#!/usr/bin/env python3
"""
Pixel-bounce (PB) flux-level tests with SHE_MetaCal.

Combines four former notebooks into one script:

    Flux_test_Metacal_3xPSF.ipynb          -> ``flux --psf-mode 3x``
    Flux_test_Metacal_DetectorPSF.ipynb    -> ``flux --psf-mode detector``
    Flux_test_Metacal-Star.ipynb           -> ``flux --psf-mode star``
    Flux_test_Metacal_alpha_beta_scan.ipynb-> ``scan``  (also the scan cells at
                                              the end of the DetectorPSF notebook)

Subcommands
-----------
flux
    For every ``gal_stamps_<flux>[_psf]`` folder: run MetaCal on the original
    stamps and on the pixel-bounced stamps (written to ``<folder>_pb/``), run
    SExtractor on both, build the pair-averaged shear estimates, then plot the
    PB-minus-original biases per flux level and log10|dg1| vs S/N.

scan
    Grid scan over the PixelBounce non-linearity parameters alpha and beta.
    The PB simulation + MetaCal is rerun for every (alpha, beta); dg1 =
    g1(PB) - g1(original) is compared with the original-catalogue S/N.
    Produces a CSV plus four kinds of plot (``--plots``):
        loglog  : log10|dg1| vs log10 S/N, linear fit per (alpha, beta)
        3d      : alpha, beta, S/N with colour = log10|dg1|
        panels  : one panel per beta, one curve per alpha
        grid    : alpha-beta heat-maps per flux level (dg1 and significance)
    The scan is expensive. Use ``--plot-only <csv>`` to redo the plots from a
    previous scan without rerunning anything.

Examples
--------
    python flux_test_metacal.py flux --psf-mode detector
    python flux_test_metacal.py flux --psf-mode star --pb alpha=0.3 beta=0.1
    python flux_test_metacal.py scan --psf-mode detector
    python flux_test_metacal.py scan --psf-mode detector \\
        --alpha 0 0.5 1 --beta -0.3 0 0.3 --plots loglog 3d
    python flux_test_metacal.py scan --psf-mode detector \\
        --plot-only pb_alpha_beta_dg1_vs_SN_detector.csv

Paths to SHE_MetaCal and arcticpy can be set with the environment variables
SHE_METACAL_PATH and ARCTIC_PATH (or --shemetacal-path / --arctic-path).
"""

import argparse
import glob
import math
import os
import pickle
import subprocess
import sys

# --------------------------------------------------------------------------
# Constants (previously the "Settings" cell)
# --------------------------------------------------------------------------
STEP = 0.01                    # metacal shear step
OBS_PIXEL_SCALE = 0.1          # arcsec / pixel, observed stamps
PSF_PIXEL_SCALE = 0.1 / 3.0    # arcsec / pixel, 3x oversampled grid
GSP = None                     # galsim GSParams
DILATE = False
PB_OVERSAMPLE = 3              # oversampling passed to add_pixel_bounce
METACAL_KEYS = ["noshear", "1p", "1m", "2p", "2m"]
PB_KEYS = ["xi", "phi", "gamma", "omega", "alpha", "beta", "xi_units"]

DEFAULT_SHE_METACAL_PATH = "/home/gtlm96/SHE_MetaCal/SHE_MetaCal/python"
DEFAULT_ARCTIC_PATH = "/home/gtlm96/arctic/python"

# One entry per original notebook. The PSF is read from ``psf_file``, wrapped
# in an InterpolatedImage with pixel scale ``psf_scale`` and drawn on an
# ``nx`` x ``nx`` grid at the same scale; the target PSFs use ``psf_scale`` too.
# NOTE: these reproduce what each notebook actually did, which does not always
# match its file name (see the README / hand-over notes).
PSF_CONFIGS = {
    # Flux_test_Metacal_3xPSF.ipynb: reads psf_detector.fits at 0.1"/px
    "3x": dict(
        psf_file="psf_detector.fits",
        psf_scale=OBS_PIXEL_SCALE,
        nx=480 // 3,
        pattern="gal_stamps_*_psf",
        pb_preset="3x",
    ),
    # Flux_test_Metacal_DetectorPSF.ipynb
    "detector": dict(
        psf_file="psf_detector_from_oversampled.fits",
        psf_scale=OBS_PIXEL_SCALE,
        nx=160,
        pattern="gal_stamps_*",
        pb_preset="detector",
    ),
    # Flux_test_Metacal-Star.ipynb: reads mock_euclid_pb.fits at 0.1/3"/px
    "star": dict(
        psf_file="mock_euclid_pb.fits",
        psf_scale=PSF_PIXEL_SCALE,
        nx=186,
        pattern="gal_stamps_*_psf",
        pb_preset="star",
    ),
}

# PixelBounce parameter sets hard-coded in the notebooks.
PB_PRESETS = {
    "3x": dict(xi=1.99, phi=1.56, gamma=1.14, omega=0.100,
               alpha=0.529, beta=-0.9943, xi_units=0.5),
    "detector": dict(xi=1.8, phi=0.26, gamma=1.0, omega=math.pi,
                     alpha=0.5, beta=-0.15, xi_units=0.5),
    "star": dict(xi=1.8, phi=0.26, gamma=1.26, omega=0.15,
                 alpha=0.5, beta=-0.15, xi_units=0.5),
}

DEFAULT_ALPHA = [0.0, 0.25, 0.5, 0.75, 1.0]
DEFAULT_BETA = [-0.30, -0.15, 0.0, 0.15, 0.30]


# --------------------------------------------------------------------------
# Lazy imports (so that ``--help`` works without the full environment)
# --------------------------------------------------------------------------
def load_dependencies(shemetacal_path, arctic_path, show=False):
    """Import the heavy / path-dependent packages into module globals."""
    global np, pd, plt, fits, ascii, galsim, tqdm
    global mcal, tools, meas, PixelBounce, add_pixel_bounce
    global TwoSlopeNorm, Rectangle

    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.patches import Rectangle
    import numpy as np
    import pandas as pd
    import galsim
    import tqdm
    from astropy.io import fits, ascii

    sys.path.append(shemetacal_path)
    sys.path.append(arctic_path)
    from SHE_MetaCal import metacal as mcal
    from SHE_MetaCal import tools
    from SHE_MetaCal import measure as meas
    from arcticpy.pixel_bounce_new import PixelBounce, add_pixel_bounce


# --------------------------------------------------------------------------
# PSF
# --------------------------------------------------------------------------
def build_psf(psf_mode, draw_method="auto"):
    """Return (image_psf, target_psfs) for the chosen PSF configuration.

    ``draw_method`` is passed to ``drawImage``. The flux notebooks used
    galsim's default ("auto", i.e. the PSF is also convolved with the pixel);
    the shear notebooks used "no_pixel".
    """
    cfg = PSF_CONFIGS[psf_mode]
    psf_input = galsim.fits.read(cfg["psf_file"], hdu=0)

    psf = galsim.InterpolatedImage(
        psf_input,
        x_interpolant="lanczos50",
        k_interpolant="lanczos50",
        wcs=galsim.PixelScale(cfg["psf_scale"]),
        gsparams=GSP,
    )
    image_psf = psf.drawImage(
        nx=cfg["nx"], ny=cfg["nx"], scale=cfg["psf_scale"], method=draw_method,
    )
    target_psfs = tools.make_target_psfs(
        [image_psf], pixel_scale=cfg["psf_scale"], step=STEP,
        dilate=DILATE, depixelize=False, pixelize=False,
    )
    return image_psf, target_psfs


# --------------------------------------------------------------------------
# PixelBounce parameters
# --------------------------------------------------------------------------
def resolve_pb_params(psf_mode, preset=None, overrides=None):
    """Preset for the PSF mode (or an explicit preset) plus KEY=VALUE overrides."""
    params = dict(PB_PRESETS[preset or PSF_CONFIGS[psf_mode]["pb_preset"]])
    for item in overrides or []:
        key, _, val = item.partition("=")
        key = key.strip()
        if key not in PB_KEYS:
            sys.exit(f"--pb: unknown parameter {key!r} (choose from {PB_KEYS})")
        val = val.strip()
        params[key] = math.pi if val.lower() == "pi" else float(val)
    return params


def apply_pixel_bounce(image, pb):
    return add_pixel_bounce(
        image,
        oversample=PB_OVERSAMPLE,
        pixel_bounce_list=[pb],
        serial_window_start=0,
        serial_window_stop=-1,
        verbosity=0,
    )


# --------------------------------------------------------------------------
# SExtractor helpers
# --------------------------------------------------------------------------
def run_sextractor(folders, sex_cmd="sex", config="default.sex",
                   param="default.param", conv="default.conv"):
    """Run SExtractor on every gal_*.fits stamp (replaces the %%bash cell)."""
    for folder in folders:
        outdir = os.path.join(folder, "sextractor")
        os.makedirs(outdir, exist_ok=True)
        for image in sorted(glob.glob(os.path.join(folder, "gal_*.fits"))):
            base = os.path.splitext(os.path.basename(image))[0]
            subprocess.run(
                [sex_cmd, image,
                 "-c", config,
                 "-PARAMETERS_NAME", param,
                 "-FILTER_NAME", conv,
                 "-CATALOG_NAME", os.path.join(outdir, base + ".cat")],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                check=False,
            )


def merge_sextractor_catalogs(folder, outfile="stamp_catalog.cat"):
    """Merge all per-stamp SExtractor catalogues in a folder into one."""
    cats = sorted(glob.glob(os.path.join(folder, "sextractor", "*.cat")))
    outfile = os.path.join(folder, outfile)

    with open(outfile, "w") as out:
        first = True
        for cat in cats:
            with open(cat) as f:
                lines = f.readlines()
            if first:
                out.writelines(lines)
                first = False
            else:
                out.writelines([l for l in lines if not l.startswith("#")])
    return outfile


def load_sextractor_catalog(folder):
    """Load the merged SExtractor catalogue (merging first if needed)."""
    catfile = os.path.join(folder, "stamp_catalog.cat")
    if not os.path.exists(catfile):
        catfile = merge_sextractor_catalogs(folder)
    return ascii.read(catfile)


# --------------------------------------------------------------------------
# Core MetaCal measurement
# --------------------------------------------------------------------------
def measure_stamp(obs_img, image_psf, target_psfs):
    """Run metacal + ellipticity measurement on one stamp.

    Returns results (raw), e ({key: (e1, e2)}), R (2x2 response matrix).
    """
    obsdict = mcal.get_all_metacal(
        [obs_img], [image_psf], target_psfs,
        wcss=[obs_img.wcs], step=STEP,
        fixnoise=False, concept_noise=False, method="auto",
    )
    results = meas.measure_ellipticities(
        obsdict, method=meas.wcsmoms_wrapper, select=True,
    )
    e = {k: (results[k]["e"][0, 0], results[k]["e"][0, 1]) for k in METACAL_KEYS}

    R11 = (e["1p"][0] - e["1m"][0]) / (2 * STEP)
    R12 = (e["2p"][0] - e["2m"][0]) / (2 * STEP)
    R21 = (e["1p"][1] - e["1m"][1]) / (2 * STEP)
    R22 = (e["2p"][1] - e["2m"][1]) / (2 * STEP)
    return results, e, np.array([[R11, R12], [R21, R22]])


def pair_average(e12):
    """Average consecutive (2i, 2i+1) rows of an (N, 2) array -> (N//2, 2).

    Assumes the sorted stamp files come in pairs (e.g. 90-degree rotated).
    """
    e12 = np.asarray(e12)
    n = len(e12) // 2
    return 0.5 * (e12[0:2 * n:2] + e12[1:2 * n:2])


def pair_shear_estimate(e12, R_mean):
    """Pair-averaged shear estimate: (e_pairs, g_pairs, g_mean, g_err)."""
    e_pairs = pair_average(e12)
    g_pairs = np.array([np.linalg.solve(R_mean, e) for e in e_pairs])
    g_mean = g_pairs.mean(axis=0)
    g_err = g_pairs.std(axis=0) / np.sqrt(len(g_pairs))
    return e_pairs, g_pairs, g_mean, g_err


def run_metacal_analysis(folders, image_psf, target_psfs, pb_params=None,
                         write_pb_stamps=True):
    """Run metacalibration over one or more flux folders.

    If ``pb_params`` is given, pixel bounce is applied to every stamp first.
    The modified stamps are written to ``<folder>_pb/`` when
    ``write_pb_stamps`` is True (the scan sets it to False so it does not
    overwrite the stamps from the main run).

    Returns {flux_level: [row dicts]}.
    """
    all_rows = {}
    pb = PixelBounce(**pb_params) if pb_params is not None else None

    for folder in folders:
        print(f"\nProcessing {folder}")
        flux_level = folder.split("_")[2]
        rows = []

        out_dir_pb = folder + "_pb"
        if pb is not None and write_pb_stamps:
            os.makedirs(out_dir_pb, exist_ok=True)

        files = sorted(glob.glob(os.path.join(folder, "gal_*.fits")))

        for i, filename in enumerate(tqdm.tqdm(files)):
            image = fits.getdata(filename)

            if pb is not None:
                image = apply_pixel_bounce(image, pb)
            obs_img = galsim.Image(image, scale=OBS_PIXEL_SCALE)

            if pb is not None and write_pb_stamps:
                fits.writeto(
                    os.path.join(out_dir_pb, f"gal_pb_{i:05d}.fits"),
                    obs_img.array, overwrite=True,
                )

            results, e, R = measure_stamp(obs_img, image_psf, target_psfs)

            for key in METACAL_KEYS:
                rows.append({
                    "Type": key,
                    "FluxLevel": flux_level,
                    "e1": e[key][0],
                    "e2": e[key][1],
                    "Tgal": results[key]["Tgal"][0],
                    "xc": results[key]["xc"][0],
                    "yc": results[key]["yc"][0],
                    "e_err": results[key]["e_err"][0],
                })

            try:
                g = np.linalg.solve(R, np.array(e["noshear"]))
            except np.linalg.LinAlgError:
                g = [np.nan, np.nan]

            rows.append({
                "Type": "Response",
                "FluxLevel": flux_level,
                "R11": R[0, 0], "R12": R[0, 1],
                "R21": R[1, 0], "R22": R[1, 1],
                "g1": g[0], "g2": g[1],
            })

        all_rows[flux_level] = rows

    return all_rows


def estimate_from_rows(rows):
    """Pair-averaged shear estimate for one flux level's rows.

    Returns df, R_mean, e_pairs, g_pairs, g_mean, g_err.
    """
    df = pd.DataFrame(rows)
    noshear = df[df["Type"] == "noshear"].reset_index(drop=True)
    response = df[df["Type"] == "Response"].reset_index(drop=True)

    R_mean = np.array([
        [response["R11"].mean(), response["R12"].mean()],
        [response["R21"].mean(), response["R22"].mean()],
    ])
    e_pairs, g_pairs, g_mean, g_err = pair_shear_estimate(
        noshear[["e1", "e2"]].to_numpy(), R_mean)
    return df, R_mean, e_pairs, g_pairs, g_mean, g_err


def create_data_frame(folders, all_rows, label, outdir="dataframes"):
    """Per-flux-level summaries, pair-averaged shear and SExtractor fluxes."""
    final = {}

    for folder in folders:
        flux_level = folder.split("_")[2]
        df, R_mean, e_pairs, g_pairs, g_mean, g_err = estimate_from_rows(
            all_rows[flux_level])

        summary = (
            df.groupby("Type")
            .agg(
                Mean_e1=("e1", "mean"), Std_e1=("e1", "std"),
                Mean_e2=("e2", "mean"), Std_e2=("e2", "std"),
                Mean_Tgal=("Tgal", "mean"),
                Mean_g1=("g1", "mean"), Mean_g2=("g2", "mean"),
            )
            .reset_index()
        )
        summary["FluxLevel"] = flux_level

        e_mean = e_pairs.mean(axis=0)
        g_est = np.linalg.solve(R_mean, e_mean)

        print("\n" + "=" * 60)
        print(f"PAIR-AVERAGED METACAL ESTIMATOR  ({folder})")
        print("=" * 60)
        print("\nMean ellipticity:\n", e_mean)
        print("\nMean response matrix:\n", R_mean)
        print("\nRecovered shear:")
        print(f"g1 = {g_est[0]:.8e}")
        print(f"g2 = {g_est[1]:.8e}")
        print("\nUsing mean response matrix:")
        print(f"g1 = {g_mean[0]:.8e} ± {g_err[0]:.8e}")
        print(f"g2 = {g_mean[1]:.8e} ± {g_err[1]:.8e}")

        cat = load_sextractor_catalog(folder)
        flux = cat["FLUX_AUTO"]
        flux_err = cat["FLUXERR_AUTO"]

        final[flux_level] = {
            "df": df,
            "summary": summary,
            "R_mean": R_mean,
            "g_pairs": g_pairs,
            "g1_mean": g_mean[0],
            "g2_mean": g_mean[1],
            "g1_err": g_err[0],
            "g2_err": g_err[1],
            "flux": flux,
            "flux_err": flux_err,
            "S/N": flux / flux_err,
        }

    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, f"final_{label}.pkl"), "wb") as f:
        pickle.dump(final, f)

    return final


def find_folders(pattern):
    folders = sorted(f for f in glob.glob(pattern)
                     if os.path.isdir(f) and not f.endswith("_pb"))
    if not folders:
        sys.exit(f"No folders match {pattern!r}")
    return folders


def finite_sn(sn):
    sn = np.asarray(sn, dtype=float)
    return sn[np.isfinite(sn)]


def _save(fig_or_plt, path, show, **kw):
    fig_or_plt.savefig(path, **kw)
    if show:
        plt.show()
    plt.close("all")


# --------------------------------------------------------------------------
# Plots for the flux test
# --------------------------------------------------------------------------
def plot_pixel_bounce_bias(signal, results, results_pb, tag, outdir=".",
                           show=False):
    """Mean (PB - original) bias and standard error at one flux level."""
    signal = str(signal)
    orig, pb = results[signal], results_pb[signal]

    orig_ns = orig["df"][orig["df"]["Type"] == "noshear"]
    pb_ns = pb["df"][pb["df"]["Type"] == "noshear"]

    cols = ["e1", "e2", "Tgal", "xc", "yc"]
    bias, err = [], []

    for c in cols:
        d = pb_ns[c].to_numpy() - orig_ns[c].to_numpy()
        bias.append(np.mean(d))
        err.append(np.std(d) / np.sqrt(len(d)))

    # Fractional flux bias
    F_orig, F_pb = np.mean(orig["flux"]), np.mean(pb["flux"])
    sigma_orig = np.sqrt(np.sum(orig["flux_err"] ** 2)) / len(orig["flux_err"])
    sigma_pb = np.sqrt(np.sum(pb["flux_err"] ** 2)) / len(pb["flux_err"])
    bias.append((F_pb - F_orig) / F_orig)
    err.append(np.sqrt((sigma_pb / F_orig) ** 2
                       + ((F_pb * sigma_orig) / F_orig ** 2) ** 2))

    # Shear biases
    for k in (0, 1):
        d = pb["g_pairs"][:, k] - orig["g_pairs"][:, k]
        bias.append(np.mean(d))
        err.append(np.std(d) / np.sqrt(len(d)))

    labels = ["e1", "e2", "Tgal", "xc", "yc", "flux", "g1", "g2"]

    print(f"\nPixel bounce biases for signal = {signal}")
    print("-" * 45)
    for lab, b, e in zip(labels, bias, err):
        print(f"{lab:5s}: {b:+.6e} ± {e:.6e}")

    plt.figure(figsize=(8, 5))
    plt.errorbar(bias, np.arange(len(labels)), xerr=err, fmt="o", capsize=4)
    plt.axvline(0, color="k", ls="--")
    plt.yticks(np.arange(len(labels)), labels)
    plt.xlabel("Pixel bounce − Original")
    plt.title(f"Signal = {signal}")
    plt.tight_layout()
    _save(plt, os.path.join(outdir, f"Flux{signal}_{tag}.pdf"), show)
    return bias, err


def plot_dg1_vs_SN(results, results_pb, sn_stat="mean",
                   savename="dg1_vs_SN.pdf", show=False):
    """log10|dg1| (PB - original) against S/N, one point per flux level.

    Error bars are propagated to log10 space as sigma / (|dg1| ln 10).
    """
    sn_func = np.nanmean if sn_stat == "mean" else np.nanmedian
    SN, dg1, dg1_err, levels = [], [], [], []

    for level in results:
        orig, pb = results[level], results_pb[level]
        n = min(len(orig["g_pairs"]), len(pb["g_pairs"]))
        d = pb["g_pairs"][:n, 0] - orig["g_pairs"][:n, 0]

        levels.append(level)
        SN.append(sn_func(finite_sn(orig["S/N"])))
        dg1.append(np.mean(d))
        dg1_err.append(np.std(d) / np.sqrt(len(d)))

    order = np.argsort(SN)
    SN = np.array(SN)[order]
    dg1 = np.array(dg1)[order]
    dg1_err = np.array(dg1_err)[order]
    levels = [levels[i] for i in order]

    with np.errstate(divide="ignore", invalid="ignore"):
        log_dg1 = np.log10(np.abs(dg1))
        log_err = dg1_err / (np.abs(dg1) * np.log(10))

    plt.figure(figsize=(8, 5))
    plt.errorbar(SN, log_dg1, yerr=log_err, fmt="o-", capsize=4)
    for x, y, lab in zip(SN, log_dg1, levels):
        plt.annotate(lab, (x, y), textcoords="offset points",
                     xytext=(5, 5), fontsize=8)
    plt.xscale("log")
    plt.xlabel("S/N")
    plt.ylabel(r"$\log_{10}|\Delta g_1|$ (pixel bounce $-$ original)")
    plt.title(r"Change in $g_1$ vs S/N")
    plt.tight_layout()
    _save(plt, savename, show)
    return SN, log_dg1, log_err


# --------------------------------------------------------------------------
# alpha-beta scan
# --------------------------------------------------------------------------
def load_or_compute_orig(psf_mode, folders, image_psf, target_psfs, outdir,
                         sex_cmd, skip_sextractor, recompute):
    """Original (no-PB) results; reuse the pickle from ``flux`` if present."""
    dfdir = os.path.join(outdir, "dataframes")
    pkl = os.path.join(dfdir, f"final_{psf_mode}_orig.pkl")
    if os.path.exists(pkl) and not recompute:
        print(f"Reusing original (no-PB) results from {pkl}")
        with open(pkl, "rb") as f:
            return pickle.load(f)

    final = run_metacal_analysis(folders, image_psf, target_psfs)
    if not skip_sextractor:
        run_sextractor(folders, sex_cmd=sex_cmd)
    for folder in folders:
        merge_sextractor_catalogs(folder)
    return create_data_frame(folders, final, f"{psf_mode}_orig", dfdir)


def run_alpha_beta_scan(folders, results, image_psf, target_psfs, base_pb,
                        alphas, betas, outdir, tag):
    """Rerun PB + MetaCal for every (alpha, beta); compare with ``results``.

    S/N always comes from the original catalogues, so the x-axis is fixed
    across the scan. Returns the scan DataFrame (also written to CSV).
    """
    levels = [f.split("_")[2] for f in folders]
    scan_rows, raw_g = [], {}

    for alpha in alphas:
        for beta in betas:
            print(f"\nAlpha-beta scan: alpha={alpha:g}, beta={beta:g}")
            pb_params = {**base_pb, "alpha": float(alpha), "beta": float(beta)}
            raw = run_metacal_analysis(folders, image_psf, target_psfs,
                                       pb_params=pb_params,
                                       write_pb_stamps=False)
            raw_g[(float(alpha), float(beta))] = {}

            for level in levels:
                if level not in results:
                    print(f"  flux level {level} not in original results; skipped")
                    continue
                orig = results[level]
                _, _, _, g_pairs, _, _ = estimate_from_rows(raw[level])
                raw_g[(float(alpha), float(beta))][level] = g_pairs

                n = min(len(orig["g_pairs"]), len(g_pairs))
                if n == 0:
                    continue
                dg1_pairs = g_pairs[:n, 0] - orig["g_pairs"][:n, 0]
                n_ok = int(np.sum(np.isfinite(dg1_pairs)))
                sn = finite_sn(orig["S/N"])

                scan_rows.append({
                    "alpha": float(alpha),
                    "beta": float(beta),
                    "flux_level": str(level),
                    "SN_mean_original": np.mean(sn) if sn.size else np.nan,
                    "SN_median_original": np.median(sn) if sn.size else np.nan,
                    "dg1_mean": np.nanmean(dg1_pairs),
                    "dg1_sem": (np.nanstd(dg1_pairs, ddof=1) / np.sqrt(n_ok)
                                if n_ok > 1 else np.nan),
                    "n_pairs": n_ok,
                })

    scan_df = pd.DataFrame(scan_rows)
    os.makedirs(outdir, exist_ok=True)
    csv = os.path.join(outdir, f"pb_alpha_beta_dg1_vs_SN_{tag}.csv")
    scan_df.to_csv(csv, index=False)
    print(f"Saved scan results to {csv}")

    dfdir = os.path.join(outdir, "dataframes")
    os.makedirs(dfdir, exist_ok=True)
    with open(os.path.join(dfdir, f"pb_alpha_beta_scan_{tag}.pkl"), "wb") as f:
        pickle.dump(raw_g, f)   # {(alpha, beta): {flux_level: g_pairs}}
    return scan_df


def plot_loglog_fits(scan_df, outdir=".", show=False):
    """log10|dg1| vs log10 S/N, one linear fit per (alpha, beta)."""
    fit_results = []
    fig, ax = plt.subplots(figsize=(10, 7))

    for (alpha, beta), sub in scan_df.groupby(["alpha", "beta"]):
        x = sub["SN_mean_original"].to_numpy(float)
        y = np.abs(sub["dg1_mean"].to_numpy(float))
        order = np.argsort(x)
        x, y = x[order], y[order]

        valid = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
        x, y = x[valid], y[valid]
        if len(x) < 2:
            print(f"alpha={alpha:g}, beta={beta:g}: not enough valid points "
                  "for a linear fit.")
            continue

        # log10|dg1| = slope * log10(S/N) + intercept
        slope, intercept = np.polyfit(np.log10(x), np.log10(y), 1)
        fit_results.append({"alpha": alpha, "beta": beta, "slope": slope,
                            "intercept": intercept, "n_points": len(x)})

        line_x = np.logspace(np.log10(x.min()), np.log10(x.max()), 100)
        line_y = 10 ** intercept * line_x ** slope
        ax.loglog(x, y, "o", markersize=4)
        ax.loglog(line_x, line_y, "-", linewidth=1.3,
                  label=rf"$\alpha={alpha:.2f},\ \beta={beta:.2f}$ "
                        rf"(slope={slope:.2f})")
        print(f"alpha={alpha:.2f}, beta={beta:.2f}: slope = {slope:.6f}, "
              f"intercept = {intercept:.6e}")

    ax.set_xlabel("S/N")
    ax.set_ylabel(r"$|\Delta g_1|$ (pixel bounce vs original)")
    ax.set_title(r"Pixel Bounce shear bias vs S/N: varying $\alpha$ and $\beta$")
    ax.grid(True, which="both", alpha=0.25)
    if fit_results:
        ax.legend(fontsize=7, ncol=2, loc="best")
    fig.tight_layout()
    _save(fig, os.path.join(outdir, "dg1_vs_SN_alpha_beta_all.pdf"), show,
          dpi=300)

    print("\nFitted slopes (ranked by |slope|):")
    for r in sorted(fit_results, key=lambda item: abs(item["slope"])):
        print(f"alpha={r['alpha']:.2f}, beta={r['beta']:.2f}: "
              f"slope={r['slope']:.5f}")
    return fit_results


def plot_3d(scan_df, outdir=".", show=False):
    """alpha, beta, S/N with colour = log10|dg1|."""
    sn = scan_df["SN_mean_original"].to_numpy(float)
    bias = np.abs(scan_df["dg1_mean"].to_numpy(float))
    valid = np.isfinite(sn) & np.isfinite(bias) & (sn > 0) & (bias > 0)
    if not valid.any():
        print("3d plot: no valid points, skipped")
        return

    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection="3d")
    scatter = ax.scatter(
        scan_df["alpha"].to_numpy(float)[valid],
        scan_df["beta"].to_numpy(float)[valid],
        sn[valid],
        c=np.log10(bias[valid]), cmap="viridis", s=55, alpha=0.9,
        depthshade=True,
    )
    ax.set_xlabel(r"$\alpha$", labelpad=12)
    ax.set_ylabel(r"$\beta$", labelpad=12)
    ax.set_zlabel("S/N", labelpad=12)
    cbar = fig.colorbar(scatter, ax=ax, pad=0.12, shrink=0.75)
    cbar.set_label(r"$\log_{10}|\Delta g_1|$")
    ax.set_title(r"Pixel Bounce: $\alpha$, $\beta$ and S/N dependence", pad=20)
    ax.view_init(elev=25, azim=45)
    fig.tight_layout()
    _save(fig, os.path.join(outdir, "3D_alpha_beta_SN_bias.pdf"), show, dpi=300)


def plot_scan_panels(scan_df, outdir=".", show=False):
    """One panel per beta, one curve per alpha: dg1 vs median S/N."""
    alphas = np.sort(scan_df["alpha"].unique())
    betas = np.sort(scan_df["beta"].unique())

    fig, axes = plt.subplots(
        1, len(betas), figsize=(5 * len(betas) if len(betas) > 1 else 8, 4.5),
        sharey=True, squeeze=False)
    axes = axes.ravel()

    for ax, beta in zip(axes, betas):
        subset_beta = scan_df[np.isclose(scan_df["beta"], beta)]
        for alpha in alphas:
            sub = subset_beta[np.isclose(subset_beta["alpha"], alpha)].copy()
            sub = sub[np.isfinite(sub["SN_median_original"])
                      & np.isfinite(sub["dg1_mean"])]
            sub = sub.sort_values("SN_median_original")
            if sub.empty:
                continue
            ax.errorbar(sub["SN_median_original"], sub["dg1_mean"],
                        yerr=sub["dg1_sem"], marker="o", linestyle="-",
                        capsize=3, label=rf"$\alpha={alpha:g}$")
        ax.axhline(0, color="k", linestyle="--", linewidth=1)
        ax.set_xscale("log")
        ax.set_xlabel("Original catalogue S/N (median)")
        ax.set_title(rf"$\beta={beta:g}$")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(fontsize=8)

    axes[0].set_ylabel(
        r"$\Delta g_1 = g_1(\mathrm{PB}) - g_1(\mathrm{original})$")
    fig.suptitle(r"Pixel-bounce shear change vs S/N across $\alpha,\beta$")
    fig.tight_layout()
    _save(fig, os.path.join(outdir, "pb_alpha_beta_dg1_vs_SN.pdf"), show,
          bbox_inches="tight")


def plot_alpha_beta_grid(scan_df, value="dg1_mean", ncols=3, show_values=True,
                         nsigma=2.0, baseline=(0.5, -0.15), savename=None,
                         show=False):
    """alpha-beta heat-map per flux level.

    value : "dg1_mean"     -> colour = Delta g1
            "significance" -> colour = Delta g1 / SEM  (sigma from zero)
    Cells with |Delta g1| < nsigma * SEM get grey text (consistent with zero).
    baseline : (alpha, beta) of the existing PB run, outlined with a black box.
    """
    lev = (scan_df.groupby("flux_level")["SN_median_original"]
           .median().sort_values())
    n = len(lev)
    ncols = min(ncols, n)
    nrows = int(np.ceil(n / ncols))

    df = scan_df.copy()
    df["significance"] = df["dg1_mean"] / df["dg1_sem"]
    cbar_label = {"dg1_mean": r"$\Delta g_1$ (PB $-$ original)",
                  "significance": r"$\Delta g_1$ / SEM  [$\sigma$]"}[value]

    # shared, symmetric colour scale so panels are directly comparable
    vals = df[value].to_numpy(float)
    vals = vals[np.isfinite(vals)]
    vmax = np.max(np.abs(vals)) if vals.size else 1.0
    vmax = vmax if np.isfinite(vmax) and vmax > 0 else 1.0
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-vmax, vmax=vmax)

    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 4.0 * nrows),
                             sharex=True, sharey=True, squeeze=False,
                             constrained_layout=True)
    flat = axes.ravel()
    mesh = None

    for ax, (level, sn) in zip(flat, lev.items()):
        sub = df[df["flux_level"] == level]
        Z = sub.pivot(index="beta", columns="alpha", values=value)
        Zs = sub.pivot(index="beta", columns="alpha", values="dg1_sem")
        Zd = sub.pivot(index="beta", columns="alpha", values="dg1_mean")
        a, b = Z.columns.to_numpy(float), Z.index.to_numpy(float)

        mesh = ax.pcolormesh(a, b, Z.to_numpy(), cmap="RdBu_r", norm=norm,
                             shading="nearest")

        if show_values:
            for i, bv in enumerate(b):
                for j, av in enumerate(a):
                    v = Z.to_numpy()[i, j]
                    if not np.isfinite(v):
                        continue
                    null = abs(Zd.to_numpy()[i, j]) < nsigma * Zs.to_numpy()[i, j]
                    txt = f"{v:.1f}" if value == "significance" else f"{v:.1e}"
                    ax.text(av, bv, txt, ha="center", va="center",
                            fontsize=6.5, color="0.55" if null else "k")

        if baseline is not None:
            ia = np.argmin(np.abs(a - baseline[0]))
            ib = np.argmin(np.abs(b - baseline[1]))
            if np.isclose(a[ia], baseline[0]) and np.isclose(b[ib], baseline[1]):
                da = np.min(np.diff(a)) if len(a) > 1 else 1
                db = np.min(np.diff(b)) if len(b) > 1 else 1
                ax.add_patch(Rectangle((a[ia] - da / 2, b[ib] - db / 2), da, db,
                                       fill=False, ec="k", lw=1.8))

        ax.set_title(f"flux {level}   (median S/N = {sn:.1f})", fontsize=10)
        ax.set_xticks(a)
        ax.set_yticks(b)

    for ax in flat[n:]:
        ax.set_visible(False)
    for ax in axes[-1, :]:
        ax.set_xlabel(r"$\alpha$")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$\beta$")

    fig.colorbar(mesh, ax=axes, shrink=0.85, label=cbar_label)
    fig.suptitle(r"Pixel-bounce shear change in the $\alpha$-$\beta$ plane, "
                 "by S/N\n(grey text: consistent with zero; boxed: existing "
                 "PB parameters)", fontsize=11)
    if savename:
        fig.savefig(savename, bbox_inches="tight")
    if show:
        plt.show()
    plt.close("all")


# --------------------------------------------------------------------------
# Subcommand drivers
# --------------------------------------------------------------------------
def cmd_flux(args):
    os.makedirs(args.outdir, exist_ok=True)
    cfg = PSF_CONFIGS[args.psf_mode]
    tag = args.psf_mode

    image_psf, target_psfs = build_psf(tag, args.draw_method)
    pb_params = resolve_pb_params(tag, args.pb_preset, args.pb)
    print("PixelBounce parameters:", pb_params)

    folders = find_folders(args.pattern or cfg["pattern"])
    folders_pb = [f + "_pb" for f in folders]

    final = run_metacal_analysis(folders, image_psf, target_psfs)
    final_pb = run_metacal_analysis(folders, image_psf, target_psfs,
                                    pb_params=pb_params)

    if not args.skip_sextractor:
        run_sextractor(folders + folders_pb, sex_cmd=args.sex_cmd)
    for folder in folders + folders_pb:
        merge_sextractor_catalogs(folder)

    dfdir = os.path.join(args.outdir, "dataframes")
    results = create_data_frame(folders, final, f"{tag}_orig", dfdir)
    results_pb = create_data_frame(folders_pb, final_pb, f"{tag}_pb", dfdir)

    for signal in results:
        plot_pixel_bounce_bias(signal, results, results_pb, tag,
                               outdir=args.outdir, show=args.show)

    plot_dg1_vs_SN(results, results_pb,
                   savename=os.path.join(args.outdir, f"dg1_vs_SN_{tag}.pdf"),
                   show=args.show)


def cmd_scan(args):
    os.makedirs(args.outdir, exist_ok=True)
    cfg = PSF_CONFIGS[args.psf_mode]
    tag = args.psf_mode
    base_pb = resolve_pb_params(tag, args.pb_preset, args.pb)
    baseline = (base_pb["alpha"], base_pb["beta"])

    if args.plot_only:
        scan_df = pd.read_csv(args.plot_only)
        scan_df["flux_level"] = scan_df["flux_level"].astype(str)
    else:
        image_psf, target_psfs = build_psf(tag, args.draw_method)
        folders = find_folders(args.pattern or cfg["pattern"])
        results = load_or_compute_orig(
            tag, folders, image_psf, target_psfs, args.outdir, args.sex_cmd,
            args.skip_sextractor, args.recompute_orig)
        print("Fixed PixelBounce parameters:",
              {k: v for k, v in base_pb.items() if k not in ("alpha", "beta")})
        scan_df = run_alpha_beta_scan(
            folders, results, image_psf, target_psfs, base_pb,
            args.alpha, args.beta, args.outdir, tag)

    plots = set(args.plots)
    if "all" in plots:
        plots = {"loglog", "3d", "panels", "grid"}

    if "loglog" in plots:
        plot_loglog_fits(scan_df, args.outdir, args.show)
    if "3d" in plots:
        plot_3d(scan_df, args.outdir, args.show)
    if "panels" in plots:
        plot_scan_panels(scan_df, args.outdir, args.show)
    if "grid" in plots:
        plot_alpha_beta_grid(
            scan_df, value="dg1_mean", baseline=baseline, show=args.show,
            savename=os.path.join(args.outdir, "pb_alpha_beta_grid_dg1.pdf"))
        plot_alpha_beta_grid(
            scan_df, value="significance", baseline=baseline, show=args.show,
            savename=os.path.join(args.outdir,
                                  "pb_alpha_beta_grid_significance.pdf"))


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def build_parser():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--psf-mode", choices=sorted(PSF_CONFIGS),
                        default="detector")
    common.add_argument("--pattern", default=None,
                        help="glob for the stamp folders (default depends on "
                             "--psf-mode: gal_stamps_*_psf for 3x/star, "
                             "gal_stamps_* for detector)")
    common.add_argument("--pb-preset", choices=sorted(PB_PRESETS), default=None,
                        help="PixelBounce parameter set (default: the one the "
                             "chosen --psf-mode notebook used)")
    common.add_argument("--pb", nargs="+", metavar="KEY=VALUE", default=None,
                        help="override PixelBounce parameters, e.g. "
                             "--pb alpha=0.3 beta=0.1 omega=pi")
    common.add_argument("--draw-method", choices=["auto", "no_pixel"],
                        default="auto",
                        help="galsim drawImage method for the PSF (flux "
                             "notebooks used auto; shear notebooks no_pixel)")
    common.add_argument("--sex-cmd", default="sex", help="SExtractor executable")
    common.add_argument("--skip-sextractor", action="store_true",
                        help="reuse existing sextractor/*.cat files")
    common.add_argument("--shemetacal-path",
                        default=os.environ.get("SHE_METACAL_PATH",
                                               DEFAULT_SHE_METACAL_PATH))
    common.add_argument("--arctic-path",
                        default=os.environ.get("ARCTIC_PATH",
                                               DEFAULT_ARCTIC_PATH))
    common.add_argument("--outdir", default=".",
                        help="where plots / CSV / dataframes/ are written")
    common.add_argument("--show", action="store_true",
                        help="display plots interactively as well as saving")

    sub = p.add_subparsers(dest="command", required=True)

    f = sub.add_parser("flux", parents=[common],
                       help="PB vs original at each flux level")
    f.set_defaults(func=cmd_flux)

    s = sub.add_parser("scan", parents=[common],
                       help="alpha-beta scan of the PB non-linearity")
    s.add_argument("--alpha", nargs="+", type=float, default=DEFAULT_ALPHA)
    s.add_argument("--beta", nargs="+", type=float, default=DEFAULT_BETA)
    s.add_argument("--plots", nargs="+", default=["all"],
                   choices=["all", "loglog", "3d", "panels", "grid"])
    s.add_argument("--plot-only", metavar="CSV", default=None,
                   help="skip the scan; redo the plots from a saved scan CSV")
    s.add_argument("--recompute-orig", action="store_true",
                   help="ignore dataframes/final_<mode>_orig.pkl and rerun the "
                        "no-PB MetaCal measurement")
    s.set_defaults(func=cmd_scan)
    return p


def main():
    args = build_parser().parse_args()
    load_dependencies(args.shemetacal_path, args.arctic_path, show=args.show)
    args.func(args)


if __name__ == "__main__":
    main()
