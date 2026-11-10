#!/usr/bin/env python3
"""
Pixel-bounce (PB) shear tests with SHE_MetaCal.

Combines four former notebooks into one script:

    Shear_test_Metacal_3xPSF.ipynb       -> ``shear --psf-mode 3x``
    Shear_test_Metacal_DetectorPSF.ipynb -> ``shear --psf-mode detector``
    Shear_test_Metacal_StarPBPSF.ipynb   -> ``shear --psf-mode starpb``
    Shear_test_Metacal_sweep.ipynb       -> ``sweep``

Subcommands
-----------
shear
    For every ``gal_stamps_<flux>_<shear>`` folder: run MetaCal on the original
    stamps and on the pixel-bounced stamps, run SExtractor on both, build the
    per-shear-level summaries, plot the PB-minus-original biases and the g1
    shear-recovery (slope / intercept) plot.

sweep
    One-at-a-time sensitivity of the additive bias (c1) to each PixelBounce
    parameter, using only the zero-shear folder.

Examples
--------
    python shear_test_metacal.py shear --psf-mode 3x
    python shear_test_metacal.py shear --psf-mode detector --pattern "gal_stamps_1300_0*"
    python shear_test_metacal.py sweep --n-points 5 --n-files 100

Paths to SHE_MetaCal and arcticpy can be set with the environment variables
SHE_METACAL_PATH and ARCTIC_PATH (or --shemetacal-path / --arctic-path).
"""

import argparse
import glob
import os
import pickle
import subprocess
import sys

# --------------------------------------------------------------------------
# Constants (previously the "Settings" cell)
# --------------------------------------------------------------------------
STEP = 0.01                    # metacal shear step
OBS_PIXEL_SCALE = 0.1          # arcsec / pixel, observed stamps
PSF_OVERSAMPLE = 3
PSF_PIXEL_SCALE = OBS_PIXEL_SCALE / PSF_OVERSAMPLE
PSF_BOXSIZE = 480              # pixels, at the oversampled scale
GSP = None                     # galsim GSParams
DILATE = False
PB_OVERSAMPLE = 3              # oversampling passed to add_pixel_bounce
METACAL_KEYS = ["noshear", "1p", "1m", "2p", "2m"]

DEFAULT_SHE_METACAL_PATH = "/home/gtlm96/SHE_MetaCal/SHE_MetaCal/python"
DEFAULT_ARCTIC_PATH = "/home/gtlm96/arctic/python"

# Which PSF image to use and how to sample it.
#   oversampled=True : PSF is on the 0.1/3 arcsec grid (480x480)
#   oversampled=False: PSF is already on the 0.1 arcsec detector grid (160x160)
PSF_CONFIGS = {
    "3x": dict(
        psf_file="psf.fits",
        oversampled=True,
        label="3x PSF",
        title="Shear recovery: 3x oversampled PSF",
    ),
    "detector": dict(
        psf_file="psf_detector_from_oversampled.fits",
        oversampled=False,
        label="Detector PSF",
        title="Shear recovery: Detector sampled PSF",
    ),
    "starpb": dict(
        psf_file="star_euclid_image_unit_pb.fits",
        oversampled=False,
        label="Star PB PSF",
        title="Shear recovery: Star PB PSF",
    ),
}

# Two PixelBounce parameter sets were hard-coded in the original notebooks:
# the shear-test notebooks used "shear", the sweep notebook used "sweep".
PB_PRESETS = {
    "shear": dict(xi=1.8, phi=0.26, gamma=1.26, omega=0.15,
                  alpha=0.5, beta=-0.15, xi_units=0.5),
    "sweep": dict(xi=1.8, phi=1.7, gamma=1.0, omega=3.141592653589793,
                  alpha=0.5, beta=0.3, xi_units=0.5),
}

# Folder-name shear label -> input g1
SHEAR_MAP = {
    "0000": 0.000,
    "0005": 0.005, "0005n": -0.005,
    "001": 0.010, "001n": -0.010,
    "002": 0.020, "002n": -0.020,
}


# --------------------------------------------------------------------------
# Lazy imports (so that ``--help`` works without the full environment)
# --------------------------------------------------------------------------
def load_dependencies(shemetacal_path, arctic_path, show=False):
    """Import the heavy / path-dependent packages into module globals."""
    global np, pd, plt, fits, ascii, galsim, tqdm
    global mcal, tools, meas, PixelBounce, add_pixel_bounce

    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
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
def build_psf(psf_mode):
    """Return (image_psf, target_psfs) for the chosen PSF configuration."""
    cfg = PSF_CONFIGS[psf_mode]
    psf_input = galsim.fits.read(cfg["psf_file"], hdu=0)

    if cfg["oversampled"]:
        wcs_scale = PSF_PIXEL_SCALE
        nx = PSF_BOXSIZE
    else:
        wcs_scale = OBS_PIXEL_SCALE
        nx = PSF_BOXSIZE // PSF_OVERSAMPLE

    psf = galsim.InterpolatedImage(
        psf_input,
        x_interpolant="lanczos50",
        k_interpolant="lanczos50",
        wcs=galsim.PixelScale(wcs_scale),
        gsparams=GSP,
    )
    image_psf = psf.drawImage(nx=nx, ny=nx, scale=wcs_scale, method="no_pixel")

    target_psfs = tools.make_target_psfs(
        [image_psf], pixel_scale=wcs_scale, step=STEP,
        dilate=DILATE, depixelize=False, pixelize=False,
    )
    return image_psf, target_psfs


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
# Core MetaCal measurement (shared by the shear pipeline and the sweep)
# --------------------------------------------------------------------------
def apply_pixel_bounce(image, pb):
    return add_pixel_bounce(
        image,
        oversample=PB_OVERSAMPLE,
        pixel_bounce_list=[pb],
        serial_window_start=0,
        serial_window_stop=-1,
        verbosity=0,
    )


def measure_stamp(obs_img, image_psf, target_psfs):
    """Run metacal + ellipticity measurement on one stamp.

    Returns
    -------
    results : dict   raw measure_ellipticities output
    e       : dict   {key: (e1, e2)} for each metacal key
    R       : (2, 2) response matrix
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
    """Average consecutive (2i, 2i+1) rows of an (N, 2) array -> (N//2, 2)."""
    e12 = np.asarray(e12)
    n = len(e12) // 2
    return 0.5 * (e12[0:2 * n:2] + e12[1:2 * n:2])


def pair_shear_estimate(e12, R_mean):
    """Pair-averaged shear estimate and its error.

    Returns g_pairs (n_pairs, 2), g_mean (2,), g_err (2,).
    """
    e_pairs = pair_average(e12)
    g_pairs = np.array([np.linalg.solve(R_mean, e) for e in e_pairs])
    g_mean = g_pairs.mean(axis=0)
    g_err = g_pairs.std(axis=0) / np.sqrt(len(g_pairs))
    return e_pairs, g_pairs, g_mean, g_err


# --------------------------------------------------------------------------
# Shear pipeline
# --------------------------------------------------------------------------
def run_metacal_analysis(folders, image_psf, target_psfs, pb_params=None):
    """Run metacalibration over one or more stamp folders.

    If ``pb_params`` is given, pixel bounce is applied to every stamp first and
    the modified stamps are written to ``<folder>_pb/``.

    Returns {shear_level: [row dicts]}.
    """
    all_rows = {}
    pb = PixelBounce(**pb_params) if pb_params is not None else None

    for folder in folders:
        print(f"\nProcessing {folder}")
        shear_level = folder.split("_")[3]
        rows = []

        if pb is not None:
            out_dir_pb = folder + "_pb"
            os.makedirs(out_dir_pb, exist_ok=True)

        files = sorted(glob.glob(os.path.join(folder, "gal_*.fits")))

        for i, filename in enumerate(tqdm.tqdm(files)):
            image = fits.getdata(filename)

            if pb is not None:
                image = apply_pixel_bounce(image, pb)
                obs_img = galsim.Image(image, scale=OBS_PIXEL_SCALE)
                fits.writeto(
                    os.path.join(out_dir_pb, f"gal_pb_{i:05d}.fits"),
                    obs_img.array, overwrite=True,
                )
            else:
                obs_img = galsim.Image(image, scale=OBS_PIXEL_SCALE)

            results, e, R = measure_stamp(obs_img, image_psf, target_psfs)

            for key in METACAL_KEYS:
                rows.append({
                    "Type": key,
                    "ShearLevel": shear_level,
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
                "ShearLevel": shear_level,
                "R11": R[0, 0], "R12": R[0, 1],
                "R21": R[1, 0], "R22": R[1, 1],
                "g1": g[0], "g2": g[1],
            })

        all_rows[shear_level] = rows

    return all_rows


def create_data_frame(folders, all_rows, label, outdir="dataframes"):
    """Build per-shear-level summaries and the pair-averaged shear estimate."""
    final = {}

    for folder in folders:
        shear_level = folder.split("_")[3]
        df = pd.DataFrame(all_rows[shear_level])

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
        summary["ShearLevel"] = shear_level

        noshear = df[df["Type"] == "noshear"].reset_index(drop=True)
        response = df[df["Type"] == "Response"].reset_index(drop=True)

        R_mean = np.array([
            [response["R11"].mean(), response["R12"].mean()],
            [response["R21"].mean(), response["R22"].mean()],
        ])

        e_pairs, g_pairs, g_mean, g_err = pair_shear_estimate(
            noshear[["e1", "e2"]].to_numpy(), R_mean)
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

        final[shear_level] = {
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


# --------------------------------------------------------------------------
# Plots for the shear pipeline
# --------------------------------------------------------------------------
def plot_pixel_bounce_bias(signal, results, results_pb, outdir=".", show=False):
    """Mean (PB - original) bias and standard error at one shear level."""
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
    plt.savefig(os.path.join(outdir, f"Flux{signal}.pdf"))
    if show:
        plt.show()
    plt.close()
    return bias, err


def _collect_g1(folders, final):
    """Return (input g1, recovered g1, error) sorted by input g1."""
    g_in, g_out, g_err = [], [], []
    for folder in folders:
        level = folder.split("_")[3]
        if level not in SHEAR_MAP:
            continue
        g_in.append(SHEAR_MAP[level])
        g_out.append(final[level]["g1_mean"])
        g_err.append(final[level]["g1_err"])
    order = np.argsort(g_in)
    return (np.array(g_in)[order], np.array(g_out)[order],
            np.array(g_err)[order])


def plot_shear_recovery(folders, folders_pb, final, final_pb, psf_mode,
                        outdir=".", show=False):
    """Recovered vs input g1 with and without PB, plus linear fits."""
    cfg = PSF_CONFIGS[psf_mode]
    g_in, g_no, e_no = _collect_g1(folders, final)
    g_in_pb, g_pb, e_pb = _collect_g1(folders_pb, final_pb)

    slope_no, icpt_no = np.polyfit(g_in, g_no, 1)
    slope_pb, icpt_pb = np.polyfit(g_in_pb, g_pb, 1)

    x = np.linspace(g_in.min() - 0.002, g_in.max() + 0.002, 200)

    plt.figure(figsize=(10, 7))
    plt.errorbar(g_in, g_no, yerr=e_no, fmt="o", markersize=8, capsize=3,
                 label=f"{cfg['label']}, no PB")
    plt.plot(x, slope_no * x + icpt_no, "-",
             label=f"{cfg['label']} no PB fit: slope = {slope_no:.3f}, "
                   f"intercept = {icpt_no:.2e}")
    plt.errorbar(g_in_pb, g_pb, yerr=e_pb, fmt="s", markersize=8, capsize=3,
                 label=f"{cfg['label']}, with PB")
    plt.plot(x, slope_pb * x + icpt_pb, "-",
             label=f"{cfg['label']} PB fit: slope = {slope_pb:.3f}, "
                   f"intercept = {icpt_pb:.2e}")
    plt.plot(x, x, ":", label="Ideal: y = x")
    plt.axhline(0, linewidth=0.8)
    plt.axvline(0, linewidth=0.8)
    plt.xlabel(r"Input $g_1$")
    plt.ylabel(r"Recovered $g_1$")
    plt.title(cfg["title"])
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"shear_recovery_{psf_mode}.pdf"))
    if show:
        plt.show()
    plt.close()

    print("=" * 60)
    print("LINEAR SHEAR RECOVERY FITS")
    print("=" * 60)
    print(f"{cfg['label']}, no PB:   slope = {slope_no:.6f}, "
          f"intercept = {icpt_no:.6e}")
    print(f"{cfg['label']}, with PB: slope = {slope_pb:.6f}, "
          f"intercept = {icpt_pb:.6e}")
    print("=" * 60)


# --------------------------------------------------------------------------
# PixelBounce parameter sweep (additive bias at zero input shear)
# --------------------------------------------------------------------------
def compute_additive_bias(folder, pb, image_psf, target_psfs, n_files=None):
    """Apply ``pb`` to the stamps in a zero-shear folder, run MetaCal, and
    return the pair-averaged recovered (g1, g2) -- i.e. the additive bias --
    and its standard error."""
    files = sorted(glob.glob(os.path.join(folder, "gal_*.fits")))
    if n_files is not None:
        files = files[:n_files]

    e_noshear, Rs = [], []
    for filename in files:
        image_pb = apply_pixel_bounce(fits.getdata(filename), pb)
        obs_img = galsim.Image(image_pb, scale=OBS_PIXEL_SCALE)
        _, e, R = measure_stamp(obs_img, image_psf, target_psfs)
        e_noshear.append(e["noshear"])
        Rs.append(R)

    R_mean = np.mean(Rs, axis=0)
    _, _, g_mean, g_err = pair_shear_estimate(np.array(e_noshear), R_mean)
    return g_mean, g_err


def sweep_pb_parameter(folder, base_params, param_name, values,
                       image_psf, target_psfs, n_files=None, verbose=True):
    """Vary one PixelBounce parameter, holding the rest at base_params."""
    g1, g1e, g2, g2e = [], [], [], []

    for v in values:
        params = dict(base_params)
        params[param_name] = v
        g_mean, g_err = compute_additive_bias(
            folder, PixelBounce(**params), image_psf, target_psfs,
            n_files=n_files)
        g1.append(g_mean[0]); g1e.append(g_err[0])
        g2.append(g_mean[1]); g2e.append(g_err[1])

        if verbose:
            print(f"{param_name} = {v:+.4f}  ->  "
                  f"c1 = {g_mean[0]:+.4e} ± {g_err[0]:.2e}, "
                  f"c2 = {g_mean[1]:+.4e} ± {g_err[1]:.2e}")

    return {
        "values": np.asarray(values),
        "g1_bias": np.asarray(g1), "g1_err": np.asarray(g1e),
        "g2_bias": np.asarray(g2), "g2_err": np.asarray(g2e),
    }


def plot_sweep(sweep_results, nominal, outdir=".", show=False):
    """c1 vs each parameter, plus a ranking of how much each one matters."""
    n = len(sweep_results)
    ncols = 3
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows),
                             squeeze=False)

    for ax, (name, res) in zip(axes.flat, sweep_results.items()):
        ax.errorbar(res["values"], res["g1_bias"], yerr=res["g1_err"],
                    fmt="o-", capsize=3)
        ax.axhline(0, color="k", ls="--", lw=0.8)
        ax.axvline(nominal[name], color="r", ls=":", lw=0.8, label="nominal")
        ax.set_xlabel(name)
        ax.set_ylabel(r"$c_1$ (additive bias)")
        ax.set_title(name)
        ax.legend(fontsize=8)
    for ax in axes.flat[n:]:
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "pb_param_sensitivity_c1.pdf"))
    if show:
        plt.show()
    plt.close()

    # Rank by total change in c1 across the swept range
    ranking = []
    for name, res in sweep_results.items():
        slope, _ = np.polyfit(res["values"], res["g1_bias"], 1)
        span = res["values"].max() - res["values"].min()
        ranking.append((name, slope, slope * span))
    ranking.sort(key=lambda r: abs(r[2]), reverse=True)

    print(f"{'param':10s} {'dC1/dparam':>14s} {'C1 change over range':>22s}")
    for name, slope, delta in ranking:
        print(f"{name:10s} {slope:+14.4e} {delta:+22.4e}")

    plt.figure(figsize=(7, 4))
    plt.barh([r[0] for r in ranking], [r[2] for r in ranking])
    plt.axvline(0, color="k", lw=0.8)
    plt.xlabel(r"Change in additive bias $c_1$ across tested range")
    plt.title("PixelBounce parameter sensitivity ranking")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "pb_param_sensitivity_ranking.pdf"))
    if show:
        plt.show()
    plt.close()
    return ranking


# --------------------------------------------------------------------------
# Subcommand drivers
# --------------------------------------------------------------------------
def cmd_shear(args):
    os.makedirs(args.outdir, exist_ok=True)
    image_psf, target_psfs = build_psf(args.psf_mode)
    pb_params = dict(PB_PRESETS[args.pb_preset])

    folders = sorted(f for f in glob.glob(args.pattern)
                     if not f.endswith("_pb") and os.path.isdir(f))
    if not folders:
        sys.exit(f"No folders match {args.pattern!r}")
    folders_pb = [f + "_pb" for f in folders]
    tag = args.psf_mode

    final = run_metacal_analysis(folders, image_psf, target_psfs)
    final_pb = run_metacal_analysis(folders, image_psf, target_psfs,
                                    pb_params=pb_params)

    if not args.skip_sextractor:
        run_sextractor(folders + folders_pb, sex_cmd=args.sex_cmd)
    for folder in folders + folders_pb:
        merge_sextractor_catalogs(folder)

    dfdir = os.path.join(args.outdir, "dataframes")
    results = create_data_frame(folders, final, f"{tag}_orig_sh", dfdir)
    results_pb = create_data_frame(folders_pb, final_pb, f"{tag}_pb_sh", dfdir)

    for signal in results:
        plot_pixel_bounce_bias(signal, results, results_pb,
                               outdir=args.outdir, show=args.show)

    plot_shear_recovery(folders, folders_pb, results, results_pb, tag,
                        outdir=args.outdir, show=args.show)


def cmd_sweep(args):
    import numpy as _np  # noqa: F401  (already loaded; keeps linters quiet)
    os.makedirs(args.outdir, exist_ok=True)
    image_psf, target_psfs = build_psf(args.psf_mode)

    nominal = dict(PB_PRESETS[args.pb_preset])
    param_ranges = {
        name: (np.linspace(0.5 * val, 1.5 * val, args.n_points) if val != 0
               else np.linspace(-0.1, 0.1, args.n_points))
        for name, val in nominal.items()
    }

    if args.folder.split("_")[3] != "0000":
        sys.exit(f"{args.folder} is not a zero-shear folder (expected "
                 "gal_stamps_<flux>_0000)")
    print("Using zero-shear folder:", args.folder)

    sweep_results = {}
    for name, values in param_ranges.items():
        print(f"\n--- Sweeping {name} ---")
        sweep_results[name] = sweep_pb_parameter(
            args.folder, nominal, name, values, image_psf, target_psfs,
            n_files=args.n_files)

    dfdir = os.path.join(args.outdir, "dataframes")
    os.makedirs(dfdir, exist_ok=True)
    with open(os.path.join(dfdir, "pb_param_sensitivity.pkl"), "wb") as f:
        pickle.dump(sweep_results, f)

    plot_sweep(sweep_results, nominal, outdir=args.outdir, show=args.show)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def build_parser():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--shemetacal-path",
                        default=os.environ.get("SHE_METACAL_PATH",
                                               DEFAULT_SHE_METACAL_PATH))
    common.add_argument("--arctic-path",
                        default=os.environ.get("ARCTIC_PATH",
                                               DEFAULT_ARCTIC_PATH))
    common.add_argument("--outdir", default=".",
                        help="where plots / dataframes/ are written")
    common.add_argument("--show", action="store_true",
                        help="display plots interactively as well as saving")

    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("shear", parents=[common],
                       help="PB vs original shear-recovery test")
    s.add_argument("--psf-mode", choices=sorted(PSF_CONFIGS), default="3x")
    s.add_argument("--pattern", default="gal_stamps_1300_0*",
                   help="glob for the stamp folders (default: %(default)s)")
    s.add_argument("--pb-preset", choices=sorted(PB_PRESETS), default="shear")
    s.add_argument("--sex-cmd", default="sex", help="SExtractor executable")
    s.add_argument("--skip-sextractor", action="store_true",
                   help="reuse existing sextractor/*.cat files")
    s.set_defaults(func=cmd_shear)

    w = sub.add_parser("sweep", parents=[common],
                       help="PixelBounce parameter sensitivity of c1")
    w.add_argument("--psf-mode", choices=sorted(PSF_CONFIGS), default="3x")
    w.add_argument("--folder", default="gal_stamps_1300_0000",
                   help="zero-shear stamp folder (default: %(default)s)")
    w.add_argument("--pb-preset", choices=sorted(PB_PRESETS), default="sweep")
    w.add_argument("--n-points", type=int, default=5)
    w.add_argument("--n-files", type=int, default=100,
                   help="stamps per point; use 0 for all")
    w.set_defaults(func=cmd_sweep)
    return p


def main():
    args = build_parser().parse_args()
    if getattr(args, "n_files", None) == 0:
        args.n_files = None
    load_dependencies(args.shemetacal_path, args.arctic_path, show=args.show)
    args.func(args)


if __name__ == "__main__":
    main()
