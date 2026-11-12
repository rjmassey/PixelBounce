#!/usr/bin/env python3
"""
Mock Euclid-like postage stamps for the SHE_MetaCal pixel-bounce tests.

Combines two former notebooks into one script:

    Euclid_galaxy_maker_3xPSF.ipynb       -> ``--preset 3x``
    Euclid_galaxy_maker_DetectorPSF.ipynb -> ``--preset detector``

What each preset does (this is what the notebooks' code did, which does not
match their file names):

    3x        Point sources: a Gaussian with sigma = 0.001" and no PSF
              convolution (the notebook loaded psf.fits but the convolution
              line was commented out, so the PSF was never used). Drawn with
              galsim's default method (pixel-convolved). Output folder
              gal_stamps_<flux>_0000, 2500 pairs, flux 13000.
    detector  Sersic galaxies (n=4, hlr=0.02", e=0.3, orientation stepping
              through 0..pi), sheared by g1=-0.02, convolved with
              psf_detector_from_oversampled.fits (0.1"/px) and drawn with
              method="no_pixel". Output folder gal_stamps_<flux>, 100 pairs,
              flux 5200.

Output
------
For each of ``n_gal`` iterations two stamps are written, ``gal_{2i:05d}.fits``
and ``gal_{2i+1:05d}.fits``. The second is the first rotated by 90 degrees
(galaxy orientation + pi/2, offset (dx, dy) -> (-dy, dx)), and the noise
realisation is added to one and subtracted from the other. The shear / flux
scripts rely on this ordering when they average consecutive pairs. Each stamp
is 160 x 160 px at 0.1"/px with a constant +bias_level added.

Every setting is a preset value that can be overridden on the command line.
``--flux`` and ``--g1`` each take several values and one folder is written per
flux / shear combination.

Folder names
------------
``{flux}`` and ``{shear}`` in --out-dir are filled in for each combination.
The shear label follows the convention of the shear-test script:

    g1 =  0      -> 0000
    g1 =  0.005  -> 0005      g1 = -0.005 -> 0005n
    g1 =  0.01   -> 001       g1 = -0.01  -> 001n
    g1 =  0.02   -> 002       g1 = -0.02  -> 002n

(the "n" marks a negative shear). Any other value falls back to the digits
after the decimal point (0.03 -> 03, -0.03 -> 03n); the shear-test script's
SHEAR_MAP does not know such labels until you add them there.

Examples
--------
    python euclid_galaxy_maker.py --preset 3x
    python euclid_galaxy_maker.py --preset detector
    python euclid_galaxy_maker.py --preset detector --flux 1300 5200 13000
    # one folder per shear: gal_stamps_1300_0000, _0005, _0005n, _001, ...
    python euclid_galaxy_maker.py --preset detector --flux 1300 \\
        --g1 0 0.005 -0.005 0.01 -0.01 0.02 -0.02
    python euclid_galaxy_maker.py --preset detector --n-gal 10 --seed 1

Only numpy, galsim, astropy and tqdm are needed (SHE_MetaCal is not).
"""

import argparse
import math
import os
import sys

# --------------------------------------------------------------------------
# Constants (previously the "Settings" cell)
# --------------------------------------------------------------------------
OBS_PIXEL_SCALE = 0.1          # arcsec / pixel
STAMP_SIZE = 160               # pixels (the notebooks' obs_boxsize)
GSP = None                     # galsim GSParams for the PSF

# Folder-name labels for |g1| (same convention as the shear-test script's
# SHEAR_MAP); a trailing "n" is added for negative shears.
SHEAR_LABELS = {0.0: "0000", 0.005: "0005", 0.01: "001", 0.02: "002"}

# Defaults for every setting; presets below override some of them.
BASE_SETTINGS = dict(
    source="sersic",           # "gaussian" (point source) or "sersic"
    flux=5200.0,               # total counts per stamp
    n_gal=100,                 # number of pairs (2 * n_gal stamps)
    sigma=0.001,               # gaussian sigma, arcsec
    sersic_n=4.0,
    hlr=0.02,                  # sersic half-light radius, arcsec
    ellipticity=0.3,
    g1=0.0,                    # gravitational shear (sersic only)
    g2=0.0,
    psf_file=None,             # None -> no PSF convolution
    psf_scale=OBS_PIXEL_SCALE, # pixel scale of psf_file, arcsec / pixel
    draw_method="no_pixel",
    bias_level=100.0,
    out_dir="gal_stamps_{flux}",   # {flux} and {shear} are filled in
)

PRESETS = {
    # Euclid_galaxy_maker_3xPSF.ipynb
    "3x": dict(
        source="gaussian", flux=13000.0, n_gal=2500, psf_file=None,
        draw_method="auto", out_dir="gal_stamps_{flux}_{shear}",
    ),
    # Euclid_galaxy_maker_DetectorPSF.ipynb
    "detector": dict(
        source="sersic", flux=5200.0, n_gal=100, g1=-0.02, g2=0.0,
        psf_file="psf_detector_from_oversampled.fits", psf_scale=OBS_PIXEL_SCALE,
        draw_method="no_pixel", out_dir="gal_stamps_{flux}",
    ),
}


# --------------------------------------------------------------------------
# Lazy imports (so that ``--help`` works without the full environment)
# --------------------------------------------------------------------------
def load_dependencies():
    """Import the heavy packages into module globals."""
    global np, galsim, tqdm, fits

    import numpy as np
    import galsim
    import tqdm
    from astropy.io import fits


# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------
def resolve_settings(args):
    """Preset values overridden by any command-line options that were given."""
    s = {**BASE_SETTINGS, **PRESETS[args.preset]}
    for key in ("source", "n_gal", "sigma", "sersic_n", "hlr", "ellipticity",
                "g2", "psf_file", "psf_scale", "draw_method",
                "bias_level", "out_dir"):
        val = getattr(args, key)
        if val is not None:
            s[key] = val
    if isinstance(s["psf_file"], str) and s["psf_file"].lower() == "none":
        s["psf_file"] = None
    s["fluxes"] = list(args.flux) if args.flux else [s["flux"]]
    s["shears"] = list(args.g1) if args.g1 else [s["g1"]]
    # Explicit shears need their level in the folder name.
    if args.out_dir is None and args.g1 and "{shear}" not in s["out_dir"]:
        s["out_dir"] += "_{shear}"
    return s


def flux_label(flux):
    """13000.0 -> '13000' (used in folder names)."""
    return str(int(flux)) if float(flux).is_integer() else str(flux)


def shear_label(g1):
    """Folder-name label for a shear: 0.005 -> '0005', -0.005 -> '0005n'."""
    a = abs(g1)
    for value, label in SHEAR_LABELS.items():
        if math.isclose(a, value, abs_tol=1e-9):
            break
    else:
        label = f"{a:.6f}".split(".")[1].rstrip("0")   # 0.03 -> '03'
        print(f"Note: shear label '{label}' for g1 = {abs(g1):g} is not in the "
              "shear-test script's SHEAR_MAP; add it there to use these "
              "folders.")
    return label + ("n" if g1 < 0 else "")


# --------------------------------------------------------------------------
# Stamp generation
# --------------------------------------------------------------------------
def make_psf(psf_file, psf_scale):
    """Interpolated PSF image used to convolve every galaxy."""
    psf_input = galsim.fits.read(psf_file, hdu=0)
    return galsim.InterpolatedImage(
        psf_input,
        x_interpolant="lanczos50",
        k_interpolant="lanczos50",
        wcs=galsim.PixelScale(psf_scale),
        gsparams=GSP,
    )


def build_pair(s, flux, i):
    """Return the two profiles (before PSF) of pair ``i``.

    The second is the first rotated by 90 degrees (orientation + pi/2).
    """
    if s["source"] == "gaussian":
        star = galsim.Gaussian(sigma=s["sigma"], flux=flux)
        return star, star

    # orientation steps through 0..pi over the n_gal pairs
    theta = (i / max(s["n_gal"] - 1, 1)) * np.pi

    galaxy = galsim.Sersic(
        n=s["sersic_n"], half_light_radius=s["hlr"], flux=flux)

    def oriented(angle):
        g = galaxy.shear(e=s["ellipticity"], beta=angle * galsim.radians)
        return g.shear(g1=s["g1"], g2=s["g2"])   # gravitational shear

    return oriented(theta), oriented(theta + np.pi / 2)


def draw_stamp(obj, psf, center, draw_method):
    """Convolve with the PSF (if any) and draw one stamp as a numpy array."""
    final = galsim.Convolve([obj, psf]) if psf is not None else obj
    img = final.drawImage(
        nx=STAMP_SIZE,
        ny=STAMP_SIZE,
        scale=OBS_PIXEL_SCALE,
        center=galsim.PositionD(*center),
        method=draw_method,
    )
    return img.array.copy()


def make_stamps(s, flux, out_dir, psf, seed=None):
    """Write ``2 * n_gal`` stamps for one flux level to ``out_dir``."""
    os.makedirs(out_dir, exist_ok=True)

    # Stamp offsets. With seed=None this is the global (unseeded) numpy RNG,
    # as in the notebooks; the noise below is always seeded by the pair index.
    rng_pos = np.random if seed is None else np.random.RandomState(seed)

    for i in tqdm.tqdm(range(s["n_gal"]), desc=out_dir):
        dx = rng_pos.uniform(-0.5, 0.5)
        dy = rng_pos.uniform(-0.5, 0.5)

        obj_1, obj_2 = build_pair(s, flux, i)
        img_1 = draw_stamp(obj_1, psf, (dx, dy), s["draw_method"])
        img_2 = draw_stamp(obj_2, psf, (-dy, dx), s["draw_method"])

        img_1 += s["bias_level"]
        img_2 += s["bias_level"]

        # Poisson-like noise with a variance set by the pair-averaged image;
        # the same realisation is added to one stamp and subtracted from the
        # other.
        sigma = np.sqrt(0.5 * (img_1 + img_2))
        noise = np.random.RandomState(seed=i).normal(
            loc=0.0, scale=sigma, size=(STAMP_SIZE, STAMP_SIZE))
        img_1 += noise
        img_2 -= noise

        fits.writeto(f"{out_dir}/gal_{2 * i:05d}.fits", img_1, overwrite=True)
        fits.writeto(f"{out_dir}/gal_{2 * i + 1:05d}.fits", img_2,
                     overwrite=True)

    print(f"Saved {2 * s['n_gal']} postage stamps ({s['n_gal']} pairs) "
          f"in {out_dir}/")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def build_parser():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", choices=sorted(PRESETS), default="detector",
                   help="settings of the notebook to reproduce "
                        "(default: %(default)s)")

    p.add_argument("--flux", nargs="+", type=float, default=None,
                   help="flux level(s); one output folder per value")
    p.add_argument("--n-gal", type=int, default=None,
                   help="number of pairs (2 stamps each)")
    p.add_argument("--out-dir", default=None,
                   help="output folder; {flux} and {shear} are filled in "
                        "(required to contain them when several --flux / "
                        "--g1 values are given). Default: the preset's, with "
                        "_{shear} appended if --g1 is given")
    p.add_argument("--seed", type=int, default=None,
                   help="seed for the stamp offsets (default: unseeded, as in "
                        "the notebooks)")

    p.add_argument("--source", choices=["gaussian", "sersic"], default=None)
    p.add_argument("--sigma", type=float, default=None,
                   help="gaussian sigma in arcsec")
    p.add_argument("--sersic-n", type=float, default=None)
    p.add_argument("--hlr", type=float, default=None,
                   help="sersic half-light radius in arcsec")
    p.add_argument("--ellipticity", type=float, default=None)
    p.add_argument("--g1", nargs="+", type=float, default=None,
                   help="gravitational shear g1 (sersic only); one folder per "
                        "value, e.g. --g1 0 0.005 -0.005 0.01 -0.01")
    p.add_argument("--g2", type=float, default=None,
                   help="gravitational shear g2 (sersic only)")

    p.add_argument("--psf-file", default=None,
                   help="PSF FITS file to convolve with, or 'none'")
    p.add_argument("--psf-scale", type=float, default=None,
                   help="pixel scale of --psf-file in arcsec/pixel")
    p.add_argument("--draw-method", choices=["auto", "no_pixel"], default=None)
    p.add_argument("--bias-level", type=float, default=None,
                   help="constant added to every pixel")
    return p


def main():
    args = build_parser().parse_args()
    s = resolve_settings(args)

    if len(s["fluxes"]) > 1 and "{flux}" not in s["out_dir"]:
        sys.exit("Several --flux values need an --out-dir containing {flux}, "
                 "e.g. --out-dir gal_stamps_{flux}_{shear}")
    if len(s["shears"]) > 1 and "{shear}" not in s["out_dir"]:
        sys.exit("Several --g1 values need an --out-dir containing {shear}, "
                 "e.g. --out-dir gal_stamps_{flux}_{shear}")
    if s["source"] == "gaussian" and (any(s["shears"]) or s["g2"]):
        print("Warning: g1/g2 are not applied to point sources "
              "(source=gaussian); the stamps are unsheared and only the "
              "folder names carry the shear label.")

    jobs = [(flux, g1, s["out_dir"].format(flux=flux_label(flux),
                                           shear=shear_label(g1)))
            for flux in s["fluxes"] for g1 in s["shears"]]
    if len({out_dir for _, _, out_dir in jobs}) != len(jobs):
        sys.exit("Some flux / shear combinations map to the same folder; "
                 "check --out-dir and for repeated --flux / --g1 values.")

    load_dependencies()
    psf = make_psf(s["psf_file"], s["psf_scale"]) if s["psf_file"] else None

    for flux, g1, out_dir in jobs:
        make_stamps({**s, "g1": g1}, flux, out_dir, psf, seed=args.seed)


if __name__ == "__main__":
    main()
