"""ABC-Kron inputs from an aperpy-2 run: the products it needs, the files it lacks, its config and a calibrated model.

ABC-Kron (https://github.com/ivolabbe/abckron, docs/inputs.md) reads eight images on one pixel grid. An aperpy-2
run with a noise-equal detection and USE_COMBINED_KRON_IMAGE = True writes five of them:

    kron, kron_err           catalogs/<DET>_<TYPE>/<KERNEL>/<DET>_KRON_K<KERNEL>_optavg/_opterr.fits  source_extract
    detect_sci, detect_err   catalogs/<DET>_<TYPE>/<DET>_optavg/_opterr.fits                           build_detection
    segmap_noise             catalogs/<DET>_<TYPE>/<KERNEL>/<DET>_SEGMAP.fits                          source_extract

(.gz appended when IS_COMPRESSED). The other three are written here into the ABC-Kron work directory:

    valid                    pixels where every band of the detection and KRON images has a positive weight,
                             eroded by a 101 x 101 px minimum filter (as for the MINERVA calibration)
    psf_native               mean of the detection bands' PSFs (intermediate/PSF/<band>_psf.fits), weighted by
                             each band's median positive weight, unit sum
    psf_matched              the PSF of the match band (<MATCH_BAND>_psf.fits), unit sum: the PSF all KRON-image bands
                             were matched to, and the one aperpy's tot_cor uses for its encircled energy

The config starts from ABC-Kron's template for a new field and takes the field-specific keys from the aperpy config
and the SUPER catalog: pixel scale, zero point, aperture diameters, Kron parameters, the SEP detection settings,
the point-source floors 1/EE (from the catalog's use_circle rows), the image size (sky blocks) and the 5-sigma
point-source depth (upper magnitude of the realistic injections).

Without a given model the field is calibrated with `abckron run-all` up to calibrate (calibration injections only),
and the model is reused by later runs with the same config.
"""
from __future__ import annotations

import json
import logging
import tomllib
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

import astropy.units as u
import numpy as np
from astropy.io import fits
from astropy.table import Table
from scipy import ndimage

log = logging.getLogger("abckron_inputs")

VALID_ERODE_PIX = 101           # docs/inputs.md: valid pixels eroded inward by a 101 x 101 px minimum filter
DEPTH_MARGIN_MAG = 2.2          # [inject.R] mag upper limit = 5-sigma point-source depth + 2.2 mag (ABC-Kron template)
BLOCK_PIX = 1500                # [inject] block_pix of the template; at most a quarter of the image side
NJY_ZEROPOINT_AB = 31.4
CALIBRATION_SKIPS = ("inject_G_val", "inject_R_val", "validate", "apply", "report")
WRITTEN = {"valid": "valid_pixels.fits", "psf_native": "native_effective_psf.fits", "psf_matched": "matched_psf.fits"}


@dataclass(frozen=True)
class AperpyProducts:
    """Files of an aperpy-2 run that ABC-Kron reads (paths as aperpy writes them)."""

    kron: Path
    kron_err: Path
    detect_sci: Path
    detect_err: Path
    segmap: Path
    catalog: Path
    psf_match: Path
    detect_bands: tuple[str, ...]
    psfs: dict[str, Path]           # native PSF per detection band
    weights: dict[str, Path]        # native weight map per detection and KRON-image band


def aperpy_products(conf: Any, det_nickname: str, kernel: str, catalog: Path | None = None) -> AperpyProducts:
    """Locate the products of an aperpy-2 run for one detection and kernel.

    Args:
        conf: the aperpy config module (or any object with its attributes).
        det_nickname: detection nickname, e.g. "LW_f277w-f356w-f444w".
        kernel: PSF-matching band, e.g. "f444w".
        catalog: the catalog to correct; default the run's SUPER catalog.

    Raises:
        NotImplementedError: the detection is not noise-equal, or the run has no combined KRON image.
        FileNotFoundError: products are missing (the message names each file and the aperpy step that writes it).
    """
    det = det_nickname.split("_")[0]
    group = conf.DETECTION_GROUPS[det]
    if group["method"] != "noise-equal":
        raise NotImplementedError(f"detection {det}: method {group['method']!r}; ABC-Kron needs a noise-equal "
                                  "(inverse-variance) detection image, so that S/N = optavg / opterr")
    if not conf.USE_COMBINED_KRON_IMAGE:
        raise NotImplementedError("USE_COMBINED_KRON_IMAGE = False: ABC-Kron needs the combined PSF-matched KRON image")
    gz = ".gz" if conf.IS_COMPRESSED else ""
    det_dir = Path(conf.DIR_CATALOGS) / f"{det_nickname}_{group['method']}"
    cat_dir = det_dir / kernel
    kron_bands = tuple(conf.KRON_COMBINED_BANDS[det])
    bands = tuple(dict.fromkeys((*group["filters"], *kron_bands)))
    weights = {}
    for b in bands:
        if b not in conf.DETECTION_IMAGES:
            raise NotImplementedError(f"band {b} of the KRON image is not a detection band (no DETECTION_IMAGES entry)")
        # the weight-file rule of build_detection.py
        weights[b] = Path(conf.DETECTION_IMAGES[b].replace(conf.WHT_REPLACE[0], conf.WHT_REPLACE[1])
                          .replace(conf.DIRWHT_REPLACE[0], conf.DIRWHT_REPLACE[1]))
    p = AperpyProducts(
        kron=cat_dir / f"{det_nickname}_KRON_K{kernel}_optavg.fits{gz}",
        kron_err=cat_dir / f"{det_nickname}_KRON_K{kernel}_opterr.fits{gz}",
        detect_sci=det_dir / f"{det_nickname}_optavg.fits{gz}",
        detect_err=det_dir / f"{det_nickname}_opterr.fits{gz}",
        segmap=cat_dir / f"{det_nickname}_SEGMAP.fits{gz}",
        catalog=(Path(catalog) if catalog
                 else cat_dir / f"{conf.PROJECT}_{conf.VERSION}_{det}_K{kernel}_SUPER_CATALOG.fits"),
        psf_match=Path(conf.DIR_PSFS) / f"{conf.MATCH_BAND.lower()}_psf.fits",
        detect_bands=tuple(group["filters"]),
        psfs={b: Path(conf.DIR_PSFS) / f"{b}_psf.fits" for b in group["filters"]},
        weights=weights)
    step = {"kron": "source_extract.py", "kron_err": "source_extract.py", "detect_sci": "build_detection.py",
            "detect_err": "build_detection.py", "segmap": "source_extract.py", "catalog": "make_supercatalog.py",
            "psf_match": "make_psfs.py"}
    missing = [f"{getattr(p, k)} ({s})" for k, s in step.items() if not getattr(p, k).is_file()]
    missing += [f"{f} (make_psfs.py)" for f in p.psfs.values() if not f.is_file()]
    missing += [f"{f} (input weight map)" for f in p.weights.values() if not f.is_file()]
    if missing:
        raise FileNotFoundError("aperpy products missing for ABC-Kron:\n  " + "\n  ".join(missing))
    return p


def write_valid_and_native_psf(p: AperpyProducts, out_dir: Path, erode_pix: int = VALID_ERODE_PIX) -> None:
    """Write valid_pixels.fits (all bands covered, eroded) and native_effective_psf.fits into out_dir."""
    covered, med = None, {}
    for b, f in p.weights.items():
        w = fits.getdata(f)
        ok = np.isfinite(w) & (w > 0)
        med[b] = float(np.median(w[ok])) if ok.any() else 0.0
        covered = ok if covered is None else covered & ok
        del w
    valid = ndimage.minimum_filter(covered.astype(np.uint8), size=erode_pix, mode="constant", cval=0)
    if not valid.any():
        raise ValueError(f"no valid pixels: no area covered by all of {list(p.weights)} after eroding by "
                         f"{erode_pix} px")
    header = fits.getheader(p.kron)
    fits.PrimaryHDU(valid, header=header).writeto(out_dir / WRITTEN["valid"], overwrite=True)
    log.info("valid pixels: %.1f%% of the image (%s bands covered, eroded by %d px)", 100 * valid.mean(),
             "+".join(p.weights), erode_pix)
    wts = [med[b] for b in p.detect_bands]
    write_psf([p.psfs[b] for b in p.detect_bands], wts, out_dir / WRITTEN["psf_native"])
    log.info("native effective PSF: bands %s, weights (median weight) %s", p.detect_bands, np.round(wts, 4))


def write_psf(psfs: list[Path], weights: list[float], out: Path) -> None:
    """Weighted mean of unit-sum PSFs, normalized to unit sum; odd square with the peak at the center.

    Raises:
        ValueError: shapes differ, are not odd squares, or the peak is off center.
    """
    stack = [np.asarray(fits.getdata(f), float) for f in psfs]
    shape = stack[0].shape
    if any(s.shape != shape for s in stack) or shape[0] != shape[1] or shape[0] % 2 == 0:
        raise ValueError(f"PSFs must be odd squares of one shape: {[s.shape for s in stack]}")
    psf = sum(w * s / s.sum() for w, s in zip(weights, stack, strict=True)) / float(np.sum(weights))
    psf /= psf.sum()
    c = shape[0] // 2
    if np.unravel_index(np.argmax(psf), shape) != (c, c):
        raise ValueError(f"PSF peak is not at the center pixel ({c}, {c}): {psfs}")
    fits.PrimaryHDU(psf.astype(np.float32)).writeto(out, overwrite=True)


def depth_5sigma_ab(kron_err: Path, valid: Path, radius_pix: float, floor: float, zeropoint_ab: float) -> float:
    """5-sigma point-source total depth (AB) of the KRON image at the median error of the valid pixels.

    sigma of the smallest aperture = median pixel error x sqrt(pi r^2) (pixel errors in quadrature; this ignores the
    pixel correlation of the PSF-matched image, which raises sigma by about 10% on MINERVA), times the point-source
    floor 1/EE of that aperture. On the MINERVA UDS cutout this gives 29.3 AB, the depth of ABC-Kron's calibration.
    """
    err = fits.getdata(kron_err)
    ok = (fits.getdata(valid) > 0) & np.isfinite(err) & (err > 0)
    sigma = float(np.median(err[ok])) * np.sqrt(np.pi * radius_pix ** 2)
    return float(zeropoint_ab - 2.5 * np.log10(5 * sigma * floor))


def set_apertures(data: dict[str, Any], apers: list[float]) -> dict[str, Any]:
    """Give ABC-Kron the run's apertures (PHOT_APER) and re-point the template keys tied to apertures.

    The template's method keys name apertures by position (max_aper_idx: D048, halo_cap_idx: D070,
    [inject.G] snr_aperture_idx: D020) or by radius (kron_floor_pix: the D020 radius). Each keeps its diameter;
    one whose aperture the run lacks (D020 for UNCOVER, whose smallest aperture is D032) moves to the smallest
    aperture. The lookup feature conc divides the first by the third aperture, whatever they are.

    Returns:
        The changed keys, {key: (template value, new value)}.

    Raises:
        ValueError: PHOT_APER is not a subset of the template's apertures, or lacks the D048 or D070 cap.
    """
    tmpl = [float(a) for a in data["photometry"]["aperture_diameters_arcsec"]]
    d = np.asarray(apers, float)
    if len(d) < 3 or np.any(np.diff(d) <= 0) or not all(np.isclose(tmpl, a, rtol=0, atol=1e-6).any() for a in d):
        raise ValueError(f"PHOT_APER {apers}: ABC-Kron needs at least three increasing apertures out of its set {tmpl}")

    def index_of(diameter: float) -> int | None:
        j = np.flatnonzero(np.isclose(d, diameter, rtol=0, atol=1e-6))
        return int(j[0]) if j.size else None

    m, g, changed = data["method"], data["inject"]["G"], {}
    for key in ("max_aper_idx", "halo_cap_idx"):
        j = index_of(tmpl[m[key]])
        if j is None:
            raise ValueError(f"PHOT_APER {apers}: no {tmpl[m[key]]} arcsec aperture for [method] {key}")
        if j != m[key]:
            changed[key] = (m[key], j)
        m[key] = j
    j = index_of(tmpl[g["snr_aperture_idx"]])
    j = 0 if j is None else j
    if j != g["snr_aperture_idx"]:
        changed["snr_aperture_idx"] = (g["snr_aperture_idx"], j)
    g["snr_aperture_idx"] = j
    radii = d / 2 / float(data["field"]["pixel_scale_arcsec"])   # pix
    floor = float(m["kron_floor_pix"])                               # pix; 0 = no floor
    if floor > 0 and not np.isclose(radii, floor, rtol=0, atol=1e-6).any():
        above = radii[radii >= floor]
        m["kron_floor_pix"] = float(above[0] if above.size else radii[-1])
        changed["kron_floor_pix"] = (floor, m["kron_floor_pix"])
    data["photometry"]["aperture_diameters_arcsec"] = [float(a) for a in d]
    return changed


def write_config(conf: Any, det_nickname: str, kernel: str, p: AperpyProducts, work_dir: Path,
                 workers: int = 8) -> Path:
    """Write <work_dir>/abckron.toml from ABC-Kron's new-field template and the aperpy settings.

    Raises:
        ValueError: pixel scale, apertures or zero points that the template's method keys do not support.
    """
    from abckron.config import config_from_dict, dump_toml
    from abckron.measure import read_catalog
    from abckron.pipeline import TEMPLATE
    from abckron.psf import release_floors

    data = tomllib.loads((resources.files("abckron") / "templates" / TEMPLATE).read_text())
    if not np.isclose(conf.PIXEL_SCALE, data["field"]["pixel_scale_arcsec"]):
        raise ValueError(f"PIXEL_SCALE {conf.PIXEL_SCALE}: ABC-Kron's pixel keys are set for "
                         f"{data['field']['pixel_scale_arcsec']} arcsec (abckron docs/config.md, 'Other pixel scales')")
    apers = [float(a) for a in conf.PHOT_APER]
    changed = set_apertures(data, apers)
    if changed:
        log.info("apertures %s arcsec; template keys re-pointed (template -> run): %s", apers,
                 ", ".join(f"{k} {a} -> {b}" for k, (a, b) in changed.items()))
    det = det_nickname.split("_")[0]
    zps = {b: conf.PHOT_ZP[b] for b in p.weights}
    if any(not np.isclose(z, conf.KRON_ZPT) for z in zps.values()):
        raise ValueError(f"band zero points {zps} differ from KRON_ZPT {conf.KRON_ZPT}: the detection and Kron "
                         "images must share one flux unit")
    dp = conf.DETECTION_PARAMS
    if dp.get("kerneltype", "gauss") != "gauss":
        raise ValueError(f"DETECTION_PARAMS kerneltype {dp['kerneltype']!r}: ABC-Kron filters with a Gaussian")
    cat_cols = read_catalog(p.catalog, ["use_aper", "use_circle", "tot_cor"])
    floors = release_floors(cat_cols, tuple(apers))
    catalog = Table.read(p.catalog)
    unit = u.Quantity(1.0, catalog["faper_KRON"].unit).to_value(u.nJy) if catalog["faper_KRON"].unit else \
        10 ** (-0.4 * (conf.TARGET_ZP - NJY_ZEROPOINT_AB))
    depth = depth_5sigma_ab(p.kron_err, work_dir / "inputs" / WRITTEN["valid"], apers[0] / 2 / conf.PIXEL_SCALE,
                            float(floors[0]), float(conf.KRON_ZPT))
    side = min(fits.getheader(p.kron)["NAXIS1"], fits.getheader(p.kron)["NAXIS2"])

    data["field"].update(name=f"{conf.PROJECT}-{conf.VERSION}-{det}-K{kernel}".lower(),
                         zeropoint_ab=float(conf.KRON_ZPT))
    data["images"] = {"dir": str(work_dir / "inputs"), "kron": str(p.kron), "kron_err": str(p.kron_err),
                      "detect_sci": str(p.detect_sci), "detect_err": str(p.detect_err), "valid": WRITTEN["valid"],
                      "psf_matched": WRITTEN["psf_matched"], "psf_native": WRITTEN["psf_native"],
                      "segmap_noise": str(p.segmap)}
    data["catalog"].update(path=str(p.catalog), xy_offset="wcs", flux_unit_njy=float(unit))
    data["photometry"].update(ee_floors=[round(float(f), 6) for f in floors], kron_param=float(conf.PHOT_KRONPARAM),
                              kron_fact=float(conf.PHOT_AUTOPARAMS[0]), kron_min=float(conf.PHOT_AUTOPARAMS[1]))
    data["detection"].update(thresh=float(dp["thresh"]), minarea=int(dp["minarea"]),
                             filter_fwhm_pix=float(dp["kernelfwhm"]), deblend_nthresh=int(dp["deblend_nthresh"]),
                             deblend_cont=float(dp["deblend_cont"]), clean=bool(dp.get("clean", False)))
    data["inject"]["block_pix"] = int(min(BLOCK_PIX, side // 4))
    data["inject"]["R"]["mag"] = [data["inject"]["R"]["mag"][0], round(depth + DEPTH_MARGIN_MAG, 1)]
    data["pipeline"]["workers"] = int(workers)
    cfg = config_from_dict(data, base_dir=work_dir)
    path = work_dir / "abckron.toml"
    path.write_text(f"# ABC-Kron config written by aperpy src/abckron_inputs.py for {det_nickname}, kernel {kernel}.\n"
                    f"# 5-sigma point-source depth {depth:.2f} AB (median KRON-image error, D{apers[0]:g} floor).\n"
                    + dump_toml(cfg))
    log.info("wrote %s (depth %.2f AB, R injections to %.1f mag, block_pix %d, floors %s)", path, depth,
             depth + DEPTH_MARGIN_MAG, data["inject"]["block_pix"], np.round(floors, 4))
    return path


def prepare(conf: Any, det_nickname: str, kernel: str, work_dir: Path, catalog: Path | None = None,
            workers: int = 8) -> Path:
    """Write the missing inputs and the config of an aperpy-2 run into work_dir; returns the config path."""
    p = aperpy_products(conf, det_nickname, kernel, catalog)
    (work_dir / "inputs").mkdir(parents=True, exist_ok=True)
    write_valid_and_native_psf(p, work_dir / "inputs")
    write_psf([p.psf_match], [1.0], work_dir / "inputs" / WRITTEN["psf_matched"])
    return write_config(conf, det_nickname, kernel, p, work_dir, workers)


def calibrated_model(cfg_path: Path, runs_root: Path, command: str, local: Path | None = None) -> Path:
    """The calibrated model of this config: from an earlier run-all with the same config, or calibrated now.

    A finished run-all (state.json with the same config sha256 and a calibrate product) is reused; an unfinished
    one is resumed; otherwise `abckron run-all` runs noise, measure, the G and R calibration injections and
    calibrate (validation sets, validate, apply and report skipped).
    """
    from abckron.config import load_config
    from abckron.pipeline import run_all

    cfg = load_config(cfg_path, local)
    sha, resume = cfg.sha256(), None
    for state in sorted(Path(runs_root).glob("run-all/v*/state.json"), reverse=True):
        d = json.loads(state.read_text())
        if d.get("config_sha256") != sha:
            continue
        s = d["steps"].get("calibrate", {})
        if s.get("status") == "done" and s.get("product") and Path(s["product"]).is_file():
            log.info("reusing the calibrated model %s (%s, same config)", s["product"], state.parent)
            return Path(s["product"])
        resume = state.parent
        break
    log.info("calibrating ABC-Kron for %s (%s): noise, measure, G and R injections, calibrate", cfg.field.name,
             f"resuming {resume}" if resume else "new run")
    run_dir = run_all(cfg, runs_root, command, skips=set(CALIBRATION_SKIPS), resume=resume)
    return Path(json.loads((run_dir / "state.json").read_text())["steps"]["calibrate"]["product"])
