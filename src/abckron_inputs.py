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

ABC-Kron's injection workers memory-map the KRON and detection images and read one stamp per injection. A gzipped
(.fits.gz) image cannot be memory-mapped, so each worker would decompress all four into memory (tens of GB each for a
full mosaic). When aperpy's products are gzipped, `prepare` therefore writes uncompressed copies of kron, kron_err,
detect_sci and detect_err into the ABC-Kron inputs directory (UNCOMPRESSED names; the originals are not touched), and
the ABC-Kron config always refers to those copies. `remove_uncompressed` deletes them after the step; a copy is
rewritten only when its original changed.

Without a given model the field is calibrated with `abckron run-all` up to calibrate (calibration injections only),
and the model is reused by later runs with the same config.
"""
from __future__ import annotations

import dataclasses
import gzip
import json
import logging
import os
import shutil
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
# uncompressed copies of gzipped aperpy products, memory-mapped by ABC-Kron (fixed names: the config does not change)
UNCOMPRESSED = {"kron": "kron.fits", "kron_err": "kron_err.fits", "detect_sci": "detect_sci.fits",
                "detect_err": "detect_err.fits"}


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


def aperpy_products(conf: Any, det_nickname: str, kernel: str, aper: str, 
                    catalog: Path | None = None) -> AperpyProducts:
    """Locate the products of an aperpy-2 run for one detection and kernel.

    Args:
        conf: the aperpy config module (or any object with its attributes).
        det_nickname: detection nickname, e.g. "LW_f277w-f356w-f444w".
        kernel: PSF-matching band, e.g. "f444w".
        aper: aperture string, e.g. "SUPER" or "D032"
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
                 else cat_dir / f"{conf.PROJECT}_{conf.VERSION}_{det}_K{kernel}_{aper}_CATALOG_kron.fits"),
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


def _uncompressed_bytes(path: Path) -> int:
    """Size of a FITS file's primary HDU once uncompressed: header and data in 2880-byte blocks."""
    h = fits.getheader(path)
    n = abs(int(h["BITPIX"])) // 8 * int(np.prod([int(h[f"NAXIS{i}"]) for i in range(1, int(h["NAXIS"]) + 1)]))
    return 2880 * (-(-len(h.tostring()) // 2880) - (-n // 2880))


def _copy_current(src: Path, dst: Path) -> bool:
    """dst is a finished copy of the current src: it exists and has src's modification time (within 2 s, the
    resolution of some external-drive file systems)."""
    return dst.is_file() and abs(dst.stat().st_mtime - src.stat().st_mtime) < 2.0


def uncompressed_copies(p: AperpyProducts, out_dir: Path) -> AperpyProducts:
    """p with kron, kron_err, detect_sci and detect_err replaced by uncompressed copies in out_dir where they are gzipped.

    A copy is written (decompressed in a stream, never held in memory) only when it is missing or its original
    changed; it gets the original's modification time. The originals are not modified.

    Raises:
        OSError: not enough free disk space in out_dir for the copies still to be written.
    """
    gz = {k: getattr(p, k) for k in UNCOMPRESSED if getattr(p, k) is not None and getattr(p, k).suffix == ".gz"}
    if not gz:
        return p
    todo = {k: src for k, src in gz.items() if not _copy_current(src, out_dir / UNCOMPRESSED[k])}
    need = sum(_uncompressed_bytes(src) for src in todo.values())
    free = shutil.disk_usage(out_dir).free
    if need > 0.95 * free:
        raise OSError(f"uncompressed copies for ABC-Kron need {need / 1e9:.1f} GB in {out_dir}, but only "
                      f"{free / 1e9:.1f} GB are free")
    for k, src in todo.items():
        dst = out_dir / UNCOMPRESSED[k]
        part = dst.with_name(dst.name + ".part")
        log.info("decompressing %s -> %s (for ABC-Kron's memory-mapped reads)", src.name, dst)
        with gzip.open(src, "rb") as fin, open(part, "wb") as fout:
            shutil.copyfileobj(fin, fout, 64 << 20)
        st = src.stat()
        os.utime(part, (st.st_atime, st.st_mtime))
        os.replace(part, dst)
    if len(todo) < len(gz):
        log.info("reusing uncompressed copies of %s", ", ".join(gz[k].name for k in gz if k not in todo))
    return dataclasses.replace(p, **{k: out_dir / UNCOMPRESSED[k] for k in gz})


def remove_uncompressed(out_dir: Path) -> None:
    """Delete the uncompressed copies (and any unfinished .part file) written by `uncompressed_copies`."""
    removed = 0
    for name in UNCOMPRESSED.values():
        for f in (out_dir / name, out_dir / (name + ".part")):
            if f.is_file():
                f.unlink()
                removed += 1
    if removed:
        log.info("removed the uncompressed copies of the ABC-Kron images from %s", out_dir)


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


def write_config(conf: Any, det_nickname: str, kernel: str, p: AperpyProducts, work_dir: Path,
                 workers: int = 8, inject: int = 96000) -> Path:
    """Write <work_dir>/abckron.toml from ABC-Kron's new-field template and the aperpy settings.

    ABC-Kron measures and calibrates with its template's own apertures (D020-D140), whatever PHOT_APER is: its
    totals use only faper_KRON from the catalog. The point-source floors 1/EE come from the catalog's use_circle
    rows; an aperture that aperpy does not use (D020 for UNCOVER) gets NaN, and ABC-Kron takes its EE from the
    matched PSF's growth curve, normalized to the other floors.

    Raises:
        ValueError: pixel scale or zero points that the template's method keys do not support, or fewer than two
            ABC-Kron apertures with a point-source floor in the catalog.
    """
    from abckron.config import config_from_dict, dump_toml
    from abckron.measure import read_catalog
    from abckron.pipeline import TEMPLATE
    from abckron.psf import release_floors

    data = tomllib.loads((resources.files("abckron") / "templates" / TEMPLATE).read_text())
    if not np.isclose(conf.PIXEL_SCALE, data["field"]["pixel_scale_arcsec"]):
        raise ValueError(f"PIXEL_SCALE {conf.PIXEL_SCALE}: ABC-Kron's pixel keys are set for "
                         f"{data['field']['pixel_scale_arcsec']} arcsec (abckron docs/config.md, 'Other pixel scales')")
    apers = [float(a) for a in data["photometry"]["aperture_diameters_arcsec"]]     # ABC-Kron's own, from D020
    det = det_nickname.split("_")[0]
    zps = {b: conf.PHOT_ZP[b] for b in p.weights}
    if any(not np.isclose(z, conf.KRON_ZPT) for z in zps.values()):
        raise ValueError(f"band zero points {zps} differ from KRON_ZPT {conf.KRON_ZPT}: the detection and Kron "
                         "images must share one flux unit")
    dp = conf.DETECTION_PARAMS
    if dp.get("kerneltype", "gauss") != "gauss":
        raise ValueError(f"DETECTION_PARAMS kerneltype {dp['kerneltype']!r}: ABC-Kron filters with a Gaussian")
    cat_cols = read_catalog(p.catalog, ["use_aper", "use_circle", "tot_cor"])
    floors = release_floors(cat_cols, tuple(apers), allow_missing=True)      # NaN: no use_circle row at that aperture
    have = np.flatnonzero(np.isfinite(floors))
    if have.size < 2:
        raise ValueError(f"point-source floors for ABC-Kron's apertures {apers} arcsec: only {have.size} found in "
                         f"{p.catalog.name} (use_circle rows); the growth-curve normalization needs two")
    if have.size < len(apers):
        log.info("no catalog floor for D%s: its EE comes from the matched PSF's growth curve",
                 ", D".join(f"{apers[j] * 100:03.0f}" for j in np.flatnonzero(~np.isfinite(floors))))
    i0 = int(have[0])                                     # smallest aperture with a floor: the depth estimate
    catalog = Table.read(p.catalog)
    unit = u.Quantity(1.0, catalog["faper_KRON"].unit).to_value(u.nJy) if catalog["faper_KRON"].unit else \
        10 ** (-0.4 * (conf.TARGET_ZP - NJY_ZEROPOINT_AB))
    depth = depth_5sigma_ab(p.kron_err, work_dir / "inputs" / WRITTEN["valid"], apers[i0] / 2 / conf.PIXEL_SCALE,
                            float(floors[i0]), float(conf.KRON_ZPT))
    side = min(fits.getheader(p.kron)["NAXIS1"], fits.getheader(p.kron)["NAXIS2"])

    data["field"].update(name=f"{conf.PROJECT}-{conf.VERSION}-{det}-K{kernel}".lower(),
                         zeropoint_ab=float(conf.KRON_ZPT))
    img = lambda f: f.name if f.parent == work_dir / "inputs" else str(f)   # noqa: E731 (copies: by name)
    data["images"] = {"dir": str(work_dir / "inputs"), "kron": img(p.kron), "kron_err": img(p.kron_err),
                      "detect_sci": img(p.detect_sci), "detect_err": img(p.detect_err), "valid": WRITTEN["valid"],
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
    data["pipeline"]["n_inject_R"] = int(inject)
    cfg = config_from_dict(data, base_dir=work_dir)
    path = work_dir / "abckron.toml"
    path.write_text(f"# ABC-Kron config written by aperpy src/abckron_inputs.py for {det_nickname}, kernel {kernel}.\n"
                    f"# 5-sigma point-source depth {depth:.2f} AB (median KRON-image error, D{apers[i0]:g} floor).\n"
                    + dump_toml(cfg))
    log.info("wrote %s (depth %.2f AB, R injections to %.1f mag, block_pix %d, floors %s)", path, depth,
             depth + DEPTH_MARGIN_MAG, data["inject"]["block_pix"], np.round(floors, 4))
    return path


def prepare(conf: Any, det_nickname: str, kernel: str, aper: str, work_dir: Path, 
            catalog: Path | None = None, workers: int = 8, inject: int = 96000) -> Path:
    """Write the missing inputs and the config of an aperpy-2 run into work_dir; returns the config path.

    Gzipped KRON and detection images are copied uncompressed into work_dir/inputs (`uncompressed_copies`); the
    caller removes them with `remove_uncompressed` when ABC-Kron is done.
    """
    p = aperpy_products(conf, det_nickname, kernel, aper, catalog)
    (work_dir / "inputs").mkdir(parents=True, exist_ok=True)
    p = uncompressed_copies(p, work_dir / "inputs")
    write_valid_and_native_psf(p, work_dir / "inputs")
    write_psf([p.psf_match], [1.0], work_dir / "inputs" / WRITTEN["psf_matched"])
    return write_config(conf, det_nickname, kernel, p, work_dir, workers, inject)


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
