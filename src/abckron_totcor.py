"""Add the ABC-Kron total-flux correction tot_cor_abc to an aperpy SUPER catalog (an optional pipeline step).

ABC-Kron (https://github.com/ivolabbe/abckron) estimates total fluxes by approximate Bayesian computation with a
local-linear regression adjustment on sources injected into the same images. Like the other aperpy steps, this one
takes the config directory, the detection nickname and the kernel. It reads the run's own products
(src/abckron_inputs.py: detection and KRON images, segmentation map, PSFs, weights, SUPER catalog), writes the three
inputs aperpy does not make and an ABC-Kron config into <catalog dir>/abckron/, calibrates the field when no model is
given (12,000 + 96,000 injections: 13.5 min with 8 workers for a 7500 x 7500 px image, of which 12 min are the
injections, whose number does not depend on the image size; the model is cached and reused, and later runs take
about 30 s), measures the totals, matches them to the catalog on `id` and adds three columns after tot_cor.

The ABC-Kron total T_abc is independent of aperpy's recipe for the total: it does not use use_circle, flag_kron, the
substitute apertures (KRON_SUBAPER_MAX) or the Kron / EE floor, and it measures its own Kron radii and reference
aperture. The only catalog quantity it uses is the denominator faper_KRON, so that the correction fits the catalog's
color-aperture fluxes:

    tot_cor_abc       T_abc / faper_KRON: the ABC-Kron total divided by faper_KRON, the circular use_aper flux on the
                      KRON image (aperpy's PSF-matched detection stack; not the Kron-ellipse flux fauto_KRON). This
                      is the denominator of aperpy's own tot_cor, so faper_X * tot_cor_abc scales every band as
                      tot_cor does and gives T_abc on the KRON image
    tot_cor_abc_err   its 1-sigma uncertainty (half the 16-84% range of the posterior, 1% systematic included)
    flag_abc          bitmask: 1 = no value (no ABC-Kron detection matched, or faper_KRON <= 0);
                      2 = the source lies outside the range of the injections (flag_lookup_sparse);
                      4 = defective error map at the source (flag_depth);
                      8 = use_aper is not an ABC-Kron aperture (no aperture-flux check; the value is still valid)

tot_cor_abc multiplies per-band aperture fluxes only: faper_X, or f_X / tot_cor where the catalog holds totals. It is
never applied to faper_KRON itself or to the Kron-ellipse fluxes fauto_*. The catalog fluxes are unchanged unless
--apply is given; tot_cor_abc is the same number for both kinds of catalog:

    --apply aper      catalogs with aperture fluxes at use_aper (faper_X, eaper_X): f_X, e_X <- faper_X, eaper_X
                      * tot_cor_abc, with the columns named by --aper-template and --aper-err-template
    --apply rescale   catalogs whose f_X, e_X are totals with the old correction, f_X = faper_X * tot_cor (the SUPER
                      catalogs): f_X, e_X <- f_X, e_X / tot_cor * tot_cor_abc

Checks, always logged; with --apply rescale or aper a failed check stops the step before anything is written, unless
--force is given:

    (a) catalog kind      r = correlation of log10(F / faper_KRON) with log10 tot_cor at S/N > 20, F the flux of the
                          --check-band that the mode multiplies (f_X for rescale, faper_X for aper). Totals that
                          include tot_cor give r >= 0.5 (MINERVA v1.2 LW: 0.90); aperture fluxes |r| <= 0.3.
    (b) matching, units   matched fraction of the use_phot rows on valid pixels >= 0.95; median faper_KRON / ABC-Kron
                          flux at use_aper within 5% of 1 at S/N > 20 (a wrong unit or position offset shows here)
    (c) point sources     median tot_cor_abc / tot_cor within 5% of 1 for use_circle rows at S/N > 20
    (d) integrity         after --apply: units and masks kept, rows without a value unchanged, no finite flux becomes
                          non-finite, no positive flux becomes non-positive

Rows without a value keep their fluxes. ABC-Kron's diagnostic report (HTML and figures) is written to abckron_report/ next to
the output catalog unless --no-report is given.

Two ways to use it:

    1. On an existing catalog: run this script (below) with --apply none (only the columns), rescale or aper.
    2. In the pipeline: set USE_ABCKRON = True in the config (with ABCKRON_APPLY, ABCKRON_MODEL and, optionally,
       ABCKRON_N_INJECT, ABCKRON_WORKERS and ABCKRON_KEEP_UNCOMPRESSED);
       make_supercatalog.py then calls run_from_config() after writing the SUPER catalog. Nothing else changes.

Usage:
    python abckron_totcor.py DIR_CONFIG DET_NICKNAME KERNEL [--abckron-model MODEL.json] [--apply {none,rescale,aper}]
        [--catalog CAT.fits] [--out OUT.fits] [--no-report] [--workers 8] [--check-band f444w] [--force]
        [--abckron-config CFG.toml [--abckron-local LOCAL.toml]]   # a hand-made ABC-Kron config instead
        [--keep-uncompressed]

Gzipped KRON and detection images are copied uncompressed into <catalog dir>/abckron/inputs/ for ABC-Kron's
memory-mapped reads (see abckron_inputs.py) and deleted when the step has finished, unless --keep-uncompressed
(ABCKRON_KEEP_UNCOMPRESSED = True) is given; after a failure they are kept, and the next run reuses them.
"""
from __future__ import annotations

import argparse
import hashlib
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import astropy.units as u
import numpy as np
from astropy.table import Table
# catalog meta keys longer than 8 characters (e.g. APER_DIAM) are written as FITS HIERARCH cards and
# read back under the same names; astropy warns about each one on every write. Silence only that warning.
import warnings
from astropy.io.fits.verify import VerifyWarning
warnings.filterwarnings('ignore', message=r"Keyword name '.*' is greater than 8 characters", category=VerifyWarning)

log = logging.getLogger("abckron_totcor")

FLAG_NO_TOTAL, FLAG_SPARSE, FLAG_DEPTH, FLAG_NO_ABC_APER = 1, 2, 4, 8
SNR_CHECK = 20.0          # S/N (faper_KRON / eaper_KRON) of the rows used by checks (a)-(c)
R_TOTALS_MIN = 0.5        # (a) totals that include tot_cor (MINERVA v1.2 LW SUPER catalog: r = 0.90)
R_APER_MAX = 0.3          # (a) aperture fluxes (MINERVA f_X / tot_cor: r = -0.14)
MATCH_MIN = 0.95          # (b) matched fraction of use_phot rows on valid pixels (MINERVA: 0.9999)
RATIO_TOL = 0.05          # (b), (c) allowed |median - 1| (MINERVA: aperture fluxes 0.983, use_circle 0.996)
APER_TOL_ARCSEC = 0.005
NJY_ZEROPOINT_AB = 31.4


def catalog_fingerprint(catalog: Table) -> str:
    """SHA-256 of a catalog's columns (names, units, dtypes, data and masks), not of its header.

    The same photometry gives the same fingerprint, so make_supercatalog.py can tell whether an existing ABC-Kron
    catalog (header ABCKSRC) was made from the SUPER catalog it has just written.
    """
    h = hashlib.sha256()
    for name in sorted(catalog.colnames):
        col = catalog[name]
        data, mask = np.ma.getdata(col), np.ma.getmaskarray(col)
        h.update(f"{name}|{col.unit}|{data.dtype.str}|{data.shape}".encode())
        h.update(repr(data.tolist()).encode() if data.dtype.kind == "O" else np.ascontiguousarray(data).tobytes())
        h.update(np.ascontiguousarray(mask).tobytes())
    return h.hexdigest()


def abc_flux_unit(zeropoint_ab: float) -> u.Quantity:
    """Flux unit of ABC-Kron's outputs, from the AB zero point of its images (31.4 for nJy, 28.9 for 10 nJy)."""
    return 10 ** (-0.4 * (zeropoint_ab - NJY_ZEROPOINT_AB)) * u.nJy


def use_aper_arcsec(catalog: Table) -> np.ndarray:
    """The catalog's use_aper as diameters in arcsec (aperpy writes it with unit arcsec)."""
    col = catalog["use_aper"]
    if col.unit is None:
        log.warning("use_aper has no unit: read as diameters in arcsec")
        return np.asarray(col, float)
    return u.Quantity(col).to_value(u.arcsec)


def aperture_index(use_aper: np.ndarray, diameters_arcsec: tuple[float, ...]) -> np.ndarray:
    """Index of each catalog use_aper among ABC-Kron's aperture diameters (arcsec); -1 where none matches."""
    d = np.asarray(diameters_arcsec, float)
    ua = np.asarray(use_aper, float)
    j = np.argmin(np.abs(ua[:, None] - d[None, :]), axis=1)
    ok = np.isfinite(ua) & (np.abs(ua - d[j]) < APER_TOL_ARCSEC)
    return np.where(ok, j, -1)


def abckron_totcor(catalog: Table, totals: Table, aperture_columns: list[str], diameters_arcsec: tuple[float, ...],
                   abc_unit: u.Quantity, kron_column: str = "faper_KRON",
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """tot_cor_abc, its error, flag_abc and an aperture-flux check for every catalog row.

    tot_cor_abc = T_abc / f_aper,cat: the ABC-Kron total divided by the catalog's own aperture flux in the band that
    tot_cor refers to (`kron_column`, the Kron image at the row's use_aper), so that f_aper,X * tot_cor_abc scales
    every band as tot_cor does and reproduces T_abc in the Kron band.

    Args:
        catalog: the aperpy catalog (columns id, use_aper, and `kron_column` with a flux unit).
        totals: ABC-Kron output per detection, with cat_id (the catalog id, -1 if unmatched), cat_match_dist,
            total, total_err, flag_lookup_sparse, flag_depth and ABC-Kron's aperture fluxes, in `abc_unit`.
        aperture_columns: ABC-Kron's aperture flux columns (f_d020, ...), in the order of `diameters_arcsec`.
        diameters_arcsec: ABC-Kron's aperture diameters.
        abc_unit: flux unit of `totals` (`abc_flux_unit`).
        kron_column: the catalog's aperture flux column in the Kron band.

    Returns:
        tot_cor_abc and its 1-sigma error (NaN without a value), flag_abc, and f_aper,cat / f_aper,abc at use_aper
        (NaN where use_aper is not an ABC-Kron aperture or there is no match).

    Raises:
        ValueError: `kron_column` carries no flux unit.
    """
    if catalog[kron_column].unit is None:
        raise ValueError(f"catalog column {kron_column} has no unit: cannot convert it to ABC-Kron's flux unit")
    n = len(catalog)
    tc, tc_err, check = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    flag = np.full(n, FLAG_NO_TOTAL, dtype=np.int16)
    t = totals[np.asarray(totals["cat_id"]) >= 0]
    # a catalog row matched by more than one ABC-Kron detection keeps the nearest
    order = np.lexsort((np.asarray(t["cat_match_dist"], float), np.asarray(t["cat_id"])))
    t = t[order]
    first = np.r_[True, np.diff(np.asarray(t["cat_id"])) != 0]
    if (~first).any():
        log.info("%d catalog rows matched by more than one ABC-Kron detection: kept the nearest", int((~first).sum()))
    t = t[first]
    row = {int(i): k for k, i in enumerate(np.asarray(catalog["id"]))}
    ci = np.array([row.get(int(i), -1) for i in np.asarray(t["cat_id"])], dtype=int)
    t, ci = t[ci >= 0], ci[ci >= 0]
    to_njy = abc_unit.to_value(u.nJy)
    f_cat = u.Quantity(catalog[kron_column]).to_value(u.nJy)[ci]
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.asarray(t["total"], float) * to_njy / f_cat
        r_err = np.asarray(t["total_err"], float) * to_njy / f_cat
    good = np.isfinite(r) & (f_cat > 0)
    tc[ci[good]], tc_err[ci[good]] = r[good], r_err[good]
    flag[ci[good]] = 0
    j = aperture_index(use_aper_arcsec(catalog)[ci], diameters_arcsec)
    fap = np.stack([np.asarray(t[c], float) for c in aperture_columns], 1) * to_njy
    f_abc = np.where(j >= 0, fap[np.arange(len(t)), np.maximum(j, 0)], np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        check[ci] = f_cat / f_abc
    flag[ci] |= np.where(j < 0, FLAG_NO_ABC_APER, 0).astype(np.int16)
    flag[ci] |= np.where(np.asarray(t["flag_lookup_sparse"], bool), FLAG_SPARSE, 0).astype(np.int16)
    flag[ci] |= np.where(np.asarray(t["flag_depth"], bool), FLAG_DEPTH, 0).astype(np.int16)
    return tc, tc_err, flag, check


def flux_bands(catalog: Table) -> list[str]:
    """Bands with both f_<band> and e_<band> columns."""
    return [c[2:] for c in catalog.colnames if c.startswith("f_") and f"e_{c[2:]}" in catalog.colnames]


def apply_rescale(catalog: Table, tot_cor_abc: np.ndarray) -> int:
    """Mode b: f_X, e_X <- f_X, e_X / tot_cor * tot_cor_abc where tot_cor_abc is finite.

    Returns:
        The number of rows changed.
    """
    scale = tot_cor_abc / np.asarray(catalog["tot_cor"], float)
    ok = np.isfinite(scale) & (scale > 0)
    for b in flux_bands(catalog):
        for c in (f"f_{b}", f"e_{b}"):
            col = catalog[c]                  # changed in place: unit, description and mask are kept
            use = ok & ~np.ma.getmaskarray(col)
            col[use] = np.asarray(col, float)[use] * scale[use]
    return int(ok.sum())


def apply_aper(catalog: Table, tot_cor_abc: np.ndarray, aper_template: str, aper_err_template: str) -> int:
    """Mode a: f_X, e_X <- aperture f_X, e_X * tot_cor_abc where tot_cor_abc is finite. Returns rows changed.

    Raises:
        KeyError: a band of the catalog has no aperture flux or error column.
        ValueError: a template resolves to faper_KRON or to a Kron-ellipse flux (fauto_*).
    """
    ok = np.isfinite(tot_cor_abc) & (tot_cor_abc > 0)
    for b in flux_bands(catalog):
        fa, ea = aper_template.format(band=b), aper_err_template.format(band=b)
        if fa.upper().endswith("_KRON") or fa.startswith("fauto_") or ea.startswith("eauto_"):
            raise ValueError(f"--apply aper: {fa} is the KRON-image or a Kron-ellipse flux; tot_cor_abc multiplies "
                             "per-band aperture fluxes only")
        if fa not in catalog.colnames or ea not in catalog.colnames:
            raise KeyError(f"--apply aper: no aperture columns {fa} and {ea} for band {b}")
        for c, src in ((f"f_{b}", fa), (f"e_{b}", ea)):
            col = catalog[c]                  # changed in place: unit, description and mask are kept
            use = ok & ~np.ma.getmaskarray(catalog[src])
            col[use] = np.asarray(catalog[src], float)[use] * tot_cor_abc[use]
    return int(ok.sum())


def add_columns(catalog: Table, tc: np.ndarray, tc_err: np.ndarray, flag: np.ndarray) -> None:
    """Insert tot_cor_abc, tot_cor_abc_err and flag_abc after tot_cor, replacing earlier copies."""
    after = catalog.colnames.index("tot_cor") + 1 if "tot_cor" in catalog.colnames else len(catalog.colnames)
    for k, (name, v) in enumerate((("tot_cor_abc", tc), ("tot_cor_abc_err", tc_err), ("flag_abc", flag))):
        if name in catalog.colnames:
            catalog.remove_column(name)
        catalog.add_column(v, name=name, index=after + k)


def log_check(check: np.ndarray, snr: np.ndarray, kron_column: str) -> None:
    """Log median and 16-84% range of f_aper,cat / f_aper,abc at use_aper, for all matched rows and at S/N >= 20."""
    for lab, m in (("all", np.isfinite(check)), ("S/N >= 20", np.isfinite(check) & (snr >= 20))):
        if m.any():
            q = np.percentile(check[m], [16, 50, 84])
            log.info("check %s / ABC-Kron aperture flux at use_aper (%s, n = %d): median %.4f, 16-84%% %.4f-%.4f",
                     kron_column, lab, m.sum(), q[1], q[0], q[2])


@dataclass(frozen=True)
class Check:
    """Result of one sanity check."""

    name: str
    ok: bool
    text: str


def _finite_pos(*a: np.ndarray) -> np.ndarray:
    return np.all([np.isfinite(x) & (x > 0) for x in a], axis=0)


def check_kind(flux: np.ndarray, faper_kron: np.ndarray, tot_cor: np.ndarray, sel: np.ndarray, mode: str,
               column: str) -> Check:
    """(a) Whether `flux` (the column the mode multiplies) holds totals with tot_cor or aperture fluxes."""
    m = sel & _finite_pos(flux, faper_kron, tot_cor)
    if m.sum() < 30:
        return Check("catalog kind", mode == "none", f"only {m.sum()} rows to test {column}")
    r = float(np.corrcoef(np.log10(tot_cor[m]), np.log10(flux[m] / faper_kron[m]))[0, 1])
    if r >= R_TOTALS_MIN:
        kind = "totals that include tot_cor"
    else:
        kind = "aperture fluxes" if abs(r) <= R_APER_MAX else "unclear"
    ok = {"rescale": r >= R_TOTALS_MIN, "aper": abs(r) <= R_APER_MAX}.get(mode, True)
    return Check("catalog kind", ok, f"r(log10 {column} / faper_KRON, log10 tot_cor) = {r:.2f} over {m.sum()} rows: "
                                     f"{column} looks like {kind}; --apply {mode}")


def check_match(tot_cor_abc: np.ndarray, use_phot: np.ndarray, on_valid: np.ndarray | None) -> Check:
    """(b) Fraction of the use_phot rows on valid pixels that received a value."""
    if on_valid is None:
        return Check("matching", True, "not tested (no celestial WCS on the valid-pixel map)")
    m = use_phot & on_valid
    f = float(np.isfinite(tot_cor_abc[m]).mean()) if m.any() else 0.0
    n = int(np.isfinite(tot_cor_abc[m]).sum())
    return Check("matching", f >= MATCH_MIN, f"{n} of {m.sum()} use_phot rows on valid pixels have tot_cor_abc "
                                             f"({100 * f:.2f}%; at least {100 * MATCH_MIN:.0f}%)")


def check_aperture_flux(check: np.ndarray, sel: np.ndarray) -> Check:
    """(b) Median faper_KRON / ABC-Kron flux at use_aper: units and positions."""
    m = sel & np.isfinite(check)
    if not m.any():
        return Check("aperture flux", True, "not tested (no row with an ABC-Kron flux at use_aper)")
    med = float(np.median(check[m]))
    return Check("aperture flux", abs(med - 1) <= RATIO_TOL,
                 f"median faper_KRON / ABC-Kron flux at use_aper = {med:.3f} over {m.sum()} rows (within "
                 f"{100 * RATIO_TOL:.0f}% of 1)")


def check_points(tot_cor_abc: np.ndarray, tot_cor: np.ndarray, point: np.ndarray | None, sel: np.ndarray) -> Check:
    """(c) Median tot_cor_abc / tot_cor of point-like rows (aperpy use_circle) at high S/N."""
    if point is None:
        return Check("point sources", True, "not tested (no use_circle column)")
    m = sel & point & _finite_pos(tot_cor_abc, tot_cor)
    if m.sum() < 10:
        return Check("point sources", True, f"not tested (only {m.sum()} use_circle rows)")
    med = float(np.median(tot_cor_abc[m] / tot_cor[m]))
    return Check("point sources", abs(med - 1) <= RATIO_TOL,
                 f"median tot_cor_abc / tot_cor = {med:.3f} over {m.sum()} use_circle rows (within "
                 f"{100 * RATIO_TOL:.0f}% of 1)")


def check_integrity(before: dict[str, Any], catalog: Table, tot_cor_abc: np.ndarray) -> Check:
    """(d) After --apply: units and masks kept, rows without a value unchanged, no value lost or sign flipped."""
    bad, keep = [], ~np.isfinite(tot_cor_abc)
    for c, (unit, data, mask) in before.items():
        col = catalog[c]
        new, nmask = np.asarray(np.ma.getdata(col), float), np.ma.getmaskarray(col)
        if col.unit != unit:
            bad.append(f"{c}: unit {unit} -> {col.unit}")
        if not np.array_equal(new[keep], data[keep], equal_nan=True) or not np.array_equal(nmask[keep], mask[keep]):
            bad.append(f"{c}: rows without tot_cor_abc changed")
        was = ~mask & np.isfinite(data)
        if (was & ~np.isfinite(new)).any() or (was & (data > 0) & ~(new > 0)).any():
            bad.append(f"{c}: finite or positive values lost")
    text = "units and masks kept, rows without a value unchanged, no value lost" if not bad else "; ".join(bad[:5])
    return Check("integrity", not bad, text)


def on_valid_pixels(catalog: Table, valid_path: Path) -> np.ndarray | None:
    """Rows whose ra, dec fall on valid pixels of the ABC-Kron images; None without a celestial WCS."""
    from astropy.io import fits
    from astropy.wcs import WCS

    hdr = fits.getheader(valid_path)
    wcs = WCS(hdr)
    if not wcs.has_celestial:
        return None
    valid = fits.getdata(valid_path) > 0
    x, y = wcs.celestial.world_to_pixel_values(np.asarray(catalog["ra"], float), np.asarray(catalog["dec"], float))
    ix, iy = np.round(x).astype(int), np.round(y).astype(int)
    inside = (ix >= 0) & (iy >= 0) & (ix < valid.shape[1]) & (iy < valid.shape[0])
    out = np.zeros(len(catalog), bool)
    out[inside] = valid[iy[inside], ix[inside]]
    return out


def run_from_config(dir_config: str | Path, det_nickname: str, kernel: str) -> None:
    """Pipeline hook, called by make_supercatalog.py when the config sets USE_ABCKRON = True.

    Reads ABCKRON_APPLY ('none', 'rescale' or 'aper'; default 'none'), ABCKRON_MODEL (a calibrated model, or None
    to calibrate the field), ABCKRON_N_INJECT (realistic injections; default 96000), ABCKRON_WORKERS (injection
    processes; default 8) and ABCKRON_KEEP_UNCOMPRESSED (keep the uncompressed image copies; default False) from the
    config and runs the step on the SUPER catalog just written. ABC-Kron counts the number of workers as part of its
    configuration, so a change of ABCKRON_WORKERS (like one of ABCKRON_N_INJECT) recalibrates the field.
    """
    import config

    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    argv = [str(dir_config), det_nickname, kernel, 
            "--apply", getattr(config, "ABCKRON_APPLY", "none"),
            "--inject", str(int(getattr(config, "ABCKRON_N_INJECT", 96000))),
            "--workers", str(int(getattr(config, "ABCKRON_WORKERS", 8)))]
    if getattr(config, "ABCKRON_KEEP_UNCOMPRESSED", False):
        argv += ["--keep-uncompressed"]
    if getattr(config, "ABCKRON_MODEL", None):
        argv += ["--abckron-model", str(config.ABCKRON_MODEL)]
    main(argv)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir_config", type=Path, help="aperpy config directory (holds config.py)")
    ap.add_argument("det_nickname", help="detection nickname, e.g. LW_f277w-f356w-f444w")
    ap.add_argument("kernel", help="PSF-matching band of the catalog, e.g. f444w")
    ap.add_argument("--catalog", type=Path, default=None, help="catalog to correct (default: the run's SUPER catalog)")
    ap.add_argument("--abckron-model", type=Path, default=None,
                    help="calibrated ABC-Kron model (JSON); default: calibrate the field (cached)")
    ap.add_argument("--abckron-config", type=Path, default=None,
                    help="a hand-made ABC-Kron config (TOML) instead of the one written from the aperpy products")
    ap.add_argument("--abckron-local", type=Path, default=None, help="machine-local paths for --abckron-config")
    ap.add_argument("--apply", choices=("none", "rescale", "aper"), default="none")
    ap.add_argument("--inject", type=int, default=96000,
                    help="number of sources injected to make ABC-Kron model (part of ABC-Kron's config: a change recalibrates)")
    ap.add_argument("--aper-template", default="faper_{band}", help="aperture flux columns for --apply aper")
    ap.add_argument("--aper-err-template", default="eaper_{band}", help="aperture error columns for --apply aper")
    ap.add_argument("--kron-aper-column", default="faper_KRON",
                    help="circular use_aper flux on the KRON image: the denominator of tot_cor_abc")
    ap.add_argument("--kron-aper-err-column", default="eaper_KRON", help="its error (for the S/N of the check)")
    ap.add_argument("--check-band", default="f444w", help="band of the catalog-kind check (a)")
    ap.add_argument("--force", action="store_true", help="write the catalog even when a sanity check fails")
    ap.add_argument("--workers", type=int, default=8,
                    help="injection processes for the calibration (part of ABC-Kron's config: a change recalibrates)")
    ap.add_argument("--keep-uncompressed", action="store_true",
                    help="keep the uncompressed copies of gzipped images in <catalog dir>/abckron/inputs/ afterwards")
    ap.add_argument("--out", type=Path, default=None,
                    help=("output catalog (default: CATALOG with '_kron' removed and '_abckron' appended, "
                         "e.g. X_SUPER_CATALOG_kron.fits -> X_SUPER_CATALOG_abckron.fits)"))
    ap.add_argument("--no-report", action="store_true", help="skip the ABC-Kron diagnostic report")
    args = ap.parse_args(argv)
    import sys

    import abckron
    from abckron.config import load_config

    matmul = ("invalid value", "divide by zero", "overflow")
    for m in matmul:
        warnings.filterwarnings("ignore", message=f"{m} encountered in matmul", category=RuntimeWarning,
                                module="abckron.inject.render")
    os.environ["PYTHONWARNINGS"] = ",".join([*filter(None, [os.environ.get("PYTHONWARNINGS")]),
                                             *(f"ignore:{m} encountered in matmul:RuntimeWarning:abckron.inject.render"
                                               for m in matmul)])

    import abckron_inputs

    sys.path.insert(0, str(args.dir_config))
    import config as conf

    products = abckron_inputs.aperpy_products(conf, args.det_nickname, args.kernel, args.catalog)
    work_dir = products.catalog.parent / "abckron"
    if args.abckron_config is not None:
        cfg_path = args.abckron_config
    else:
        cfg_path = abckron_inputs.prepare(conf, args.det_nickname, args.kernel, work_dir, products.catalog,
                                          workers=args.workers, inject=args.inject)
    model = args.abckron_model
    if model is None:
        model = abckron_inputs.calibrated_model(cfg_path, work_dir / "runs", " ".join(sys.argv), args.abckron_local)
    cfg = load_config(cfg_path, args.abckron_local)

    out = args.out or products.catalog.with_name(products.catalog.stem.replace("_kron", "") + '_abckron.fits')
    apcols = list(cfg.aperture_columns)
    keep = ("det_id", "cat_id", "cat_match_dist", "x", "y", "selected", *apcols)
    report_dir = None if args.no_report else out.with_name("abckron_report")
    totals = abckron.catalog_totals(cfg, model, keep=keep, report_dir=report_dir)
    if args.abckron_config is None and not args.keep_uncompressed:
        abckron_inputs.remove_uncompressed(work_dir / "inputs")    # ABC-Kron is done with the images
    from catalog_meta import _fit_comment, read_table
    catalog = read_table(products.catalog)                 # with the header comments, which the output keeps
    source_fingerprint = catalog_fingerprint(catalog)     # of the input, before any column is added or changed
    tc, tc_err, flag, check = abckron_totcor(catalog, totals, apcols, tuple(cfg.photometry.aperture_diameters_arcsec),
                                             abc_flux_unit(cfg.field.zeropoint_ab), args.kron_aper_column)
    fk = np.asarray(np.ma.filled(catalog[args.kron_aper_column], np.nan), float)
    snr = fk / np.asarray(np.ma.filled(catalog[args.kron_aper_err_column], np.nan), float)
    log_check(check, snr, args.kron_aper_column)
    use_phot = np.asarray(catalog["use_phot"]) == 1 if "use_phot" in catalog.colnames else np.ones(len(catalog), bool)
    hi = use_phot & (snr > SNR_CHECK)
    tot_cor = np.asarray(catalog["tot_cor"], float)
    band_col = (args.aper_template if args.apply == "aper" else "f_{band}").format(band=args.check_band)
    if band_col not in catalog.colnames:
        raise SystemExit(f"--check-band {args.check_band}: no column {band_col}")
    checks = [check_kind(np.asarray(np.ma.filled(catalog[band_col], np.nan), float), fk, tot_cor, hi, args.apply,
                         band_col),
              check_match(tc, use_phot, on_valid_pixels(catalog, cfg.image_path("valid"))),
              check_aperture_flux(check, hi),
              check_points(tc, tot_cor, np.asarray(catalog["use_circle"]) == 1
                           if "use_circle" in catalog.colnames else None, hi)]
    add_columns(catalog, tc, tc_err, flag)
    n_changed = 0
    if args.apply != "none":
        before = {c: (catalog[c].unit, np.asarray(np.ma.getdata(catalog[c]), float).copy(),
                      np.ma.getmaskarray(catalog[c]).copy())
                  for b in flux_bands(catalog) for c in (f"f_{b}", f"e_{b}")}
        if args.apply == "rescale":
            n_changed = apply_rescale(catalog, tc)
        else:
            n_changed = apply_aper(catalog, tc, args.aper_template, args.aper_err_template)
        checks.append(check_integrity(before, catalog, tc))
    for c in checks:
        (log.info if c.ok else log.warning)("check %-14s %s: %s", c.name, "ok" if c.ok else "FAILED", c.text)
    failed = [c.name for c in checks if not c.ok]
    if failed and args.apply != "none" and not args.force:
        raise SystemExit(f"--apply {args.apply}: checks failed ({', '.join(failed)}); nothing written. Inspect the "
                         "log, then rerun with --force to write anyway")
    cards = {"TOTCOR": ("abckron" if args.apply != "none" else "aperpy", "total correction in f_X: abckron or aperpy"),
             "ABCKAPP": (args.apply, "how tot_cor_abc was applied (--apply)"),
             "ABCKSRC": (source_fingerprint, "column fingerprint of the corrected catalog"),
             "ABCKVER": (abckron.__version__, "ABC-Kron version"),
             "ABCKMOD": (Path(model).name, "ABC-Kron calibrated model"),
             "ABCKDEN": (args.kron_aper_column, "denominator of tot_cor_abc"),
             "ABCKCHK": (("failed: " + ",".join(failed)) if failed else "ok", "ABC-Kron sanity checks")}
    catalog.meta.update({k: (v, _fit_comment(k, v, c)) for k, (v, c) in cards.items()})
    catalog.write(out, overwrite=True)
    has = np.isfinite(tc)
    nbit = {b: int(((flag & b) > 0).sum()) for b in (FLAG_NO_TOTAL, FLAG_SPARSE, FLAG_DEPTH, FLAG_NO_ABC_APER)}
    log.info("%s: tot_cor_abc for %d of %d rows (%.1f%%); flag_abc bits 1/2/4/8: %d/%d/%d/%d; --apply %s changed %d "
             "rows; model %s; report: %s", out, has.sum(), len(tc), 100 * has.mean(), *nbit.values(), args.apply,
             n_changed, model, report_dir)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    main()
