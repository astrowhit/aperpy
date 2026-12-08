"""Add the ABC-Kron total-flux correction tot_cor_abc to an aperpy SUPER catalog (an optional pipeline step).

ABC-Kron (https://github.com/ivolabbe/abckron) estimates total fluxes by approximate Bayesian computation with a
local-linear regression adjustment on sources injected into the same images. Like the other aperpy steps, this one
takes the config directory, the detection nickname and the kernel. It reads the run's own products
(src/abckron_inputs.py: detection and Kron images, segmentation map, PSFs, weights, SUPER catalog), writes the three
inputs aperpy does not make and an ABC-Kron config into <catalog dir>/abckron/, calibrates the field when no model is
given (about 25 min on 8 cores for a 7500 x 7500 px image; the model is cached and reused), measures the totals,
matches them to the catalog on `id` and adds three columns after tot_cor:

    tot_cor_abc       T_abc / faper_KRON: the ABC-Kron total divided by the catalog's own Kron-band aperture flux at
                      use_aper, in the same aperture whose fluxes tot_cor multiplies; so faper_X * tot_cor_abc scales
                      every band as tot_cor does and gives T_abc in the Kron band
    tot_cor_abc_err   its 1-sigma uncertainty (half the 16-84% range of the posterior, 1% systematic included)
    flag_abc          bitmask: 1 = no value (no ABC-Kron detection matched, or faper_KRON <= 0);
                      2 = the source lies outside the range of the injections (flag_lookup_sparse);
                      4 = defective error map at the source (flag_depth);
                      8 = use_aper is not an ABC-Kron aperture (no aperture-flux check; the value is still valid)

As a check of the aperture photometry, the median and 16-84% range of faper_KRON / ABC-Kron's aperture flux at
use_aper are logged. The catalog fluxes are unchanged unless --apply is given; tot_cor_abc is the same number for
both kinds of catalog:

    --apply aper      catalogs with aperture fluxes at use_aper (faper_X, eaper_X): f_X, e_X <- faper_X, eaper_X
                      * tot_cor_abc, with the columns named by --aper-template and --aper-err-template
    --apply rescale   catalogs whose f_X, e_X are totals with the old correction, f_X = faper_X * tot_cor (the SUPER
                      catalogs): f_X, e_X <- f_X, e_X / tot_cor * tot_cor_abc

Rows without a value keep their fluxes. ABC-Kron's diagnostic report (HTML and figures) is written next to the output
catalog unless --no-report is given.

Usage:
    python abckron_totcor.py DIR_CONFIG DET_NICKNAME KERNEL [--abckron-model MODEL.json] [--apply {none,rescale,aper}]
        [--catalog CAT.fits] [--out OUT.fits] [--no-report] [--workers 8]
        [--abckron-config CFG.toml [--abckron-local LOCAL.toml]]   # a hand-made ABC-Kron config instead
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.table import Table

log = logging.getLogger("abckron_totcor")

FLAG_NO_TOTAL, FLAG_SPARSE, FLAG_DEPTH, FLAG_NO_ABC_APER = 1, 2, 4, 8
APER_TOL_ARCSEC = 0.005
NJY_ZEROPOINT_AB = 31.4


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
    """
    ok = np.isfinite(tot_cor_abc) & (tot_cor_abc > 0)
    for b in flux_bands(catalog):
        fa, ea = aper_template.format(band=b), aper_err_template.format(band=b)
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


def main() -> None:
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
    ap.add_argument("--aper-template", default="faper_{band}", help="aperture flux columns for --apply aper")
    ap.add_argument("--aper-err-template", default="eaper_{band}", help="aperture error columns for --apply aper")
    ap.add_argument("--kron-aper-column", default="faper_KRON",
                    help="catalog aperture flux in the Kron band at use_aper: the denominator of tot_cor_abc")
    ap.add_argument("--kron-aper-err-column", default="eaper_KRON", help="its error (for the S/N of the check)")
    ap.add_argument("--workers", type=int, default=8, help="injection processes for the calibration")
    ap.add_argument("--out", type=Path, default=None, help="output catalog (default: CATALOG with _ABCKRON)")
    ap.add_argument("--no-report", action="store_true", help="skip the ABC-Kron diagnostic report")
    args = ap.parse_args()
    import sys

    import abckron
    from abckron.config import load_config

    import abckron_inputs

    sys.path.insert(0, str(args.dir_config))
    import config as conf

    products = abckron_inputs.aperpy_products(conf, args.det_nickname, args.kernel, args.catalog)
    work_dir = products.catalog.parent / "abckron"
    if args.abckron_config is not None:
        cfg_path = args.abckron_config
    else:
        cfg_path = abckron_inputs.prepare(conf, args.det_nickname, args.kernel, work_dir, products.catalog,
                                          workers=args.workers)
    model = args.abckron_model
    if model is None:
        model = abckron_inputs.calibrated_model(cfg_path, work_dir / "runs", " ".join(sys.argv), args.abckron_local)
    cfg = load_config(cfg_path, args.abckron_local)

    out = args.out or products.catalog.with_name(products.catalog.stem + "_ABCKRON.fits")
    apcols = list(cfg.aperture_columns)
    keep = ("det_id", "cat_id", "cat_match_dist", "x", "y", "selected", *apcols)
    report_dir = None if args.no_report else out.with_name(out.stem + "_report")
    totals = abckron.catalog_totals(cfg, model, keep=keep, report_dir=report_dir)
    catalog = Table.read(products.catalog)
    tc, tc_err, flag, check = abckron_totcor(catalog, totals, apcols, tuple(cfg.photometry.aperture_diameters_arcsec),
                                             abc_flux_unit(cfg.field.zeropoint_ab), args.kron_aper_column)
    log_check(check, np.asarray(catalog[args.kron_aper_column], float) /
              np.asarray(catalog[args.kron_aper_err_column], float), args.kron_aper_column)
    add_columns(catalog, tc, tc_err, flag)
    n_changed = 0
    if args.apply == "rescale":
        n_changed = apply_rescale(catalog, tc)
    elif args.apply == "aper":
        n_changed = apply_aper(catalog, tc, args.aper_template, args.aper_err_template)
    catalog.meta.update({"TOTCOR": "abckron" if args.apply != "none" else "aperpy", "ABCKAPP": args.apply,
                         "ABCKVER": abckron.__version__, "ABCKMOD": Path(model).name,
                         "ABCKDEN": args.kron_aper_column})
    catalog.write(out, overwrite=True)
    has = np.isfinite(tc)
    nbit = {b: int(((flag & b) > 0).sum()) for b in (FLAG_NO_TOTAL, FLAG_SPARSE, FLAG_DEPTH, FLAG_NO_ABC_APER)}
    log.info("%s: tot_cor_abc for %d of %d rows (%.1f%%); flag_abc bits 1/2/4/8: %d/%d/%d/%d; --apply %s changed %d "
             "rows; model %s; report: %s", out, has.sum(), len(tc), 100 * has.mean(), *nbit.values(), args.apply,
             n_changed, model, report_dir)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    main()
