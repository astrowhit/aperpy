"""Tests for src/abckron_totcor.py on small synthetic tables (no ABC-Kron run, no data files)."""
from __future__ import annotations

import sys
from pathlib import Path

import astropy.units as u
import numpy as np
import pytest
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import abckron_totcor as bt  # noqa: E402

DIAM = (0.20, 0.32, 0.48)
APCOLS = ["f_d020", "f_d032", "f_d048"]
NJY = bt.abc_flux_unit(31.4)


def make_catalog() -> Table:
    """Four rows: ids 10, 11, 12, 13; tot_cor 2; Kron-band aperture fluxes in 10 nJy; f_X = 2 x aperture flux."""
    cat = Table({"id": [10, 11, 12, 13], "tot_cor": [2.0, 2.0, 2.0, 2.0]})
    cat["use_aper"] = [0.20, 0.32, 0.48, 0.70] * u.arcsec
    cat["faper_KRON"] = np.array([1.0, 1.0, 0.8, 1.0]) * u.Unit("10 nJy")   # 10, 10, 8, 10 nJy
    cat["faper_f444w"], cat["eaper_f444w"] = [5.0, 5.0, 5.0, 5.0], [1.0, 1.0, 1.0, 1.0]
    cat["f_f444w"], cat["e_f444w"] = 2 * cat["faper_f444w"], 2 * cat["eaper_f444w"]
    return cat


def make_totals() -> Table:
    """ABC-Kron detections in nJy: 10 matched twice (the nearer has total 30), 11 sparse, 12 depth floor, 13 matched
    but its use_aper (0.70) is not an ABC-Kron aperture here, one unmatched detection."""
    t = Table({"cat_id": [10, 10, 11, 12, 13, -1], "cat_match_dist": [0.3, 1.5, 0.2, 0.1, 0.4, np.nan],
               "total": [30.0, 99.0, 40.0, 24.0, 50.0, 7.0], "total_err": [3.0, 9.0, 4.0, 2.4, 5.0, 1.0],
               "flag_lookup_sparse": [False, False, True, False, False, False],
               "flag_depth": [False, False, False, True, False, False]})
    t["f_d020"] = [10.5, 10.0, 99.0, 99.0, 99.0, 1.0]
    t["f_d032"] = [99.0, 99.0, 9.5, 99.0, 99.0, 1.0]
    t["f_d048"] = [99.0, 99.0, 99.0, 8.0, 99.0, 1.0]
    return t


def test_totcor_divides_by_catalog_aperture_flux_in_njy():
    cat = make_catalog()
    tc, tc_err, flag, check = bt.abckron_totcor(cat, make_totals(), APCOLS, DIAM, NJY)
    np.testing.assert_allclose(tc, [3.0, 4.0, 3.0, 5.0])         # 30/10 (nearer match), 40/10, 24/8, 50/10
    np.testing.assert_allclose(tc_err, [0.3, 0.4, 0.3, 0.5])
    # faper_KRON x tot_cor_abc reproduces the ABC-Kron total (nJy)
    np.testing.assert_allclose(cat["faper_KRON"].quantity.to_value(u.nJy) * tc, [30.0, 40.0, 24.0, 50.0])
    assert list(flag) == [0, bt.FLAG_SPARSE, bt.FLAG_DEPTH, bt.FLAG_NO_ABC_APER]
    np.testing.assert_allclose(check[:3], [10 / 10.5, 10 / 9.5, 8 / 8.0])   # catalog / ABC-Kron aperture flux
    assert np.isnan(check[3])                                      # use_aper 0.70 not among ABC-Kron's apertures


def test_totcor_converts_abckron_flux_unit():
    tc_njy, *_ = bt.abckron_totcor(make_catalog(), make_totals(), APCOLS, DIAM, NJY)
    t = make_totals()
    for c in ("total", "total_err", *APCOLS):
        t[c] = t[c] / 10.0                                          # the same fluxes in units of 10 nJy (zp 28.9)
    tc_10, *_ = bt.abckron_totcor(make_catalog(), t, APCOLS, DIAM, bt.abc_flux_unit(28.9))
    np.testing.assert_allclose(tc_10, tc_njy, rtol=1e-12)


def test_no_value_without_match_or_positive_aperture_flux():
    cat = make_catalog()
    cat["faper_KRON"][1] = -0.5                                   # column unit 10 nJy
    t = make_totals()
    t["cat_id"][4] = -1                                             # row 13 unmatched
    tc, tc_err, flag, _ = bt.abckron_totcor(cat, t, APCOLS, DIAM, NJY)
    assert np.isnan(tc[1]) and np.isnan(tc_err[1]) and flag[1] == bt.FLAG_NO_TOTAL | bt.FLAG_SPARSE
    assert np.isnan(tc[3]) and flag[3] == bt.FLAG_NO_TOTAL


def test_catalog_aperture_flux_needs_a_unit():
    cat = make_catalog()
    cat["faper_KRON"] = np.asarray(cat["faper_KRON"])
    with pytest.raises(ValueError, match="no unit"):
        bt.abckron_totcor(cat, make_totals(), APCOLS, DIAM, NJY)


def test_rescale_divides_out_tot_cor():
    cat = make_catalog()
    tc, *_ = bt.abckron_totcor(cat, make_totals(), APCOLS, DIAM, NJY)
    assert bt.apply_rescale(cat, tc) == 4
    np.testing.assert_allclose(cat["f_f444w"], [15.0, 20.0, 15.0, 25.0])    # 10 / 2 x tot_cor_abc
    np.testing.assert_allclose(cat["e_f444w"], [3.0, 4.0, 3.0, 5.0])


def test_aper_mode_matches_rescale_when_totals_are_aperture_times_tot_cor():
    a, b = make_catalog(), make_catalog()
    tc, *_ = bt.abckron_totcor(a, make_totals(), APCOLS, DIAM, NJY)
    bt.apply_rescale(a, tc)
    bt.apply_aper(b, tc, "faper_{band}", "eaper_{band}")
    np.testing.assert_allclose(a["f_f444w"], b["f_f444w"])
    np.testing.assert_allclose(a["e_f444w"], b["e_f444w"])


def test_aper_mode_requires_aperture_columns():
    cat = make_catalog()
    cat.remove_column("faper_f444w")
    with pytest.raises(KeyError):
        bt.apply_aper(cat, np.ones(len(cat)), "faper_{band}", "eaper_{band}")


def test_add_columns_places_them_after_tot_cor():
    cat = make_catalog()
    bt.add_columns(cat, np.ones(4), np.zeros(4), np.zeros(4, dtype=np.int16))
    i = cat.colnames.index("tot_cor")
    assert cat.colnames[i + 1:i + 4] == ["tot_cor_abc", "tot_cor_abc_err", "flag_abc"]


def test_apply_keeps_units_and_masks():
    for mode in ("rescale", "aper"):
        cat = make_catalog()
        for c in ("f_f444w", "e_f444w", "faper_f444w", "eaper_f444w"):
            cat[c].unit = u.Unit("10 nJy")
        cat = Table(cat, masked=True)
        cat["f_f444w"].mask[0] = True
        cat["faper_f444w"].mask[0] = True
        tc, *_ = bt.abckron_totcor(cat, make_totals(), APCOLS, DIAM, NJY)
        if mode == "rescale":
            bt.apply_rescale(cat, tc)
        else:
            bt.apply_aper(cat, tc, "faper_{band}", "eaper_{band}")
        assert cat["f_f444w"].unit == u.Unit("10 nJy") and cat["e_f444w"].unit == u.Unit("10 nJy")
        assert bool(cat["f_f444w"].mask[0]) and not cat["f_f444w"].mask[1:].any()
        np.testing.assert_allclose(cat["f_f444w"][1:], [20.0, 15.0, 25.0])


def test_aper_mode_refuses_kron_image_and_kron_ellipse_fluxes():
    cat = make_catalog()
    cat["f_KRON"], cat["e_KRON"] = cat["f_f444w"], cat["e_f444w"]
    cat["eaper_KRON"] = cat["eaper_f444w"]
    with pytest.raises(ValueError, match="KRON-image or a Kron-ellipse"):
        bt.apply_aper(cat, np.ones(len(cat)), "faper_{band}", "eaper_{band}")
    cat = make_catalog()
    with pytest.raises(ValueError, match="KRON-image or a Kron-ellipse"):
        bt.apply_aper(cat, np.ones(len(cat)), "fauto_{band}", "eauto_{band}")


def test_check_kind_tells_totals_from_aperture_fluxes():
    rng = np.random.default_rng(1)
    n = 2000
    fk = 10 ** rng.uniform(1, 3, n)
    tot_cor = 10 ** rng.uniform(0.05, 0.6, n)
    color = 10 ** rng.normal(-0.03, 0.08, n)
    totals, aper = fk * tot_cor * color, fk * color
    sel = np.ones(n, bool)
    assert bt.check_kind(totals, fk, tot_cor, sel, "rescale", "f_x").ok
    assert not bt.check_kind(totals, fk, tot_cor, sel, "aper", "f_x").ok
    assert bt.check_kind(aper, fk, tot_cor, sel, "aper", "faper_x").ok
    assert not bt.check_kind(aper, fk, tot_cor, sel, "rescale", "faper_x").ok
    assert bt.check_kind(aper, fk, tot_cor, sel, "none", "faper_x").ok


def test_checks_of_matching_units_and_point_sources():
    sel = np.ones(100, bool)
    assert bt.check_aperture_flux(np.full(100, 0.98), sel).ok
    assert not bt.check_aperture_flux(np.full(100, 0.1), sel).ok           # a factor-10 unit error
    tc = np.full(100, 2.0)
    tc[:10] = np.nan                                                       # 90% matched
    assert not bt.check_match(tc, sel, sel).ok and bt.check_match(tc[10:], sel[10:], sel[10:]).ok
    assert bt.check_points(np.full(100, 2.26), np.full(100, 2.265), sel, sel).ok
    assert not bt.check_points(np.full(100, 3.0), np.full(100, 2.265), sel, sel).ok


def test_check_integrity_detects_lost_units():
    cat = make_catalog()
    cat["f_f444w"].unit = cat["e_f444w"].unit = u.Unit("10 nJy")
    tc, *_ = bt.abckron_totcor(cat, make_totals(), APCOLS, DIAM, NJY)
    tc[3] = np.nan
    before = {c: (cat[c].unit, np.asarray(cat[c], float).copy(), np.ma.getmaskarray(cat[c]).copy())
              for c in ("f_f444w", "e_f444w")}
    bt.apply_rescale(cat, tc)
    assert bt.check_integrity(before, cat, tc).ok
    cat["f_f444w"].unit = None
    assert not bt.check_integrity(before, cat, tc).ok


def test_run_from_config_reads_the_config_options(monkeypatch):
    import types

    seen = {}
    monkeypatch.setattr(bt, "main", lambda argv: seen.setdefault("argv", argv))
    monkeypatch.setitem(sys.modules, "config", types.SimpleNamespace(ABCKRON_APPLY="rescale", ABCKRON_MODEL="m.json"))
    bt.run_from_config("cfgdir", "LW_f277w-f356w-f444w", "f444w")
    assert seen["argv"] == ["cfgdir", "LW_f277w-f356w-f444w", "f444w", "--apply", "rescale",
                            "--abckron-model", "m.json"]
    seen.clear()
    monkeypatch.setitem(sys.modules, "config", types.SimpleNamespace())          # defaults: --apply none, calibrate
    bt.run_from_config("cfgdir", "LW_f277w-f356w-f444w", "f444w")
    assert seen["argv"] == ["cfgdir", "LW_f277w-f356w-f444w", "f444w", "--apply", "none"]
