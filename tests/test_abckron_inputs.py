"""Tests for src/abckron_inputs.py on a small synthetic aperpy-2 run (no ABC-Kron calibration, no data files)."""
from __future__ import annotations

import json
import sys
import tomllib
from importlib import resources
from pathlib import Path
from types import SimpleNamespace

import astropy.units as u
import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

pytest.importorskip("abckron")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import abckron_inputs as ai  # noqa: E402

DET, KERN, BANDS = "LW_f277w-f356w-f444w", "f444w", ("f277w", "f356w", "f444w")
APER = [0.2, 0.32, 0.48, 0.7, 1.0, 1.4]
FLOORS = [2.265115, 1.557899, 1.357699, 1.204449, 1.164208, 1.114007]
N, PSF_N = 160, 11


def header() -> fits.Header:
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval, w.wcs.crpix, w.wcs.cdelt = [34.4, -5.1], [N / 2, N / 2], [-0.04 / 3600, 0.04 / 3600]
    return w.to_header()


def gaussian_psf(sigma: float) -> np.ndarray:
    y, x = np.indices((PSF_N, PSF_N)) - PSF_N // 2
    p = np.exp(-(x ** 2 + y ** 2) / (2 * sigma ** 2))
    return p / p.sum()


def make_run(root: Path, method: str = "noise-equal") -> SimpleNamespace:
    """aperpy-2 file layout with 160 x 160 px images; band weights 1, 2, 4 with a hole in f356w at x = 40-44."""
    ext, psfs, cats = root / "external", root / "intermediate" / "PSF", root / "catalogs"
    det_dir, cat_dir = cats / f"{DET}_{method}", cats / f"{DET}_{method}" / KERN
    for d in (ext, psfs, cat_dir):
        d.mkdir(parents=True)
    h = header()
    for i, b in enumerate(BANDS):
        fits.writeto(ext / f"mock-{b}_sci.fits", np.zeros((N, N), np.float32), h)
        w = np.full((N, N), 2.0 ** i, np.float32)
        if b == "f356w":
            w[:, 40:45] = 0
        fits.writeto(ext / f"mock-{b}_wht.fits", w, h)
        fits.writeto(psfs / f"{b}_psf.fits", gaussian_psf(1.0 + i))
    err = np.full((N, N), 0.1, np.float32)
    for name, data in ((f"{DET}_optavg.fits", np.zeros((N, N), np.float32)), (f"{DET}_opterr.fits", err)):
        fits.writeto(det_dir / name, data, h)
    for name, data in ((f"{DET}_KRON_K{KERN}_optavg.fits", np.zeros((N, N), np.float32)),
                       (f"{DET}_KRON_K{KERN}_opterr.fits", err), (f"{DET}_SEGMAP.fits", np.zeros((N, N), np.int32))):
        fits.writeto(cat_dir / name, data, h)
    # SUPER catalog: two use_circle rows per aperture carry the floor 1/EE as tot_cor
    cat = Table({"id": np.arange(12), "use_aper": np.repeat(APER, 2) * u.arcsec, "use_circle": np.ones(12, int),
                 "tot_cor": np.repeat(FLOORS, 2), "use_phot": np.ones(12, int)})
    cat["faper_KRON"] = np.ones(12) * u.Unit("10 nJy")
    cat.write(cat_dir / "MOCK_t1_LW_Kf444w_SUPER_CATALOG.fits")
    return SimpleNamespace(
        DIR_IMAGES=str(ext) + "/", DIR_OUTPUT=str(root / "output") + "/", DIR_PSFS=str(psfs) + "/",
        DIR_CATALOGS=str(cats) + "/", PROJECT="MOCK", VERSION="t1", IS_COMPRESSED=False,
        WHT_REPLACE=("sci", "wht"), DIRWHT_REPLACE=(str(root / "output") + "/", str(ext) + "/"), PIXEL_SCALE=0.04,
        PHOT_APER=list(APER), PHOT_AUTOPARAMS=(2.5, 1.0), PHOT_KRONPARAM=6.0,
        DETECTION_PARAMS=dict(thresh=1.2, minarea=3, kernelfwhm=3.5, deblend_nthresh=32, deblend_cont=1e-4,
                              clean=False),
        DETECTION_GROUPS={"LW": {"filters": BANDS, "method": method}}, USE_COMBINED_KRON_IMAGE=True,
        KRON_COMBINED_BANDS={"LW": BANDS}, KRON_ZPT=31.4, PHOT_ZP={b: 31.4 for b in BANDS}, TARGET_ZP=28.9,
        MATCH_BAND="f444w", DETECTION_IMAGES={b: str(ext / f"mock-{b}_sci.fits") for b in BANDS})


def test_products_found_and_missing_named(tmp_path):
    conf = make_run(tmp_path)
    p = ai.aperpy_products(conf, DET, KERN)
    assert p.kron.name == f"{DET}_KRON_K{KERN}_optavg.fits" and p.detect_err.name == f"{DET}_opterr.fits"
    assert p.weights["f356w"].name == "mock-f356w_wht.fits"
    p.segmap.unlink()
    with pytest.raises(FileNotFoundError, match=r"SEGMAP.fits \(source_extract.py\)"):
        ai.aperpy_products(conf, DET, KERN)


def test_chi_mean_detection_not_supported(tmp_path):
    with pytest.raises(NotImplementedError, match="noise-equal"):
        ai.aperpy_products(make_run(tmp_path, method="chi-mean"), DET, KERN)


def test_valid_mask_and_native_psf(tmp_path):
    p = ai.aperpy_products(make_run(tmp_path), DET, KERN)
    ai.write_valid_and_native_psf(p, tmp_path, erode_pix=5)
    valid = fits.getdata(tmp_path / "valid_pixels.fits")
    expect = np.ones((N, N), bool)
    expect[:, 38:47] = False                                       # hole 40-44 grown by 2 px
    expect[:2], expect[-2:], expect[:, :2], expect[:, -2:] = False, False, False, False   # image edge
    np.testing.assert_array_equal(valid > 0, expect)
    psf = fits.getdata(tmp_path / "native_effective_psf.fits")
    want = (1 * gaussian_psf(1.0) + 2 * gaussian_psf(2.0) + 4 * gaussian_psf(3.0)) / 7   # median weights 1, 2, 4
    np.testing.assert_allclose(psf, want / want.sum(), rtol=1e-5)


def test_valid_mask_must_not_be_empty(tmp_path):
    p = ai.aperpy_products(make_run(tmp_path), DET, KERN)
    with pytest.raises(ValueError, match="no valid pixels"):
        ai.write_valid_and_native_psf(p, tmp_path, erode_pix=N + 1)


def test_write_psf_rejects_even_shape(tmp_path):
    fits.writeto(tmp_path / "even.fits", np.ones((10, 10)))
    with pytest.raises(ValueError, match="odd squares"):
        ai.write_psf([tmp_path / "even.fits"], [1.0], tmp_path / "out.fits")


def test_config_takes_aperpy_settings(tmp_path):
    from abckron.config import load_config

    conf = make_run(tmp_path)
    cfg = load_config(ai.prepare(conf, DET, KERN, tmp_path / "abckron", workers=3))
    assert cfg.field.zeropoint_ab == 31.4 and cfg.field.pixel_scale_arcsec == 0.04
    np.testing.assert_allclose(cfg.photometry.ee_floors, FLOORS)
    assert cfg.detection.deblend_nthresh == 32 and cfg.detection.filter_fwhm_pix == 3.5
    assert cfg.catalog.xy_offset == "wcs" and cfg.catalog.flux_unit_njy == pytest.approx(10.0)
    assert cfg.inject.block_pix == N // 4 and cfg.pipeline.workers == 3
    depth = 31.4 - 2.5 * np.log10(5 * 0.1 * np.sqrt(np.pi * 2.5 ** 2) * FLOORS[0])
    assert cfg.inject.R.mag[1] == pytest.approx(round(depth + 2.2, 1))
    assert cfg.image_path("kron") == ai.aperpy_products(conf, DET, KERN).kron
    assert cfg.image_path("valid").is_file() and cfg.image_path("psf_matched").is_file()


def keep_catalog_apertures(conf: SimpleNamespace, apers: list[float]) -> None:
    """Rewrite the mock SUPER catalog with use_circle rows at `apers` only (aperpy's PHOT_APER = apers)."""
    path = next(Path(conf.DIR_CATALOGS).glob("*/*/*_SUPER_CATALOG.fits"))
    cat = Table.read(path)
    keep = np.isin(np.round(np.asarray(cat["use_aper"], float), 6), np.round(apers, 6))      # arcsec
    cat[keep].write(path, overwrite=True)
    conf.PHOT_APER = list(apers)


def test_config_keeps_abckron_apertures_for_uncover(tmp_path):
    """UNCOVER (PHOT_APER from D032): ABC-Kron keeps its D020-D140 apertures and method keys; the D020 floor is
    NaN (its EE comes from the PSF growth curve), and the depth is estimated at D032."""
    from abckron.config import load_config
    from abckron.pipeline import TEMPLATE

    conf = make_run(tmp_path)
    keep_catalog_apertures(conf, APER[1:])
    cfg = load_config(ai.prepare(conf, DET, KERN, tmp_path / "abckron"))
    tmpl = tomllib.loads((resources.files("abckron") / "templates" / TEMPLATE).read_text())
    assert list(cfg.photometry.aperture_diameters_arcsec) == APER
    assert np.isnan(cfg.photometry.ee_floors[0])
    np.testing.assert_allclose(cfg.photometry.ee_floors[1:], FLOORS[1:])
    assert cfg.method.max_aper_idx == tmpl["method"]["max_aper_idx"]
    assert cfg.method.halo_cap_idx == tmpl["method"]["halo_cap_idx"]
    assert cfg.method.kron_floor_pix == tmpl["method"]["kron_floor_pix"]
    assert cfg.inject.G.snr_aperture_idx == tmpl["inject"]["G"]["snr_aperture_idx"]
    depth = 31.4 - 2.5 * np.log10(5 * 0.1 * np.sqrt(np.pi * 4.0 ** 2) * FLOORS[1])
    assert cfg.inject.R.mag[1] == pytest.approx(round(depth + 2.2, 1))


def test_config_needs_two_floors(tmp_path):
    conf = make_run(tmp_path)
    keep_catalog_apertures(conf, [1.4])                                          # one floor only
    with pytest.raises(ValueError, match="only 1 found"):
        ai.prepare(conf, DET, KERN, tmp_path / "abckron")


def test_calibrated_model_reuses_a_finished_run(tmp_path, monkeypatch):
    import abckron.pipeline
    from abckron.config import load_config

    cfg_path = ai.prepare(make_run(tmp_path), DET, KERN, tmp_path / "abckron")
    model = tmp_path / "model.json"
    model.write_text("{}")
    run = tmp_path / "runs" / "run-all" / "v01"
    run.mkdir(parents=True)
    state = {"config_sha256": load_config(cfg_path).sha256(),
             "steps": {"calibrate": {"status": "done", "product": str(model)}}}
    (run / "state.json").write_text(json.dumps(state))

    def no_run(*a, **k):
        raise AssertionError("run_all must not run")

    monkeypatch.setattr(abckron.pipeline, "run_all", no_run)
    assert ai.calibrated_model(cfg_path, tmp_path / "runs", "test") == model
