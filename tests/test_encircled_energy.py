"""Regression floor for the encircled-energy tables and their band lookup (webb_tools.get_ee / psf_cog).

Run with pytest, or directly: python tests/test_encircled_energy.py
"""
import importlib.util
import os
import sys

import numpy as np
from astropy.io import ascii

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
CONFIG = os.path.join(ROOT, 'config')
sys.path.insert(0, os.path.join(ROOT, 'src'))
from webb_tools import psf_cog, get_ee  # noqa: E402

TABLES = ('Encircled_Energy_SW_ETCv2.txt', 'Encircled_Energy_LW_ETCv2.txt', 'Encircled_Energy_WFC3_ETCv2.txt',
          'Encircled_Energy_ACS_ETCv2.txt', 'Encircled_Energy_UVIS_ETCv2.txt', 'Encircled_Energy_NIRISS_ETCv2.txt')
NIRISS = 'Encircled_Energy_NIRISS_ETCv2.txt'
UVIS = 'Encircled_Energy_UVIS_ETCv2.txt'
BUILDERS = (('make_niriss_ee_table.py', NIRISS), ('make_uvis_ee_table.py', UVIS))
PIXSCL = 0.04  # arcsec/px of the test PSF


def gaussian_psf(fwhm=0.15, size=201):
    """Circular Gaussian PSF stamp, unit sum; fwhm in arcsec at PIXSCL."""
    sig = fwhm / 2.3548 / PIXSCL  # px
    y, x = np.mgrid[:size, :size] - size / 2.
    psf = np.exp(-0.5 * (x**2 + y**2) / sig**2)
    return psf / psf.sum()


def test_tables_are_cumulative():
    for name in TABLES:
        tab = ascii.read(os.path.join(CONFIG, name))
        r = np.asarray(tab['aper_radius'], float)
        assert np.all(np.diff(r) > 0), f'{name}: radii not increasing'
        for col in tab.colnames[1:]:
            ee = np.asarray(tab[col], float)
            assert np.all((ee > 0) & (ee <= 1)), f'{name} {col}: EE outside (0, 1]'
            assert np.all(np.diff(ee) >= 0), f'{name} {col}: EE decreases with radius'


def test_tables_match_builders():
    for script, name in BUILDERS:
        spec = importlib.util.spec_from_file_location('mk', os.path.join(ROOT, 'bin', script))
        mk = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mk)
        built = mk.build()
        shipped = ascii.read(os.path.join(CONFIG, name))
        assert built.colnames == shipped.colnames, name
        for col in built.colnames:
            assert np.allclose(built[col], shipped[col], atol=1e-4), f'{name} {col}: shipped table differs from builder'


def test_niriss_pinned_values():
    tab = ascii.read(os.path.join(CONFIG, NIRISS))
    row = int(np.argmin(np.abs(tab['aper_radius'] - 1.0488)))  # 16 NIRISS px
    assert np.isclose(tab['aper_radius'][row], 1.0488)
    assert np.isclose(tab['F444W'][row], 0.8896) and np.isclose(tab['F158M'][row], 0.9559)
    assert np.isclose(tab['F444W'][-1], 0.9647)  # continued tail, not the on-sky 0.9037


def test_uvis_pinned_values():
    tab = ascii.read(os.path.join(CONFIG, UVIS))
    r = np.asarray(tab['aper_radius'], float)  # arcsec
    at = lambda x: int(np.flatnonzero(np.isclose(r, x))[0])
    # STScI UVIS2 values, unchanged
    assert np.isclose(tab['F606W'][at(0.04)], 0.26982) and np.isclose(tab['F275W'][at(1.98)], 0.984)
    assert np.isclose(tab['F336W'][at(0.99)], 0.94682) and np.isclose(tab['F814W'][at(0.99)], 0.9463)
    # the two repaired points
    assert np.isclose(tab['F475X'][at(0.40)], 0.87377) and np.isclose(tab['F814W'][at(0.51)], 0.91571)


def test_get_ee_columns():
    # the instrument suffix selects the table and is stripped from the column name; case does not matter
    for band, name, col in (('F444W', 'Encircled_Energy_LW_ETCv2.txt', 'F444W'), ('f444wn', NIRISS, 'F444W'),
                            ('F158MN', NIRISS, 'F158M'), ('F160W', 'Encircled_Energy_WFC3_ETCv2.txt', 'F160W'),
                            ('F606W', 'Encircled_Energy_ACS_ETCv2.txt', 'F606W'),
                            ('F275WU', 'Encircled_Energy_UVIS_ETCv2.txt', 'F275W')):
        tab, ee_col = get_ee(band)
        assert ee_col == col, (band, ee_col)
        assert np.array_equal(tab[ee_col], ascii.read(os.path.join(CONFIG, name))[col]), band
    assert get_ee('F999W')[0] is None


def test_psf_cog_dispatch():
    psf = gaussian_psf()
    for band, name, col in (('F444W', 'Encircled_Energy_LW_ETCv2.txt', 'F444W'), ('F444WN', NIRISS, 'F444W'),
                            ('F150W', 'Encircled_Energy_SW_ETCv2.txt', 'F150W'), ('F158MN', NIRISS, 'F158M'),
                            ('F275WU', UVIS, 'F275W')):
        tab = ascii.read(os.path.join(CONFIG, name))
        for r in (1.0, 2.0, 3.0):  # arcsec; at and beyond the 1" anchor the curve is the table's
            ee = psf_cog(psf, band, nearrad=np.array([r]), pixel_scale=PIXSCL)[0]
            assert np.isclose(ee, np.interp(r, tab['aper_radius'], tab[col]), atol=2e-3), (band, r, ee)
    try:
        psf_cog(psf, 'F999W', nearrad=np.array([1.0]), pixel_scale=PIXSCL)
    except ValueError:
        pass
    else:
        raise AssertionError('psf_cog accepted an unknown band')


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_') and callable(fn):
            fn()
            print(f'{name}: ok')
