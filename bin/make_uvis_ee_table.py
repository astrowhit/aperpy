"""Build config/Encircled_Energy_UVIS_ETCv2.txt from the STScI WFC3/UVIS2 encircled-energy table.

Input: config/wfc3uvis2_aper_007_syn.csv, unchanged from
https://www.stsci.edu/files/live/sites/www/files/home/hst/instrumentation/wfc3/data-analysis/photometric-calibration/uvis-encircled-energy/_documents/wfc3uvis2_aper_007_syn.csv
(STScI "WFC3/UVIS Encircled Energy" page; UVIS2 is the chip STScI recommends except for small apertures in
the UVIS1 C512A subarray corner). One row per filter, one APER#<radius> column per radius in arcsec.

Output has the layout of the other tables, so webb_tools.get_ee reads it the same way: an `aper_radius`
column in arcsec and one column per band, named without aperpy's 'U' suffix (get_ee strips it: F275WU -> F275W).
The two FFFFF rows (2000 and 11000 Angstrom anchors) are dropped.

Values are STScI's except where a curve decreases with radius. The decrease comes from a single point in each
case, and that point is replaced by linear interpolation in radius between its neighbours:
- F475X at 0.40": 0.9071 between 0.8666 and 0.8810 (the same spike is in the UVIS1 file).
- F814W, F845M, F850LP and F953N at 0.51": below the 0.48" value. STScI gives these four bands the curve of
  its 11000 Angstrom anchor row.
Both points lie inside 1", so the values aperpy reads (the 1" anchor and the tail in psf_cog, 2" in renorm_psf)
are STScI's unchanged.

Run from the repository root: python bin/make_uvis_ee_table.py
"""
import os
import numpy as np
from astropy.io import ascii
from astropy.table import Table

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
SRC = os.path.join(ROOT, 'config', 'wfc3uvis2_aper_007_syn.csv')
OUT = os.path.join(ROOT, 'config', 'Encircled_Energy_UVIS_ETCv2.txt')


def repair(r, ee):
    """Replace single-point spikes or dips that make ee decrease with r; r in arcsec. Returns (ee, radii fixed)."""
    ee = np.array(ee, float)
    fixed = []
    for i in np.flatnonzero(np.diff(ee) < 0):
        j = i if (i + 2 < len(ee) and ee[i] > ee[i + 2]) else i + 1  # spike at i, otherwise dip at i+1
        assert 0 < j < len(ee) - 1, f'cannot repair an end point at {r[j]}"'
        ee[j] = np.round(np.interp(r[j], r[[j - 1, j + 1]], ee[[j - 1, j + 1]]), 5)
        fixed.append(float(r[j]))
    assert np.all(np.diff(ee) >= 0), 'decrease left after repair: not a single-point glitch'
    return ee, fixed


def build(verbose=False):
    raw = ascii.read(SRC, format='csv')
    raw = raw[raw['FILTER'] != 'FFFFF']
    apers = [c for c in raw.colnames if c.startswith('APER#')]
    r = np.array([float(c.split('#')[1]) for c in apers])  # arcsec

    tab = Table()
    tab['aper_radius'] = r
    for row in raw:
        ee, fixed = repair(r, [row[c] for c in apers])
        if verbose and fixed:
            print(f"{row['FILTER']}: interpolated at {fixed} arcsec")
        tab[row['FILTER']] = ee
    return tab


if __name__ == '__main__':
    tab = build(verbose=True)
    tab.meta['comments'] = [
        'WFC3/UVIS2 encircled energy; built by bin/make_uvis_ee_table.py from the STScI wfc3uvis2_aper_007_syn.csv',
        'aper_radius in arcsec; FFFFF anchor rows dropped; one point each in F475X (0.40") and in',
        'F814W/F845M/F850LP/F953N (0.51") interpolated so that every curve is non-decreasing',
    ]
    tab.write(OUT, format='ascii.basic', overwrite=True)
    print(f'wrote {OUT}')
