"""Build config/Encircled_Energy_NIRISS_ETCv2.txt from the JDox NIRISS encircled-energy file.

Input: config/NIRISS_EEdata.txt, unchanged from
https://jwst-docs.stsci.edu/files/216454246/216454259/1/1762451074004/NIRISS_EEdata.txt
(linked from the JDox "NIRISS Point Spread Functions" page; curves measured on commissioning data).

Output has the layout of the NIRCam/HST tables, so webb_tools.get_ee reads it the same way: an `aper_radius`
column in arcsec and one column per band, named without aperpy's 'N' suffix (get_ee strips it: F444WN -> F444W).

Corrections applied, in order:
1. Labels: the JDox file calls the five medium bands F140W, F158W, F380W, F430W and F480W; NIRISS has
   F140M, F158M, F380M, F430M and F480M (the JDox filter list and EAZY's FILTER.RES agree).
2. Radii: NIRISS pixels -> arcsec with 0.0656 arcsec/px, the geometric mean of the JDox detector plate scales
   (0.0653 in x, 0.0658 in y), rather than the rounded 0.066.
3. F444W tail: on sky the F444W curve tracks its neighbours to 18 px, then falls below both and declines
   beyond 30 px, which a cumulative curve cannot do. Beyond 18 px it is continued with the shape of the
   pivot-weighted mean of F430M and F480M, scaled to match at 18 px.
4. Monotonicity: the other on-sky tails dip by <1% beyond ~2"; every curve is replaced by its running maximum.

Run from the repository root: python bin/make_niriss_ee_table.py
"""
import os
import numpy as np
from astropy.io import ascii
from astropy.table import Table

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
SRC = os.path.join(ROOT, 'config', 'NIRISS_EEdata.txt')
OUT = os.path.join(ROOT, 'config', 'Encircled_Energy_NIRISS_ETCv2.txt')

PIXSCL = np.sqrt(0.0653 * 0.0658)  # arcsec / NIRISS px (JDox plate scales in x and y)
RELABEL = {'F140W': 'F140M', 'F158W': 'F158M', 'F380W': 'F380M', 'F430W': 'F430M', 'F480W': 'F480M'}
PIVOT = {'F430M': 4.2838, 'F444W': 4.4277, 'F480M': 4.8152}  # micron, EAZY FILTER.RES jwst_niriss_* lambda_c
R0_F444W = 18.0  # px; last radius where F444W agrees with its neighbours' blend (see check printed below)


def build():
    raw = ascii.read(SRC)
    r_px = np.asarray(raw['Radius_pix'], float)
    ee = {}
    for col in raw.colnames[1:]:
        band = col.replace('EE_', '')
        ee[RELABEL.get(band, band)] = np.asarray(raw[col], float)

    w = (PIVOT['F444W'] - PIVOT['F430M']) / (PIVOT['F480M'] - PIVOT['F430M'])
    blend = (1 - w) * ee['F430M'] + w * ee['F480M']
    i0 = int(np.flatnonzero(r_px == R0_F444W)[0])
    print('F444W / neighbour blend by radius [px]:')
    print('  ' + '  '.join(f'{r:.0f}:{a / b:.4f}' for r, a, b in zip(r_px, ee['F444W'], blend) if r >= 10))
    tail = r_px > R0_F444W
    ee['F444W'] = ee['F444W'].copy()
    ee['F444W'][tail] = ee['F444W'][i0] * blend[tail] / blend[i0]

    tab = Table()
    tab['aper_radius'] = np.round(r_px * PIXSCL, 4)  # arcsec
    for band, curve in ee.items():
        curve = np.minimum(np.maximum.accumulate(curve), 1.0)
        tab[band] = np.round(curve, 4)
    return tab


if __name__ == '__main__':
    tab = build()
    tab.meta['comments'] = [
        'NIRISS imaging encircled energy; built by bin/make_niriss_ee_table.py from the JDox NIRISS_EEdata.txt',
        'aper_radius in arcsec (0.0656 arcsec/px); medium bands relabelled (JDox file names them ...W);',
        'F444W continued beyond 18 px with the F430M/F480M shape; all curves made non-decreasing',
    ]
    tab.write(OUT, format='ascii.basic', overwrite=True)  # '#' comment lines, then a plain header like the NIRCam tables
    print(f'wrote {OUT}')
