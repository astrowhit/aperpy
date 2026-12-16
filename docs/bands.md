# Bands and encircled energies

## Band names

Bands are named as in the instrument documentation, in lower case in `FILTERS` and in file names. Some instruments share
band names, so two of them have a suffix:

| Instrument | Suffix | Example |
|---|---|---|
| NIRCam, ACS, WFC3/IR | none | `f444w`, `f606w`, `f160w` |
| WFC3/UVIS | `u` | `f606wu` |
| NIRISS imaging | `n` | `f444wn`, `f158mn` |

List them in `FILTERS_UVIS` and `FILTERS_NIRISS`. In the EAZY translate file, NIRISS bands should point to the
`jwst_niriss_*` curves, numbers 350–361 in `FILTER.RES.latest`. `config/pivots.translate` has all of these entries.

## Encircled energies

A PSF measured from stars in the field misses the light at large radii. aperpy therefore continues its curve of growth
beyond 1" with tabulated encircled energies. There is one table per instrument in `config/`:

| Bands | Table |
|---|---|
| NIRCam SW, LW | `Encircled_Energy_SW_ETCv2.txt`, `Encircled_Energy_LW_ETCv2.txt` |
| WFC3/IR | `Encircled_Energy_WFC3_ETCv2.txt` |
| ACS | `Encircled_Energy_ACS_ETCv2.txt` |
| WFC3/UVIS | `Encircled_Energy_UVIS_ETCv2.txt` |
| NIRISS | `Encircled_Energy_NIRISS_ETCv2.txt` |

### Where the NIRISS and UVIS tables come from

The NIRISS table is made by `bin/make_niriss_ee_table.py` from the JDox file `NIRISS_EEdata.txt`. The script

- renames five medium bands that the JDox file calls `...W`;
- converts radii from pixels to arcsec, at 0.0656" per pixel;
- continues the F444W curve beyond 1.2" with the shape of its neighbors F430M and F480M; and
- makes every curve non-decreasing.

The UVIS table is made by `bin/make_uvis_ee_table.py` from STScI's UVIS2 table `wfc3uvis2_aper_007_syn.csv`. Its values
are STScI's, except for one point each in F475X (0.40") and in F814W, F845M, F850LP and F953N (0.51"). Those decrease
with radius, so they are interpolated from their neighbors. They lie within 1", where aperpy does not use the table.

`tests/test_encircled_energy.py` checks the tables, and that each band finds its own.
