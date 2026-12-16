# Photometric redshifts

`eazy_photoz.py` runs [EAZY](https://github.com/gbrammer/eazy-py)
([Brammer et al. 2008](https://ui.adsabs.harvard.edu/abs/2008ApJ...686.1503B/abstract)) on a catalog. `bin/example.py`
runs it for every combination of:

| Setting | Meaning |
|---|---|
| `EAZY_APERS` | catalogs to fit: `'SUPER'`, or an aperture diameter such as `0.32` |
| `TEMPLATE_SETS` | template sets, see below |
| `EAZY_BACKENDS` | `'standard'` and/or `'jit'` |

`TRANSLATE_FNAME` is an EAZY translate file that links the flux columns to filter curves.
`config/pivots.translate` lists all supported bands and is a good starting point.

## Template sets

| Name | EAZY templates |
|---|---|
| `fsps_full` | `fsps_full/tweak_fsps_QSF_12_v3` |
| `sfhz` | `sfhz/carnall_sfhz_13` |
| `sfhz_blue` | `sfhz/blue_sfhz_13` |
| `sfhz_blue_agn` | `sfhz/agn_blue_sfhz_13` |
| `larson` | `LarsonTemp/newtemp_fsps_L22tweaked_v2` |

To use your own, add it to the config:

```python
TEMPLATE_PARAM_FILES = {'my_set': '/path/to/my_set.param'}
TEMPLATE_SETS = ['my_set']
```

## Settings of the fit

- Redshifts from 0.01 to 20, in steps of 0.005 in $\ln(1+z)$.
- A systematic uncertainty of 5% of the flux is added to every band. With `EAZY_FLOOR = True`, uncertainties below 5% are
  raised to 5% instead.
- `MAG_PRIOR = True` applies EAZY's magnitude prior, with the prior `PRIOR_FILE` (`'F160W'`, `'K'` or `'R'`) evaluated
  in the band `PRIOR_FILTER`.
- No extinction correction is applied, because the catalogs are already corrected.

## Zero-point corrections

With `ITERATE_ZP = True`, EAZY first compares the observed fluxes to its best-fit templates, and adjusts the zero point
of each band. It does this five times, with sources that have `use_phot = 1` and a signal-to-noise above 10 in more than
six bands. Output names then contain `zpiter`.

These corrections absorb problems in the templates as well as in the calibration, so do not treat them as measurements of
the zero points. Compare them between template sets before you apply them anywhere else.

`ITERATE_ZP_LIKE_GABE` selects another recipe, based on the residuals of bright sources against wavelength. It replaces
the one above and is meant for experts.

(two-eazy-backends)=
## Two EAZY backends

`'standard'` is eazy-py as published. `'jit'` is
[T. Harvey's fork](https://github.com/tHarvey303/eazy-py), which is faster because it compiles the fits with numba.
See [](installation.md#the-faster-eazy) for how to install it next to the standard one.

| Setting | Default | Meaning |
|---|---|---|
| `EAZY_JIT_PATH` | `None` | folder, or list of folders, with the fork and numba; `None` if it is installed in the environment |
| `EAZY_JIT_THREADS` | `None` | number of threads; `None` uses all cores |
| `EAZY_FIXES` | `False` | switch on the fork's own corrections to eazy-py |

`EAZY_FIXES = False` is meant to reproduce standard eazy-py. It needs version 0.8.8 of the fork or later: some earlier
versions always apply the corrections. On a test with 300 synthetic sources, both backends then gave identical redshifts
and $\chi^2$, and stellar masses that differed by 0.15% in the median.

Output from the fork has `_jit` after the name of the template set, so the two never overwrite each other. The script
stops if the eazy-py it finds is not the one you asked for.

## Output

Names start with `<PROJECT>_<VERSION>_<group>_K<KERNEL>_<catalog>_`, followed by `zpiter_` if the zero points were
adjusted.

| File | Content |
|---|---|
| `CATALOG_<templates>.zout.fits` | redshifts, rest-frame fluxes and stellar population parameters |
| `CATALOG.<templates>.eazypy.h5` | the full EAZY state, which can be loaded again to plot single sources |
| `figures/*.photoz-specz.pdf` | comparison to spectroscopic redshifts, if `ZSPEC` is set |
| `figures/*_reldiff_*.pdf`, `*_dmag_*.pdf`, `*_ztest_*.pdf` | residuals per band against wavelength, redshift and magnitude |
| `figures/*_properties_scatter.pdf` | stellar mass, star formation rate and rest-frame colors |

The `zout` table has one row per source, in the order of the catalog. aperpy adds these columns to
[EAZY's own](https://eazy-py.readthedocs.io):

| Column | Meaning |
|---|---|
| `flag_eazy` | **1 = good fit**: positive redshift, finite mass, and $\chi^2 < 300$ |
| `u_v`, `v_j` | rest-frame $U-V$ and $V-J$ (AB mag) |
| `uvj_class` | 1 = quiescent, 0 = star-forming, −1 = outside the diagram or not measured |
| `star_chi2`, `star_min_chi2`, `star_min_chinu`, `star_min_ix` | fits with stellar templates |

The sources compared to spectroscopic redshifts are chosen by `SN_LIM_EAZY`, `SN_FILT_EAZY` and the `*_SEL_EAZY`
settings. These affect only the figure, not the catalog.
