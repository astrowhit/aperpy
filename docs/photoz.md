# Photometric redshifts

`eazy_photoz.py` runs [EAZY](https://github.com/gbrammer/eazy-py)
([Brammer et al. 2008](https://ui.adsabs.harvard.edu/abs/2008ApJ...686.1503B/abstract)) on a catalog.
`bin/pipeline_example.py` runs it for every combination of:

| Setting | Meaning |
|---|---|
| `EAZY_APERS` | catalogs to fit: `'SUPER'`, or an aperture diameter such as `0.32` |
| `TEMPLATE_SETS` | template sets, see below |
| `ITERATE_ZP` | zero-point iterations: `'none'`, `'iterate'` and/or `'iterate_spatial'`, see below |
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
  in the band `PRIOR_FILTER`. `PRIOR_FILTER` is given to EAZY even without the prior, because it is also the reference
  band of the zero-point iterations.
- No extinction correction is applied, because the catalogs are already corrected.

## Zero-point corrections

`ITERATE_ZP` lists the zero-point treatments to run. Each writes its own output, so they never overwrite each other:

| Entry | What happens | Name tag |
|---|---|---|
| `'none'` | no zero-point corrections | |
| `'iterate'` | EAZY compares the observed fluxes to its best-fit templates, and adjusts the zero point of each band. It does this five times, with sources that have `use_phot = 1` and a signal-to-noise above 10 in more than six bands | `zpiter_` |
| `'iterate_spatial'` | sources brighter than 26 mag in `MATCH_BAND` with `use_phot = 1` are fitted, and the zero points are adjusted three times from their residuals against wavelength. From the second round on, offsets that vary across the field are corrected too. | `zpi-spatial_` |

Both hold the zero point of one band fixed and adjust the others relative to it: `PRIOR_FILTER`, whether or not the
magnitude prior is used. Without `PRIOR_FILTER` in the config, `'iterate'` uses F160W and `'iterate_spatial'` uses
`MATCH_BAND`. Their diagnostic figures are in `figures/eazy/zpiter/`, and the maps of the spatial offsets in
`figures/eazy/zpiter/spatial_offsets/`.

These corrections absorb problems in the templates as well as in the calibration, so do not treat them as measurements of
the zero points. Compare them between template sets before you apply them anywhere else.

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

With `'jit'` and `EAZY_FIXES = True`, the script stops if the fork has no audit fixes (no `eazy.fixes` module, as in
versions from before them). Once EAZY is set up, it checks that the fixes are on or off, as asked, in the fit and in
every template, and stops if not. With `'standard'`, `EAZY_FIXES` is ignored with a note.

Output from the fork has `_jit` after the name of the template set, so the two never overwrite each other. The script
stops if the eazy-py it finds is not the one you asked for.

## Output

Names start with `<PROJECT>_<VERSION>_<group>_K<KERNEL>_<catalog>_`, followed by `zpiter_` or `zpi-spatial_` if the
zero points were adjusted.

| File | Content |
|---|---|
| `CATALOG_<templates>.zout.fits` | redshifts, rest-frame fluxes and stellar population parameters |
| `CATALOG.<templates>.eazypy.h5` | the full EAZY state, which can be loaded again to plot single sources |
| `figures/eazy/*.photoz-specz.pdf` | comparison to spectroscopic redshifts, if `ZSPEC` is set |
| `figures/eazy/*_reldiff_*.pdf`, `*_dmag_*.pdf`, `*_ztest_*.pdf` | residuals per band against wavelength, redshift and magnitude |
| `figures/eazy/*_properties_scatter.pdf` | stellar mass, star formation rate and rest-frame colors |
| `figures/eazy/zpiter/` | residuals of each zero-point iteration; `spatial_offsets/` holds the maps of `'iterate_spatial'` |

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

(rerunning-eazy)=
## Rerunning EAZY

The `zout` header records how it was made:

| Keyword | Meaning |
|---|---|
| `EZBACKND`, `EZVERSN` | backend and eazy-py version |
| `EZFIXES` | audit fixes: `y`, `n`, or `none` for the standard backend |
| `EZPRIOR`, `EZPRFILE`, `EZPRFILT` | magnitude prior applied (`y` or `n`), its file and its filter (`none` without the prior) |

With `OVERWRITE = False`, an existing `zout` is reused only if the audit fixes and the prior settings agree with the
config; otherwise EAZY runs again. Other settings, such as `EAZY_FLOOR` or the contents of a template file, are not
checked. A `zout` from before these keywords is taken to be without the audit fixes, and EAZY's own `PRIOR` keyword
tells whether its prior was on. If it was, the prior filter is unknown, and EAZY runs again.
