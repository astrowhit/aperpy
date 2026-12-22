# Configuration

All settings are in a Python file called `config.py`, in a folder of your own. Every script imports it, so it can compute
values, for example list your images with `glob`.

*Default* below is the value in the template `config/config.py`. It is a starting point, not a recommendation for your
data. Settings marked ○ may be left out, and then have the value given here.

## General

| Setting | Default | Meaning |
|---|---|---|
| `APERPY` | | path of the aperpy repository; used in the config itself |
| `PROJECT`, `VERSION` | | used in file names and headers |
| `OVERWRITE` | `False` | redo steps whose output exists; see [](quickstart.md#running-it-again) |
| `PIXEL_SCALE` | 0.04 | pixel scale of all images (arcsec) |
| `IS_COMPRESSED` | `True` | write detection images and segmentation maps as `.fits.gz` |

## Folders and files

End all folder names with a slash.

| Setting | Default | Meaning |
|---|---|---|
| `WORKING_DIR` | | parent of the folders below |
| `DIR_IMAGES` | `images/` | input images |
| `DIR_OUTPUT` | `output/` | background-subtracted and matched images |
| `DIR_PSFS`, `DIR_KERNELS` | `intermediate/…` | PSFs and kernels |
| `DIR_CATALOGS` | `catalogs/` | detection images and catalogs |
| `DIR_CONFIG` | | folder of the config and the translate file |
| `BORROW_HEADER_FILE` | | image whose astrometric keywords are given to resampled images |
| `SKYEXT` | `'_skysubvar'` | ending of background-subtracted images; `''` to use images as they are |
| `BLOCK_WHT_REPLACE` | `('sci', 'wht')` | how to get a weight file name from a science file name, when resampling |
| `WHT_REPLACE`, `DIRWHT_REPLACE` | | the same for later steps: file name and folder |
| `PATH_*_ENERGY` | `config/…` | [encircled energy](bands.md#encircled-energies) tables |
| `DIR_SFD` | | SFD dust maps |
| `USE_EXPTIME` | `False` | use exposure maps and add `t_<band>` columns |

If you set `SKYEXT = ''`, also set `WHT_REPLACE = ('sci', 'wht')` and fill `DETECTION_IMAGES` from `DIR_IMAGES`, as
`config/config_example.py` does.

## Bands

| Setting | Meaning |
|---|---|
| `SW_FILTERS`, `LW_FILTERS` | NIRCam bands; images of `SW_FILTERS` are resampled if needed |
| `FILTERS_NIRISS` | NIRISS bands, with suffix `N` |
| `FILTERS_ACS`, `FILTERS_WFC`, `FILTERS_UVIS` | ACS, WFC3/IR and WFC3/UVIS bands, the last with suffix `U` |
| `HST_FILTERS`, `WEBB_FILTERS`, `FILTERS` | combinations of these; `FILTERS`, in lower case, lists the bands that are measured |
| `PHOT_ZP` | AB zero point of each image |
| `TARGET_ZP`, `FLUX_UNIT` | AB zero point (28.9) and unit (`'10*nJy'`) of the catalogs; change both together |

## Background

| Setting | Default | Meaning |
|---|---|---|
| `BACKTYPE` | `'var'` | `'var'`: SEP's variable background; `'global'`: its mean; `'med'`: sigma-clipped median; `'none'` |
| `BACKPARAMS` | | box size, filter size and thresholds for `sep.Background` (pixels) |
| `IS_CLUSTER` | `False` | median-filter the windows below |
| `MED_CENTERS`, `MED_SIZE` | | list of window centers, and their size |
| `FILTER_SIZE` | 8.3 | width of the median filter (arcsec) |
| `BLOCK_SIZE` | 10 | binning before filtering, for speed (pixels); must divide the window evenly |

## PSFs

See [](psfs.md).

| Setting | Default | Meaning |
|---|---|---|
| `MATCH_BAND` | `'f444w'` | band whose PSF all others are matched to |
| `KERNELS` | `{'f444w': …}` | its keys are the bands to run the pipeline for; use `MATCH_BAND` |
| `PSF_REF_NAME` | `<MATCH_BAND>_psf.fits` | PSF used for the total corrections; `None` for the same file |
| `MAGLIM` | (14, 26) | magnitude range of stars to stack |
| `PSF_EXCLUDE_POSITIONS` ○ | `[]` | boxes in which no star is used |
| `PSF_STARCAT_DIR` ○ | `None` | folder with existing star lists |
| `USE_FFT_CONV` | `True` | convolve with FFTs, which is much faster |
| `CONV_MISSING_FRAC` ○ | 0.05 | largest fraction of the kernel that may fall on missing data |

`PSF_DICT` holds one value per band for each of these:

| Key | Default | Meaning |
|---|---|---|
| `cutout_size` | 4 | size of the PSF image (arcsec) |
| `npeaks` | 1000 | number of peaks to consider as stars |
| `threshold_max` | 10 | detection threshold for peaks (× noise) |
| `range` | [1.2, 3] | range of flux ratios to search for the stellar sequence |
| `mag_lim` | 24 | faintest star |
| `snr_lim` | 1000 | lowest signal-to-noise of a star in the stack |
| `sigma` | 2.8 | clipping threshold of the stack |
| `aper_scale` | 0.04 / `PIXEL_SCALE` | scales the radii used to find stars |
| `radii` | | replaces these radii (pixels) |
| `method` | `'regz'` | `'regz'` or `'window'` |
| `lambda`, `penalty` | 1e-4, `'laplacian'` | regularization, for `'regz'` |
| `alpha`, `beta` | | window shape, for `'window'` |
| `oversample` | 1 | oversampling when the kernel is computed |

## Detection

See [](detection.md).

| Setting | Meaning |
|---|---|
| `DETECTION_GROUPS` | detection images to make: bands, method and options |
| `DETECTION_PARAMS` | settings of SEP and the detection kernel |
| `DETECTION_NICKNAMES`, `DETECTION_IMAGES` | computed by the config from the groups and your files |
| `FLAG_CLEANED`, `USE_CLEANED` | mark sources that cleaning would remove, and exclude them from `use_phot` |
| `ID_FLOOR` | number added to all IDs |
| `XCAT_FILENAMES_MAIN`, `XCAT_NAME_MAIN`, `XCAT_RAD_MAIN` | keep the IDs of an earlier catalog: one file per group, its ID column, and the radius (arcsec) |

## Photometry and total fluxes

See [](photometry.md).

| Setting | Default | Meaning |
|---|---|---|
| `PHOT_APER` | 0.32 to 1.4 | aperture diameters (arcsec) |
| `SCI_APER` | | the aperture you expect to use most; also the size of the empty-sky check |
| `MAKE_SCIREADY_ALL` | `True` | write a catalog for every aperture, not only `SCI_APER`; needed for the SUPER catalog |
| `PHOT_AUTOPARAMS` | 2.5, 1.0 | Kron factor, and minimum scaled Kron radius |
| `PHOT_KRONPARAM` | 6.0 | region used to compute the Kron radius (× `a_image`) |
| `PHOT_FLUXRADIUS` | 0.5, 0.6 | flux fractions for the flux radius; keep 0.5 |
| `PHOT_USEMASK` | `True` | exclude neighbors from Kron fluxes and radii |
| `PHOT_USEMASK_APER` ○ | `PHOT_USEMASK` | exclude neighbors from circular apertures |
| `PHOT_EMPTYAPER_DIAMS` | | additional empty-aperture diameters (arcsec) |
| `PHOT_EMPTYAPER_SEED` ○ | 1 | random seed for their positions; `None` for new positions each time |
| `USE_COMBINED_KRON_IMAGE` | `True` | measure totals on a combined image instead of `MATCH_BAND` |
| `KRON_COMBINED_BANDS` | | bands of that image, for each detection group |
| `KRON_ZPT` | 28.9 | its AB zero point |
| `GROW_SEGMAP` | `True` | grow segments by one pixel when looking for neighbors |
| `KRON_MASKBLENDS` | `True` | look for unreliable Kron radii of blended sources |
| `KRON_BADKRON_RULE` ○ | `'subaper'` | what to do with them: `'subaper'` or `'circle'` |
| `KRON_SUBAPER_MAX` | 2.0 | substitute aperture for the largest `PHOT_APER` (arcsec) |
| `KRON_OVERLAP_FRAC` ○ | `None` | overlap with other sources above which a source counts as blended |
| `BLEND_SHRINK_FACTOR` | | divides the size of blended sources when their aperture is chosen |
| `APPLY_MWDUST` | `'MEDIAN'` | `'MEDIAN'`, `'VAR'` or `None` |
| `WFC_CORR` ○ | `False` | correct WFC3/IR fluxes for nonlinearity |

### ABC-Kron

| Setting | Default | Meaning |
|---|---|---|
| `USE_ABCKRON` ○ | `False` | correct the SUPER and single-aperture catalogs with ABC-Kron |
| `ABCKRON_APPLY` ○ | `'none'` | `'none'` or `'rescale'` |
| `ABCKRON_N_INJECT` ○ | 96,000 | number of injected sources; a change calibrates again |
| `ABCKRON_WORKERS` ○ | 8 | number of injection processes; a change calibrates again |
| `ABCKRON_KEEP_UNCOMPRESSED` ○ | `False` | keep the uncompressed image copies between runs |
| `ABCKRON_MODEL` ○ | `None` | calibrated model; `None` to calibrate on your field |

## Flags and matches

See [](flags.md). For each group, `*_USE` switches the selection on or off.

| Settings | Selection |
|---|---|
| `PS_WEBB_*`, `PS_HST_*` | point-like sources: band (`FILT`), the two apertures (`FLUXRATIO`), allowed range, magnitude limit and its aperture |
| `AUTOSTAR_*` | stars from the PSF lists: bands, radius, and number of bands needed |
| `GAIA_*` | Gaia stars: radius and maximum number of rows |
| `EXTERNALSTARS_*`, `FN_EXTERNALSTARS` | your own star list |
| `BADWHT_*`, `FN_BADWHT`, `SATURATEDSTAR_*` | sources on pixels where an image equals 1, and the magnitude limit to call them saturated stars |
| `BP_*` | bad pixels, as for `PS_WEBB_*`; `BP_FILT` has one band per detection group |
| `SB_*` | sources in one band: signal-to-noise limit, aperture, and whether to exclude them from `use_phot` |
| `ANBP_*` | sources near missing data: radius, and smallest and largest hole (pixels) |
| `REGMASK_*`, `FN_REGMASK`, `FILTERS_TO_SKIP` | DS9 region file, or `'AUTO'` for star masks |
| `EXTRABAD_*`, `FN_EXTRABAD` | positions to avoid |
| `BADOBJECT_USE`, `PATH_BADOBJECT` | sources to flag as artifacts: a `.npy` file with their IDs |
| `COVERAGE_USE`, `COV_*`; `COVERAGE2_USE`, `COV2_*` | coverage: bands, number needed, name, and whether `use_phot` and the photo-z figure need it |
| `NBANDS_USE`, `NBANDS_*`; `NBANDS2_USE`, `NBANDS2_*` | number of bands: which to count, name, and the selection for the photo-z figure |
| `FLUX_RATIO_*` | flux ratios to add to the catalog: bands and the two apertures |
| `RA_RANGE`, `DEC_RANGE` | area of the Gaia query; computed by the config |
| `XCAT_*`, `XCAT2_*`, `XCAT3_*` | other catalogs to match: file, (ID column, name to use), and radius (arcsec) |

| Setting | Meaning |
|---|---|
| `ZSPEC` | table of spectroscopic redshifts, or `None` |
| `ZRA`, `ZDEC`, `ZCOL` | its column names |
| `ZCONF` | quality column and accepted values, e.g. `('zconf', (3, 4))`, or `None` |
| `MAX_SEP` | matching radius |

## EAZY

See [](photoz.md).

| Setting | Default | Meaning |
|---|---|---|
| `TRANSLATE_FNAME` | | translate file: a full path, or a name in the config folder |
| `EAZY_APERS` ○ | all | catalogs to fit |
| `TEMPLATE_SETS` | | template sets to use |
| `TEMPLATE_PARAM_FILES` ○ | | your own template sets |
| `ITERATE_ZP` ○ | `['none']` | zero-point iterations to run: `'none'`, `'iterate'` and/or `'iterate_spatial'` |
| `EAZY_FLOOR` | `False` | minimum uncertainty of 5%, instead of adding 5% |
| `MAG_PRIOR` ○ | `False` | use the magnitude prior |
| `PRIOR_FILE`, `PRIOR_FILTER` ○ | `'F160W'`, `'f160w'` | which prior, and the band to evaluate it in; `PRIOR_FILTER` is also the reference band of the zero-point iterations |
| `EAZY_BACKENDS` ○ | `['standard']` | `'standard'` and/or `'jit'` |
| `EAZY_JIT_PATH`, `EAZY_JIT_THREADS` ○ | `None` | where the fork is, and its number of threads |
| `EAZY_FIXES` ○ | `False` | the fork's own corrections |
| `SN_LIM_EAZY`, `SN_FILT_EAZY` | | signal-to-noise cut for the photo-z figure, and the band it applies to (`'kron'` for the Kron image) |
