# The pipeline step by step

Each step is a script in `src/` that takes the folder of your `config.py` as its first argument.
`bin/pipeline_example.py` calls them in this order:

| Step | Script | Further arguments |
|---|---|---|
| 1. Resample | `resample.py` | |
| 2. Subtract background | `subtract_background.py` | |
| 3. Make PSFs and kernels | `make_psfs.py` | |
| 4. Match the PSFs | `convolve_images.py` | `KERNEL` |
| 5. Build the detection image | `build_detection.py` | `DETECTION` |
| 6. Detect and measure | `source_extract.py` | `DETECTION KERNEL` |
| 7. Combine, correct and flag | `combine_catalogs_kronlike.py` | `DETECTION KERNEL` |
| 8. Choose apertures | `make_supercatalog.py` | `DETECTION KERNEL` |
| 9. Photometric redshifts | `eazy_photoz.py` | `DETECTION KERNEL APERTURE TEMPLATES [ZP_MODE] [BACKEND]` |

For example:

```bash
python src/source_extract.py /path/to/config/ LW_f277w-f356w-f444w f444w
```

`KERNEL`
: The band whose PSF all images are matched to, e.g. `f444w`. `bin/pipeline_example.py` loops over the keys of
  `KERNELS`. `make_psfs.py` makes kernels only to `MATCH_BAND`, so in practice `KERNEL` and `MATCH_BAND` are the same
  band.

`DETECTION`
: The detection nickname. It is the name of a detection group, followed by `_` and its bands if it has three or fewer:
  `LW_f277w-f356w-f444w`, or only `WEBB` for a group of many bands. The config builds these as `DETECTION_NICKNAMES`.
  Group names must not contain `_`.

`ZP_MODE`, `BACKEND`
: Optional arguments of `eazy_photoz.py`: the [zero-point iteration](photoz.md#zero-point-corrections) (`none`,
  `iterate` or `iterate_spatial`; default `none`) and the [EAZY backend](photoz.md#two-eazy-backends) (`standard` or
  `jit`; default `standard`). If `ZP_MODE` is left out, the backend can take its place. `bin/pipeline_example.py`
  loops over `ITERATE_ZP` and `EAZY_BACKENDS`.

## What each step writes

### 1. Resample

Block-sums the images of bands in `SW_FILTERS` to `PIXEL_SCALE`, weighting the pixels by the weight map, and copies the
astrometric keywords from `BORROW_HEADER_FILE`. If `USE_EXPTIME`, coarser exposure maps are replicated onto the same
grid.

- Writes `*_block40_sci.fits` and `*_block40_wht.fits` in `DIR_IMAGES` (40 is the pixel scale in mas).
- Moves the originals to `DIR_IMAGES/raw/`.

### 2. Subtract background

Subtracts a background from every image and writes `*_sci_skysub<BACKTYPE>.fits` in `DIR_OUTPUT`. With
`BACKTYPE = 'var'` the background itself is saved too.

For cluster fields, `IS_CLUSTER = True` replaces the background inside chosen windows by a median filter, which removes
bright cluster galaxies and intracluster light.

To skip this step, set `SKYEXT = ''`. Otherwise `SKYEXT` must be `'_skysub' + BACKTYPE`, e.g. `'_skysubvar'`.

### 3. Make PSFs and kernels

Finds stars, stacks them to one PSF per band, and computes the matching kernels. See [](psfs.md).

- `DIR_PSFS/<band>_psf.fits`: the PSF, with the flux it was stacked with.
- `DIR_PSFS/<band>_psf_norm.fits`: the same, normalized to the tabulated encircled energy within 2".
- `DIR_KERNELS/<band>_kernel.fits`: the kernel to `MATCH_BAND`.
- `DIR_PSFS/../diagnostics/`: star catalogs and diagnostic figures.

### 4. Match the PSFs

Convolves each image with its kernel and writes `*_<KERNEL>-matched.fits` in `DIR_OUTPUT`. Weight maps are turned into
uncertainties, convolved with the same kernel and turned back into weights.

Pixels without data would leak into their surroundings as zeros. So a pixel is set to no data if more than
`CONV_MISSING_FRAC` of the absolute kernel weight around it falls on missing data.

### 5. Build the detection image

Combines the bands of the detection group into `DIR_CATALOGS/<DETECTION>_<method>/`. See [](detection.md).

### 6. Detect and measure

Runs SEP on the detection image, then measures every band at the detected positions, both on the PSF-matched and on the
original images. All results are in `DIR_CATALOGS/<DETECTION>_<method>/<KERNEL>/`:

- `<DETECTION>_SEGMAP.fits`: the segmentation map, whose values are the source IDs.
- `<DETECTION>_DET_CATALOG.fits`: the detection catalog.
- `<DETECTION>_OBJECTS.reg`: a DS9 region file of the sources.
- `<band>_<DETECTION>_K<KERNEL>_PHOT_CATALOG.fits`: photometry of one band on its matched image, and `KNone` for the
  original image.
- `<DETECTION>_K<KERNEL>_<band>_emptyaper_stats.npy`: the empty-aperture statistics, for the diameters in `PHOT_APER`
  and `PHOT_EMPTYAPER_DIAMS`.
- `figures/`: noise histograms, depth against aperture size, and the positions of the empty apertures.

### 7. Combine, correct and flag

Joins the bands, computes total fluxes and uncertainties, corrects for Galactic extinction, sets the flags and matches
spectroscopic redshifts. See [](photometry.md) and [](flags.md).

- `<DETECTION>_K<KERNEL>_COMBINED_CATALOG.fits`: everything that was measured.
- `<PROJECT>_<VERSION>_<group>_K<KERNEL>_D<aperture>_CATALOG.fits`: one tidy catalog per aperture; `D032` is 0.32".
- `figures/<DETECTION>_K<KERNEL>_star_id.png`: how stars and bad pixels were selected.

### 8. Choose apertures

Writes the [SUPER catalog](catalogs.md), with the best aperture for each source, and DS9 region files. If switched on,
the [ABC-Kron totals](photometry.md#abc-kron-totals) and the
[WFC3/IR correction](photometry.md#wfc3ir-count-rate-nonlinearity) are applied here, to the SUPER catalog and the
single-aperture catalogs. ABC-Kron works in `abckron/` and writes its diagnostic report to `abckron_report/`, both
in the catalog folder.

### 9. Photometric redshifts

Runs EAZY on the SUPER catalog or on a single-aperture catalog. Its figures go to `figures/eazy/`. See [](photoz.md).
