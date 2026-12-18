# Quickstart

## 1. Make a working directory

Each version of a catalog lives in its own folder. A helper makes the subfolders; run it from `src/`:

```bash
python -c "from webb_tools import new_workingspace; new_workingspace('v1.0', '/path/to/field')"
```

```text
/path/to/field/v1.0/
├── external/        input images (DIR_IMAGES)
├── output/          background-subtracted and PSF-matched images (DIR_OUTPUT)
├── intermediate/    PSFs, kernels and diagnostics (DIR_PSFS, DIR_KERNELS)
└── catalogs/        detection images and catalogs (DIR_CATALOGS)
```

:::{note}
The template config calls the image folder `images/`, while this helper makes `external/`. Set `DIR_IMAGES` to the one
you use.
:::

If only the settings change between two versions, and not the images, {py:func}`webb_tools.reuse_images` links the old
images into the new folder instead of copying them.

## 2. Add your images

For each band, put a science and a weight mosaic in `DIR_IMAGES`:

| File | Content |
|---|---|
| `*<band>*_sci.fits[.gz]` | science image |
| `*<band>*_wht.fits[.gz]` | inverse-variance weight; 0 where there is no data |
| `*<band>*_exp.fits[.gz]` | exposure time, only if `USE_EXPTIME = True` |
| `*<band>*wcs.csv` | table of exposures, only for automatic star masks (`FN_REGMASK = 'AUTO'`) |

The band name is in lower case and must stand on its own in the file name: `uncover_f606w_sci.fits` and
`field-f606w-clear_drc_sci.fits` both work. There must be exactly one match for each band, so keep other versions of an
image out of this folder.

All images must be aligned on the same sky grid. Images of bands listed in `SW_FILTERS` may have smaller pixels, if their
scale divides evenly into `PIXEL_SCALE` (for example 0.02" into 0.04"). All others must already be at `PIXEL_SCALE`.

## 3. Write your config

Copy `config/config.py` to a folder of your own and edit it there. `config/config_example.py` is a complete example from
the MINERVA survey. The settings you must change are:

| Setting | What to put |
|---|---|
| `APERPY` | path of the aperpy repository |
| `PROJECT`, `VERSION` | used in every catalog name |
| `WORKING_DIR` and the `DIR_*` paths | your folders |
| `BORROW_HEADER_FILE` | an image that is already at `PIXEL_SCALE` |
| `SW_FILTERS`, `LW_FILTERS`, `FILTERS_*` | the bands you have |
| `DETECTION_GROUPS` | which bands to detect on, and how |
| `KRON_COMBINED_BANDS`, `BP_FILT` | one entry per detection group |
| `PHOT_ZP` | AB zero point of each image |
| `DIR_SFD`, `TRANSLATE_FNAME` | dust maps and EAZY translate file |
| `ZSPEC` | spectroscopic redshifts, or `None` |
| the flag settings | turn off (`*_USE = False`) any flag whose input file you do not have |

:::{important}
End every `DIR_*` path with a slash. Some scripts join them to file names as plain text.
:::

Every setting is described in [](configuration.md).

## 4. Run the pipeline

Copy `bin/pipeline_example.py`, set `DIR_CONFIG` (the folder that holds your `config.py`) and `PATH_APERPY` (the
repository's `src/`), and switch on the steps you want:

```python
resample = True
subtract = True
make_psf = True
convolve = True
make_detection = True
make_catalogs = True
run_eazy = True
```

```bash
python my_run.py
```

The first time, run one step at a time and look at its diagnostic figures before you go on. The PSFs deserve the most
care, since everything after them depends on them: see [](psfs.md#check-the-psfs).

## 5. Use the catalog

The main product is the SUPER catalog, in which each source has the aperture best suited to its size:

```text
catalogs/<detection>_<method>/<kernel>/<PROJECT>_<VERSION>_<group>_K<kernel>_SUPER_CATALOG.fits
```

```python
from astropy.table import Table

cat = Table.read('PROJECT_v0.0.1_LW_Kf444w_SUPER_CATALOG.fits')
good = cat[cat['use_phot'] == 1]          # reliable photometry, not a star
flux, err = good['f_f444w'], good['e_f444w']   # total flux and uncertainty
```

The columns are described in [](catalogs.md).

## Running it again

Most steps skip work that is already done, so it is safe to start again after a crash. With `OVERWRITE = True` they redo
it.

| Step | What it does when its output exists (`OVERWRITE = False`) |
|---|---|
| background, PSFs | skipped, even if the inputs or settings have changed |
| EAZY | skipped, unless the audit fixes (`EAZY_FIXES`) or the magnitude prior settings changed; see [](photoz.md#rerunning-eazy) |
| kernels | skipped, even if the PSFs have changed |
| PSF-matched images | redone if older than the image, weight or kernel |
| noise-equal detection image | skipped, even if the images have changed |
| chi-mean detection image | redone only if `positive_only` or the smoothing kernel changed |
| detection and segmentation map | redone if the detection image or any detection setting (including `smooth_fact`) changed |
| combined Kron image (`*_KRON_K*_optavg`, `_opterr`) | redone if older than the PSF-matched images |
| photometry of each band | redone if older than its images or the detection catalog |
| combined and SUPER catalogs | always redone |
| ABC-Kron catalog (`*_SUPER_CATALOG_abckron.fits`) | reused if it was made with the same `ABCKRON_APPLY` from the same SUPER photometry |

"Older" refers to the times of the files, so these steps do not notice a changed setting, such as `KRON_COMBINED_BANDS`
or `PHOT_APER`. After you change a setting or replace an image, delete the affected products or set `OVERWRITE = True`.
