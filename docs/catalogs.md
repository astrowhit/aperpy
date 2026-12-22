# Catalog contents

Each detection and kernel has three kinds of catalog, in `DIR_CATALOGS/<DETECTION>_<method>/<KERNEL>/`:

| File | Content |
|---|---|
| `*_SUPER_CATALOG.fits` | **start here**: each source in the aperture that suits it best |
| `*_D032_CATALOG.fits` etc. | all sources in one aperture (here 0.32") |
| `*_COMBINED_CATALOG.fits` | every measurement in every aperture, with long column names |

The columns below are those of the first two. `<band>` is e.g. `f444w`.

:::{important}
- Fluxes are **total** fluxes, already corrected for PSF, aperture and Galactic extinction.
- The unit is in the column; normally 10 nJy, i.e. an AB zero point of 28.9. Then $m_\mathrm{AB} = 28.9 - 2.5\log_{10} f$.
- A missing measurement is NaN.
:::

## Identity and position

| Column | Unit | Meaning |
|---|---|---|
| `id` | | source ID; also the value in the segmentation map |
| `x`, `y` | pix | position in the detection image; the first pixel is 0, not 1 as in DS9 |
| `ra`, `dec` | deg | sky position |
| `ebv_mw` | mag | Galactic E(B−V) |
| `z_spec` | | matched spectroscopic redshift, if `ZSPEC` is set |
| `id_<name>`, `match_radius_<name>` | –, arcsec | ID and distance in another catalog (`XCAT_*`) |

## Photometry

| Column | Unit | Meaning |
|---|---|---|
| `f_<band>`, `e_<band>` | flux | total flux and 1σ uncertainty |
| `w_<band>` | | weight at the source, relative to the 99th percentile of the image |
| `t_<band>` | as input | median exposure time at the source, if `USE_EXPTIME` |
| `tot_cor` | | factor from aperture to total flux, the same for all bands |
| `tot_cor_err` | | its uncertainty, only with ABC-Kron applied |
| `faper_KRON`, `eaper_KRON` | flux | flux and uncertainty in the circular aperture on the Kron image |
| `fauto_KRON` | flux | flux in the Kron ellipse, or its substitute, on the Kron image |
| `flux_ratio_<band>` | | flux ratio of two apertures (`FLUX_RATIO_APERSIZE`) in the image that is not PSF-matched; useful to select point sources |

To recover the flux in the aperture itself, divide: `f_<band> / tot_cor`. For bands in `FILTERS_WFC` this still includes
the [nonlinearity correction](photometry.md#wfc3ir-count-rate-nonlinearity), if it was applied.

## Size and shape

| Column | Unit | Meaning |
|---|---|---|
| `use_aper` | arcsec | diameter of the aperture chosen for this source (SUPER catalog only) |
| `iso_area` | arcsec² | area of the segment |
| `a_image`, `b_image` | pix | semi-major and semi-minor axis (1σ) in the detection image |
| `theta_J2000` | deg | angle of the major axis |
| `flux_radius` | arcsec | half-light radius on the Kron image, not corrected for the PSF |
| `kron_radius` | `a_image` | scaled Kron radius: the ellipse has semi-axes `kron_radius × a_image` and `kron_radius × b_image` |
| `kron_radius_circ` | arcsec | radius of the circle with the same area |
| `kron_overlap_frac` | | fraction of the Kron aperture on other sources, if `KRON_OVERLAP_FRAC` is set |

`kron_radius` and `kron_radius_circ` are empty where `use_circle = 1`.

:::{warning}
Despite its name, `theta_J2000` is **not** a position angle East of North. It is SEP's angle: counter-clockwise from the
image's *x* axis. If North is up and East is left, the position angle is `theta_J2000 - 90`, modulo 180.
:::

## Flags

| Column | Good value | Meaning |
|---|---|---|
| `use_phot` | 1 | reliable photometry: **use this one** |
| `flag_nophot` | 0 | no measurement in any band |
| `flag_lowsnr` | 0 | signal-to-noise below 3 on the Kron image |
| `flag_star` | 0 | star |
| `flag_artifact` | 0 | artifact |
| `flag_nearbcg` | 0 | near a source in your `EXTRABAD` table |
| `flag_singleband` | 0 | detected in exactly one band |
| `flag_clean` | 0 | would be removed by SEP's cleaning |
| `flag_deblend` | 0 | deblended from a neighbor by SEP |
| `flag_kron` | 0 | unreliable Kron radius, usually because of blending |
| `use_circle` | either | total flux uses the point-source correction, normal for small sources |
| `flag_<name>_coverage` | **1** | measured in enough bands |
| `n_bands_<name>` | | number of measured bands |

Some columns are present only if their setting is on. [](flags.md) explains how each flag is set.

## ABC-Kron columns

In the `*_CATALOG_abckron.fits` files, and in the catalogs themselves if `ABCKRON_APPLY = 'none'`. With `'rescale'`,
the catalogs instead have ABC-Kron's value in `tot_cor`, its uncertainty in `tot_cor_err`, and `flag_abc = 1` wherever
any of the bits below is set.

| Column | Meaning |
|---|---|
| `tot_cor_abc`, `tot_cor_abc_err` | ABC-Kron's factor from aperture to total flux, and its 1σ uncertainty |
| `flag_abc` | sum of: 1 = no value; 2 = source unlike any injected one; 4 = defective uncertainty map; 8 = aperture not used by ABC-Kron (the value is still valid) |

## Header

The COMBINED, single-aperture and SUPER catalogs record the settings of the run in their header, so you can trace how a
catalog was made. For example:

| Keyword | Meaning |
|---|---|
| `APERPY` | commit of aperpy; `+dirty` means there were uncommitted changes |
| `DETBANDS`, `DETMETH`, `DETTHRSH` | detection bands, method and threshold |
| `DETSMTH`, `DETSFACT` | chi-mean smoothing, and the factor `thresh` was multiplied by |
| `BACKTYPE`, `BACKPARS` | background subtraction |
| `MATCHBND`, `PHOTAPER` | PSF-matching band and apertures |
| `KRONIMG`, `KRONRULE` | bands of the Kron image and the rule for blends |
| `MW_CORR` | type of Galactic extinction correction |
| `WFCCORR` | `True` if the WFC3/IR correction was applied |
| `ABCAPPLY`, `ABCNSRC`, `ABCWRKS` | with `USE_ABCKRON`: how ABC-Kron is applied, and its number of injections and processes |
| `ABCKMSHA`, `ABCKNINJ`, `ABCKWRKS`, `ABCKMCFG` | after ABC-Kron: hash of the calibrated model, and the injections, processes and `ABCKRON_MODEL` it was made with |
| `TOTCOR`, `ABCKAPP`, `ABCKSRC`, `ABCKMOD`, `ABCKCHK` | after ABC-Kron: which correction is in `f_X`, how it was applied, a fingerprint of the corrected photometry, the model, and the result of the checks |

```python
from astropy.io import fits

print(repr(fits.getheader('PROJECT_v0.0.1_LW_Kf444w_SUPER_CATALOG.fits', 1)))
```

Each entry has a comment that explains it. {py:func}`catalog_meta.run_meta` writes these entries, and
{py:func}`catalog_meta.read_table` reads a catalog with the comments.
