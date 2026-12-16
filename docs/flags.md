# Flags

Most users need only `use_phot`: select `use_phot == 1` for sources with reliable photometry. This page explains what
goes into it.

Each selection is switched on by its own `*_USE` setting. All of them are in the COMBINED catalog; the final catalogs
have the summary columns.

## Stars

`flag_star = 1` if any of these selections finds a star, and the source is not also an artifact:

| Selection | Setting | Criterion |
|---|---|---|
| Point-like in JWST | `PS_WEBB_*` | flux ratio between two apertures within a range, and brighter than a limit, in one band |
| Point-like in HST | `PS_HST_*` | the same for an HST band |
| PSF stars | `AUTOSTAR_*` | in the PSF star lists of at least `AUTOSTAR_NFILT` bands |
| Gaia | `GAIA_*` | matches a Gaia source with a measured proper motion |
| Your own list | `EXTERNALSTARS_*` | matches a star in your table |
| Flagged pixels | `BADWHT_*` | lies on a pixel where the image `FN_BADWHT` equals 1 |

:::{warning}
With `AUTOSTAR_NFILT = 1`, one band is enough. Compact galaxies can enter a single band's star list, so look at the
sources this selects before you rely on it.
:::

`figures/<DETECTION>_K<KERNEL>_star_id.png` shows the flux-ratio selections. Use it to set the ranges for your data,
since they depend on the PSF.

## Artifacts

`flag_artifact = 1` if any of these apply:

| Selection | Setting | Criterion |
|---|---|---|
| Near missing data | `ANBP_*` | close to a hole in the detection image, such as the core of a saturated star |
| Bad pixel | `BP_*` | more concentrated than a point source |
| One band only | `SB_*` | above `SB_SN_LIMIT` in exactly one band; counts only if `SB_USE_PHOT` |
| Masked region | `REGMASK_*` | inside a DS9 region file |
| Your own list | `BADOBJECT_USE`, `PATH_BADOBJECT` | its ID is in your `.npy` file |
| Near a known problem | `EXTRABAD_*` | matches your table, e.g. residuals of subtracted galaxies (also `flag_nearbcg`) |

A strong emission-line galaxy can also be detected in one band only.

### Automatic star masks

With `FN_REGMASK = 'AUTO'` and `GAIA_USE = True`, the diffraction spikes of Gaia stars brighter than 19 mag are masked in
each band, scaled to each star's brightness and rotated to each exposure. This does not set `flag_artifact`. Instead,
the fluxes of affected sources are set to NaN in that band only. List bands to leave alone in `FILTERS_TO_SKIP`.

## Coverage

`COVERAGE_USE` and `COVERAGE2_USE` each add a flag for a set of bands, named after `COV_NAME`:

```text
flag_jwst_coverage = 1    measured in at least COV_NBAND of the bands in COV_FILTS
flag_jwst_coverage = 0    measured in fewer
```

So here, unlike in the other flags, **1 is good**. `NBANDS_USE` and `NBANDS2_USE` add the number of measured bands in a
set, e.g. `n_bands_jwst`.

## use_phot

`use_phot = 1` requires all of these:

- signal-to-noise of at least 3 in the Kron image, in this aperture (`flag_lowsnr = 0`);
- not selected as a star or an artifact;
- not removed by cleaning (`flag_clean = 0`), if `USE_CLEANED`;
- enough coverage, for each coverage flag with `COV_USE_PHOT` or `COV2_USE_PHOT` set to `True`;
- a measurement in at least one band (`flag_nophot = 0`).

`use_phot` does not consider blending. For clean isolated sources, also select `flag_kron == 0`.
