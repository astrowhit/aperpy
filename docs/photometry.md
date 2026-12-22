# Photometry

This page follows one source from its aperture fluxes to the total fluxes in the catalog.

In short: colors are measured in a circular aperture on PSF-matched images. One number per source, `tot_cor`, then scales
the fluxes of all bands to total. So the colors do not depend on how well the total is known.

## Aperture fluxes

Fluxes are measured in circular apertures with the diameters in `PHOT_APER` (arcsec), at the same position in every band.
Pixels that belong to a neighbor in the segmentation map are replaced by the mean of the rest of the aperture. Set
`PHOT_USEMASK_APER = False` to leave neighbors in.

(total-fluxes)=
## Total fluxes

The total is measured on the *Kron image*: the inverse-variance weighted mean of the PSF-matched images in
`KRON_COMBINED_BANDS`. Columns from it have `KRON` in their name. With `USE_COMBINED_KRON_IMAGE = False`, the image of
`MATCH_BAND` is used instead.

1. The Kron radius $r_\mathrm{K}$ is computed, and the flux $F_\mathrm{auto}$ measured in an ellipse with semi-axes
   $k\,r_\mathrm{K}$ times the detection's `a` and `b`. `PHOT_AUTOPARAMS` sets $k$ (2.5) and the minimum of
   $k\,r_\mathrm{K}$ (1.0).
2. The light outside this ellipse is added, assuming a point source. $\mathrm{EE}(r)$ is the fraction of the PSF of
   `MATCH_BAND` within $r$, and $r_\mathrm{circ}$ the radius of a circle with the area of the ellipse.
3. The correction is the ratio to the flux in the circular aperture, $F_\mathrm{aper}$:

$$
\texttt{tot\_cor} = \frac{F_\mathrm{auto}}{\mathrm{EE}(r_\mathrm{circ})}\,\frac{1}{F_\mathrm{aper}} .
$$

Every band is multiplied by the same `tot_cor`. The PSF curve of growth is measured within 1" and follows the tabulated
[encircled energies](bands.md#encircled-energies) beyond.

### Small sources

A source cannot need a smaller correction than a point source. So if the ellipse is smaller than the aperture, or
`tot_cor` would fall below $1/\mathrm{EE}(r_\mathrm{aper})$, that value is used instead and `use_circle = 1`.

### Blended sources

Light from neighbors can make the Kron radius far too large. With `KRON_MASKBLENDS = True`, a source is a blend
candidate if

- SEP flagged it, for example as deblended;
- its segment touches another (after growing all segments by one pixel if `GROW_SEGMAP`); or
- more than `KRON_OVERLAP_FRAC` of its Kron aperture falls on other segments (off if `None`).

A candidate still keeps its Kron flux if the circularized Kron aperture is smaller than its segment, or if it is both
brighter than all its neighbors and too large for the largest substitute aperture.

What happens to the rest depends on `KRON_BADKRON_RULE`:

| Rule | Total flux | Marked by |
|---|---|---|
| `'subaper'` | flux in the next larger circular aperture, divided by its $\mathrm{EE}$. Above the largest aperture in `PHOT_APER`, `KRON_SUBAPER_MAX` is used | `flag_kron = 1` |
| `'circle'` | flux in the same aperture with the point-source correction, as in UNCOVER v5.2 | `use_circle = 1` and `flag_kron = 1` |

## Uncertainties

Pixels in mosaics are correlated, so summing pixel variances underestimates the noise. aperpy measures it instead: it
places 10,000 circular apertures on empty sky in each noise-equalized, PSF-matched image, and fits a Gaussian to their
fluxes. For a width $\sigma_\mathrm{NE}(d)$ at aperture diameter $d$,

$$
e_\mathrm{aper} = \frac{\sigma_\mathrm{NE}(d)}{\sqrt{w}}, \qquad
\texttt{e\_band} = e_\mathrm{aper} \times \texttt{tot\_cor},
$$

where $w$ is the median weight in the 9 × 9 pixels around the source.

The apertures are measured at the diameters in `PHOT_APER` and `PHOT_EMPTYAPER_DIAMS`. Their positions are free of
sources out to `SCI_APER`. In larger apertures, pixels of sources are masked and the flux is scaled to the full area;
apertures with more than 5% of their area masked are left out.

:::{note}
- No separate term for the photon noise of the source is added. If your weight maps do not include it, uncertainties of
  bright sources are underestimated.
- The uncertainty of `tot_cor` is not included, since it is common to all bands.
- Zero-point uncertainties are not included. EAZY adds 5% of the flux itself; see [](photoz.md).
:::

## Choosing the aperture

A small aperture gives the best signal-to-noise for a small source, but misses color gradients in a large one. The SUPER
catalog therefore uses a different aperture for each source, based on the diameter $d_\mathrm{iso}$ of a circle with the
area of its segment:

- **Isolated sources** get the largest aperture in `PHOT_APER` smaller than $d_\mathrm{iso}$.
- **Blended sources** (`flag_kron = 1`) get the largest one smaller than $d_\mathrm{iso}$ divided by
  `BLEND_SHRINK_FACTOR`.
- **Sources below the smallest aperture, or with `use_phot = 0`**, get the smallest.

The choice is recorded in `use_aper`.

## Galactic extinction

Fluxes and uncertainties are corrected for Milky Way dust with the
[Fitzpatrick & Massa (2007)](https://ui.adsabs.harvard.edu/abs/2007ApJ...663..320F/abstract) law at the pivot wavelength
of each band, for $R_V = 3.1$. E(B−V) comes from the SFD maps, scaled by 0.86.

| `APPLY_MWDUST` | Correction |
|---|---|
| `'MEDIAN'` | one value for the whole field |
| `'VAR'` | a value for each source |
| `None` | none |

The catalogs are already corrected: do not correct them again.

(wfc3ir-count-rate-nonlinearity)=
## WFC3/IR count-rate nonlinearity

With `WFC_CORR = True`, fluxes and uncertainties in `FILTERS_WFC` are multiplied by

$$
10^{\,0.4 \times 0.0077 \times [\min(m, 23) - 12] / 2.5},
$$

i.e. 0.0077 mag per factor of 10 in flux, relative to 12 mag and constant beyond 23 mag. Corrected catalogs have
`WFCCORR = True` in their header, so running the step again does not apply it twice. Switch it off if your images are
already corrected.

(abc-kron-totals)=
## ABC-Kron totals

[ABC-Kron](https://github.com/ivolabbe/abckron) is an independent way to estimate total fluxes. It injects artificial
sources into your images, and learns from them how the measured fluxes relate to the true total. With
`USE_ABCKRON = True` it runs after the SUPER catalog is made, and corrects the SUPER catalog and every single-aperture
catalog:

| `ABCKRON_APPLY` | Result |
|---|---|
| `'none'` | fluxes are unchanged; the columns `tot_cor_abc`, `tot_cor_abc_err` and `flag_abc` are added |
| `'rescale'` | fluxes and uncertainties are rescaled; `tot_cor` becomes the ABC-Kron value and `tot_cor_err` is added |

With `'rescale'`, a source without an ABC-Kron value keeps its original correction, and its `tot_cor_err` is NaN. The
Kron-ellipse flux (`fauto_KRON`) is removed from the catalog.

A source has the same ABC-Kron total in every catalog, but each catalog divides it by its own aperture flux on the Kron
image (`faper_KRON`). So `tot_cor` differs between the catalogs, while the total flux in the Kron band agrees. The
aperture of a single-aperture catalog comes from its `APER_DIAM` header entry, and that of the SUPER catalog from
`use_aper`.

Each corrected catalog keeps its usual name, with these files next to it (`<catalog>` is `SUPER` or an aperture such
as `D032`):

| File | Content |
|---|---|
| `*_<catalog>_CATALOG_kron.fits` | the catalog before ABC-Kron |
| `*_<catalog>_CATALOG_abckron.fits` | the catalog with all ABC-Kron columns |
| `abckron_report/` | ABC-Kron's diagnostic report (HTML and figures) |

A catalog is replaced only once ABC-Kron has succeeded for it, so a failure leaves it as it was. The SUPER catalog is
always built from the uncorrected single-aperture catalogs, and if you switch `USE_ABCKRON` off again, those are put
back under their usual names.

The SUPER catalog goes first: its run calibrates ABC-Kron and measures every detection in your images. The
single-aperture catalogs reuse both (the measurement is saved as `abckron/totals.fits`) and only match the result to
their rows by ID, which takes seconds.

An existing `*_abckron.fits` is reused if it was made with the same `ABCKRON_APPLY` from the same photometry, and with
the same calibration. For the SUPER catalog that means the same `ABCKRON_N_INJECT`, `ABCKRON_WORKERS` and
`ABCKRON_MODEL`; for a single-aperture catalog, the same calibrated model as the SUPER catalog, compared by a hash of the
model file. So a change of these settings recalibrates and then corrects every catalog again.

It needs:

- a `noise-equal` detection (other detections skip the step with a message) with a Gaussian kernel;
- `USE_COMBINED_KRON_IMAGE = True`, with all Kron bands also detection bands;
- the same zero point, `KRON_ZPT`, for all of those bands;
- a pixel scale of 0.04".

The calibration takes most of the time: about 13.5 minutes with 8 processes for 96,000 injections
(`ABCKRON_N_INJECT`). It is saved and reused as long as the settings stay the same, even if the images have changed, so
delete the `abckron/` folder after replacing images. `ABCKRON_N_INJECT` and `ABCKRON_WORKERS` count as settings, so
changing either calibrates again. You can also give a calibrated model in `ABCKRON_MODEL`.

The injection processes (`ABCKRON_WORKERS`, default 8) memory-map the Kron and detection images, which gzipped images
do not allow. With `IS_COMPRESSED = True`, the step therefore first writes uncompressed copies of the four images to
`abckron/inputs/`, and deletes them when it has finished; `ABCKRON_KEEP_UNCOMPRESSED = True` keeps them for the next
run. The copies need as much disk space as the uncompressed images, and the step stops before writing them if there is
not enough. Fewer workers need less memory, but take longer.

Before it rescales any flux, the step checks the catalog for consistency, and stops without writing if a check fails. The
log says which, and for which catalog. Two of the checks must pass for the SUPER catalog, but are only logged for a
single-aperture catalog:

- whether the fluxes are totals that include `tot_cor`, judged by how they correlate with `tot_cor`. The SUPER
  catalog's rows are copies of the single-aperture catalogs' rows, so its result holds for them too. In a large
  aperture `tot_cor` varies too little, compared with the colors, for the correlation to tell.
- whether ABC-Kron's and aperpy's corrections agree for point-like sources (`use_circle = 1`), which tests ABC-Kron's
  normalization. In a large aperture many small sources count as point-like, and aperpy's totals for them, from an
  aperture far larger than the source, can rightly differ from ABC-Kron's.
