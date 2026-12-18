# Detection

Sources are detected on one image that combines several bands. Each entry of `DETECTION_GROUPS` defines one such image,
and each group gets its own set of catalogs:

```python
DETECTION_GROUPS = {'LW': {}}
DETECTION_GROUPS['LW']['filters'] = ('f277w', 'f356w', 'f444w')
DETECTION_GROUPS['LW']['method'] = 'noise-equal'
```

The images come from `DETECTION_IMAGES`, which the config fills. They are not PSF-matched.

## Noise-equalized images

`'method': 'noise-equal'` makes the inverse-variance weighted mean of the bands, divided by its uncertainty. The result
is a signal-to-noise image:

$$
\frac{S}{N} = \frac{\sum_i h_i\, f_i\, w_i}{\sqrt{\sum_i h_i^2\, w_i}},
$$

where $f_i$ is the science image of band $i$, $w_i$ its weight, and $h_i$ an assumed spectral shape.

| Option | Default | Meaning |
|---|---|---|
| `weighting` | `'flat'` | `'flat'`: the same $h_i$ for all bands, i.e. flat in $f_\nu$. `'opt'`: $h_i = 1$ for bands with a pivot wavelength above 1 µm and $10^{-3}$ below |

[ABC-Kron](photometry.md#abc-kron-totals) works only with this method.

## Chi-mean images

`'method': 'chi-mean'` adds the squared signal-to-noise of the bands, takes the square root, and scales the result to
zero mean and unit standard deviation for pure noise. It is sensitive to sources that are bright in only some bands.

The noise of mosaics is correlated, so it is measured rather than taken from the weight map. The weight map of each
band is split into regions of similar depth, and the noise is fitted in each.

| Option | Default | Meaning |
|---|---|---|
| `n_regions` | 2 | number of depth regions |
| `positive_only` | `False` | set negative signal-to-noise to zero before squaring, so negative pixels never add signal |
| `smooth` | `False` | smooth each band with the detection kernel before squaring, which helps faint, extended sources |
| `smooth_fact` | $\sum K / \sqrt{\sum K^2}$ | with `smooth`, the factor that `thresh` is multiplied by (see below) |

:::{warning}
**The meaning of `thresh` changes with `smooth`.** Without it, SEP filters the detection image and compares the
*filtered* values to `thresh`. Filtering lowers the noise, but SEP does not rescale it, so `thresh = 1` is well above
1σ. With `smooth`, the image has unit noise after smoothing and SEP does not filter it, so `thresh = 1` would really be
1σ.

To keep the same `thresh` comparable, `source_extract.py` multiplies it by `smooth_fact` for a smoothed image. By
default this is $\sum K / \sqrt{\sum K^2}$ for the kernel $K$, the ratio for uncorrelated noise: about 5.3 for a
Gaussian of `kernelfwhm = 3.5` pixels. Correlated noise makes the real ratio smaller, so a lower `smooth_fact` may
match your unsmoothed detections better. Check the number of detections on a negative or empty image. The catalog header
records the factor used as `DETSFACT`.

If `smooth` in the config and the detection image disagree, `source_extract.py` stops and asks you to run
`build_detection.py` again.
:::

## Detection settings

`DETECTION_PARAMS` is passed to
[`sep.extract`](https://sep.readthedocs.io/en/stable/api/sep.extract.html), except for the first three settings, which
define the detection kernel:

| Setting | Default | Meaning |
|---|---|---|
| `kernelfwhm` | 3.5 | FWHM of the Gaussian kernel, or radius of the top hat (pixels) |
| `kerneltype` | `'gauss'` | `'gauss'` or `'tophat'` |
| `kernelsize` | set by astropy | size of the kernel array (pixels) |
| `thresh` | 1.0 | detection threshold |
| `minarea` | 3 | minimum number of connected pixels |
| `deblend_nthresh` | 64 | number of deblending levels |
| `deblend_cont` | 1e-5 | minimum flux contrast for deblending; lower splits more |
| `clean`, `clean_param` | `False`, 1.0 | remove spurious detections near bright sources |

With `clean = False` and `FLAG_CLEANED = True`, detection runs a second time with cleaning. Sources that disappear are
kept, but marked in `flag_clean`.

## Source IDs

IDs run from 1 in the order of detection. Two settings change that:

- `ID_FLOOR` adds a constant to every ID, so that catalogs of different fields cannot be confused.
- `XCAT_FILENAMES_MAIN` keeps the IDs of an earlier catalog for sources within `XCAT_RAD_MAIN` arcsec. New sources are
  numbered after the highest old ID. `ID_FLOOR` is then ignored.

In both cases the segmentation map is renumbered too, and the old and new IDs are listed in
`<DETECTION>_NEW_ID_MAPPING.txt`.
