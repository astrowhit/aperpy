# PSFs and kernels

Colors are only meaningful if every band measures the same part of a galaxy. So aperpy builds a PSF for each band from
stars in the field, and convolves all images to the PSF of `MATCH_BAND`, normally the band with the broadest PSF.

Settings are given per band in `PSF_DICT`.

## Finding stars

1. The brightest peaks in the image are found (`npeaks`, above `threshold_max` times the noise).
2. For each peak, the flux is measured in five circular apertures. Their radii in pixels are 0.5, 1, 2, 4 and 7.5 times
   `aper_scale`, or your own `radii`.
3. Stars all have the same ratio of flux in the fifth aperture to flux in the third, so they form a narrow sequence. The
   most common ratio within `range` is found, and peaks within 20% of it are kept.
4. Peaks fainter than `mag_lim`, off-center peaks, and outliers from a straight line in ratio against magnitude are
   removed.

## Stacking

Stars between the magnitudes in `MAGLIM` are cut out (`cutout_size` arcsec), centered and normalized. Those with a
signal-to-noise above `snr_lim` and no bright neighbor are averaged, with pixels that deviate by more than `sigma`
standard deviations clipped. The central 4 pixels are never clipped.

Two settings control the star sample by hand:

- `PSF_EXCLUDE_POSITIONS` lists boxes, as `(x, y, half_width)` in 0-indexed pixels, whose stars are never used.
- `PSF_STARCAT_DIR` points to star lists from an earlier run, which are used instead of a new search.

## Matching kernels

| `method` | How the kernel is made | Settings |
|---|---|---|
| `'regz'` | Wiener filter with regularization | `lambda`: strength; `penalty`: `'laplacian'` acts like Pypher |
| `'window'` | ratio of Fourier transforms with a split cosine bell window | `alpha`, `beta` |

Both use [photutils](https://photutils.readthedocs.io). `oversample` computes the kernel on a finer grid. A smaller
`lambda` matches the PSF more closely, but amplifies noise.

## Check the PSFs

Look at these figures in the `diagnostics/` folder next to `DIR_PSFS` before you go on:

| Figure | What to look for |
|---|---|
| `<band>_psf_diagnostic.pdf` | a clear, flat stellar sequence, with the selected stars on it |
| `<band>_stamps_used.pdf` | no galaxies, close pairs or saturated stars among the stamps |
| `kernels.pdf` | the curve of growth of each matched PSF, divided by the target's, should be close to 1 from the smallest aperture radius outward |

If the wrong objects are selected, narrow `range` around the stellar sequence first, then adjust `mag_lim`.
