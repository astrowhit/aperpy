# aperpy

*Another aPERture Photometry code in pYthon*

aperpy is a front-to-back aperture photometry pipeline for deep, space-based galaxy fields. It is designed for JWST and
HST imaging. Starting from science and weight mosaics, it

1. brings all images to one pixel scale and, if needed, subtracts the background;
2. builds empirical PSFs from stars in the field, and the kernels that match them to one band;
3. detects sources with [SEP](https://sep.readthedocs.io) on a combined detection image;
4. measures PSF-matched photometry in several circular apertures, with uncertainties from empty apertures;
5. corrects to total flux with Kron-like ellipses and the PSF curve of growth;
6. chooses the most suitable aperture for each source, and flags stars and artifacts;
7. writes ready-to-use catalogs, and fits photometric redshifts with EAZY.

The method follows mainly [Whitaker et al. (2011)](https://ui.adsabs.harvard.edu/abs/2011ApJ...735...86W/abstract) and
[Labbé et al. (2003)](https://ui.adsabs.harvard.edu/abs/2003AJ....125.1107L/abstract), and is described in
[Weaver et al. (2024)](https://ui.adsabs.harvard.edu/abs/2024ApJS..270....7W/abstract). If you use aperpy, please
[cite it](citing.md).

## Where to start

- **Running it for the first time:** [](installation.md), then [](quickstart.md).
- **Using a catalog someone else made:** [](catalogs.md).
- **Looking up a setting:** [](configuration.md).

aperpy is under active development. We strongly recommend that you
[get in touch](https://github.com/astrowhit/aperpy/blob/main/AUTHORS.md) before you start a large project with it.

```{toctree}
:hidden:
:caption: Getting started

installation
quickstart
```

```{toctree}
:hidden:
:caption: How it works

pipeline
detection
psfs
photometry
flags
photoz
```

```{toctree}
:hidden:
:caption: Reference

catalogs
configuration
bands
api
citing
```
