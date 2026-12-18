# aperpy

**Another aPERture Photometry code in pYthon**

[![Documentation](https://readthedocs.org/projects/aperpy/badge/?version=latest)](https://aperpy.readthedocs.io)
[![License: BSD](https://img.shields.io/badge/license-BSD-blue.svg)](LICENSE)
[![Paper](https://img.shields.io/badge/ApJS-270%2C%207-orange.svg)](https://doi.org/10.3847/1538-4365/ad07e0)

![We are open](https://media1.tenor.com/m/mLLwCJYYRrgAAAAd/we-are-open-sponge.gif)

aperpy is a front-to-back aperture photometry pipeline for deep, space-based galaxy fields. It takes JWST and HST mosaics
and returns ready-to-use catalogs with total fluxes, flags and photometric redshifts. The catalogs of the
UNCOVER survey are made with it.

**[Read the documentation →](https://aperpy.readthedocs.io)**

## What it does

| Step | Script |
|---|---|
| Brings all images to one pixel scale | `resample.py` |
| Subtracts the background, and cluster galaxies if needed | `subtract_background.py` |
| Builds empirical PSFs from stars, and matching kernels | `make_psfs.py` |
| Matches the PSFs of all bands | `convolve_images.py` |
| Combines bands into a detection image | `build_detection.py` |
| Detects sources and measures aperture and Kron-like fluxes | `source_extract.py` |
| Corrects to total flux, measures uncertainties, flags stars and artifacts | `combine_catalogs_kronlike.py` |
| Chooses the best aperture for each source | `make_supercatalog.py` |
| Fits photometric redshifts with EAZY | `eazy_photoz.py` |

Most steps also make diagnostic figures.

## Quick start

```bash
git clone https://github.com/astrowhit/aperpy.git
cd aperpy
pip install -r requirements.txt
```

1. Copy `config/config.py` to a folder of your own, and set your paths, bands and detection images.
   `config/config_example.py` is a complete example.
2. Copy `bin/pipeline_example.py`, point it to your config, and switch on the steps you want.
3. Run it: `python my_run.py`.

You also need the [SFD dust maps](https://github.com/kbarbary/sfddata). The
[quickstart](https://aperpy.readthedocs.io/en/latest/quickstart.html) explains each step.

## Where to find what

| I want to… | Page |
|---|---|
| understand the columns and flags of a catalog | [Catalog contents](https://aperpy.readthedocs.io/en/latest/catalogs.html) |
| know how total fluxes and uncertainties are measured | [Photometry](https://aperpy.readthedocs.io/en/latest/photometry.html) |
| look up a setting | [Configuration](https://aperpy.readthedocs.io/en/latest/configuration.html) |
| check how to name my bands | [Bands and encircled energies](https://aperpy.readthedocs.io/en/latest/bands.html) |

## Citing

If you use aperpy, please cite
[Weaver et al. (2024), ApJS, 270, 7](https://ui.adsabs.harvard.edu/abs/2024ApJS..270....7W/abstract). The
[BibTeX entry](https://aperpy.readthedocs.io/en/latest/citing.html) is in the documentation.

The method follows mainly [Whitaker et al. (2011)](https://ui.adsabs.harvard.edu/abs/2011ApJ...735...86W/abstract) and
[Labbé et al. (2003)](https://ui.adsabs.harvard.edu/abs/2003AJ....125.1107L/abstract). aperpy relies on SEP
([Barbary 2016](https://ui.adsabs.harvard.edu/abs/2016JOSS....1...58B/abstract)) and EAZY
([Brammer et al. 2008](https://ui.adsabs.harvard.edu/abs/2008ApJ...686.1503B/abstract)).

## Contact

aperpy is under active development, and we strongly recommend that you get in touch before you start:
[john.weaver.astro@gmail.com](mailto:john.weaver.astro@gmail.com). Questions, bug reports and pull requests are welcome.
The authors are listed in [AUTHORS.md](AUTHORS.md).
