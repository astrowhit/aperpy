# Installation

aperpy is a set of scripts, not an installable package. You download the repository, install its dependencies, and run
the scripts from where they are.

```bash
git clone https://github.com/astrowhit/aperpy.git
cd aperpy
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The versions pinned in
[`requirements.txt`](https://github.com/astrowhit/aperpy/blob/main/requirements.txt) are the ones tested, with
Python 3.13.

## Data files you need

Galactic dust maps
: `combine_catalogs_kronlike.py` reads the SFD dust maps. Download them from
  [kbarbary/sfddata](https://github.com/kbarbary/sfddata) and set `DIR_SFD` to the folder that holds them. They are
  needed even when no extinction correction is applied, because E(B−V) is written to the catalogs.

EAZY templates and filters
: `eazy_photoz.py` downloads these the first time it runs, so it needs a network connection then.

Encircled energies
: These tables come with aperpy, in `config/`. See [](bands.md).

Gaia stars
: If `GAIA_USE = True`, the Gaia archive is queried once and the result saved as `gaia.fits` in `DIR_OUTPUT`. On a
  machine without a network connection, put that file there beforehand. It needs the columns `ra`, `dec`, `pmra` and
  `pmdec`, and for the automatic star masks also `ref_epoch` and `phot_g_mean_mag`.

## Optional parts

### ABC-Kron

[ABC-Kron](https://github.com/ivolabbe/abckron) gives an independent estimate of total fluxes (see
[](photometry.md#abc-kron-totals)). It needs Python 3.11 or later:

```bash
pip install "abckron @ git+https://github.com/ivolabbe/abckron@v0.6.1"
```

### The faster EAZY

[T. Harvey's fork of eazy-py](https://github.com/tHarvey303/eazy-py) speeds up the template fits with numba. Install it
in a folder of its own, so that it does not replace the standard eazy-py:

```bash
pip install --no-deps --target /path/to/eazy-jit numba llvmlite \
    "git+https://github.com/tHarvey303/eazy-py.git@0.8.8"
```

Then set `EAZY_JIT_PATH = '/path/to/eazy-jit'` in your config. See [](photoz.md#two-eazy-backends).
