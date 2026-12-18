# Helper functions

The pipeline steps are scripts, described in [](pipeline.md). The functions on this page can also be used on their own,
for example in a notebook, if `src/` is on your path:

```python
import sys
sys.path.insert(0, '/path/to/aperpy/src')

from band_files import find_band_file
```

This is a selection of the functions that have documentation.

## Files and folders

```{eval-rst}
.. autofunction:: band_files.has_band
.. autofunction:: band_files.find_band_files
.. autofunction:: band_files.find_band_file
.. autofunction:: webb_tools.reuse_images
```

## Detection

```{eval-rst}
.. autofunction:: build_detection.detection_kernel
.. autofunction:: build_detection.smooth_snr
.. autofunction:: build_detection.chi_mean_moments
```

## Photometry

```{eval-rst}
.. autofunction:: webb_tools.empty_apertures
.. autofunction:: webb_tools.compute_isofluxes
.. autofunction:: webb_tools.segment_overlap
```

## Catalogs

```{eval-rst}
.. autofunction:: webb_tools.crossmatch
.. autofunction:: catalog_meta.run_meta
.. autofunction:: catalog_meta.aperpy_commit
.. autofunction:: catalog_meta.read_table
.. autofunction:: abckron_totcor.abckron_totcor
.. autofunction:: abckron_totcor.catalog_fingerprint
```
