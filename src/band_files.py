"""Find files by filter (band) name, whatever separators the file names use.

A band matches only as a whole token: the characters next to it must not be letters or digits. So 'f606w' is found
in 'uncover_f606w_sci.fits', 'abell2744clu-grizli-v7.4-f606w-clear_drc_sci.fits' or 'f606w.sci.fits', but not in
'..._f606wu_sci.fits' or '..._f150w2_...' (for 'f150w'). Matching ignores case.

`find_band_file` looks only at the part of a file name before its fixed ending (e.g. 'sci_skysubvar_f444w-matched'),
so a band that also appears in that ending (the kernel band of PSF-matched images) cannot cause a false match.
"""
from __future__ import annotations

import os
import re

FITS = ('.fits', '.fits.gz')


def band_regex(band: str) -> re.Pattern:
    """Regular expression of `band` as a whole token (not touching a letter or digit), case-insensitive."""
    return re.compile(rf'(?<![a-z0-9]){re.escape(band)}(?![a-z0-9])', re.IGNORECASE)


def has_band(name: str, band: str) -> bool:
    """Whether `band` is a whole token of `name` (use a file's base name, not its full path)."""
    return band_regex(band).search(name) is not None


def find_band_files(directory: str, band: str, suffix: str, endings: tuple[str, ...] = FITS) -> list[str]:
    """Paths in `directory` named <stem><suffix><ending>, with `band` a whole token of <stem>; sorted.

    Args:
        directory: folder to search (not recursive).
        band: filter name, e.g. 'f606w'.
        suffix: fixed part of the name between the stem and the ending, e.g. 'sci', 'wht', 'sci_skysubvar',
            'sci_skysubvar_f444w-matched', '_psf', 'star_cat', 'wcs'; '' for none.
        endings: allowed file endings; FITS ('.fits', '.fits.gz') by default. Backups such as '.fits.gz.og' end
            differently and are never matched.
    """
    hits = []
    for name in os.listdir(directory):
        for end in endings:
            tail = suffix + end
            if name.endswith(tail) and has_band(name[:len(name) - len(tail)], band):
                hits.append(os.path.join(directory, name))
                break
    return sorted(hits)


def find_band_file(directory: str, band: str, suffix: str, endings: tuple[str, ...] = FITS) -> str:
    """The one file of `find_band_files`.

    Raises:
        FileNotFoundError: no file, or more than one (all are listed).
    """
    hits = find_band_files(directory, band, suffix, endings)
    if len(hits) != 1:
        want = f"<...{band}...>{suffix}{'|'.join(endings)}"
        raise FileNotFoundError(f'expected exactly one file {want} in {directory}, found {len(hits)}: {hits}')
    return hits[0]
