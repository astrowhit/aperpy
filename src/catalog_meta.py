"""Header cards that record a run's settings in its catalogs: detection, background, photometry, totals, code.

`run_meta(conf, det_nickname, kernel)` returns {KEYWORD: (value, comment)}; assign the items to `Table.meta` before
writing. Keywords have at most 8 characters and values are FITS scalars (lists are joined with commas), so the
cards are plain FITS. A setting the config does not define is recorded with aperpy's default, where it has one.

`Table.read` keeps a card's value but not its comment. `read_table` reads a catalog with the comments, so that a
catalog read and written again (the ABC-Kron step, the WFC3/IR correction) keeps them.
"""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any
import numpy as np
try:  # run from src/ (pipeline scripts) or with src/ on sys.path
    from build_detection import detection_kernel
except ImportError:  # imported as a package module, e.g. 'from src.webb_tools import psf_cog'
    from .build_detection import detection_kernel

APERPY_DIR = Path(__file__).resolve().parents[1]
DETECTION_KEYS = ('thresh', 'minarea', 'kerneltype', 'kernelfwhm', 'kernelsize', 'deblend_nthresh', 'deblend_cont',
                  'clean', 'clean_param')
CHI_MEAN_NREG_DEFAULT = 2   # build_detection.py's number of noise regions when the group sets no 'n_regions'
CHI_MEAN_POSIT_DEFAULT = False # build_detection.py defaults to not using positive only chi-mean when the group sets no 'positive_only'
CHI_MEAN_SMTH_DEFAULT = False # build_detection.py defaults to not smooth individual filter S/N when the group sets no 'smooth'
NEQ_WEIGHTING_DEFAULT = 'flat' # build_detection.py's default fnu weighting when the group sets no 'weighting'
ABC_N_INJECT_DEFAULT = 96000 # abc-kron's default number of injected sources
ABC_WORKERS_DEFAULT = 8 # abc-kron's default number of workers


def _value(v: Any) -> Any:
    """A FITS header value: None -> 'none', sequences -> comma-joined string, numpy scalars -> Python."""
    if v is None:
        return 'none'
    if isinstance(v, dict):
        return ','.join(f'{k}={_value(x)}' for k, x in v.items())
    if isinstance(v, (list, tuple)):
        return ','.join(str(_value(x)) for x in v)
    if hasattr(v, 'item'):
        return v.item()
    return v


def _fit_comment(key: str, value: Any, comment: str) -> str:
    """The comment, shortened to fit on the card (astropy would truncate it with a warning)."""
    from astropy.io import fits
    if isinstance(value, str) and len(value) > 68:   # strings too long for one card continue on CONTINUE cards
        return comment
    # the value field ends at column 30 at the least (short strings are padded to it)
    room = 80 - max(len(fits.Card(key, value).image.rstrip()), 30) - 3
    if len(comment) <= room:
        return comment
    # no comment rather than a few letters of one; FITS drops a trailing space on reading, so do it here
    return comment[:room].rstrip() if room >= 10 else ''


def read_table(path: str | Path, **kwargs: Any) -> Any:
    """Table.read(path, **kwargs), with each header card's comment kept: such meta values become (value, comment).

    Writing the table again (Table.write) then writes the comments too. Only cards of the table's HDU are read
    (extension 1, or `hdu` from kwargs).
    """
    from astropy.io import fits
    from astropy.table import Table
    table = Table.read(path, **kwargs)
    header = fits.getheader(path, kwargs.get('hdu', 1))
    for key in list(table.meta):
        value = table.meta[key]
        if isinstance(key, str) and not isinstance(value, (tuple, list, dict)) and key in header \
                and header.comments[key]:
            table.meta[key] = (value, header.comments[key])
    return table


def _thresh_sigma(dp: dict, group: dict) -> Any:
    """SEP thresh in units of the noise std of the image SEP thresholds ('none' without thresh or kernelfwhm).

    Pre-smoothed chi-mean ('smooth': True): thresh itself, since the image has unit noise (the per-region noise fit
    runs after smoothing) and SEP does not filter it. Otherwise SEP filters with K / sum(K), which scales white unit
    noise by sqrt(sum K^2) / sum K, so thresh is divided by that factor. With correlated noise the filtered noise is
    higher than this white-noise value, so the true number of sigma is somewhat lower.
    """
    t = dp.get('thresh')
    if t is None or 'kernelfwhm' not in dp:
        return 'none'
    if group.get('method') == 'chi-mean' and group.get('smooth', CHI_MEAN_SMTH_DEFAULT):
        k = detection_kernel(dp)
        corr = group.get('smooth_fact', k.sum()/np.sqrt(np.sum(k**2)))
        return round(corr, 2)
    return 'none'


def aperpy_commit(repo: Path = APERPY_DIR) -> str:
    """Short commit of the aperpy checkout, with '+dirty' for uncommitted tracked changes; 'unknown' without git."""
    def git(*args: str) -> str:
        return subprocess.run(['git', '-C', str(repo), *args], capture_output=True, text=True).stdout.strip()
    head = git('rev-parse', '--short', 'HEAD')
    if not head:
        return 'unknown'
    return head + ('+dirty' if git('status', '--porcelain', '--untracked-files=no') else '')


def run_meta(conf: Any, det_nickname: str, kernel: str) -> dict[str, tuple[Any, str]]:
    """Settings of the run (config module `conf`) for one detection and PSF-matching kernel, as FITS cards."""
    get = lambda name, default=None: getattr(conf, name, default)  # noqa: E731
    det = det_nickname.split('_')[0]
    group = get('DETECTION_GROUPS', {}).get(det, {})
    dp = dict(get('DETECTION_PARAMS', {}))
    autop = tuple(get('PHOT_AUTOPARAMS', (2.5, 1.0)))
    usemask = get('PHOT_USEMASK', True)
    kron_bands = get('KRON_COMBINED_BANDS', {}).get(det) if get('USE_COMBINED_KRON_IMAGE', False) else None
    cards = {
        # detection (SEP, source_extract.py)
        'DETTHRSH': (_value(dp.get('thresh')), 'config thresh, provided to SEP'),
        'DETMINAR': (_value(dp.get('minarea')), 'SEP minarea (pix)'),
        'DETKTYPE': (_value(dp.get('kerneltype', 'gauss')), 'detection kernel (SEP filter or S/N smoothing)'),
        'DETKFWHM': (_value(dp.get('kernelfwhm')), 'detection kernel FWHM (pix; tophat: radius)'),
        'DETKSIZE': (_value(dp.get('kernelsize')), 'detection kernel size (pix)'),
        'DBNTHRSH': (_value(dp.get('deblend_nthresh')), 'SEP deblend_nthresh'),
        'DBCONT': (_value(dp.get('deblend_cont')), 'SEP deblend_cont'),
        'DETCLEAN': (_value(dp.get('clean')), 'SEP clean'),
        'DETCLPAR': (_value(dp.get('clean_param')), 'SEP clean_param'),
        'DETOTHER': (_value({k: v for k, v in dp.items() if k not in DETECTION_KEYS} or None),
                     'other DETECTION_PARAMS'),
        'DETGROUP': (det, 'detection group'),
        'DETBANDS': (_value(group.get('filters')), 'filters in the detection image'),
        'DETMETH': (_value(group.get('method')), 'detection image combination'),
        'DETWHTNG': (_value(group.get('weighting', NEQ_WEIGHTING_DEFAULT)) if group.get('method') == 'noise-equal'
                     else 'none', 'fnu weighting for noise-equalized stack'),
        'DETNREG': (_value(group.get('n_regions', CHI_MEAN_NREG_DEFAULT)) if group.get('method') == 'chi-mean'
                    else 'none', 'number of chi-mean noise regions'),
        'DETPOSIT': (_value(group.get('positive_only', CHI_MEAN_POSIT_DEFAULT)) if group.get('method') == 'chi-mean'
                     else 'none', 'use positive value pixels only in chi-mean'),
        'DETSMTH': (_value(group.get('smooth', CHI_MEAN_SMTH_DEFAULT)) if group.get('method') == 'chi-mean'
                    else 'none', 'smooth before coadding in chi-mean'),
        'DETSFACT': (_thresh_sigma(dp, group), 'SEP thresh multiplier when smooth=True'),
        'FLAGCLN': (_value(get('FLAG_CLEANED')), 'flag_clean from a second pass, clean=True'),
        'USECLN': (_value(get('USE_CLEANED')), 'flag_clean sources out of use_phot'),
        # background
        'BACKTYPE': (_value(get('BACKTYPE')), 'background subtraction type'),
        'BACKPARS': (_value(get('BACKPARAMS')), 'SEP bkg (pix)'),
        # photometry
        'PIXSCALE': (_value(get('PIXEL_SCALE')), 'pixel scale (arcsec)'),
        'KERNEL': (kernel, 'PSF-matching band of the catalog'),
        'MATCHBND': (_value(get('MATCH_BAND')), 'band the PSFs are matched to'),
        'CONVMISS': (_value(get('CONV_MISSING_FRAC')), 'max |kernel| fraction on missing pixels'),
        'PHOTAPER': (_value(get('PHOT_APER')), 'colour aperture diameters (arcsec)'),
        'SCIAPER': (_value(get('SCI_APER')), 'science aperture diameter (arcsec)'),
        'PHOTMASK': (_value(usemask), 'Kron, auto, radii exclude neighbour segs'),
        'MASKAPER': (_value(get('PHOT_USEMASK_APER', usemask)), 'colour apertures exclude neighbour segs'),
        'KRONPAR': (_value(get('PHOT_KRONPARAM', 6.0)), 'r_Kron moment integrated to this x a'),
        'KRONFACT': (_value(autop[0]), 'Kron factor k (aperture k x r_Kron)'),
        'KRONMIN': (_value(autop[1]), 'minimum of k x r_Kron (units of a)'),
        'FLUXRAD': (_value(get('PHOT_FLUXRADIUS')), 'FLUX_RADIUS fractions'),
        'KRONIMG': (_value(kron_bands), 'bands of the combined KRON image'),
        'KRONZPT': (_value(get('KRON_ZPT')), 'KRON image AB zero point'),
        'EASEED': (_value(get('PHOT_EMPTYAPER_SEED')), 'empty-aperture RNG seed'),
        # totals and blends
        'GROWSEG': (_value(get('GROW_SEGMAP')), 'segmap grown before the friends check'),
        'BLENDSHR': (_value(get('BLEND_SHRINK_FACTOR')), 'isophotal-area shrink factor for blends'),
        'KRONMBL': (_value(get('KRON_MASKBLENDS')), 'blend-aware bad-Kron flagging'),
        'KRONRULE': (_value(get('KRON_BADKRON_RULE')), 'bad-Kron total rule'),
        'KSUBMAX': (_value(get('KRON_SUBAPER_MAX')), 'largest substitute aperture (arcsec)'),
        'KOVLFRAC': (_value(get('KRON_OVERLAP_FRAC')), 'blend if Kron-aper fraction on other segs'),
        'ABCSTEP': (_value(get('USE_ABCKRON', False)), 'ABC-Kron total correction step run'),
        # code
        'APERPY': (aperpy_commit(), 'astrowhit/aperpy commit'),
    }
    try:
        import sep
        cards['SEPVER'] = (str(sep.__version__), 'SEP version')
    except ImportError:
        pass
    if get('USE_ABCKRON', False):
        cards['ABCAPPLY'] = (_value(get('ABCKRON_APPLY')), 'how tot_cor_abc is applied')
        cards['ABCNSRC'] = (_value(get('ABCKRON_N_INJECT', ABC_N_INJECT_DEFAULT)), 
                            'number of injected sources in abc-kron')
        cards['ABCWRKS'] = (_value(get('ABCKRON_WORKERS', ABC_WORKERS_DEFAULT)), 
                            'number of mp workers used in abc-kron')
    return {k: (v, _fit_comment(k, v, c)) for k, (v, c) in cards.items()}
