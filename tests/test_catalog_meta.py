"""catalog_meta.run_meta: run settings as plain FITS cards in the catalog header."""
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from astropy.io import fits
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from catalog_meta import run_meta  # noqa: E402

CONF = SimpleNamespace(
    DETECTION_GROUPS={'LW': {'filters': ('f277w', 'f356w', 'f444w'), 'method': 'noise-equal'}},
    DETECTION_PARAMS=dict(thresh=1.2, minarea=3, kernelfwhm=3.5, deblend_nthresh=32, deblend_cont=0.0001,
                          clean_param=1.0, clean=False),
    PHOT_APER=[0.32, 0.48, 0.7, 1.0, 1.4], PHOT_AUTOPARAMS=(2.5, 1.0), PHOT_KRONPARAM=6.0, PHOT_FLUXRADIUS=(0.5, 0.6),
    PHOT_USEMASK=True, PHOT_USEMASK_APER=False, BACKTYPE='var', BACKPARAMS=dict(bw=128, bh=128, fw=3, fh=3, maskthresh=1, fthresh=0.),
    PIXEL_SCALE=0.04, MATCH_BAND='f444w', USE_COMBINED_KRON_IMAGE=True,
    KRON_COMBINED_BANDS={'LW': ('f277w', 'f356w', 'f444w')}, KRON_BADKRON_RULE='subaper', KRON_OVERLAP_FRAC=None,
    PHOT_EMPTYAPER_SEED=np.int64(1), CONV_MISSING_FRAC=0.05)


def test_detection_and_photometry_settings():
    m = run_meta(CONF, 'LW_f277w-f356w-f444w', 'f444w')
    assert m['DETBANDS'][0] == 'f277w,f356w,f444w' and m['DETMETH'][0] == 'noise-equal'
    assert (m['DETTHRSH'][0], m['DETMINAR'][0], m['DETKFWHM'][0]) == (1.2, 3, 3.5)
    assert (m['DBNTHRSH'][0], m['DBCONT'][0], m['DETCLEAN'][0]) == (32, 0.0001, False)
    assert m['DETKTYPE'][0] == 'gauss' and m['DETOTHER'][0] == 'none' and m['DETNREG'][0] == 'none'
    assert m['PHOTAPER'][0] == '0.32,0.48,0.7,1.0,1.4' and m['KRONIMG'][0] == 'f277w,f356w,f444w'
    assert (m['KRONFACT'][0], m['KRONMIN'][0], m['KRONPAR'][0]) == (2.5, 1.0, 6.0)
    assert m['MASKAPER'][0] is False and m['KOVLFRAC'][0] == 'none' and m['EASEED'][0] == 1
    assert m['BACKPARS'][0] == 'bw=128,bh=128,fw=3,fh=3,maskthresh=1,fthresh=0.0'


def test_chi_mean_noise_regions():
    groups = {'SW': {'filters': ['f115w', 'f150w'], 'method': 'chi-mean', 'n_regions': 3},
              'LW': {'filters': ['f277w', 'f444w'], 'method': 'chi-mean'}}
    conf = SimpleNamespace(DETECTION_GROUPS=groups, DETECTION_PARAMS=CONF.DETECTION_PARAMS)
    sw = run_meta(conf, 'SW_f115w-f150w', 'f444w')
    assert sw['DETNREG'][0] == 3 and sw['DETBANDS'][0] == 'f115w,f150w' and sw['DETMETH'][0] == 'chi-mean'
    assert run_meta(conf, 'LW_f277w-f444w', 'f444w')['DETNREG'][0] == 2   # build_detection's default


def test_old_config_gets_defaults():
    old = SimpleNamespace(DETECTION_GROUPS=CONF.DETECTION_GROUPS, DETECTION_PARAMS=CONF.DETECTION_PARAMS,
                          PHOT_USEMASK=False)
    m = run_meta(old, 'LW_f277w-f356w-f444w', 'f444w')
    assert m['MASKAPER'][0] is False and m['KRONPAR'][0] == 6.0 and m['KRONIMG'][0] == 'none'


def test_cards_are_plain_fits(tmp_path):
    m = run_meta(CONF, 'LW_f277w-f356w-f444w', 'f444w')
    assert all(len(k) <= 8 for k in m)
    t = Table({'id': [1, 2]})
    t.meta.update(m)
    with warnings.catch_warnings():
        warnings.simplefilter('error')          # no truncated card
        t.write(tmp_path / 'cat.fits')
    hdr = fits.getheader(tmp_path / 'cat.fits', 1)
    for k, (v, comment) in m.items():
        assert hdr[k] == v and hdr.comments[k] == comment
