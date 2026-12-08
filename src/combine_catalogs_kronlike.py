from collections import OrderedDict
from astropy.io import fits
from astropy.table import Table, hstack, Column, vstack, MaskedColumn
import numpy as np
import os, sys, glob
try:
    from sfdmap2 import sfdmap
except ImportError:  # the original sfdmap package has the same SFDMap API
    import sfdmap
import astropy.units as u
from astropy.coordinates import SkyCoord
from astroquery.svo_fps import SvoFps
import extinction
import matplotlib.pyplot as plt
from webb_tools import psf_cog, fit_apercurve, crossmatch, segment_overlap
from astropy.convolution import convolve

import warnings
from astropy.io.fits.verify import VerifyWarning
warnings.simplefilter('ignore', category=VerifyWarning)

import sys
PATH_CONFIG = sys.argv[1]
sys.path.insert(0, PATH_CONFIG)

from config import FILTERS, DIR_SFD, APPLY_MWDUST, DIR_CATALOGS, DIR_OUTPUT, DIR_IMAGES,\
    MATCH_BAND, PIXEL_SCALE, PHOT_APER, DIR_KERNELS, DIR_PSFS, ZSPEC, TRANSLATE_FNAME,\
    MAX_SEP, SCI_APER, MAKE_SCIREADY_ALL, TARGET_ZP, ZCONF, ZRA, ZDEC, ZCOL, FLUX_UNIT, \
    PS_WEBB_FLUXRATIO, PS_WEBB_FLUXRATIO_RANGE, PS_WEBB_FILT, PS_WEBB_MAGLIMIT, PS_WEBB_APERSIZE, \
    PS_HST_FLUXRATIO, PS_HST_FLUXRATIO_RANGE, PS_HST_FILT, PS_HST_MAGLIMIT, PS_HST_APERSIZE, \
    RA_RANGE, DEC_RANGE, BP_FLUXRATIO, BP_FLUXRATIO_RANGE, BP_FILT, BP_MAGLIMIT, BP_APERSIZE, \
    GAIA_ROW_LIMIT, GAIA_XMATCH_RADIUS, FN_BADWHT, SATURATEDSTAR_MAGLIMIT, SATURATEDSTAR_FILT, \
    FN_EXTRABAD, EXTRABAD_XMATCH_RADIUS, EXTRABAD_LABEL, PATH_BADOBJECT, SB_SN_LIMIT, SB_APERSIZE, \
    SB_USE_PHOT, SATURATEDSTAR_APERSIZE, PS_WEBB_USE, PS_HST_USE, GAIA_USE, BADWHT_USE, EXTRABAD_USE, \
    BP_USE, SB_USE, BADOBJECT_USE, PHOT_USEMASK, PROJECT, VERSION, SKYEXT,\
    USE_COMBINED_KRON_IMAGE, KRON_MASKBLENDS, KRON_SUBAPER_MAX, FLAG_CLEANED, USE_CLEANED,\
    XCAT_FILENAME, XCAT_NAME, XCAT2_FILENAME, XCAT2_NAME, XCAT3_FILENAME, XCAT3_NAME, \
    ANBP_USE, ANBP_XMATCH_RADIUS, IS_COMPRESSED, ANBP_MIN_NPIX, ANBP_MAX_NPIX, \
    PSF_REF_NAME, EXTERNALSTARS_USE, FN_EXTERNALSTARS, EXTERNALSTARS_XMATCH_RADIUS, REGMASK_USE, FN_REGMASK, \
    AUTOSTAR_USE, AUTOSTAR_BANDS, AUTOSTAR_XMATCH_RADIUS, AUTOSTAR_NFILT, XCAT_RAD, XCAT2_RAD, XCAT3_RAD, \
    USE_EXPTIME, DETECTION_GROUPS, COVERAGE_USE, COV_FILTS, COV_NBAND, COV_NAME, COV_USE_PHOT, \
    COVERAGE2_USE, COV2_FILTS, COV2_NBAND, COV2_NAME, COV2_USE_PHOT, \
    NBANDS_USE, NBANDS_FILTS, NBANDS_NAME, NBANDS2_USE, NBANDS2_FILTS, NBANDS2_NAME, \
    FLUX_RATIO_USE, FLUX_RATIO_FILTS, FLUX_RATIO_APERSIZE, FILTERS_TO_SKIP, OVERWRITE
try:
    from config import KRON_BADKRON_RULE
except ImportError:
    KRON_BADKRON_RULE = 'subaper' # configs written before this option used the aperpy-2 rule
assert KRON_BADKRON_RULE in ('subaper', 'circle'), f"KRON_BADKRON_RULE must be 'subaper' or 'circle', not {KRON_BADKRON_RULE!r}"
try:
    from config import KRON_OVERLAP_FRAC
except ImportError:
    KRON_OVERLAP_FRAC = None # off: configs written before this option
assert KRON_OVERLAP_FRAC is None or (KRON_BADKRON_RULE == 'subaper' and KRON_MASKBLENDS), \
    "KRON_OVERLAP_FRAC needs KRON_BADKRON_RULE = 'subaper' and KRON_MASKBLENDS = True"
try:
    from config import PHOT_USEMASK_APER
except ImportError:
    PHOT_USEMASK_APER = PHOT_USEMASK
PHOT_USEMASK_APER = PHOT_USEMASK and PHOT_USEMASK_APER # masked apertures are measured only when PHOT_USEMASK


DET_NICKNAME =  sys.argv[2] #'LW_f277w-f356w-f444w'
KERNEL = sys.argv[3] #'f444w'

DET_TYPE = DETECTION_GROUPS[DET_NICKNAME.split('_')[0]]['method']
FULLDIR_CATALOGS = os.path.join(DIR_CATALOGS, f'{DET_NICKNAME}_{DET_TYPE}/{KERNEL}/')

def DIR_KERNEL(band):
    return glob.glob(os.path.join(DIR_KERNELS, f'{KERNEL}*/{band.lower()}_kernel.fits'))[0]

if PSF_REF_NAME==None:
    FNAME_REF_PSF = os.path.join(DIR_PSFS, f'{MATCH_BAND}_psf.fits')
else:
    FNAME_REF_PSF = os.path.join(DIR_PSFS, PSF_REF_NAME)

def sigma_aper(filter, weight, apersize=0.7):
    # Equation 5
    # apersize = str(apersize).replace('.', '_') + 'arcsec'
    stats = np.load(os.path.join(FULLDIR_CATALOGS, f'{DET_NICKNAME}_K{KERNEL}_{filter.lower()}_emptyaper_stats.npy'), allow_pickle=True).item()
    try:
        sigma_nmad_filt = stats[filter.lower()][apersize]['fit_std']
    except:
        sigma_nmad_filt = stats[apersize]['fit_std']
    # sigma_nmad_filt = ERROR_TABLE[f'e{apersize}'][ERROR_TABLE['filter']==filter.lower()][0]
    # g_i = 1.*2834.508 # here's to hoping.  EFFECTIVE GAIN!
    fluxerr = sigma_nmad_filt / np.sqrt(weight)  #+ (flux_aper / g_i)
    fluxerr[weight<=0] = np.inf
    return fluxerr

def sigma_total(sigma_aper, tot_cor):
    # equation 6
    return sigma_aper * tot_cor

def sigma_ref_total(sigma1, alpha, beta, kronrad_circ, wht_ref):
    # equation 7
    term1 = (sigma1 * alpha * (np.pi * kronrad_circ**2)**(beta/2.)) / np.sqrt(wht_ref)
    term1[wht_ref<=0] = np.inf
    # g_ref = 1.
    # term2 = flux_refauto / g_ref
    return term1 # + term2)

# def sigma_full(sigma_total, sigma_ref_total, sigma_total_ref):
#     # equation 8
#     sig_full = sigma_total**2 + sigma_ref_total**2 - sigma_total_ref**2
#     # print(np.sum(sig_full < 0) / len(sig_full))
#     return np.sqrt(sig_full)

def flux_ref_total(flux_ref_auto, frac):
    # equation 9
    return flux_ref_auto  / frac

def flux_total(flux_aper, tot_cor):
    # equation 10
    return flux_aper * tot_cor

KRON_MATCH_BAND = None
USE_FILTERS = FILTERS
if (KERNEL != 'None') & (USE_COMBINED_KRON_IMAGE):
    # kron_bands = KRON_COMBINED_BANDS[DET_NICKNAME.split('_')[0]]
    # if len(kron_bands)<=3:
    #     KRON_MATCH_BAND = '+'.join(kron_bands)
    #     if '+' not in KRON_MATCH_BAND:
    #         KRON_MATCH_BAND = 'sb-' + KRON_MATCH_BAND
    # else:
    KRON_MATCH_BAND = 'KRON'
    USE_FILTERS = [KRON_MATCH_BAND, ] + list(FILTERS)

# loop over filters
for filter in USE_FILTERS:
    filename = os.path.join(FULLDIR_CATALOGS, f'{filter}_{DET_NICKNAME}_K{KERNEL}_PHOT_CATALOG.fits')
    if not os.path.exists(filename):
        print(f'ERROR :: {filename} not found!')
        sys.exit()

    cat = Table.read(filename)
    # print(filter)

    # rename columns if needed:
    for coln in cat.colnames:
        if 'RADIUS' in coln or 'APER' in coln or 'FLAG' in coln or 'AUTO' in coln or 'WHT' in coln or 'ISO' in coln or 'EXP' in coln:
            if coln in ['FLAG_DEBLEND', 'FLAG_CLEAN']:
                continue

            newcol = f'{filter}_{coln}'.replace('.', '_')
            # print(f'   {cat[coln].name} --> {newcol}')
            cat[coln].name = newcol

            try:
                cat[newcol] = cat[newcol].filled(np.nan)
                # print('Filled with NaN!')
            except:
                pass

    if filter == USE_FILTERS[0]:
        maincat = cat
    else:
        newcols = [coln for coln in cat.colnames if coln not in maincat.colnames]
        maincat = hstack([maincat, cat[newcols]])

outfilename = os.path.join(FULLDIR_CATALOGS, f'{DET_NICKNAME}_K{KERNEL}_COMBINED_CATALOG.fits')

for filter in USE_FILTERS:
    filename = os.path.join(FULLDIR_CATALOGS, f'{filter}_{DET_NICKNAME}_KNone_PHOT_CATALOG.fits')
    if not os.path.exists(filename):
        print(f'ERROR :: {filename} not found!')
        sys.exit()

    cat = Table.read(filename)
    # print(filter)

    # rename columns if needed:
    for coln in cat.colnames:
        if 'RADIUS' in coln or 'APER' in coln or 'FLAG' in coln or 'AUTO' in coln or 'WHT' in coln or 'ISO' in coln:

            newcol = f'{filter}_{coln}'.replace('.', '_')
            # print(f'   {cat[coln].name} --> {newcol}')
            cat[coln].name = newcol

            try:
                cat[newcol] = cat[newcol].filled(np.nan)
                # print('Filled with NaN!')
            except:
                pass

    if filter == USE_FILTERS[0]:
        maincat_unmatched = cat
    else:
        newcols = [coln for coln in cat.colnames if coln not in maincat_unmatched.colnames]
        maincat_unmatched = hstack([maincat_unmatched, cat[newcols]])

outfilename = os.path.join(FULLDIR_CATALOGS, f'{DET_NICKNAME}_K{KERNEL}_COMBINED_CATALOG.fits')

# print(maincat.colnames)

if USE_COMBINED_KRON_IMAGE:
    # kron_bands = KRON_COMBINED_BANDS[DET_NICKNAME.split('_')[0]]
    # if len(kron_bands)<=3:
    #     KRON_MATCH_BAND = '+'.join(kron_bands)
    #     if '+' not in KRON_MATCH_BAND:
    #         KRON_MATCH_BAND = 'sb-' + KRON_MATCH_BAND
    # else:
    KRON_MATCH_BAND = 'KRON'
else:
    KRON_MATCH_BAND = MATCH_BAND # behaves as usual with a single ref band

# grab MATCH_BAND PSF convolved to kernel
psfmodel = fits.getdata(FNAME_REF_PSF)
if KERNEL == MATCH_BAND:
    conv_psfmodel = psfmodel.copy()
else:
    kernel = fits.getdata(DIR_KERNEL(MATCH_BAND))
    conv_psfmodel = convolve(psfmodel, kernel)

mask = ''
if PHOT_USEMASK:
    mask = '_masked'
# colour (circular) apertures: masked like Kron unless PHOT_USEMASK_APER = False (UNCOVER <= v5.4.1 masked Kron only)
mask_aper = '_masked' if PHOT_USEMASK_APER else ''

KRON_APERS = PHOT_APER
if (KRON_SUBAPER_MAX is not None) & (KRON_MASKBLENDS):
    KRON_APERS = KRON_APERS + [KRON_SUBAPER_MAX,]

# Get some static refband stuff
plotname = os.path.join(FULLDIR_CATALOGS, f'figures/aper_{KRON_MATCH_BAND}_nmad.pdf')
stats_matchband = np.load(os.path.join(FULLDIR_CATALOGS, f'{DET_NICKNAME}_K{KERNEL}_{KRON_MATCH_BAND.lower()}_emptyaper_stats.npy'), allow_pickle=True).item()
if KRON_MATCH_BAND in stats_matchband.keys():
    stats_matchband = stats_matchband[KRON_MATCH_BAND]
# p, pcov, sigma1 = fit_apercurve(stats_matchband[KRON_MATCH_BAND], plotname=plotname, stat_type=['fit_std'], pixelscale=PIXEL_SCALE)
if 'apercurve' in stats_matchband.keys():
    alpha = stats_matchband['apercurve']['alpha']
    beta = stats_matchband['apercurve']['beta']
    sig1 = stats_matchband['apercurve']['sigma1']
else:
    print('Missing apercurve fits; running now but NOT saving')
    p, pcov, sigma1 = fit_apercurve(stats_matchband, plotname=plotname, stat_type=['fit_std'], pixelscale=PIXEL_SCALE)
    alpha, beta = p['fit_std']
    sig1 = sigma1['fit_std']
wht_ref = maincat[f'{KRON_MATCH_BAND}_SRC_MEDWHT']
f_ref_auto = maincat[f'{KRON_MATCH_BAND}_FLUX_AUTO{mask}'].copy()
sel_badkron = (f_ref_auto <= 0) | ~np.isfinite(f_ref_auto)
sel_badkron |= ~np.isfinite(wht_ref) | (wht_ref <= 0)
# sel_badkron |= (maincat['flag'] > 0)

# some extra columns
maincat['iso_area'] = maincat['tnpix'] * PIXEL_SCALE**2
maincat['iso_area'].unit = u.arcsec**2


if KRON_MASKBLENDS or (KRON_BADKRON_RULE == 'circle'):
    # Check if object is really bright in its group, if so then sel_badkron = False
    isofluxes = maincat[f'{KRON_MATCH_BAND}_FLUX_ISO']
    is_dominant = np.ones(len(isofluxes), dtype=bool) # assume dominance. Things without friends should not be flagged as blends.
    has_friends = np.zeros(len(isofluxes), dtype=bool)
    import pickle
    assoc = pickle.load(open(os.path.join(FULLDIR_CATALOGS, f'{DET_NICKNAME}_K{KERNEL}_friends.pickle'), 'rb'))
    # 'subaper': a blend is dominant only if it is also too large for the largest substitute aperture (arcsec);
    # 'circle' has no substitute apertures and keeps the v5.2 dominance test
    if KRON_BADKRON_RULE == 'subaper':
        too_large = np.asarray(maincat[f'{KRON_MATCH_BAND}_KRON_RADIUS_CIRC{mask}']) * PIXEL_SCALE > KRON_APERS[-1] / 2
    else:
        too_large = np.ones(len(maincat), dtype=bool)
    for i, id in enumerate(maincat['ID']):
        if len(assoc[id]) == 0: continue # it has no friends :(
        has_friends[i] = True
        friends = np.isin(maincat['ID'], assoc[id])
        is_dominant[i] = np.all(isofluxes[i] > isofluxes[friends]) & too_large[i]
    kronrad_area = np.pi * (maincat[f'{KRON_MATCH_BAND}_KRON_RADIUS_CIRC{mask}'] * PIXEL_SCALE)**2

    # KRON_OVERLAP_FRAC (Wren): also a blend candidate if more than this fraction of the circularised Kron aperture
    # lies on other segments, touching or not. Its dominance is then tested against the touching friends AND every
    # segment inside the aperture: sources without touching friends would otherwise count as dominant by default.
    overlaps = np.zeros(len(maincat), dtype=bool)
    if KRON_OVERLAP_FRAC is not None:
        fn_seg = glob.glob(os.path.join(FULLDIR_CATALOGS, f'{DET_NICKNAME}_SEGMAP.fits')) + \
                 glob.glob(os.path.join(FULLDIR_CATALOGS, f'{DET_NICKNAME}_SEGMAP.fits.gz'))
        assert len(fn_seg) == 1, f'expected one segmap for {DET_NICKNAME}, found {fn_seg}'
        overlap_frac, neighbours = segment_overlap(fits.getdata(fn_seg[0]), maincat['x'], maincat['y'],
                                                   maincat[f'{KRON_MATCH_BAND}_KRON_RADIUS_CIRC{mask}'], # px
                                                   maincat['ID'], min_frac=KRON_OVERLAP_FRAC)
        maincat['kron_overlap_frac'] = overlap_frac
        overlaps = np.nan_to_num(overlap_frac) > KRON_OVERLAP_FRAC
        row_of_id = {sid: j for j, sid in enumerate(np.asarray(maincat['ID']))}
        for i in np.flatnonzero(overlaps):
            sid = maincat['ID'][i]
            others = [row_of_id[o] for o in np.union1d(assoc[sid], neighbours[sid]) if o in row_of_id]
            is_dominant[i] = np.all(isofluxes[i] > isofluxes[others]) & too_large[i]
        print(f'{np.sum(overlaps)} objects have > {KRON_OVERLAP_FRAC:.0%} of their Kron aperture on other segments '
              f'({np.sum(overlaps & ~has_friends & ~(maincat["flag"] > 0))} of them not otherwise blend candidates)')

    if KRON_BADKRON_RULE == 'subaper':
        sel_badkron[(maincat['flag'] > 0) | has_friends | overlaps] = True # blends probably have bad Kron except...
        sel_badkron[sel_badkron & (kronrad_area < maincat[f'iso_area'])] = False # not dominant but has reasonable Kron
        sel_badkron[sel_badkron & is_dominant] = False # dominant, Kron is ~fine
    else: # 'circle', the v5.2 (UNCOVER) selection
        sel_badkron[(maincat['flag'] > 0)] = True
        sel_badkron[sel_badkron & (kronrad_area < maincat[f'iso_area'])] = False
        sel_badkron[sel_badkron & (is_dominant & (kronrad_area < 1.5*maincat[f'iso_area']))] = False

print(f'Found {np.sum(sel_badkron)} objects with unreliable kron radii (e.g. blends)')

# raise
for filter in USE_FILTERS:
    relwht = maincat[f'{filter}_SRC_MEDWHT'] / maincat[f'{filter}_MAX_WHT']
    # relwht[~np.isfinite(wht_ref) | np.isnan(wht_ref)] = np.nan
    newcoln = f'{filter}_RELWHT'
    maincat.add_column(Column(relwht, newcoln))

for i_a, apersize in enumerate(PHOT_APER):
    str_aper = str(apersize).replace('.', '_')

    # use KRON_MATCH_BAND Kron to correct to total fluxes and ferr
    f_ref_auto = maincat[f'{KRON_MATCH_BAND}_FLUX_AUTO{mask}'].copy()
    kronrad_circ = maincat[f'{KRON_MATCH_BAND}_KRON_RADIUS_CIRC{mask}'].copy()
    kronrad = maincat[f'{KRON_MATCH_BAND}_KRON_RADIUS{mask}'].copy()

    # f_ref_aper = maincat[f'{KRON_MATCH_BAND}_FLUX_APER{str_aper}'].copy()
    f_ref_aper = maincat[f'{KRON_MATCH_BAND}_FLUX_APER{str_aper}{mask_aper}'].copy()

    sel_badkron |= (np.isnan(f_ref_aper)) #| (f_ref_aper <= 0)
    # f_ref_auto[~np.isfinite(maincat[f'{KRON_MATCH_BAND}_RELWHT'])] = np.nan 
    # # if you don't have a weight then you don't have a flux_err, so you don't have flux, and so you shouldn't show auto either.
    # f_ref_auto = np.ma.array(f_ref_auto, mask=~np.isfinite(maincat[f'{KRON_MATCH_BAND}_RELWHT']),
    #                          fill_value=np.nan)

    psffrac_ref_auto = psf_cog(conv_psfmodel, MATCH_BAND.upper(), nearrad = kronrad_circ * PIXEL_SCALE, pixel_scale = PIXEL_SCALE, dir_config = PATH_CONFIG) # in pixels
    # F160W kernel convolved MATCH_BAND PSF + missing flux from F160W beyond 2" radius
    f_ref_total = f_ref_auto / psffrac_ref_auto # equation 9
    # if apersize == PHOT_APER[0]:
    # maincat.add_column(MaskedColumn(maincat[f'{KRON_MATCH_BAND}_FLUX_AUTO{mask}'], newcoln, 
    #                                 mask=bad_auto, fill_value=np.nan))

    min_corr = 1. / psf_cog(conv_psfmodel, MATCH_BAND.upper(), nearrad=(apersize / 2.), pixel_scale = PIXEL_SCALE, dir_config = PATH_CONFIG) # defaults to EE(<R_aper)
    tot_corr = f_ref_total / f_ref_aper

    sel_badkron |= ~np.isfinite(tot_corr)

    # 'circle' (v5.2): a bad Kron radius sends the source to the circular aperture (use_circle below)
    # 'subaper': if kron rad is bad (e.g. blended), use next largest color aperture as sub
    # if Aper is largest phot aper, use special substitute aper
    if KRON_BADKRON_RULE == 'circle':
        pass
    elif i_a + 1 >= len(KRON_APERS): # no larger aperture to substitute (KRON_SUBAPER_MAX None or KRON_MASKBLENDS False)
        kronrad_circ[sel_badkron] = apersize / PIXEL_SCALE / 2.
        tot_corr[sel_badkron] = min_corr
        f_ref_auto[sel_badkron] = f_ref_aper[sel_badkron]
        f_ref_total[sel_badkron] = (f_ref_auto * tot_corr)[sel_badkron]
    else: 
        kron_sub = KRON_APERS[i_a+1]
        kron_sub_str = str(kron_sub).replace('.', '_')
        kronrad_circ[sel_badkron] = kron_sub / PIXEL_SCALE / 2.
        auto_sub = maincat[f'{KRON_MATCH_BAND}_FLUX_APER{kron_sub_str}{mask_aper}'].copy()
        f_ref_auto[sel_badkron] = auto_sub[sel_badkron]
        psffrac_ref_sub = psf_cog(conv_psfmodel, MATCH_BAND.upper(), nearrad = kronrad_circ * PIXEL_SCALE, pixel_scale = PIXEL_SCALE, dir_config = PATH_CONFIG)
        f_ref_total[sel_badkron] = (f_ref_auto / psffrac_ref_sub)[sel_badkron]
        tot_corr[sel_badkron] = (f_ref_total / f_ref_aper)[sel_badkron]


    use_circle = (kronrad_circ < (apersize / PIXEL_SCALE / 2.)) | (f_ref_auto <= f_ref_aper) # too small
    if KRON_BADKRON_RULE == 'circle':
        use_circle |= sel_badkron # not reliable
    use_circle |= tot_corr < min_corr # tot_cor still small
    use_circle |= ~np.isfinite(tot_corr) # tot_cor still bad

    # per aperture: clearing sel_badkron itself would also drop the substitute aperture at every larger aperture
    if KRON_BADKRON_RULE == 'subaper':
        flag_kron = sel_badkron & ~use_circle # don't want overlap between flag_kron and use_circle
    else: # 'circle': flag_kron marks the bad-Kron sources sent to use_circle (v5.2)
        flag_kron = sel_badkron.copy()
    kronrad_circ[use_circle] = apersize / PIXEL_SCALE / 2.
    # print(apersize, np.sum(use_circle), np.min(kronrad_circ), apersize / PIXEL_SCALE / 2.)
    f_ref_auto[use_circle] = f_ref_aper[use_circle]
    bad_auto = (~np.isfinite(f_ref_auto)) | (~np.isfinite(maincat[f'{KRON_MATCH_BAND}_RELWHT']))

    
    tot_corr[use_circle] = min_corr
    # keep the reference-band diagnostics consistent with tot_corr (as in v5.2)
    f_ref_total[use_circle] = (f_ref_aper * min_corr)[use_circle]
    psffrac_ref_auto[use_circle] = 1. / min_corr

    # kronrad[use_circle] = np.nan #
    # kronrad_circ[use_circle] = np.nan #
    # kronrad = np.ma.array(kronrad, mask=use_circle, fill_value=np.nan)
    # kronrad_circ = np.ma.array(kronrad_circ, mask=use_circle, fill_value=np.nan)

    print(f'Found {np.sum(flag_kron)} ({np.sum(flag_kron)/len(flag_kron)*100:.1f}) objects with unreliable Kron radii (flag_kron==1)')
    print(f'Found {np.sum(use_circle)} ({np.sum(use_circle)/len(use_circle)*100:.1f}) objects with small Kron radii (use_circle==1)')

    # idx = np.argwhere(tot_corr < min_corr)
    # for i in idx:
    #     print(i[0], min_corr, np.array(tot_corr[i]), np.array(f_ref_auto / f_ref_aper / psffrac_ref_auto)[i], np.array(1/ psffrac_ref_auto)[i])
    #           #np.array(f_ref_total[i]), np.array(f_ref_auto[i]), np.array(f_ref_aper[i]), psffrac_ref_auto[i], np.array(kronrad_circ*2*PIXEL_SCALE)[i])
    # print(np.sum(tot_corr < min_corr))
    # # print(min_corr, np.nanmin(tot_corr), f_ref_total[np.argmin(tot_corr)], f_ref_aper[np.argmin(tot_corr)])
    if np.any(tot_corr < min_corr):
        print(f'ERROR: A TOTAL CORRECTION IS LESS THAN THE MINIMUM POSSIBLE AT {apersize}')
        raise

    newcoln =f'{KRON_MATCH_BAND}_FLUX_REF_AUTO_APER{str_aper}'
    maincat.add_column(Column(f_ref_auto, newcoln))

    maincat.add_column(Column(tot_corr, f'TOTAL_CORR_APER{str_aper}'))
    # maincat.add_column(MaskedColumn(tot_corr, f'TOTAL_CORR_APER{str_aper}', mask=np.isnan(tot_corr),
    #                                 fill_value=np.nan))

    sig_ref_aper = sigma_aper(KRON_MATCH_BAND.upper(), wht_ref, apersize) # sig_aper,KRON_MATCH_BAND
    sig_total_ref = sigma_total(sig_ref_aper, tot_corr) # sig_total,KRON_MATCH_BAND
    sig_ref_total = sigma_ref_total(sig1, alpha, beta, kronrad_circ, wht_ref)

    newcoln =f'{KRON_MATCH_BAND}_USE_CIRCLE_APER{str_aper}'
    maincat.add_column(Column(use_circle.astype(int), newcoln))
    newcoln =f'{KRON_MATCH_BAND}_FLAG_KRON_APER{str_aper}'
    maincat.add_column(Column(flag_kron.astype(int), newcoln))
    newcoln =f'{KRON_MATCH_BAND}_KRON_RADIUS_CIRC_APER{str_aper}'
    # maincat.add_column(Column(kronrad_circ, newcoln))
    maincat.add_column(MaskedColumn(kronrad_circ, newcoln, mask=use_circle,
                                    fill_value=np.nan))
    newcoln =f'{KRON_MATCH_BAND}_KRON_RADIUS_APER{str_aper}'
    # maincat.add_column(Column(kronrad, newcoln))
    maincat.add_column(MaskedColumn(kronrad, newcoln, mask=use_circle, 
                                    fill_value=np.nan))
    newcoln =f'{KRON_MATCH_BAND}_PSFFRAC_REF_AUTO_APER{str_aper}'
    maincat.add_column(Column(psffrac_ref_auto, newcoln))
    newcoln =f'{KRON_MATCH_BAND}_FLUX_REFTOTAL_APER{str_aper}'
    # maincat.add_column(Column(f_ref_total, newcoln))
    maincat.add_column(MaskedColumn(f_ref_total, newcoln, mask=~np.isfinite(maincat[f'{KRON_MATCH_BAND}_RELWHT']),
                                    fill_value=np.nan))
    newcoln =f'{KRON_MATCH_BAND}_FLUXERR_REFTOTAL_MINDIAM{str_aper}'
    maincat.add_column(Column(sig_ref_total, newcoln))

    for filter in USE_FILTERS:            
        f_aper = maincat[f'{filter}_FLUX_APER{str_aper}{mask_aper}']
        f_total = flux_total(f_aper, tot_corr)  # f_aper * tot_corr
        wht = maincat[f'{filter}_SRC_MEDWHT']
        # medwht = maincat[f'{filter}_MED_WHT']

        # get the flux uncertainty in the aperture for this band
        sig_aper = sigma_aper(filter, wht, apersize)
        sig_aper[np.isnan(f_aper)] = np.nan
        f_aper[np.isnan(sig_aper)] = np.nan
        f_total[np.isnan(sig_aper) | np.isnan(f_aper)] = np.nan
        # sig_aper = np.ma.array(sig_aper, mask=np.isnan(f_aper), fill_value=np.nan)
        # f_aper = np.ma.array(f_aper, mask=np.isnan(sig_aper), fill_value=np.nan)
        # f_total = np.ma.array(f_total, mask=np.isnan(sig_aper) | np.isnan(f_aper),
        #                       fill_value=np.nan)
        # do again for each aperture
        sig_total = sigma_total(sig_aper, tot_corr)
        # sig_total = sigma_total(np.where(np.isnan(f_aper), np.nan, sig_aper), tot_corr)
        # sig_full = sigma_full(sig_total, sig_ref_total, sig_total_ref)

        # add new columns
        newcoln = f'{filter}_FLUX_APER{str_aper}_COLOR'
        # maincat.add_column(MaskedColumn(f_aper, newcoln, mask=np.isnan(sig_aper),
        #                                 fill_value=np.nan))
        maincat.add_column(Column(f_aper, newcoln))
        newcoln =f'{filter}_FLUXERR_APER{str_aper}_COLOR'
        # maincat.add_column(MaskedColumn(sig_aper, newcoln, mask=np.isnan(f_aper),
        #                                 fill_value=np.nan))
        maincat.add_column(Column(sig_aper, newcoln))
        newcoln = f'{filter}_FLUX_APER{str_aper}_TOTAL'
        # maincat.add_column(MaskedColumn(f_total, newcoln, mask=np.isnan(sig_aper) | np.isnan(f_aper), 
        #                                 fill_value=np.nan))
        maincat.add_column(Column(f_total, newcoln))
        newcoln = f'{filter}_FLUXERR_APER{str_aper}_TOTAL'
        # maincat.add_column(MaskedColumn(sig_total, newcoln, mask=np.isnan(sig_aper) | np.isnan(f_aper),
        #                                 fill_value=np.nan))
        maincat.add_column(Column(sig_total, newcoln))

        # newcoln =f'{filter}_FLUXERR_APER{str_aper}_FULL'
        # maincat.add_column(Column(sig_full, newcoln))

# ADD SFD maps (2011 scales by 0.86, which is default. otherwise use scaling=1.0)
m = sfdmap.SFDMap(DIR_SFD)
ebmv = m.ebv(maincat['RA'], maincat['DEC'])
maincat.add_column(Column(ebmv, name='EBV'), 1+np.where(np.array(maincat.colnames) == 'DEC')[0][0])

if APPLY_MWDUST == 'MEDIAN':
    Av = np.median(ebmv)*3.1
elif APPLY_MWDUST == 'VAR':
    Av = 3.1 * ebmv

# Perform a MW correction (add new columns to the master)
if APPLY_MWDUST is not None:
    from eazy.filters import FilterFile
    from eazy.param import TranslateFile
    # Symlink templates & filters from the eazy-code repository
    import eazy
    from eazy.utils import path_to_eazy_data
    envpath = os.getenv('EAZYCODE')
    if envpath is None:
        envpath = os.path.join(path_to_eazy_data(), 'eazy-photoz')
    print('EAZYCODE = '+envpath)
    try:
        eazy.symlink_eazy_inputs()
    except:
        Warning('Could not add symlinks...might be OK.')

    try:
        tr = TranslateFile(os.path.join(PATH_CONFIG, TRANSLATE_FNAME))
    except:
        print(f'WARNING: Cannot load config translate file ({TRANSLATE_FNAME}). Using default!')
        from webb_tools import PIVOT_TRANSLATE
        tr = TranslateFile(PIVOT_TRANSLATE)
    res = FilterFile()
    
    filter_pwav = OrderedDict()
    print('Building directory of pivot wavelengths')
    for filter in FILTERS:
        filter_pwav[filter] = np.nan # ensures the order: atten_factor below is matched to FILTERS by position
        for tryfilt in tr.trans:
            if 'F' not in tr.trans[tryfilt]:
                continue
            if tryfilt.endswith(filter):
                num = int(tr.trans[tryfilt][1:])
                filter_pwav[filter] = res[num].pivot
                print(filter, tryfilt, filter_pwav[filter])
                break

    atten_mag = extinction.fm07(np.array(list(filter_pwav.values())), Av) # atten_mag in magnitudes from Fitzpatrick + Massa 2007
    atten_factor = 10** (-0.4 * atten_mag) # corresponds in order to FILTERS
    for i, filter in enumerate(FILTERS):
        if np.isnan(atten_factor[i]):
            print('No associated filter found in "Extinction": check eazy translate file (TRANSLATE_FNAME in config)')
        print(f'{filter} ::  {atten_factor[i]:2.5f}x or {atten_mag[i]:2.5f} AB')
    print('Applying Milky Way Attenuation correction (FM+07)')
    for coln in maincat.colnames:
        if 'RADIUS' in coln:
            continue
        filtname = coln.split('_')[0]
        if filtname in FILTERS:
            if 'FLUX' in coln:
                maincat[coln] /= atten_factor[np.array(FILTERS) == filtname][0]

            elif 'MAG' in coln:
                maincat[coln] -= atten_mag[np.array(FILTERS) == filtname][0]


SEL_STAR = np.zeros(len(maincat),dtype=bool)

# Save specific flux ratios to catalog
if FLUX_RATIO_USE:
    str_aperrat = f'{str(FLUX_RATIO_APERSIZE[0]).replace(".", "_")}-{str(FLUX_RATIO_APERSIZE[1]).replace(".", "_")}'
    for filtR in FLUX_RATIO_FILTS:
        flux_rats = maincat_unmatched[f'{filtR}_FLUX_APER{str(FLUX_RATIO_APERSIZE[0]).replace(".", "_")}{mask_aper}']  \
                        / maincat_unmatched[f'{filtR}_FLUX_APER{str(FLUX_RATIO_APERSIZE[1]).replace(".", "_")}{mask_aper}']
        
        newcoln = f'{filtR}_FLUX_RATIO_APER{str_aperrat}'
        maincat.add_column(Column(flux_rats, newcoln))

# Select in F160W
if PS_HST_USE:
    str_aper = str(PS_HST_APERSIZE).replace('.', '_')
    mag_hst = TARGET_ZP - 2.5*np.log10(maincat[f'{PS_HST_FILT}_FLUX_APER{str_aper}{mask_aper}'])
    size_hst = maincat_unmatched[f'{PS_HST_FILT}_FLUX_APER{str(PS_HST_FLUXRATIO[0]).replace(".", "_")}{mask_aper}']  \
                    / maincat_unmatched[f'{PS_HST_FILT}_FLUX_APER{str(PS_HST_FLUXRATIO[1]).replace(".", "_")}{mask_aper}']

    SEL_HST = (size_hst > PS_HST_FLUXRATIO_RANGE[0]) & (size_hst < PS_HST_FLUXRATIO_RANGE[1]) & (mag_hst < PS_HST_MAGLIMIT)
    print(f'Flagged {np.sum(SEL_HST)} objects as point-like (stars) from {PS_HST_FILT}')
    maincat.add_column(Column(SEL_HST.astype(int), name='star_hst_flag'))
    fsize_hst = maincat[f'{PS_HST_FILT}_FLUX_RADIUS_FRAC0_5{mask}'] * PIXEL_SCALE
    SEL_STAR |= SEL_HST

# star-galaxy flag
# Select from Webb band
if PS_WEBB_USE:
    str_aper = str(PS_WEBB_APERSIZE).replace('.', '_')
    mag = TARGET_ZP - 2.5*np.log10(maincat[f'{PS_WEBB_FILT}_FLUX_APER{str_aper}{mask_aper}'])
    size = maincat_unmatched[f'{PS_WEBB_FILT}_FLUX_APER{str(PS_WEBB_FLUXRATIO[0]).replace(".", "_")}{mask_aper}']  \
                    / maincat_unmatched[f'{PS_WEBB_FILT}_FLUX_APER{str(PS_WEBB_FLUXRATIO[1]).replace(".", "_")}{mask_aper}']
    SEL_WEBB = (size > PS_WEBB_FLUXRATIO_RANGE[0]) & (size < PS_WEBB_FLUXRATIO_RANGE[1]) & (mag < PS_WEBB_MAGLIMIT)
    print(f'Flagged {np.sum(SEL_WEBB)} objects as point-like (stars) from {PS_WEBB_FILT}')
    maincat.add_column(Column(SEL_WEBB.astype(int), name='star_webb_flag'))
    fsize = maincat[f'{PS_WEBB_FILT}_FLUX_RADIUS_FRAC0_5{mask}'] * PIXEL_SCALE
    SEL_STAR |= SEL_WEBB

# external stars
if EXTERNALSTARS_USE:
    SEL_EXTERNALSTARS = np.zeros(len(maincat), dtype=bool)
    tab_badobj = Table.read(FN_EXTERNALSTARS)
    mCATALOG_badobj, mtab_badobj = crossmatch(maincat, tab_badobj, [EXTERNALSTARS_XMATCH_RADIUS], plot=True)
    SEL_EXTERNALSTARS = np.isin(maincat['ID'], mCATALOG_badobj['ID'])
    print(f'Flagged {np.sum(SEL_EXTERNALSTARS)} objects as bad from the external star table')
    maincat.add_column(Column(SEL_EXTERNALSTARS.astype(int), name='external_stars_flag'))
    SEL_STAR |= SEL_EXTERNALSTARS

# Auto stars from PSF catalogs
if AUTOSTAR_USE:
    starcat = Table([])
    for filt in AUTOSTAR_BANDS:
        print(filt)
        # find_stars now writes '{filt}_star_cat.fits'; runs made before aperpy-2 wrote '<image name>_star_cat.fits'.
        # Prefer the new name, fall back to the old one; exact band token ('f606w' must not match 'f606wu')
        diagdir = os.path.join(DIR_PSFS, '../diagnostics/')
        hits = glob.glob(os.path.join(diagdir, f'{filt}_star_cat.fits'))
        if not hits:
            hits = glob.glob(os.path.join(diagdir, f'*_{filt}_*star_cat.fits'))
        if len(hits) != 1:
            sys.exit(f'ERROR :: expected exactly one PSF star catalog for {filt}, found {len(hits)}: {hits}')
        startab = Table.read(hits[0])
        mCATALOG_autostar, mtab_autostar = crossmatch(maincat, startab, [AUTOSTAR_XMATCH_RADIUS], plot=True)
        SEL_AUTOSTAR_FILTER = np.isin(maincat['ID'], mCATALOG_autostar['ID'])
        if filt == AUTOSTAR_BANDS[0]:
            maincat.add_column(Column(SEL_AUTOSTAR_FILTER.astype(int), name='auto_nstars'))
        else:
            maincat['auto_nstars'] += SEL_AUTOSTAR_FILTER.astype(int)
    SEL_AUTOSTAR = np.asarray(maincat['auto_nstars']) >= AUTOSTAR_NFILT # count over all bands, not the last band
    maincat.add_column(Column(SEL_AUTOSTAR.astype(int), name='auto_stars_flag'))
    print(f'Flagged {np.sum(SEL_AUTOSTAR)} objects as stars from combined star table')
    SEL_STAR |= SEL_AUTOSTAR

# GAIA selection
if GAIA_USE:
    fn_gaia = os.path.join(DIR_OUTPUT, 'gaia.fits')
    if os.path.exists(fn_gaia):
        tab_gaia = Table.read(fn_gaia)
    else:
        from astroquery.gaia import Gaia
        Gaia.ROW_LIMIT = GAIA_ROW_LIMIT  # Ensure the default row limit.
        cra, cdec = np.mean(RA_RANGE)*u.deg, np.mean(DEC_RANGE)*u.deg
        coord = SkyCoord(ra=cra, dec=cdec, unit=(u.degree, u.degree), frame='icrs')
        radius = u.Quantity(np.hypot((RA_RANGE[1]-RA_RANGE[0])/2, (DEC_RANGE[1]-DEC_RANGE[0])/2), u.deg)
        j = Gaia.cone_search_async(coord, radius=radius)
        gaia = j.get_results()
        # gaia.pprint()
        tab_gaia = Table(gaia)['solution_id', 'source_id', 'ra', 'dec', 'ref_epoch', 
                               'pmra', 'pmdec', 'phot_g_mean_mag']
        tab_gaia.write(os.path.join(DIR_OUTPUT, 'gaia.fits'), format='fits', overwrite=True)

    from webb_tools import crossmatch
    mCATALOG_gaia, mtab_gaia = crossmatch(maincat, tab_gaia, [GAIA_XMATCH_RADIUS,])
    has_pm = np.hypot(mtab_gaia['pmra'], mtab_gaia['pmdec']) > 0
    SEL_GAIA = np.isin(maincat['ID'], mCATALOG_gaia['ID'][has_pm])
    print(f'Flagged {np.sum(SEL_GAIA)} objects as point-like (stars) from GAIA')
    maincat.add_column(Column(SEL_GAIA.astype(int), name='star_gaia_flag'))
    SEL_STAR |= SEL_GAIA

# Select by WEBB weight saturation (for stars AND bad pixels)
if BADWHT_USE:
    weightmap = fits.getdata(FN_BADWHT) # this is lazy, but OK.
    str_aper = str(SATURATEDSTAR_APERSIZE).replace('.', '_')
    mag_sat = TARGET_ZP - 2.5*np.log10(maincat[f'{SATURATEDSTAR_FILT}_FLUX_APER{str_aper}{mask_aper}'])
    SEL_BADWHT = (weightmap[maincat['y'].astype(int).value, maincat['x'].astype(int).value] == 1)
    sw_wht = maincat[f'{SATURATEDSTAR_FILT}_SRC_MEDWHT'].copy()
    sw_wht[np.isnan(sw_wht)] = 0
    SEL_BADWHT[sw_wht <= 0] = 0
    maincat.add_column(Column(SEL_BADWHT.astype(int), name='bad_wht_flag'))
    SEL_SATSTAR = SEL_BADWHT & (mag_sat < SATURATEDSTAR_MAGLIMIT)
    maincat.add_column(Column(SEL_SATSTAR.astype(int), name='saturated_star_flag'))
    print(f'Flagged {np.sum(SEL_SATSTAR)} objects as saturated bright sources (stars) from {FN_BADWHT}')
    SEL_STAR |= SEL_BADWHT

# Stars shouldn't also be artifacts (or artifacts be classed as stars)
maincat.add_column(Column(np.zeros(len(maincat)).astype(int), name='combined_artifact_flag'))
# artifacts near saturated objects
if ANBP_USE:
    DETIMG_NAME = f'{DET_NICKNAME}_{DET_TYPE}/{DET_NICKNAME}_{DET_TYPE}.fits'
    if IS_COMPRESSED:
        DETIMG_NAME +='.gz'
    from astropy.wcs import WCS
    wcs = WCS(fits.getheader(os.path.join(DIR_CATALOGS, DETIMG_NAME)))
    det_img = fits.getdata(os.path.join(DIR_CATALOGS, DETIMG_NAME))
    badmap = np.where((det_img == 0)|(~np.isfinite(det_img)), 1, 0)
    from scipy.ndimage import label, center_of_mass
    labels, __ = label(badmap)
    ulabels, npix = np.unique(labels, return_counts=True)
    ulabels = ulabels[(npix<ANBP_MAX_NPIX) & (npix>ANBP_MIN_NPIX)]
    npix = npix[(npix<ANBP_MAX_NPIX) & (npix>ANBP_MIN_NPIX)] # gets rid of anything too big (e.g. background)
    coms = np.array(center_of_mass(badmap.T, labels.T, ulabels))
    tab = Table([ulabels, npix], names=['label', 'npix'])
    coords = wcs.all_pix2world(coms, 0) # center_of_mass is 0-indexed, like sep
    tab['ra'] = coords.T[0]
    tab['dec'] = coords.T[1]
    from webb_tools import crossmatch
    mCATALOG_anbp, mtab_anbp = crossmatch(maincat, tab, [ANBP_XMATCH_RADIUS,])
    # tab.write('labels_table.fits', format='fits')
    SEL_ANBP = np.isin(maincat['ID'], mCATALOG_anbp['ID'])
    maincat.add_column(Column(SEL_ANBP.astype(int), name='artifacts_near_badpixels_flag'))
    maincat['combined_artifact_flag'][SEL_ANBP] = 1
    print(f'Flagged {np.sum(SEL_ANBP)} objects as being artifacts near saturated pixels (stars) or edges')
    del det_img, labels, badmap

SEL_GEN = np.copy(SEL_STAR)
if ANBP_USE:
    SEL_GEN |= SEL_ANBP


# LW bad pixel flag
if BP_USE:
    str_aper = str(BP_APERSIZE).replace('.', '_')
    BP_FILT_SEL = BP_FILT[DET_NICKNAME.split('_')[0]]
    # BP_FILT_SEL = 'f410m'
    mag_bp = TARGET_ZP - 2.5*np.log10(maincat[f'{BP_FILT_SEL}_FLUX_APER{str_aper}{mask_aper}'])
    size_bp = maincat_unmatched[f'{BP_FILT_SEL}_FLUX_APER{str(BP_FLUXRATIO[0]).replace(".", "_")}{mask_aper}']  \
                    / maincat_unmatched[f'{BP_FILT_SEL}_FLUX_APER{str(BP_FLUXRATIO[1]).replace(".", "_")}{mask_aper}']
    SEL_LWBADPIXEL = (size_bp > BP_FLUXRATIO_RANGE[0]) & (size_bp < BP_FLUXRATIO_RANGE[1])
    SEL_LWBADPIXEL &= (mag_bp < BP_MAGLIMIT)
    print(f'Flagged {np.sum(SEL_LWBADPIXEL)} objects as bad pixels via flux ratios')
    maincat.add_column(Column(SEL_LWBADPIXEL.astype(int), name='bad_pixel_lw_flag'))
    maincat['combined_artifact_flag'][SEL_LWBADPIXEL] = 1
    # SEL_BADPIX = SEL_LWBADPIXEL | SEL_BADWHT
    SEL_GEN |= SEL_LWBADPIXEL

# SNR bad pixel flag
if SB_USE:
    str_aper = str(SB_APERSIZE).replace('.', '_')
    N_SNLIM = np.zeros(len(maincat), dtype=int)
    for bpfilt in FILTERS:
        snr_bp = maincat[f'{bpfilt}_FLUX_APER{str_aper}_COLOR'] / \
                 maincat[f'{bpfilt}_FLUXERR_APER{str_aper}_COLOR'] 
        N_SNLIM += ((snr_bp > SB_SN_LIMIT) & np.isfinite(snr_bp)).astype(int)
    SEL_SINGLEBAND = (N_SNLIM == 1)
    print(f'Flagged {np.sum(SEL_SINGLEBAND)} objects as single band sources')
    maincat.add_column(Column(SEL_SINGLEBAND.astype(int), name='single_band_flag'))
    if SB_USE_PHOT:
        maincat['combined_artifact_flag'][SEL_SINGLEBAND] = 1
        SEL_GEN |= SEL_SINGLEBAND

# diagnostic plot
if PS_WEBB_USE or PS_HST_USE or BP_USE:
    fig, axes = plt.subplots(ncols=4, figsize=(20, 5))
    plot_elts = []
    if PS_WEBB_USE:
        axes[0].text(16, 0.8, f'{PS_WEBB_FILT}-selected stars', fontsize=15, color='royalblue')
        axes[0].hlines(PS_WEBB_FLUXRATIO_RANGE[0], 0, PS_WEBB_MAGLIMIT, alpha=0.5, color='royalblue')
        axes[0].hlines(PS_WEBB_FLUXRATIO_RANGE[1], 0, PS_WEBB_MAGLIMIT, alpha=0.5, color='royalblue')
        axes[0].vlines(PS_WEBB_MAGLIMIT, PS_WEBB_FLUXRATIO_RANGE[0], PS_WEBB_FLUXRATIO_RANGE[1], alpha=0.5, color='royalblue')
        axes[0].scatter(mag, size, s=3, alpha=0.2, c='grey')
        axes[0].invert_yaxis()
        axes[0].set(xlim=(15.2, 30.2), ylim=(0, 5), ylabel=(f'$\\mathcal{{F}}~({PS_WEBB_FLUXRATIO[0]} / {PS_WEBB_FLUXRATIO[1]})$'), xlabel=f'${PS_WEBB_FILT}$ Mag (AB)')
        plot_elts.append((SEL_WEBB, 'royalblue', None))

    if PS_HST_USE:
        axes[1].text(16, 0.8, f'{PS_HST_FILT}-selected stars', fontsize=15, color='orange')
        axes[1].hlines(PS_HST_FLUXRATIO_RANGE[0], 0, PS_HST_MAGLIMIT, alpha=0.5, color='orange')
        axes[1].hlines(PS_HST_FLUXRATIO_RANGE[1], 0, PS_HST_MAGLIMIT, alpha=0.5, color='orange')
        axes[1].vlines(PS_HST_MAGLIMIT, PS_HST_FLUXRATIO_RANGE[0], PS_HST_FLUXRATIO_RANGE[1], alpha=0.5, color='orange')
        axes[1].scatter(mag_hst, size_hst, s=3, alpha=0.2, c='grey')
        axes[1].invert_yaxis()
        axes[1].set(xlim=(15.2, 30.2), ylim=(0, 5), xlabel=f'${PS_HST_FILT}$ Mag (AB)', ylabel=(f'$\\mathcal{{F}}~({PS_HST_FLUXRATIO[0]} / {PS_HST_FLUXRATIO[1]})$'))
        plot_elts.append((SEL_HST, 'orange', None))

    if GAIA_USE:
        plot_elts.append((SEL_GAIA, 'green', 'GAIA stars'))

    if EXTERNALSTARS_USE:
        plot_elts.append((SEL_EXTERNALSTARS, 'purple', 'External stars'))

    if BADWHT_USE: # plz don't use this.
        plot_elts.append((SEL_SATSTAR, 'pink', f'{SATURATEDSTAR_FILT} saturated stars'))

    if AUTOSTAR_USE:
        plot_elts.append((SEL_AUTOSTAR, 'gold', f'Automatically-selected stars'))

    if BP_USE:
        if PS_WEBB_USE:
            axes[0].scatter(mag[SEL_LWBADPIXEL], size[SEL_LWBADPIXEL], s=12, alpha=0.8, c='firebrick', label='Bad LW pixel')
            axes[2].scatter(mag, fsize, s=3, alpha=0.2, c='grey')
            axes[2].scatter(mag[SEL_LWBADPIXEL], fsize[SEL_LWBADPIXEL], s=12, alpha=0.8, c='firebrick', label='Bad LW pixel')
            axes[2].invert_yaxis()
            axes[2].set(xlim=(15.2, 32), ylim=(0, 0.4), ylabel=(f'${PS_WEBB_FILT}$ Flux Radius (arcsec)'), xlabel=f'${PS_WEBB_FILT}$ Mag (AB)')
        
        if PS_HST_USE:
            axes[1].scatter(mag_hst[SEL_LWBADPIXEL], size_hst[SEL_LWBADPIXEL], s=12, alpha=0.8, c='firebrick')
            axes[2].scatter(mag_hst, fsize_hst, s=3, alpha=0.2, c='grey')
            axes[2].scatter(mag_hst[SEL_LWBADPIXEL], fsize_hst[SEL_LWBADPIXEL], s=12, alpha=0.8, c='firebrick', label='Bad LW pixel')
            axes[2].invert_yaxis()
            axes[2].set(xlim=(15.2, 32), ylim=(0, 0.4), ylabel=(f'${PS_HST_FILT}$ Flux Radius (arcsec)'), xlabel=f'${PS_HST_FILT}$ Mag (AB)')
        
        axes[3].text(17, 1.13, 'Bad Pixels in LW bands', fontsize=15, color='firebrick')
        axes[3].hlines(BP_FLUXRATIO_RANGE[0], 0, BP_MAGLIMIT, alpha=0.5, color='firebrick')
        axes[3].hlines(BP_FLUXRATIO_RANGE[1], 0, BP_MAGLIMIT, alpha=0.5, color='firebrick')
        axes[3].vlines(BP_MAGLIMIT, BP_FLUXRATIO_RANGE[0], BP_FLUXRATIO_RANGE[1], alpha=0.5, color='firebrick')

        axes[3].scatter(mag_bp, size_bp, s=3, alpha=0.2, c='grey')

        axes[3].scatter(mag_bp[SEL_LWBADPIXEL], size_bp[SEL_LWBADPIXEL], s=12, alpha=0.8, c='firebrick')
        axes[3].invert_yaxis()
        axes[3].set(xlim=(15.2, 30.2), ylim=(0, 2), ylabel=(f'$\\mathcal{{F}}~({BP_FLUXRATIO[0]} / {BP_FLUXRATIO[1]})$'), xlabel=f'${BP_FILT_SEL}$ Mag (AB)')


    for stars, color, label in plot_elts:
        if PS_WEBB_USE:
            axes[0].scatter(mag[stars], size[stars], s=12, alpha=1, c=color, label=label)
        if PS_HST_USE:
            axes[1].scatter(mag_hst[stars], size_hst[stars], s=12, alpha=1, c=color)
        if BP_USE:
            if PS_WEBB_USE:
                axes[2].scatter(mag[stars], fsize[stars], s=12, alpha=1, c=color)
            if PS_HST_USE:
                axes[2].scatter(mag_hst[stars], fsize_hst[stars], s=12, alpha=1, c=color)
            axes[3].scatter(mag_bp[stars], size_bp[stars], s=12, alpha=1, c=color)
        if AUTOSTAR_USE:
            if PS_WEBB_USE:
                axes[2].scatter(mag[stars], fsize[stars], s=12, alpha=1, c=color)
            if PS_HST_USE:
                axes[2].scatter(mag_hst[stars], fsize_hst[stars], s=12, alpha=1, c=color)
            if BP_USE:
                axes[3].scatter(mag_bp[stars], size_bp[stars], s=12, alpha=1, c=color)

    axes[0].legend(loc='upper left', ncol=1, fontsize=11, markerscale=1.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FULLDIR_CATALOGS, f'figures/{DET_NICKNAME}_K{KERNEL}_star_id.png'))

# user supplied bad objects
if BADOBJECT_USE:
    SEL_BADOBJECT = np.zeros(len(maincat), dtype=bool)
    id_badobjects = np.load(PATH_BADOBJECT, allow_pickle=True).getitem()
    SEL_BADOBJECT = np.isin(maincat['ID'], id_badobjects)
    print(f'Flagged {np.sum(SEL_BADOBJECT)} objects as bad based on user-supplied ID')
    print(f'   based on file {PATH_BADOBJECT}')
    maincat.add_column(Column(SEL_BADOBJECT.astype(int), name='badobject_flag'))
    maincat['combined_artifact_flag'][SEL_BADOBJECT] = 1
    SEL_GEN |= SEL_BADOBJECT

# masked stuff
if REGMASK_USE:
    if FN_REGMASK == 'AUTO':
        if not GAIA_USE:
            raise FileNotFoundError('FN_REGMASK == AUTO requires USE_GAIA == True. Check config.')
        if 'phot_g_mean_mag' not in tab_gaia.colnames:
            raise KeyError('phot_g_mean_mag column not in Gaia table. Delete gaia.fits and rerun.')

        DIR_MASKS = os.path.join(DIR_OUTPUT, 'star_masks/')
        os.makedirs(DIR_MASKS, exist_ok=True)

        def find_one_fits(pattern):
            # exact band token in the pattern ('f606w' must not match 'f606wu'); skip backups such as '.fits.gz.og'
            hits = [h for h in glob.glob(pattern) if h.endswith(('.fits', '.fits.gz'))]
            if len(hits) != 1:
                sys.exit(f'ERROR :: expected exactly one file for {pattern}, found {len(hits)}: {hits}')
            return hits[0]

        from regions import CircleSkyRegion, Regions
        tab_gaia = tab_gaia[tab_gaia['phot_g_mean_mag']<19]
        detcoords = SkyCoord(tab_gaia['ra'], tab_gaia['dec'])
        gaiaregs = []
        for coord, obj in zip(detcoords, tab_gaia):
            gaiaregs.append(CircleSkyRegion(coord, 5*u.arcsec, visual={'color':'red'}, 
                            meta={'text':f'{obj['phot_g_mean_mag']:.2f}; {obj['pmra']:.1f}; {obj['pmdec']:.1f}'}))

        gaiareg = Regions(gaiaregs)
        gaiareg.write(os.path.join(DIR_MASKS, 'gaia.reg'), overwrite=True, format='ds9')
        
        from webb_tools import build_star_mask

        STARMASK_NAME = os.path.join(DIR_MASKS, f"{PROJECT}_{VERSION}")
        
        for pfilt in FILTERS:  
            fn_mask = f'{STARMASK_NAME}_{pfilt}_starmask_dilated.fits.gz'
            if pfilt in FILTERS_TO_SKIP:
                continue

            if not os.path.exists(fn_mask) or OVERWRITE: 

                DIR_PHOTWHT = DIR_IMAGES
                if SKYEXT == '':
                    DIR_PHOTSCI = DIR_IMAGES
                else:
                    DIR_PHOTSCI = DIR_OUTPUT

                PATH_PHOTSCI = find_one_fits(os.path.join(DIR_PHOTSCI, f'*_{pfilt}_*sci{SKYEXT}.fits*'))
                PATH_PHOTWHT = find_one_fits(os.path.join(DIR_PHOTWHT, f'*_{pfilt}_*wht.fits*'))

                try:
                    wcs_table = glob.glob(os.path.join(DIR_IMAGES, f'*{pfilt}*wcs.csv'))[0]
                except:
                    raise FileNotFoundError(f'{pfilt.upper()} WCS table does not exist. Check DJA.')
                build_star_mask(PATH_PHOTSCI, PATH_PHOTWHT, tab_gaia, wcs_table, STARMASK_NAME)
            
            star_mask = fits.getdata(fn_mask)
            
            SEL_CONTAM = star_mask[np.round(maincat['y']).astype(int), 
                                   np.round(maincat['x']).astype(int)] == 1
            del star_mask
            
            print(f'{sum(SEL_CONTAM)} sources masked for star contamination in {pfilt.upper()}')

            for apersize in PHOT_APER:
                str_aper = str(apersize).replace('.', '_')
                # maincat[f'{pfilt}_FLUX_APER{str_aper}_TOTAL'].mask |= SEL_CONTAM
                # maincat[f'{pfilt}_FLUXERR_APER{str_aper}_TOTAL'].mask |= SEL_CONTAM\
                # fcol = f'{pfilt}_FLUX_APER{str_aper}_TOTAL'
                # ecol = f'{pfilt}_FLUXERR_APER{str_aper}_TOTAL'
                for fcol, ecol in zip([f'{pfilt}_FLUX_APER{str_aper}_TOTAL', f'{pfilt}_FLUX_APER{str_aper}_COLOR'],
                                      [f'{pfilt}_FLUXERR_APER{str_aper}_TOTAL', f'{pfilt}_FLUXERR_APER{str_aper}_COLOR']):
                    # NaN in the data as well as the mask: later steps test np.isfinite on the data, not the mask
                    for col in (fcol, ecol):
                        data = np.where(SEL_CONTAM, np.nan, np.ma.getdata(maincat[col]))
                        maincat[col] = MaskedColumn(data, mask=SEL_CONTAM | np.ma.getmaskarray(maincat[col]), fill_value=np.nan)

    else:
        from regions import Regions
        regs = Regions.read(FN_REGMASK)
        SEL_REGMASK = np.zeros(len(maincat), dtype=bool)
        catcoords = SkyCoord(maincat['RA'], maincat['DEC'])
        DETIMG_NAME = f'{DET_NICKNAME}_{DET_TYPE}/{DET_NICKNAME}_{DET_TYPE}.fits'
        if IS_COMPRESSED:
            DETIMG_NAME +='.gz'
        from astropy.wcs import WCS
        wcs = WCS(fits.getheader(os.path.join(DIR_CATALOGS, DETIMG_NAME)))
        for reg in regs:
            SEL_REGMASK |= reg.contains(catcoords, wcs=wcs)
        print(f'Flagged {np.sum(SEL_REGMASK)} objects in masked regions')
        maincat['combined_artifact_flag'][SEL_REGMASK] = 1 # this one is more debatable since bright stars will get caught.
        SEL_GEN |= SEL_REGMASK

# extra bad flag (e.g. bCG)
if EXTRABAD_USE:
    SEL_EXTRABAD = np.zeros(len(maincat), dtype=bool)
    tab_badobj = Table.read(FN_EXTRABAD)
    mCATALOG_badobj, mtab_badobj = crossmatch(maincat, tab_badobj, [EXTRABAD_XMATCH_RADIUS], plot=True)
    SEL_EXTRABAD = np.isin(maincat['ID'], mCATALOG_badobj['ID'])
    print(f'Flagged {np.sum(SEL_EXTRABAD)} objects as bad from the extra table ({EXTRABAD_LABEL})')
    maincat.add_column(Column(SEL_EXTRABAD.astype(int), name='extrabad_flag'))
    maincat['combined_artifact_flag'][SEL_EXTRABAD] = 1
    SEL_GEN |= SEL_EXTRABAD


SEL_STAR &= maincat['combined_artifact_flag'] == 0
print(f'Flagged {np.sum(SEL_STAR)} total objects as stars ({np.sum(SEL_STAR)/len(SEL_STAR)*100:2.2f}%)')
maincat.add_column(Column(SEL_STAR.astype(int), name='star_flag'))

if USE_CLEANED and FLAG_CLEANED:
    SEL_CLEAN = maincat['FLAG_CLEAN'] == 1
    SEL_GEN |= SEL_CLEAN

for apersize in PHOT_APER:
    print(f'\nFlagging in {apersize} arcsec apertures:')
    SEL_GEN_APER = np.copy(SEL_GEN)

    # low-snr flag
    # for coln in maincat.colnames: print(coln)
    str_aper = str(apersize).replace('.', '_')
    snr_ref = maincat[f'{KRON_MATCH_BAND}_FLUX_APER{str_aper}_COLOR'] / maincat[f'{KRON_MATCH_BAND}_FLUXERR_APER{str_aper}_COLOR']
    snr_ref[maincat[f'{KRON_MATCH_BAND}_FLUXERR_APER{str_aper}_COLOR']<=0] = -1
    SEL_LOWSNR = (snr_ref < 3) | np.isnan(maincat[f'{KRON_MATCH_BAND}_RELWHT'])
    print(f'Flagged {np.sum(SEL_LOWSNR)} objects as having low SNR < 3')
    maincat.add_column(Column(SEL_LOWSNR.astype(int), name=f'lowsnr_flag{str_aper}'))


    # coverage flags for chosen filters
    if COVERAGE_USE:
        N_COV = np.zeros(len(maincat), dtype=int)
        for filt in COV_FILTS:
            N_COV += np.isfinite(maincat[f'{filt}_FLUX_APER{str_aper}_COLOR']).astype(int)
        SEL_COV = (N_COV < COV_NBAND)
        print(f'Flagged {np.sum(SEL_COV)} objects as missing {COV_NAME.upper()} coverage')
        maincat.add_column(Column((~SEL_COV).astype(int), name=f'{COV_NAME}_coverage_flag{str_aper}'))
        if COV_USE_PHOT:
            SEL_GEN_APER |= SEL_COV

    if COVERAGE2_USE:
        N_COV2 = np.zeros(len(maincat), dtype=int)
        for filt in COV2_FILTS:
            N_COV2 += np.isfinite(maincat[f'{filt}_FLUX_APER{str_aper}_COLOR']).astype(int)
        SEL_COV2 = (N_COV2 < COV2_NBAND)
        print(f'Flagged {np.sum(SEL_COV2)} objects as missing {COV2_NAME.upper()} coverage')
        maincat.add_column(Column((~SEL_COV2).astype(int), name=f'{COV2_NAME}_coverage_flag{str_aper}'))
        if COV2_USE_PHOT:
            SEL_GEN_APER |= SEL_COV2

    # report number of bands for chosen filters
    if NBANDS_USE:
        NBANDS = np.zeros(len(maincat), dtype=int)
        if NBANDS_FILTS == None:
            NBANDS_FILTS_USE = FILTERS
            NBANDS_NAME_str = ''
        else:
            NBANDS_FILTS_USE = NBANDS_FILTS
            NBANDS_NAME_str = f'_{NBANDS_NAME}'.lower()
        for filt in NBANDS_FILTS_USE:
            try:
                NBANDS += np.isfinite(maincat[f'{filt.lower()}_FLUX_APER{str_aper}{mask_aper}']).astype(int)
            except KeyError:
                continue
        maincat.add_column(Column(NBANDS.astype(int), name=f'n_bands{NBANDS_NAME_str}{str_aper}'))

    # report number of bands for chosen filters
    if NBANDS2_USE:
        NBANDS2 = np.zeros(len(maincat), dtype=int)
        if NBANDS2_FILTS == None:
            NBANDS2_FILTS_USE = FILTERS
            NBANDS2_NAME_str = ''
        else:
            NBANDS2_FILTS_USE = NBANDS2_FILTS
            NBANDS2_NAME_str = f'_{NBANDS2_NAME}'.lower()
        for filt in NBANDS2_FILTS_USE:
            try:
                NBANDS2 += np.isfinite(maincat[f'{filt.lower()}_FLUX_APER{str_aper}{mask_aper}']).astype(int)
            except KeyError:
                continue
        maincat.add_column(Column(NBANDS2.astype(int), name=f'n_bands{NBANDS2_NAME_str}{str_aper}'))

    
    # use flag (minimum SNR cut + not a star)
    use_phot = np.zeros(len(maincat)).astype(int)
    use_phot[~SEL_LOWSNR] = 1
    use_phot[SEL_GEN_APER] = 0
    print(f'Flagged {np.sum(use_phot)} objects as reliable ({np.sum(use_phot)/len(use_phot)*100:2.1f}%)')
    maincat.add_column(Column(use_phot, name=f'use_phot{str_aper}'))
    # use 1 only


# z-spec
if ZSPEC is not None:
    ztable = Table.read(ZSPEC)
    conf_constraint = np.ones(len(ztable), dtype=bool)
    if ZCONF is not None:
        conf_constraint = np.isin(ztable[ZCONF[0]], np.array(ZCONF[1]))
    ztable = ztable[conf_constraint & (ztable[ZDEC] >= -90.) & (ztable[ZDEC] <= 90.)]
    zcoords = SkyCoord(ztable[ZRA]*u.deg, ztable[ZDEC]*u.deg)
    catcoords = SkyCoord(maincat['RA'], maincat['DEC'])
    idx, d2d, d3d = catcoords.match_to_catalog_sky(zcoords)
    max_sep = MAX_SEP
    sep_constraint = d2d < max_sep
    print(f'Matched to {np.sum(sep_constraint)} objects with spec-z')

    maincat.add_column(Column(d2d.to(u.arcsec), name='z_spec_radius'))
    for colname in ztable.colnames:
        filler = np.zeros(len(maincat), dtype=ztable[colname].dtype)
        try:
            np.nan * filler
        except:
            pass
        filler[sep_constraint] = ztable[idx[sep_constraint]][colname]
        if colname == ZCOL:
            colname = 'z_spec'
            filler[filler<=0] = np.nan
        else:
            colname = f'z_spec_{colname}'
        maincat.add_column(Column(filler, name=colname))


# Spit it out!
from datetime import date
today = date.today().strftime("%d/%m/%Y")
maincat.meta['CREATED'] = today
maincat.meta['MW_CORR'] = str(APPLY_MWDUST)
maincat.meta['KERNEL'] = KERNEL
maincat.meta['PHOT_ZP'] = TARGET_ZP
maincat.meta['PHOT_UNIT'] = FLUX_UNIT
maincat.meta['PIXSCALE'] = PIXEL_SCALE
maincat.meta['WEBBSTARFILT'] = PS_WEBB_FILT
maincat.meta['HSTSTARFILT'] = PS_HST_FILT
if FN_EXTRABAD is not None:
    maincat.meta['EXTRABAD'] = EXTRABAD_LABEL
import config as _config
from catalog_meta import run_meta
maincat.meta.update(run_meta(_config, DET_NICKNAME, KERNEL))

for i, colname in enumerate(maincat.colnames):
    if 'FLAG' in colname:
        continue
    elif 'RADIUS' in colname:
        if ('KRON_RADIUS_CIRC' in colname) | ('FLUX_RADIUS' in colname):
            maincat[colname].unit = u.arcsec
            maincat[colname] *= PIXEL_SCALE
    elif 'FLUX' in colname:
        maincat[colname].unit = FLUX_UNIT
    elif colname in ('a', 'b', 'x', 'y'):
        maincat[colname].unit = u.pixel
    elif colname == 'theta':
        maincat[colname] = np.rad2deg(maincat[colname])
        maincat[colname].unit = u.deg

    # print(i, colname)


try:
    maincat.write(outfilename, overwrite=True)
    print(f'Added date stamp! ({today})')
    print('Wrote first-pass combined catalog to ', outfilename)
except:
    print('WARNING: Could not make combined file. Saving only ancillary info (e.g. flags)')
    outfilecols = []
    for coln in maincat.colnames:
        skip = False
        for filt in FILTERS:
            if filt in coln:
                skip = True
        if not skip:
            outfilecols.append(coln)
    smallfilename = outfilename.replace('.fits', '_small.fits')
    maincat[outfilecols].write(smallfilename, overwrite=True)
    print('Wrote first-pass small combined catalog to ', smallfilename)


for apersize in PHOT_APER:
    if apersize==SCI_APER or MAKE_SCIREADY_ALL:
        str_aper = str(apersize).replace('.', '_')
        # restrict + rename columns to be a bit more informative
        cols = OrderedDict()
        cols['ID'] = 'id'
        cols['x'] = 'x'
        cols['y'] = 'y'
        cols['RA'] = 'ra'
        cols['DEC'] = 'dec'
        cols['EBV'] = 'ebv_mw'
        cols[f'{KRON_MATCH_BAND}_FLUX_APER{str_aper}_COLOR'] = f'faper_{KRON_MATCH_BAND}'
        cols[f'{KRON_MATCH_BAND}_FLUXERR_APER{str_aper}_COLOR'] = f'eaper_{KRON_MATCH_BAND}'
        cols[f'{KRON_MATCH_BAND}_FLUX_REF_AUTO_APER{str_aper}'] = f'fauto_{KRON_MATCH_BAND}'
        cols[f'{KRON_MATCH_BAND}_RELWHT'] = f'w_{KRON_MATCH_BAND}'

        for filter in FILTERS:
            cols[f'{filter}_FLUX_APER{str_aper}_TOTAL'] = f'f_{filter}'
            cols[f'{filter}_FLUXERR_APER{str_aper}_TOTAL'] = f'e_{filter}'
            cols[f'{filter}_RELWHT'] = f'w_{filter}'
            if USE_EXPTIME:
                cols[f'{filter}_SRC_MEDEXP'] = f't_{filter}'
        
        if FLUX_RATIO_USE:
            for filtR in FLUX_RATIO_FILTS:
                cols[f'{filtR}_FLUX_RATIO_APER{str_aperrat}'] = f'flux_ratio_{filtR}'

        cols[f'TOTAL_CORR_APER{str_aper}'] = 'tot_cor'

        # cols[f'{KRON_MATCH_BAND}_FLAG_AUTO{mask}'] = 'flag_auto'
        cols[f'{KRON_MATCH_BAND}_KRON_RADIUS_APER{str_aper}'] = 'kron_radius'   # this is the modified KR where KR = sci_aper/2 for small things.
        cols[f'{KRON_MATCH_BAND}_KRON_RADIUS_CIRC_APER{str_aper}'] = 'kron_radius_circ' # ditto
        cols['iso_area'] = 'iso_area'
        if 'kron_overlap_frac' in maincat.colnames:
            cols['kron_overlap_frac'] = 'kron_overlap_frac'
        cols['a'] = 'a_image'
        cols['b'] = 'b_image'
        cols['theta'] = 'theta_J2000'
        cols[f'{KRON_MATCH_BAND}_FLUX_RADIUS_FRAC0_5{mask}'] = 'flux_radius'
        if ZSPEC is not None:
            cols['z_spec'] = 'z_spec'
        cols[f'lowsnr_flag{str_aper}'] = 'flag_lowsnr'
        cols['star_flag'] = 'flag_star'
        if EXTRABAD_USE:
            cols['extrabad_flag'] = 'flag_nearbcg'
        if SB_USE:
            cols['single_band_flag'] = 'flag_singleband'
        if FLAG_CLEANED:
            cols['FLAG_CLEAN'] = 'flag_clean'
        cols['combined_artifact_flag'] = 'flag_artifact'
        if COVERAGE_USE:
            cols[f'{COV_NAME}_coverage_flag{str_aper}'] = f'flag_{COV_NAME.lower()}_coverage'
        cols[f'use_phot{str_aper}'] = 'use_phot'
        if COVERAGE2_USE:
            cols[f'{COV2_NAME}_coverage_flag{str_aper}'] = f'flag_{COV2_NAME.lower()}_coverage'
        if NBANDS_USE:
            print(NBANDS_NAME_str)
            cols[f'n_bands{NBANDS_NAME_str}{str_aper}'] = f'n_bands{NBANDS_NAME_str}'
        if NBANDS2_USE:
            cols[f'n_bands{NBANDS2_NAME_str}{str_aper}'] = f'n_bands{NBANDS2_NAME_str}'
        cols['FLAG_DEBLEND'] = 'flag_deblend'
        cols[f'{KRON_MATCH_BAND}_FLAG_KRON_APER{str_aper}'] = 'flag_kron'
        cols[f'{KRON_MATCH_BAND}_USE_CIRCLE_APER{str_aper}'] = 'use_circle' # where kron radius is not used.


        subcat = maincat[list(cols.keys())].copy()
        subcat.meta['APER_DIAM'] = apersize

        for coln in subcat.colnames:
            newcol = cols[coln]
            print(f'   {subcat[coln].name} --> {newcol}')
            subcat[coln].name = newcol
            # stats on subcat[coln]
            if 'f_' in newcol:
                print(f'      {np.nansum(np.isfinite(subcat[newcol]))} fluxes measured ({np.nansum(subcat[newcol]>0)} > 0)')


        if XCAT_FILENAME is not None:
            # Crossmatch to DR1 and make a new column (ID + radius)
            from webb_tools import crossmatch
            from astropy.table import Table, Column, MaskedColumn
            cat_old = Table.read(XCAT_FILENAME)
            mcat_new, mcat_old, idx1, idx2, sep = crossmatch(subcat, cat_old, thresh=[XCAT_RAD*u.arcsec], plot=True, return_idx=True, return_sep=True)
            ids = np.zeros(len(subcat))
            ids[idx1] = cat_old[XCAT_NAME[0]][idx2]
            matchrad = np.zeros(len(subcat)) # arcsec
            matchrad[idx1] = sep
            subcat.add_column(MaskedColumn(ids, name=f'id_{XCAT_NAME[1]}', mask=ids<=0, dtype='i4'))
            subcat.add_column(MaskedColumn(matchrad*u.arcsec, name=f'match_radius_{XCAT_NAME[1]}', mask=ids<=0))

        if XCAT2_FILENAME is not None:
            # Crossmatch to DR1 and make a new column (ID + radius)
            from webb_tools import crossmatch
            from astropy.table import Table, Column, MaskedColumn
            cat_old = Table.read(XCAT2_FILENAME)
            mcat_new, mcat_old, idx1, idx2, sep = crossmatch(subcat, cat_old, thresh=[XCAT2_RAD*u.arcsec], plot=True, return_idx=True, return_sep=True)
            ids = np.zeros(len(subcat))
            ids[idx1] = cat_old[XCAT2_NAME[0]][idx2]
            matchrad = np.zeros(len(subcat)) # arcsec
            matchrad[idx1] = sep
            subcat.add_column(MaskedColumn(ids, name=f'id_{XCAT2_NAME[1]}', mask=ids<=0, dtype='i4'))
            subcat.add_column(MaskedColumn(matchrad*u.arcsec, name=f'match_radius_{XCAT2_NAME[1]}', mask=ids<=0))

        if XCAT3_FILENAME is not None:
            # Crossmatch to DR1 and make a new column (ID + radius)
            from webb_tools import crossmatch
            from astropy.table import Table, Column, MaskedColumn
            cat_old = Table.read(XCAT3_FILENAME)
            mcat_new, mcat_old, idx1, idx2, sep = crossmatch(subcat, cat_old, thresh=[XCAT3_RAD*u.arcsec], plot=True, return_idx=True, return_sep=True)
            ids = np.zeros(len(subcat))
            ids[idx1] = cat_old[XCAT3_NAME[0]][idx2]
            matchrad = np.zeros(len(subcat)) # arcsec
            matchrad[idx1] = sep
            subcat.add_column(MaskedColumn(ids, name=f'id_{XCAT3_NAME[1]}', mask=ids<=0, dtype='i4'))
            subcat.add_column(MaskedColumn(matchrad*u.arcsec, name=f'match_radius_{XCAT3_NAME[1]}', mask=ids<=0))


        # Kill any weight that has no flux
        for coln in subcat.colnames:
            if 'f_' in coln:
                badsel = np.isnan(subcat[coln]) | ~np.isfinite(subcat[coln])# | np.ma.is_masked(subcat[coln])
                subcat[coln.replace('f_', 'w_')][badsel] = np.nan
                # subcat[coln.replace('f_', 'w_')] = np.ma.array(subcat[coln.replace('f_', 'w_')],
                #                                                mask=badsel, fill_value=np.nan)
                # subcat[coln.replace('f_', 'w_')] = MaskedColumn(subcat[coln.replace('f_', 'w_')], 
                #                                                 mask=badsel, fill_value=np.nan)


        fluxes = np.array([subcat[coln] for coln in subcat.colnames if 'f_' in coln])
        badsel = np.nansum(np.isfinite(fluxes) | (fluxes > 0), 0) == 0
        print(f'Found {np.sum(badsel)} objects with NO viable photometry whatsoever. {np.sum(badsel & (subcat["use_phot"]==0))} already flagged. Flagging rest.')
        subcat['use_phot'][badsel] = 0
        subcat.add_column(Column(np.where(badsel, 1, 0), name='flag_nophot', dtype='i4'), 1+subcat.colnames.index('use_phot'))
        for coln in subcat.colnames:
            if 'radius' in coln:
                subcat[coln][badsel] = np.nan
                # subcat[coln] = np.ma.array(subcat[coln], mask=badsel, fill_value=np.nan)
                # subcat[coln] = MaskedColumn(subcat[coln], mask=badsel, fill_value=np.nan)

        str_aper = str_aper.replace('_', '')
        if len(str_aper) == 2:
            str_aper += '0' # 07 -> 070
        sub_outfilename = outfilename.replace('COMBINED', f'D{str_aper}')
        sub_outfilename = sub_outfilename.replace(DET_NICKNAME+'_K', f"{PROJECT}_{VERSION}_{DET_NICKNAME.split('_')[0]}_K")
        subcat.write(sub_outfilename, overwrite=True, serialize_method='data_mask')
        print('Wrote formatted combined catalog to ', sub_outfilename)
