import os, glob
from typing import OrderedDict
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
import numpy as np
APERPY = '/Users/secutler/Documents/aperpy/'
OVERWRITE = False

### GENERAL
KERNELS = {}
KERNELS['f444w'] = 'regularization'

DETECTION_PARAMS = dict(
    thresh = 1.0,
    minarea = 3,
    kernelfwhm = 3.5,
    deblend_nthresh = 64,
    deblend_cont = 0.00001,
    clean_param = 1.0,
    clean = False,
    )

PHOT_APER = [0.2, 0.32, 0.48, 0.7, 1.0, 1.4] # diameter in arcsec
PHOT_AUTOPARAMS = 2.5, 1.0 # Kron-scaling radius, minimum kron factor
PHOT_FLUXRADIUS = 0.5, 0.6 # FLUX_RADIUS at 50% and 60% of flux (always keep 0.5!)
PHOT_KRONPARAM = 6.0 # SE hardcodes this as 6.0
PHOT_USEMASK = True # masks out neighbors when measuring kron, auto fluxes, and flux radius (yes circ apers?)
PHOT_USEMASK_APER = True # use the masked circular (colour) apertures too; False = unmasked, as UNCOVER <= v5.4.1 (PHOT_USEMASK if unset)
FLAG_CLEANED = True # flag sources that would be cleaned by SEP
USE_CLEANED = True # remove flag_clean=1 sources from use_phot

PIXEL_SCALE = 0.04 # arcsec / px
APPLY_MWDUST = 'MEDIAN'
USE_FFT_CONV = True
CONV_MISSING_FRAC = 0.05 # matched pixels with more of the |kernel| weight on missing data are set to no data

PHOT_EMPTYAPER_DIAMS = np.linspace(0.16, 1.4, 30)
PHOT_EMPTYAPER_SEED = 1 # RNG seed for the empty-aperture positions (None: new positions each run)

GROW_SEGMAP = True # grow segmap to more aggressively flag blends
BLEND_SHRINK_FACTOR = 1.2 # factor by which the isophotal areas are shrunk for assigning apertures to blends

SCI_APER = 0.32 # set to the aperture size you expect to use most
MAKE_SCIREADY_ALL = True # make aperture corrected catalogs for all apertures

### DIRECTORIES
PROJECT = 'MINERVA-COSMOS'
SURVEY = PROJECT.split('-')[0]
FIELD = PROJECT.split('-')[1]
REDUCTION = 'grizli'
VERSION = 'n3.0_v2.0'
XCAT_VERSION = None
DRIVE = f'/Volumes/SanDisk4/{SURVEY}/'
WORKING_DIR = f'{DRIVE}{FIELD}/{VERSION}'
DIR_IMAGES = os.path.join(WORKING_DIR, 'external/')
DIR_OUTPUT = os.path.join(WORKING_DIR, 'output/')
DIR_PSFS = os.path.join(WORKING_DIR, 'intermediate/PSF/')
DIR_KERNELS = os.path.join(WORKING_DIR, 'intermediate/kernels/')
DIR_CATALOGS = os.path.join(WORKING_DIR, 'catalogs/')
DIR_CONFIG = f'/Users/secutler/Documents/{SURVEY}/'
IS_COMPRESSED = True # outputs files as .gz

USE_EXPTIME = True # use exposure time maps to get median exposure time for each source

BORROW_HEADER_FILE = glob.glob(DIR_IMAGES+'*f444w*sci.fits*')[0]

PATH_SW_ENERGY = os.path.join(APERPY, 'config/Encircled_Energy_SW_ETCv2.txt')
PATH_LW_ENERGY = os.path.join(APERPY, 'config/Encircled_Energy_LW_ETCv2.txt')
PATH_WFC_ENERGY = os.path.join(APERPY, 'config/Encircled_Energy_WFC3_ETCv2.txt')
PATH_ACS_ENERGY = os.path.join(APERPY, 'config/Encircled_Energy_ACS_ETCv2.txt')
# UVIS filters have suffix U, e.g. F275WU
PATH_UVIS_ENERGY = os.path.join(APERPY, 'config/Encircled_Energy_UVIS_ETCv2.txt')
# NIRISS can now be run alongside NIRCam; NIRISS filters have suffix N, e.g. F158MN
PATH_NIRISS_ENERGY = os.path.join(APERPY, 'config/Encircled_Energy_NIRISS_ETCv2.txt')

SKYEXT = ''
BLOCK_WHT_REPLACE = ('sci', 'wht')
WHT_REPLACE = ('sci', 'wht')
DIRWHT_REPLACE = (DIR_OUTPUT, DIR_IMAGES)
DIR_SFD = '~/sfddata-master'
ZSPEC = f'/Users/secutler/Documents/{SURVEY}/{FIELD.lower()}/{FIELD.lower()}_zspec.fits'
ZCOL= 'z'
ZRA = 'ra'
ZDEC = 'dec'
ZCONF = 'use', 1
MAX_SEP = 0.3 * u.arcsec

### MEDIAN FILTERING
IS_CLUSTER = False
FILTER_SIZE = 5 # arcsec
MED_CENTERS = SkyCoord(3.587*u.deg, -30.40*u.deg)
MED_SIZE = 1.3*u.arcmin
BLOCK_SIZE = 4 # pixels

### BACKGROUNDS
BACKPARAMS = dict(bw=128, bh=128, fw=3, fh=3, maskthresh=1, fthresh=0.)
BACKTYPE = 'var'

FILTERS_UVIS = ['F275WU','F336WU']
FILTERS_ACS = ['F435W','F475W','F606W','F814W','F850LP']
FILTERS_WFC = ['F098M','F105W','F125W','F140W','F160W']
HST_FILTERS = FILTERS_UVIS + FILTERS_ACS + FILTERS_WFC

SW_FILTERS = ['F070W','F090W','F115W','F140M','F150W','F162M','F182M','F200W','F210M']
LW_FILTERS = ['F250M','F277W','F300M','F335M','F356W','F360M','F410M','F430M','F444W','F460M','F480M']
FILTERS_NIRISS = []

WEBB_FILTERS = SW_FILTERS + LW_FILTERS + FILTERS_NIRISS

FILTERS = HST_FILTERS + WEBB_FILTERS
FILTERS = [filt.lower() for filt in FILTERS]

WFC_CORR = True # correction for count-rate non-linearity in WFC3 IR data

### DETECTION COADD # use '-' in nicknames, NOT '_'
DETECTION_GROUPS = {
                    'WEBB':{},
                    # 'ACS+WEBB':{},
                    # 'LW':{}
                    }

DET_FILTS = ['f090w', 'f115w', 'f140m', 'f150w', 'f162m', 'f182m', 'f200w', 'f210m',
             'f250m', 'f277w', 'f300m', 'f356w', 'f360m', 'f410m', 'f444w', 'f460m']
DETECTION_GROUPS['WEBB']['filters'] = tuple(DET_FILTS)
DETECTION_GROUPS['WEBB']['method'] = 'noise-equal'

# CHI_MEAN_FILTS = [filt for filt in FILTERS if filt.upper() not in FILTERS_WFC]
# DETECTION_GROUPS['ACS+WEBB']['filters'] = tuple(CHI_MEAN_FILTS)
# DETECTION_GROUPS['ACS+WEBB']['method'] = 'chi-mean'
# DETECTION_GROUPS['ACS+WEBB']['n_regions'] = 3
# DETECTION_GROUPS['ACS+WEBB']['positive_only'] = True
# pre-smoothing the detection image requires a higher thresh than smooth=False (i.e., thresh * smooth_fact)
# typically, this thresh is increased by a factor of `sum(k)/np.sqrt(sum(k**2))` where k is the detection kernel,
# though this factor can change depending on the noise properties of your detection image
# DETECTION_GROUPS['ACS+WEBB']['smooth'] = True
# smooth_fact=5.28 is typical for a kernel with fwhm=3.5,
# if smooth_fact is None or is not provided, default to `sum(k)/np.sqrt(sum(k**2))`
# DETECTION_GROUPS['ACS+WEBB']['smooth_fact'] = None 

# DETECTION_GROUPS['LW']['filters'] = ('f277w', 'f356w', 'f444w')
# DETECTION_GROUPS['LW']['method'] = 'noise-equal'

USE_COMBINED_KRON_IMAGE = True   # uses a REF_BAND PSF-matched NE image for kron radius/flux + flux radius
KRON_COMBINED_BANDS = {}
KRON_COMBINED_BANDS['WEBB'] = tuple(DET_FILTS)
# KRON_COMBINED_BANDS['ACS+WEBB'] = tuple(CHI_MEAN_FILTS)
# KRON_COMBINED_BANDS['LW'] = ('f277w', 'f356w', 'f444w')
KRON_ZPT = 28.9 # I hope it's the same as all of your combined mosaics!
KRON_MASKBLENDS = True # if True, mask large Kron radii for blended sources
KRON_SUBAPER_MAX = 2.0 # aperture to substitute for sources with unreliable Kron when color aper is 1.4"
# total flux for sources with an unreliable Kron radius (flag_kron=1), e.g. blends:
# 'subaper' = next larger aperture divided by the PSF curve of growth (aperpy-2); 'circle' = circular colour aperture with
# its point-source correction, use_circle=1 (UNCOVER v5.2). 'subaper' if unset.
KRON_BADKRON_RULE = 'subaper'
# also treat a source as a blend if more than this fraction of its circularised Kron aperture lies on other segments,
# touching or not ('subaper' only; dominance is then tested against those segments too). None = off.
KRON_OVERLAP_FRAC = 0.05

### ABC-KRON TOTAL-FLUX CORRECTION (optional; src/abckron_totcor.py, https://github.com/ivolabbe/abckron)
USE_ABCKRON = True # after make_supercatalog.py, write <SUPER catalog>_abckron.fits with tot_cor_abc
ABCKRON_APPLY = 'rescale' # 'none': only add tot_cor_abc; 'rescale': f_X, e_X <- f_X, e_X / tot_cor * tot_cor_abc
ABCKRON_N_INJECT = 400000 # number of injected sources used to create ABC-Kron model (default 96000)
ABCKRON_MODEL = None # calibrated ABC-Kron model (JSON); None: calibrate the field first (cached)
ABCKRON_WORKERS = 8 # ABC-Kron's injection processes (default 8)
ABCKRON_KEEP_UNCOMPRESSED = False # keep the uncompressed copies between runs (default False)

DETECTION_NICKNAMES = []
for nickname in DETECTION_GROUPS:
    if len(DETECTION_GROUPS[nickname]['filters'])<=3:
        joined = '-'.join(DETECTION_GROUPS[nickname]['filters'])
        DETECTION_NICKNAMES.append(f'{nickname}_{joined}')
    else:
        DETECTION_NICKNAMES.append(nickname)

DETECTION_IMAGES = OrderedDict()
for group in DETECTION_GROUPS:
    for filt in DETECTION_GROUPS[group]['filters']:
        path = glob.glob(f'{DIR_IMAGES}*{filt}*sci.fits*')[0]
        DETECTION_IMAGES[filt] = path

ID_FLOOR = 2000000 # value to add to all IDs
# zero if you want to leave them untouched, will not work with XCAT below
### CROSSMATCH to old ID versions
if XCAT_VERSION is None:
    XCAT_FILENAMES_MAIN = None
else:
    XCAT_FILENAMES_MAIN = {
                           'WEBB': f'{DRIVE}/{FIELD}/{XCAT_VERSION}/catalogs/WEBB_noise-equal/f444w/{PROJECT}_{XCAT_VERSION}_WEBB_Kf444w_SUPER_CATALOG.fits',
                           # 'ACS+WEBB': f'{DRIVE}/{FIELD}/{XCAT_VERSION}/catalogs/ACS+WEBB_chi-mean/f444w/{PROJECT}_{XCAT_VERSION}_ACS+WEBB_Kf444w_SUPER_CATALOG.fits',
                           # 'LW': f'{DRIVE}/{FIELD}/{XCAT_VERSION}/catalogs/LW_f277w-f356w-f444w_noise-equal/f444w/{PROJECT}_{XCAT_VERSION}_LW_Kf444w_SUPER_CATALOG.fits'
                          }
XCAT_NAME_MAIN = 'id' # column to include, name to use
XCAT_RAD_MAIN = 0.08

### ZEROPOINTS
PHOT_ZP = OrderedDict()
TARGET_ZP = 28.9
FLUX_UNIT = '10*nJy'

### PSF parameters
MATCH_BAND = 'f444w' # indicates band used to match PSFs
PSF_REF_NAME = f'{MATCH_BAND.lower()}_psf.fits'
MAGLIM = (14, 26)
PSF_EXCLUDE_POSITIONS = [] # e.g., [(x, y, half_width), ...]
# in 0-indexed pixels of the PSF source images
# peaks inside these boxes never enter the PSF stack
PSF_STARCAT_DIR = None # directory of existing candidate-star lists to reuse instead of running find_stars
PSF_DICT = {
    # oPSF generation
    'cutout_size':{}, # diameter of PSF cutout in arcsec
    'range':{}, # range of flux ratios for determining point-source locus
    'threshold_max':{}, # point source detection threshold
    'mag_lim':{}, # magnitude limit for point source detection
    'snr_lim':{}, # minimum S/N for a point-source to be included in oPSF
    'sigma':{}, # standard deviation for sigma-clipping
    'npeaks':{}, # number of peaks to retain in star finding step
    'aper_scale':{}, # multiplicative factor for scaling default aperture size
    'radii':{}, # manually set aperture sizes, will ignore aper_scale if set

    # PSF homogenization
    'method':{}, # method used to homogenize PSF ('pypher' or 'phoutils')
    'lambda':{}, # Wiener regularization parameter for PSF homogenization
    'penalty': {}, # regularization penalty operator. 'laplacian' is Pypher-like
    'oversample':{}, # oversampling factor for PSF homogenization
    'alpha':{}, # alpha parameter for photutils SplitCosineBellWindow
    'beta':{}, # beta parameter for photutils SplitCosineBellWindow
}

for filt in FILTERS:
    PHOT_ZP[filt] = 28.9

    PSF_DICT['cutout_size'][filt] = 4
    PSF_DICT['range'][filt] = [1.2, 3]
    PSF_DICT['threshold_max'][filt] = 10
    PSF_DICT['mag_lim'][filt] = 24.0
    PSF_DICT['snr_lim'][filt] = 1000
    PSF_DICT['sigma'][filt] = 2.8
    PSF_DICT['npeaks'][filt] = 1000
    PSF_DICT['aper_scale'][filt] = 0.04 / PIXEL_SCALE

    if filt == 'f160w':
        PSF_DICT['range'][filt] = [1.2, 3.5]
    
    if filt == 'f140w':
        PSF_DICT['range'][filt] = [2.5, 4]
    
    if filt == 'f606w':
        PSF_DICT['npeaks'][filt] = 2000

    if filt == 'f336wu':
        PSF_DICT['mag_lim'][filt] = 26
        PSF_DICT['range'][filt] = [0, 2]
        PSF_DICT['radii'][filt] = [0.5, 1, 4, 8, 10]
        PSF_DICT['sigma'][filt] = 2.5

    if filt == 'f275wu':
        PSF_DICT['mag_lim'][filt] = 26
        PSF_DICT['range'][filt] = [1.5, 3]
        PSF_DICT['radii'][filt] = [0.5, 1., 1.5, 2., 4.]
        PSF_DICT['sigma'][filt] = 2.5

    PSF_DICT['method'][filt] = 'regz'
    if filt.upper() in FILTERS_WFC:
        PSF_DICT['lambda'][filt] = 3e-5
        PSF_DICT['penalty'][filt] = 'laplacian'
    elif filt in ['f430m', 'f460m', 'f470n', 'f480m']:
        PSF_DICT['lambda'][filt] = 3e-5
        PSF_DICT['penalty'][filt] = 'laplacian'
    else:
        PSF_DICT['lambda'][filt] = 1e-4 # 3e-3
        PSF_DICT['penalty'][filt] = 'laplacian'
    PSF_DICT['oversample'][filt] = 1 # 3
    PSF_DICT['alpha'][filt] = 0.2
    PSF_DICT['beta'][filt] = 0.59

### PHOTOZ
TRANSLATE_FNAME = f'/Users/secutler/Documents/{SURVEY}/{FIELD.lower()}/{VERSION}/{SURVEY.lower()}_{FIELD.lower()}_{VERSION[:4]}.translate'
EAZY_FLOOR = False
MAG_PRIOR = True # use the eazy magnitude prior; off by default (False if unset)
PRIOR_FILE = 'F160W' # eazy prior template filter (F160W, K, R); read only if MAG_PRIOR
PRIOR_FILTER = 'f160w' # filter to use with magnitude prior; read only if MAG_PRIOR
# EAZY backends to run: 'standard' (eazy-py as installed) and/or 'jit' (T. Harvey's numba fork of eazy-py).
# Each backend writes its own outputs; 'jit' adds '_jit' after the template set in every file name.
EAZY_BACKENDS = ['standard',] # ['standard', 'jit'] (['standard'] if unset)
EAZY_JIT_PATH = None # directories put first on sys.path for 'jit' (fork checkout, numba site dir); None = fork installed
EAZY_JIT_THREADS = None # numba threads for 'jit'; None = all cores (overrides a pipeline-wide NUMBA_NUM_THREADS=1)
EAZY_FIXES = False # Turn on T. Harvey's EAzY fixes
# ZP iteration options:
# 'none' = no zp iteration, 'iterate' = simple zp iteration
# 'iterate_spatial' = bright-source bspline residual iteration in eazy_photoz.py
#    (EXPERTS ONLY, reference filter is PRIOR_FILTER if set, defaults to MATCH_BAND)
ITERATE_ZP = ['iterate', 'none']
TEMPLATE_SETS = ['larson', 'sfhz_blue_agn']
EAZY_APERS = ['SUPER',]#,0.20]
SN_LIM_EAZY = 5 # S/N cutoff for comparing EAzY photo-z to spec-z
SN_FILT_EAZY = 'kron' # filter to check for S/N cutoff

### AREA CALCULATIONS (for e.g. GAIA query)
FNAME = glob.glob(f'{DIR_IMAGES}*{MATCH_BAND.lower()}*sci.fits*')[0]
hdr = fits.getheader(FNAME)
L1,L2 = hdr['NAXIS1'],hdr['NAXIS2']
crval1,crval2 = hdr['CRVAL1'],hdr['CRVAL2']
crpix1,crpix2 = hdr['CRPIX1'],hdr['CRPIX2']
ra_min = crval1-(crpix1*PIXEL_SCALE/3600)
dec_min = crval2-(crpix2*PIXEL_SCALE/3600)
ra_max = crval1+((L1-crpix1)*PIXEL_SCALE/3600)
dec_max = crval2+((L2-crpix2)*PIXEL_SCALE/3600)
RA_RANGE = (ra_min, ra_max)
DEC_RANGE = (dec_min, dec_max)

# Save flux ratios to catalog for user PS selections
FLUX_RATIO_USE = True
FLUX_RATIO_FILTS = ['f200w', 'f444w']
FLUX_RATIO_APERSIZE = (0.7, 0.32)

### STARS AND BAD PIXELS -- currrently set for f444w-matched images only!
# POINT-LIKE FLAG - WEBB
PS_WEBB_USE = True
PS_WEBB_FLUXRATIO = (0.7, 0.32)
PS_WEBB_FLUXRATIO_RANGE = (1.0, 1.2)
PS_WEBB_FILT = 'f200w'
PS_WEBB_MAGLIMIT = 25.0
PS_WEBB_APERSIZE = 0.7

# POINT-LIKE FLAG - HST
PS_HST_USE = True
PS_HST_FLUXRATIO = (1.4, 0.7)
PS_HST_FLUXRATIO_RANGE = (1.0, 1.2)
PS_HST_FILT = 'f160w'
PS_HST_MAGLIMIT = 23.8
PS_HST_APERSIZE = 0.7

# AUTOSTAR -- flag stars found in PSF star catalogs
AUTOSTAR_USE = True
AUTOSTAR_BANDS = FILTERS
AUTOSTAR_XMATCH_RADIUS = 0.3*u.arcsec
AUTOSTAR_NFILT = 1

# GAIA
GAIA_USE = True
GAIA_ROW_LIMIT = 10000
GAIA_XMATCH_RADIUS = 0.6*u.arcsec

# EXTERNAL STARS (useful for high proper motion stars)
EXTERNALSTARS_USE = False
FN_EXTERNALSTARS = f'/Users/secutler/Documents/{SURVEY}/{FIELD.lower()}/{FIELD.lower()}_3dhst_stars.fits'
EXTERNALSTARS_XMATCH_RADIUS = 1*u.arcsec

# COVERAGE FLAGS (flag sources with no coverage in certain bands)
COVERAGE_USE = True
COV_FILTS = [f.lower() for f in WEBB_FILTERS]
COV_NBAND = 4 # required number of bands with coverage to have flag=0
COV_NAME = 'jwst'
COV_SEL_EAZY = True
COV_USE_PHOT = True # include coverage flag in use_phot conditions

# COVERAGE FLAGS (flag sources with no coverage in certain bands)
COVERAGE2_USE = True
COV2_FILTS = ['f435w','f606w']
COV2_NBAND = 2 # required number of bands with coverage to have flag=0
COV2_NAME = 'acs'
COV2_SEL_EAZY = False
COV2_USE_PHOT = False # include coverage flag in use_phot conditions

# NUMBER OF BANDS (can choose to use specific bands; e.g. medium bands, etc.)
NBANDS_USE = True
# Set to None to use all bands
NBANDS_FILTS = WEBB_FILTERS
NBANDS_NAME = 'JWST'
NBANDS_SEL_EAZY = False
NBANDS_NLIM_EAZY = None

# NUMBER OF BANDS (can choose to use specific bands; e.g. medium bands, etc.)
NBANDS2_USE = True
# Set to None to use all bands
NBANDS2_FILTS = ['F140M','F162M','F182M','F210M',
                'F250M','F300M','F335M','F360M','F430M','F460M','F480M'] 
NBANDS2_NAME = 'MB'
NBANDS2_SEL_EAZY = True
NBANDS2_NLIM_EAZY = 8

# BADWHT
BADWHT_USE = True
FN_BADWHT = glob.glob(DIR_IMAGES+'*f200w*wht.fits*')[0]
SATURATEDSTAR_MAGLIMIT = 21
SATURATEDSTAR_FILT = 'f200w'
SATURATEDSTAR_APERSIZE = 0.7

# EXTRABAD (e.g. bCGs)
EXTRABAD_USE = False
FN_EXTRABAD = ''
EXTRABAD_XMATCH_RADIUS = 0.5*u.arcsec
EXTRABAD_LABEL = ''

# REGMASK (mask region file of your choice)
REGMASK_USE = True
# if FN_REGMASK == 'AUTO' and USE_GAIA == True, automatically create star masks
FN_REGMASK = 'AUTO' #f'/Users/secutler/Documents/{SURVEY}/{FIELD.lower()}/{VERSION}/{PROJECT}_{VERSION}_starspike_mask.reg'
# defines which filters to not create star masks for
FILTERS_TO_SKIP = []

### BAD PIXELS
BP_USE = True
BP_FLUXRATIO = (0.7, 0.32)
BP_FLUXRATIO_RANGE = (0, 1.1)
BP_FILT = {
           'WEBB':'f444w',
        #    'LW':'f444w',
        #    'ACS+WEBB':'f444w'
           }
BP_MAGLIMIT = 26.
BP_APERSIZE = 0.7

### Single-band sources (potential bad pixels and strong emitters)
SB_USE = True
SB_SN_LIMIT = 3
SB_APERSIZE = 0.2
SB_USE_PHOT = True

### ARTIFACTS NEAR BAD PIXELS, EDGES (e.g. saturated star segments)
ANBP_USE = True
ANBP_XMATCH_RADIUS = 3*u.arcsec
ANBP_MIN_NPIX = 10
ANBP_MAX_NPIX = 10000

### USER SUPPLED BAD IDs
BADOBJECT_USE = False
PATH_BADOBJECT = None

### CROSSMATCH (otherwise set to None)
XCAT_FILENAME = None
XCAT_NAME = 'id', 'DR1' # column to include, name to use
XCAT_RAD = 0.08

### CROSSMATCH (otherwise set to None)
XCAT2_FILENAME = None
XCAT2_NAME = 'id', 'INT_v2'
XCAT2_RAD = 0.08

### CROSSMATCH (otherwise set to None)
XCAT3_FILENAME = None
XCAT3_NAME = 'id_msa', 'msa'
XCAT3_RAD = 0.24