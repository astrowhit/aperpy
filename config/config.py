import os, glob
from typing import OrderedDict
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
import numpy as np
APERPY = '/path/to/aperpy/'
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
PHOT_AUTOPARAMS = 2.5, 1.0 # Kron-scaling radius, mimumum kron factor
PHOT_FLUXRADIUS = 0.5, 0.6 # FLUX_RADIUS at 50% and 60% of flux (always keep 0.5!)
PHOT_KRONPARAM = 6.0 # SE hardcodes this as 6.0
PHOT_USEMASK = True # masks out neighbors when measuring kron, auto fluxes, flux radius and circular apertures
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
PROJECT = 'PROJECT'
VERSION = 'v0.0.1'
WORKING_DIR = 'path/to/working/directory'
DIR_IMAGES = os.path.join(WORKING_DIR, 'images/')
DIR_OUTPUT = os.path.join(WORKING_DIR, 'output/')
DIR_PSFS = os.path.join(WORKING_DIR, 'intermediate/PSF/')
DIR_KERNELS = os.path.join(WORKING_DIR, 'intermediate/kernels/')
DIR_CATALOGS = os.path.join(WORKING_DIR, 'catalogs/')
DIR_CONFIG = 'path/to/config/'
IS_COMPRESSED = True # outputs files as .gz

USE_EXPTIME = False # use exposure time maps to get median exposure time for each source

BORROW_HEADER_FILE = 'path/to/image/file/'

PATH_SW_ENERGY = os.path.join(APERPY, 'config/Encircled_Energy_SW_ETCv2.txt')
PATH_LW_ENERGY = os.path.join(APERPY, 'config/Encircled_Energy_LW_ETCv2.txt')
PATH_WFC_ENERGY = os.path.join(APERPY, 'config/Encircled_Energy_WFC3_ETCv2.txt')
PATH_ACS_ENERGY = os.path.join(APERPY, 'config/Encircled_Energy_ACS_ETCv2.txt')
# UVIS filters have suffix U, e.g. F275WU
PATH_UVIS_ENERGY = os.path.join(APERPY, 'config/Encircled_Energy_UVIS_ETCv2.txt')
# NIRISS can now be run alongside NIRCam; NIRISS filters have suffix N, e.g. F158MN
PATH_NIRISS_ENERGY = os.path.join(APERPY, 'config/Encircled_Energy_NIRISS_ETCv2.txt')

SKYEXT = '_skysubvar'
BLOCK_WHT_REPLACE = ('sci', 'wht') # for resampling images
WHT_REPLACE = (f'sci{SKYEXT}', 'wht') # for pipeline steps after subtraction
DIRWHT_REPLACE = (DIR_OUTPUT, DIR_IMAGES) #i.e. no change
DIR_SFD = 'path/to/sfddata-master' # you need to install SFDMap! # pip install sfdmap + download maps
ZSPEC = 'path/to/spec_z.fits'
ZCOL = 'z'
ZRA = 'RA'
ZDEC = 'DEC'
ZCONF = 'zconf', (3, 4) # confidence flag
MAX_SEP = 0.3 * u.arcsec

### MEDIAN FILTERING FOR CLUSTER GALAXY REMOVAL
IS_CLUSTER = False  # if True, use median filtering
MED_CENTERS = [SkyCoord(3.587*u.deg, -30.40*u.deg)] # where to center the median filter regions
MED_SIZE = 1.3*u.arcmin
BLOCK_SIZE = 10 # pixels
FILTER_SIZE = 8.3 # arcsec

### BACKGROUNDS
BACKPARAMS = dict(bw=32, bh=32, fw=8, fh=8, maskthresh=1, fthresh=0.)
BACKTYPE = 'var' # var, global, med, or none

FILTERS_UVIS = []
FILTERS_ACS = ['F435W','F606W','F814W']
FILTERS_WFC = ['F105W','F125W','F140W','F160W']
HST_FILTERS = FILTERS_UVIS + FILTERS_ACS + FILTERS_WFC

SW_FILTERS = ['F090W','F115W','F150W','F200W']
LW_FILTERS = ['F277W','F356W','F410M','F444W']
FILTERS_NIRISS = []
WEBB_FILTERS = SW_FILTERS + LW_FILTERS + FILTERS_NIRISS

FILTERS = HST_FILTERS + WEBB_FILTERS
FILTERS = [filt.lower() for filt in FILTERS]

WFC_CORR = True # correction for count-rate non-linearity in WFC3 IR data

### DETECTION COADD # use '-' in nicknames, NOT '_'
DETECTION_GROUPS = {'LW':{}, 'WEBB':{}}
DETECTION_GROUPS['LW']['filters'] = ('f277w', 'f356w', 'f444w')
DETECTION_GROUPS['LW']['method'] = 'noise-equal'

DETECTION_GROUPS['WEBB']['filters'] = tuple(FILTERS)
DETECTION_GROUPS['WEBB']['method'] = 'chi-mean'
DETECTION_GROUPS['WEBB']['n_regions'] = 3
DETECTION_GROUPS['WEBB']['positive_only'] = True
# pre-smoothing the detection image requires a higher thresh than smooth=False (i.e., thresh * smooth_fact)
# typically, this thresh is increased by a factor of `sum(k)/np.sqrt(sum(k**2))` where k is the detection kernel,
# though this factor can change depending on the noise properties of your detection image
DETECTION_GROUPS['WEBB']['smooth'] = True
# smooth_fact=5.28 is typical for a kernel with fwhm=3.5,
# if smooth_fact is None or is not provided, default to `sum(k)/np.sqrt(sum(k**2))`
DETECTION_GROUPS['WEBB']['smooth_fact'] = None 

USE_COMBINED_KRON_IMAGE = True   # uses a REF_BAND PSF-matched NE image for kron radius/flux + flux radius
KRON_COMBINED_BANDS = {}
KRON_COMBINED_BANDS['LW'] = ('f277w', 'f356w', 'f444w')
KRON_COMBINED_BANDS['WEBB'] = tuple(FILTERS)
KRON_ZPT = 28.9 # I hope it's the same as all of your combined mosaics!
KRON_MASKBLENDS = True # if True, mask large Kron radii for blended sources 
KRON_SUBAPER_MAX = 2.0 # aperture to substitute for sources with unreliable Kron when color aper is 1.4"
# total flux for sources with an unreliable Kron radius (flag_kron=1), e.g. blends:
# 'subaper' = next larger aperture divided by the PSF curve of growth (aperpy-2); 'circle' = circular colour aperture with
# its point-source correction, use_circle=1 (UNCOVER v5.2). 'subaper' if unset.
KRON_BADKRON_RULE = 'subaper'
# also treat a source as a blend if more than this fraction of its circularised Kron aperture lies on other segments,
# touching or not ('subaper' only; dominance is then tested against those segments too). None = off.
KRON_OVERLAP_FRAC = None

### ABC-KRON TOTAL-FLUX CORRECTION (optional; src/abckron_totcor.py, https://github.com/ivolabbe/abckron)
USE_ABCKRON = False # after make_supercatalog.py, write <SUPER catalog>_abckron.fits with tot_cor_abc
ABCKRON_APPLY = 'none' # 'none': only add tot_cor_abc; 'rescale': f_X, e_X <- f_X, e_X / tot_cor * tot_cor_abc
ABCKRON_N_INJECT = 96000 # number of injected sources used to create ABC-Kron model (default 96000)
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
        for path in glob.glob(DIR_OUTPUT+'*'):
            if (f'sci{SKYEXT}.fits.gz' in path) & (filt in path):
                DETECTION_IMAGES[filt] = path

ID_FLOOR = 0 # value to add to all IDs
# zero if you want to leave them untouched, will not work with XCAT below

### CROSSMATCH to old ID versions
# set path to None to ignore
XCAT_FILENAMES_MAIN = None 
# or e.g., 
# XCAT_FILENAMES_MAIN = {'LW': 'path/to/previous/LW/catalog/version.fits',
#                        'WEBB': 'path/to/previous/WEBB/catalog/version.fits'}
XCAT_NAME_MAIN = 'id' # column to include, name to use
XCAT_RAD_MAIN = 0.08


### ZEROPOINTS
PHOT_ZP = OrderedDict()
TARGET_ZP = 28.9
FLUX_UNIT = '10*nJy'

### PSF parameters
MATCH_BAND = 'f444w' # indicates band used to match PSFs
PSF_REF_NAME = f'{MATCH_BAND.lower()}_psf.fits'
MAGLIM = (14,26)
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

# can edit these for filters of your choosing
for filt in FILTERS:
    PHOT_ZP[filt] = 28.9

    PSF_DICT['cutout_size'][filt] = 4
    PSF_DICT['range'][filt] = [1.2,3]
    PSF_DICT['threshold_max'][filt] = 10
    PSF_DICT['mag_lim'][filt] = 24.0
    PSF_DICT['snr_lim'][filt] = 1000
    PSF_DICT['sigma'][filt] = 2.8
    PSF_DICT['npeaks'][filt] = 1000
    PSF_DICT['aper_scale'][filt] = 0.04/PIXEL_SCALE

    PSF_DICT['method'][filt] = 'regz'
    PSF_DICT['lambda'][filt] = 1e-4
    PSF_DICT['penalty'][filt] = 'laplacian'
    PSF_DICT['oversample'][filt] = 1
    PSF_DICT['alpha'][filt] = 0.2
    PSF_DICT['beta'][filt] = 0.59


### PHOTOZ
TRANSLATE_FNAME = '/path/to/eazy.translate'
EAZY_FLOOR = False
MAG_PRIOR = False # use the eazy magnitude prior; off by default (False if unset)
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
ITERATE_ZP = ['none',]
TEMPLATE_SETS = ('fsps_full', 'sfhz')
EAZY_APERS = ['SUPER', 0.32] #Catalogs to run eazy on
SN_LIM_EAZY = 5 # S/N cutoff for comparing EAzY photo-z to spec-z
SN_FILT_EAZY = 'kron' # filter to check for S/N cutoff

### AREA CALCULATIONS (for e.g. GAIA query)
FNAME = glob.glob(f'{DIR_IMAGES}*{LW_FILTERS[-1].lower()}*sci.fits*')[0]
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
PS_WEBB_FLUXRATIO_RANGE = (1.1, 1.2)
PS_WEBB_FILT = 'f200w'
PS_WEBB_MAGLIMIT = 25.0
PS_WEBB_APERSIZE = 0.7

# POINT-LIKE FLAG - HST
PS_HST_USE = True
PS_HST_FLUXRATIO = (0.7, 0.32)
PS_HST_FLUXRATIO_RANGE = (1.5, 1.65)
PS_HST_FILT = 'f160w'
PS_HST_MAGLIMIT = 23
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
FN_EXTERNALSTARS = 'path/to/external/files/star_catalog.fits' # includes ra and dec at minimum
EXTERNALSTARS_XMATCH_RADIUS = 0.7*u.arcsec

# COVERAGE FLAGS (flag sources with no coverage in certain bands)
COVERAGE_USE = True
COV_FILTS = [f.lower() for f in WEBB_FILTERS]
COV_NBAND = 1 # required number of bands with coverage to have flag=0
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
# When plotting photoz-specz in eazy, select on NBANDS >= NLIM
NBANDS_SEL_EAZY = False
NBANDS_NLIM_EAZY = None

# NUMBER OF BANDS (can choose to use specific bands; e.g. medium bands, etc.)
NBANDS2_USE = True
# Set to None to use all bands
NBANDS2_FILTS = [filt.lower() for filt in SW_FILTERS]
NBANDS2_NAME = 'NIRCAM_SW'
# When plotting photoz-specz in eazy, select on NBANDS2 >= NLIM
NBANDS2_SEL_EAZY = True
NBANDS2_NLIM_EAZY = 4

# BADWHT (useful for bad regions of the images)
BADWHT_USE = True 
FN_BADWHT = 'path/to/external/files/weight.fits'
SATURATEDSTAR_MAGLIMIT = 21
SATURATEDSTAR_FILT = 'f200w'
SATURATEDSTAR_APERSIZE = 0.7

# EXTRABAD (e.g. bCGs)
EXTRABAD_USE = False
FN_EXTRABAD = 'path/to/external/files/bCG_residuals.fits'
EXTRABAD_XMATCH_RADIUS = 3*u.arcsec
EXTRABAD_LABEL = 'bCG residuals'

# REGMASK (mask region file of your choice)
REGMASK_USE = True
# if FN_REGMASK == 'AUTO' and USE_GAIA == True, 
# automatically create star masks using WCS tables 
FN_REGMASK = 'path/to/external/files/starspike_mask.reg'
# defines which filters to not create star masks for if AUTO
FILTERS_TO_SKIP = []

### BAD PIXELS
BP_USE = True
BP_FLUXRATIO = (0.7, 0.32)
BP_FLUXRATIO_RANGE = (0, 1.1)
BP_FILT = {'LW':'f444w', 'WEBB':'f444w'}
BP_MAGLIMIT = 26.
BP_APERSIZE = 0.7

### Single-band sources (potential bad pixels and strong emitters)
SB_USE = True
SB_SN_LIMIT = 3
SB_APERSIZE = 0.2
SB_USE_PHOT = True # include the SB selection in the use_phot selection

### ARTIFACTS NEAR BAD PIXELS, EDGES
ANBP_USE = True
ANBP_XMATCH_RADIUS = 3*u.arcsec
ANBP_MIN_NPIX = 10 
ANBP_MAX_NPIX = 1000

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