import os, sys
import multiprocessing
if __name__ == '__main__':
    multiprocessing.set_start_method('fork')

DIR_CONFIG = sys.argv[1]
sys.path.insert(0, DIR_CONFIG)
import config

# Optional arguments after the template set:
#   6th, zeropoint iteration: 'none' (the default), 'iterate' (EAZY's iterate_zp_templates) or 'iterate_spatial'
#        (G. Brammer's bright-source bspline recipe with spatial offsets)
#   7th, EAZY backend: 'standard' (eazy-py as installed, the default) or 'jit' (T. Harvey's numba fork)
# With the zeropoint iteration left out, the backend can be given 6th. The backend must be set up before eazy (and
# numba) are imported.
ZP_MODE_NAMES = ('none', 'iterate', 'iterate_spatial')
EAZY_BACKEND_NAMES = ('standard', 'jit')

OPTIONAL_ARGS = sys.argv[6:]
# check if backend option is first optional argument
if OPTIONAL_ARGS and OPTIONAL_ARGS[0] in EAZY_BACKEND_NAMES:
    OPTIONAL_ARGS = ['none'] + OPTIONAL_ARGS
if len(OPTIONAL_ARGS) > 2:
    raise ValueError(f'eazy_photoz.py takes at most 7 arguments, got extra {OPTIONAL_ARGS[2:]}')

ZP_MODE = OPTIONAL_ARGS[0] if len(OPTIONAL_ARGS) > 0 else 'none'
if ZP_MODE not in ZP_MODE_NAMES:
    raise ValueError(f'zeropoint iteration must be one of {ZP_MODE_NAMES}, not {ZP_MODE!r}')

BACKEND = OPTIONAL_ARGS[1] if len(OPTIONAL_ARGS) > 1 else 'standard'
if BACKEND not in EAZY_BACKEND_NAMES:
    raise ValueError(f'EAZY backend must be one of {EAZY_BACKEND_NAMES}, not {BACKEND!r}')

if BACKEND == 'jit':
    EAZY_JIT_PATH = getattr(config, 'EAZY_JIT_PATH', None)
    EAZY_JIT_THREADS = getattr(config, 'EAZY_JIT_THREADS', None)
    if isinstance(EAZY_JIT_PATH, str):
        EAZY_JIT_PATH = [EAZY_JIT_PATH]
    for path in reversed(EAZY_JIT_PATH or []):
        sys.path.insert(0, path)
    # the fork's prange loops follow NUMBA_NUM_THREADS, which pipelines often pin to 1 for multiprocessing
    if EAZY_JIT_THREADS is None:
        os.environ.pop('NUMBA_NUM_THREADS', None) # numba then uses all cores
    else:
        os.environ['NUMBA_NUM_THREADS'] = str(int(EAZY_JIT_THREADS))

import inspect
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from astropy.table import Table

import eazy
import eazy.utils
import eazy.photoz
import eazy.hdf5
from eazy.param import TranslateFile
print(eazy.__version__)

# only the numba fork has use_numba; refuse to label one backend's output with the other's name
IS_JIT_EAZY = 'use_numba' in inspect.signature(eazy.photoz.PhotoZ.fit_catalog).parameters
if IS_JIT_EAZY != (BACKEND == 'jit'):
    raise RuntimeError(f'EAZY backend {BACKEND!r} requested, but the eazy at {os.path.dirname(eazy.__file__)} is '
                       f'{"the numba fork" if IS_JIT_EAZY else "standard eazy-py"}. Check EAZY_JIT_PATH or the environment.')
print(f'EAZY backend: {BACKEND} ({os.path.dirname(eazy.__file__)})')
FIT_KWARGS = {'use_numba': True} if BACKEND == 'jit' else {}

# Fetch the eazy-photoz data (templates, filters) if they are not already installed
eazy.fetch_eazy_photoz()

# Symlink templates & filters from the eazy-code repository
# envpath = os.getenv('EAZYCODE')
# if envpath is None:
#     envpath = os.path.join(eazy.utils.path_to_eazy_data(), 'eazy-photoz')
# print('EAZYCODE = '+envpath)

# quiet numpy/astropy warnings
import warnings
from astropy.utils.exceptions import AstropyWarning

np.seterr(all='ignore')
warnings.simplefilter('ignore', category=AstropyWarning)

DET_NICKNAME =  sys.argv[2] #'LW_f277w-f356w-f444w'
KERNEL = sys.argv[3] #'f444w'
if 'SUPER' not in sys.argv[4]:
    APERSIZE = str(sys.argv[4]).replace('.', '_')
else:
    APERSIZE = 'SUPER'
TEMPLATES = sys.argv[5]
# output names: standard keeps the historical names, other backends add their name after the template set
TEMPLATE_TAG = TEMPLATES if BACKEND == 'standard' else f'{TEMPLATES}_{BACKEND}'

from config import DIR_CATALOGS, DETECTION_GROUPS, TRANSLATE_FNAME, TARGET_ZP, \
                   FILTERS, MATCH_BAND, PROJECT, VERSION, OVERWRITE, \
                   EAZY_FLOOR, COVERAGE_USE, COV_NAME, COV_SEL_EAZY, \
                   SN_LIM_EAZY, SN_FILT_EAZY, COVERAGE2_USE, COV2_NAME, COV2_SEL_EAZY, \
                   NBANDS_USE, NBANDS_NAME, NBANDS_SEL_EAZY, NBANDS_NLIM_EAZY, \
                   NBANDS2_USE, NBANDS2_NAME, NBANDS2_SEL_EAZY, NBANDS2_NLIM_EAZY

MAG_PRIOR = getattr(config, 'MAG_PRIOR', False)

DET_TYPE = DETECTION_GROUPS[DET_NICKNAME.split('_')[0]]['method']
FULLDIR_CATALOGS = os.path.join(DIR_CATALOGS, f'{DET_NICKNAME}_{DET_TYPE}/{KERNEL}/')
EAZY_PLOT_DIR = os.path.join(FULLDIR_CATALOGS, 'figures/eazy/')
os.makedirs(EAZY_PLOT_DIR, exist_ok=True)
# zeropoint-iteration diagnostic pngs
ZPITER_PLOT_DIR = os.path.join(EAZY_PLOT_DIR, 'zpiter/')
# zeropoint-iteration spatial offsets
ZPSPATIAL_PLOT_DIR = os.path.join(ZPITER_PLOT_DIR, 'spatial_offsets/')   

translate_file = os.path.join(DIR_CONFIG, TRANSLATE_FNAME)
tr = TranslateFile(translate_file)

params = {}

if APERSIZE != 'SUPER':
    nickname = APERSIZE.replace('_', '')
    if len(nickname) == 2:
        nickname += '0' # 07 -> 070
    nickname = 'D'+nickname
else:
    nickname = 'SUPER'

is_zpiter = ''
if ZP_MODE == 'iterate':
    is_zpiter = 'zpiter_'
elif ZP_MODE == 'iterate_spatial':
    is_zpiter = 'zpi-spatial_'

catalog_path = os.path.join(FULLDIR_CATALOGS, f"{PROJECT}_{VERSION}_{DET_NICKNAME.split('_')[0]}_K{KERNEL}_{nickname}_CATALOG.fits")
catalog = Table.read(catalog_path)
if EAZY_FLOOR:
    # set 5% error floor for sources with err<0.05*phot
    for col in catalog.colnames:
        if 'f_' in col:
            SN_mask = (catalog[col]/catalog[col.replace('f_','e_')]) > 20
            catalog[col.replace('f_','e_')][SN_mask] = catalog[col][SN_mask]/20
    params['SYS_ERR'] = 0

else: params['SYS_ERR'] = 0.05

# rewrite without the data_mask columns, so masked fluxes reach EAZY as NaN (eazy reads the stored values and
# ignores '<col>.mask'); one file per template set and backend, since those runs can share a catalog concurrently
catalog_path = catalog_path.replace('.fits', f'.{TEMPLATE_TAG}.ezinput.fits')
catalog.write(catalog_path, overwrite=True)


params['CATALOG_FILE'] = catalog_path
params['MAIN_OUTPUT_FILE'] = os.path.join(FULLDIR_CATALOGS, f"{PROJECT}_{VERSION}_{DET_NICKNAME.split('_')[0]}_K{KERNEL}_{nickname}_{is_zpiter}CATALOG.{TEMPLATE_TAG}.eazypy")
zout_name = os.path.join(FULLDIR_CATALOGS, f'{PROJECT}_{VERSION}_{DET_NICKNAME.split("_")[0]}_K{KERNEL}_{nickname}_{is_zpiter}CATALOG_{TEMPLATE_TAG}.zout.fits')

if MAG_PRIOR:
    params['APPLY_PRIOR'] = 'y'
    PRIOR_FILE = getattr(config, 'PRIOR_FILE', 'F160W')
    if PRIOR_FILE.upper() == 'F160W':
        params['PRIOR_FILE'] = f'templates/prior_F160W_TAO.dat'
    elif PRIOR_FILE.upper() == 'K':
        params['PRIOR_FILE'] = f'templates/prior_K_TAO.dat'
    elif PRIOR_FILE.upper() == 'R':
        params['PRIOR_FILE'] = f'templates/prior_R_extend.dat'
    else:
        raise ValueError(f'PRIOR_FILE {PRIOR_FILE.upper()} unknown; known: F160W, K, or R')
else:
    params['APPLY_PRIOR'] = 'n'
# the prior filter is still used for things like ZP iteration even if mag prior is off
# default to f160w if not set
PRIOR_FILTER = getattr(config, 'PRIOR_FILTER', 'f160w')
params['PRIOR_FILTER'] = int(tr.trans[f'f_{PRIOR_FILTER.lower()}'][1:])
params['PRIOR_ABZP'] = TARGET_ZP
params['MW_EBV'] = 0.0
params['CAT_HAS_EXTCORR'] = 'y'
params['N_MIN_COLORS'] = 2
params['Z_COLUMN'] = 'z_phot'
params['USE_ZSPEC_FOR_REST'] = 'n'

# T. Harvey's audit fixes exist only in the jit fork (eazy.fixes, switched by the AUDIT_FIXES parameter). A fork
# checkout from before the audit has no eazy.fixes and silently ignores AUDIT_FIXES, so refuse to run with the
# fixes requested there; after PhotoZ is set up, the setting is checked again on the objects it built.
EAZY_FIXES = bool(getattr(config, 'EAZY_FIXES', False))
if BACKEND == 'jit':
    import importlib.util
    if EAZY_FIXES and importlib.util.find_spec('eazy.fixes') is None:
        raise RuntimeError(f'EAZY_FIXES=True, but the eazy at {os.path.dirname(eazy.__file__)} has no audit fixes '
                           '(no eazy.fixes module): update the fork, or set EAZY_FIXES=False')
    params['AUDIT_FIXES'] = 'y' if EAZY_FIXES else 'n'
elif EAZY_FIXES:
    print('EAZY_FIXES=True applies only to the jit backend: standard eazy-py runs without the audit fixes.')
FIXES_TAG = params['AUDIT_FIXES'] if BACKEND == 'jit' else 'none'   # recorded in the zout header (EZFIXES)

UBVJ_FILTERS = [153,154,155,161] # Maiz-Appellaniz & 2MASS

RF_FILTERS = [270, 274] # UV tophat
RF_FILTERS += [120, 121] # GALEX
RF_FILTERS += [156, 157, 158, 159, 160] #SDSS
RF_FILTERS += [161, 162, 163] # 2MASS
RF_FILTERS += [414, 415, 416] # synthetic ugi (Antwi-Danso+22)


params['Z_MAX'] = 20. #30.
params['Z_STEP'] = 0.005 #005

TEMPLATE_PARAM_FILES = {
    'fsps_full': 'templates/fsps_full/tweak_fsps_QSF_12_v3.param',
    'sfhz': 'templates/sfhz/carnall_sfhz_13.param',
    'sfhz_blue': 'templates/sfhz/blue_sfhz_13.param',
    'sfhz_blue_agn': 'templates/sfhz/agn_blue_sfhz_13.param',
    'larson': 'templates/LarsonTemp/newtemp_fsps_L22tweaked_v2.param',
}
try:  # a config can add template sets or point a name at its own param file
    from config import TEMPLATE_PARAM_FILES as _config_template_files
    TEMPLATE_PARAM_FILES.update(_config_template_files)
except ImportError:
    pass
if TEMPLATES not in TEMPLATE_PARAM_FILES:
    raise ValueError(f'Template set {TEMPLATES} unknown; known: {sorted(TEMPLATE_PARAM_FILES)} (add it to TEMPLATE_PARAM_FILES in config)')
params['TEMPLATES_FILE'] = TEMPLATE_PARAM_FILES[TEMPLATES]
print(f'Templates: {TEMPLATES} -> {params["TEMPLATES_FILE"]}')

params['VERBOSITY'] = 1

# Fit settings that the zout file name does not record. They are written to the zout header, and an existing zout
# made with different settings is refit rather than reused (like DETHASH for the detection). The prior file and
# filter only matter when the prior is applied, so they are 'none' when it is not.
FIT_SETTINGS = {
                'EZFIXES': (FIXES_TAG, 'jit fork audit fixes (none: standard backend)'),
                'EZPRIOR': (params['APPLY_PRIOR'], 'apparent-magnitude prior applied'),
                'EZPRFILE': (os.path.basename(params['PRIOR_FILE']) if MAG_PRIOR else 'none', 'magnitude prior file'),
                'EZPRFILT': (params['PRIOR_FILTER'] if MAG_PRIOR else 'none',
                            f'magnitude prior filter (f_{PRIOR_FILTER.lower()})' if MAG_PRIOR else 'magnitude prior filter'),
               }

def recorded_fit_settings(path):
    # the settings an existing zout was made with; None where it cannot be told
    from astropy.io import fits
    import re
    h = fits.getheader(path, 1)
    rec = {k: h.get(k, None) for k in FIT_SETTINGS}
    if rec['EZFIXES'] is None:
        # made before the EZFIXES card: taken to be without the fixes (refit when they are requested)
        rec['EZFIXES'] = 'n' if BACKEND == 'jit' else 'none'
    if rec['EZPRIOR'] is None and 'PRIOR' in h:
        # made before the EZPRIOR cards: eazy's own PRIOR card says whether the prior was applied, and its comment
        # names the prior file; the prior filter was not recorded
        rec['EZPRIOR'] = 'y' if h['PRIOR'] else 'n'
        if not h['PRIOR']:
            rec['EZPRFILE'] = rec['EZPRFILT'] = 'none'
        else:
            m = re.search(r'\((.+)\)', h.comments['PRIOR'])
            rec['EZPRFILE'] = os.path.basename(m.group(1)) if m else None
    return rec

print(zout_name)
RERUN_SETTINGS = False
if not OVERWRITE and os.path.exists(zout_name):
    made_with = recorded_fit_settings(zout_name)
    changed = [f'{k} {"unknown" if made_with[k] is None else made_with[k]} -> {v}'
               for k, (v, _) in FIT_SETTINGS.items() if made_with[k] != v]
    if changed:
        print(f'{os.path.basename(zout_name)} was made with other fit settings ({"; ".join(changed)}): '
              f'rerunning EAzY.')
        RERUN_SETTINGS = True
if OVERWRITE or RERUN_SETTINGS or not os.path.exists(zout_name):
    ez = eazy.photoz.PhotoZ(param_file=None,  #cosmology=WMAP9,
                                translate_file=translate_file,
                                zeropoint_file=None, params=params,
                                load_prior=False, load_products=False)

    if BACKEND == 'jit':
        # the fixes actually in use: the PhotoZ object, and the templates and template grid it built (each stores
        # the setting it was created with)
        built = {'PhotoZ': ez.audit_fixes}
        built.update({f'template {i}': t.audit_fixes for i, t in enumerate(getattr(ez, 'templates', []))
                      if 'audit_fixes' in getattr(t, '__dict__', {})})
        if 'audit_fixes' in getattr(getattr(ez, 'tempfilt', None), '__dict__', {}):
            built['template grid'] = ez.tempfilt.audit_fixes
        wrong = [k for k, v in built.items() if bool(v) != EAZY_FIXES]
        if wrong:
            raise RuntimeError(f'EAZY_FIXES = {EAZY_FIXES}, but the audit fixes are {not EAZY_FIXES} in: '
                               f'{", ".join(wrong)}')
        print(f'EAZY audit fixes: {"on" if EAZY_FIXES else "off"} (checked on {len(built)} objects)')

    print(ez.cosmology)

    NITER = 5
    NBIN = np.minimum(ez.NOBJ//100, 180)

    ez.cat = ez.cat.filled(-99)
    # ez.cat = Table(ez.cat, masked=False)

    ez.param.params['VERBOSITY'] = 1.

    
    main_output_file = ez.param.params['MAIN_OUTPUT_FILE']

    if ZP_MODE == 'iterate':
        # EAZY names the pngs it saves during the zeropoint iteration (_zp_NNN.png)
        # after MAIN_OUTPUT_FILE, so point it into ZPITER_PLOT_DIR while iterating
        os.makedirs(ZPITER_PLOT_DIR, exist_ok=True)
        ez.param.params['MAIN_OUTPUT_FILE'] = os.path.join(ZPITER_PLOT_DIR, os.path.basename(main_output_file))
        for iter in range(NITER):
            print('Iteration: ', iter)

            sn = ez.fnu/ez.efnu
            clip = (sn > 10).sum(axis=1) > 6
            clip &= ez.cat['use_phot'] == 1
            ez.iterate_zp_templates(idx=ez.idx[clip], update_templates=False,
                                    update_zeropoints=True, iter=iter, n_proc=8,
                                    save_templates=False, error_residuals=(iter > 0),
                                    NBIN=NBIN, get_spatial_offset=False)

    if ZP_MODE == 'iterate_spatial':
        # save spatial offsets specifically to another sub-directory
        os.makedirs(ZPSPATIAL_PLOT_DIR, exist_ok=True)
        
        # bright-source bspline residual iteration (G. Brammer's recipe)
        bright = (TARGET_ZP - 2.5*np.log10(ez.cat[f'f_{MATCH_BAND}']) ) < 26
        bright &= ez.cat['use_phot'] == 1
        # reference filter is PRIOR_FILTER if set, defaults to MATCH_BAND
        REF_BAND = getattr(config, 'PRIOR_FILTER', MATCH_BAND).lower()
        ref_filter = ez.f_numbers[list(ez.flux_columns).index(f'f_{REF_BAND}')]
        zp_iter = 0
        ez.fit_catalog(n_proc=8, selection=bright, **FIT_KWARGS)

        while zp_iter < 3:
            # switch to spatial offset directory
            ez.param.params['MAIN_OUTPUT_FILE'] = os.path.join(ZPSPATIAL_PLOT_DIR, os.path.basename(main_output_file))
            zp_iter += 1

            _ = ez.residuals(ref_filter=ref_filter, use_bspline=True, update_zeropoints=True, selection=bright,
                            update_templates=False)
            ez.fit_at_zbest()

            #spatial zeropoints
            if (zp_iter > 1):
                ez.spatial_statistics(apply=True, cmap='cubehelix', nbin=(25, 25), close=True,
                                        catalog_mask=bright, save_results=False, output_suffix=f'.{zp_iter:03d}')

            print('# ix filt f_number zp')
            print(f'# iter {zp_iter}')
            for i in np.argsort(ez.lc):
                print(f"{i:2} {ez.flux_columns[i].split('_')[0]:12} {ez.f_numbers[i]:3} {ez.zp[i]:.3f}")

            _ = ez.fit_catalog(n_proc=8, selection=bright, **FIT_KWARGS)

            _ = ez.residuals(ref_filter=ref_filter, use_bspline=True, update_zeropoints=False, selection=bright,
                            update_templates=False)

            # switch to zpiter directory
            ez.param.params['MAIN_OUTPUT_FILE'] = os.path.join(ZPITER_PLOT_DIR, os.path.basename(main_output_file))
            _.savefig(f"{ez.param.params['MAIN_OUTPUT_FILE']}.residuals.{zp_iter:03d}.png")

    ez.param.params['MAIN_OUTPUT_FILE'] = main_output_file   # the h5 and other outputs stay in FULLDIR_CATALOGS

    # Turn off error corrections derived above
    # ez.efnu = ez.efnu_orig
    ez.set_sys_err(positive=True)
    if MAG_PRIOR:
        ez.set_prior(verbose=True)

    # Full catalog
    sample = ez.idx # all

    ez.fit_catalog(sample, n_proc=8, prior=MAG_PRIOR, beta_prior=False, **FIT_KWARGS)

    comp_sel = ez.cat['use_phot']==1
    if COVERAGE_USE and COV_SEL_EAZY:
        comp_sel &= ez.cat[f'flag_{COV_NAME.lower()}_coverage'] == 1
    if COVERAGE2_USE and COV2_SEL_EAZY:
        comp_sel &= ez.cat[f'flag_{COV2_NAME.lower()}_coverage'] == 1
    if NBANDS_USE and NBANDS_SEL_EAZY:
        comp_sel &= (ez.cat[f'n_bands_{NBANDS_NAME.lower()}'] >= NBANDS_NLIM_EAZY)
    if NBANDS2_USE and NBANDS2_SEL_EAZY:
        comp_sel &= (ez.cat[f'n_bands_{NBANDS2_NAME.lower()}'] >= NBANDS2_NLIM_EAZY)
    if SN_FILT_EAZY.lower() != 'kron':
        comp_sel &= (ez.cat[f'f_{SN_FILT_EAZY}']/ez.cat[f'e_{SN_FILT_EAZY}']) > SN_LIM_EAZY
    else:
        comp_sel &= (ez.cat[f'faper_{SN_FILT_EAZY.upper()}']/ez.cat[f'eaper_{SN_FILT_EAZY.upper()}']) > SN_LIM_EAZY

    if 'z_spec' in ez.cat.colnames: # no z_spec column when ZSPEC is None
        ez.zphot_zspec(include_errors=False, zmax=np.nanmax(ez.cat['z_spec'])+1e-16,
                       selection=comp_sel, title=PROJECT.upper())
        fig = plt.gcf()
        fig.savefig(os.path.join(EAZY_PLOT_DIR, f'{PROJECT}_{VERSION}_{DET_NICKNAME.split("_")[0]}_K{KERNEL}_{nickname}_{is_zpiter}CATALOG_{TEMPLATE_TAG}.photoz-specz.pdf'))


else:
    print('EAzY will not be rerun. Check OVERWRITE param in config '
          'if this is not the desired effect.')

    pcat = Table.read(catalog_path).filled(-99)
    # pcat = Table(Table.read(catalog_path), masked=False)
    if 'z_spec' not in pcat.colnames: # no z_spec column when ZSPEC is None: nothing to plot
        sys.exit()
    ezcat = Table.read(zout_name).filled(-99)
    zbest = ezcat['z_phot']
    ZSPEC = ezcat['z_spec']

    selection = pcat['use_phot']==1
    if COVERAGE_USE and COV_SEL_EAZY:
        selection &= pcat[f'flag_{COV_NAME.lower()}_coverage'] == 1
    if COVERAGE2_USE and COV2_SEL_EAZY:
        selection &= pcat[f'flag_{COV2_NAME.lower()}_coverage'] == 1
    if NBANDS_USE and NBANDS_SEL_EAZY:
        selection &= (pcat[f'n_bands_{NBANDS_NAME.lower()}'] >= NBANDS_NLIM_EAZY)
    if NBANDS2_USE and NBANDS2_SEL_EAZY:
        selection &= (pcat[f'n_bands_{NBANDS2_NAME.lower()}'] >= NBANDS2_NLIM_EAZY)
    if SN_FILT_EAZY.lower() != 'kron':
        selection &= (pcat[f'f_{SN_FILT_EAZY}']/pcat[f'e_{SN_FILT_EAZY}']) > SN_LIM_EAZY
    else:
        selection &= (pcat[f'faper_{SN_FILT_EAZY.upper()}']/pcat[f'eaper_{SN_FILT_EAZY.upper()}']) > SN_LIM_EAZY
    
    fig = eazy.utils.zphot_zspec(zbest, ZSPEC, 
                        zlimits=None, title=PROJECT.upper(),
                        selection=selection, min_zphot=0.02, 
                        zmin=0, zmax=np.nanmax(pcat['z_spec'])+1e-16)
    fig = plt.gcf()
    fig.savefig(os.path.join(EAZY_PLOT_DIR, f'{PROJECT}_{VERSION}_{DET_NICKNAME.split("_")[0]}_K{KERNEL}_{nickname}_{is_zpiter}CATALOG_{TEMPLATE_TAG}.photoz-specz.pdf'))
    del pcat
    del ezcat
    sys.exit()

zout, hdu = ez.standard_output(rf_pad_width=0.5, rf_max_err=2, n_proc=2,
                               prior=MAG_PRIOR, beta_prior=False,
                               UBVJ=UBVJ_FILTERS,
                               extra_rf_filters = RF_FILTERS, **FIT_KWARGS)

ez.fit_phoenix_stars()
star_coln = ['star_chi2', 'star_min_ix', 'star_min_chi2', 'star_min_chinu']

for coln in star_coln:
    zout[coln] = ez.__dict__[coln]
    print(coln)

u_v = -2.5*np.log10(zout['restU'] / zout['restV'])
v_j = -2.5*np.log10(zout['restV'] / zout['restJ'])

def uvj_sel(v_j):
    ret = 0.72*v_j + 0.75
    ret[v_j >= 1.6] = 1E20
    ret[v_j < 0.9] = 1.4
    return ret

clas = np.nan * np.ones(len(zout), dtype=int)
out = uvj_sel(v_j)
clas[u_v >= out] = 1 # QG
clas[u_v < out] = 0 # SF
clas[(u_v > 2.4) | (u_v < 0.0) | (v_j < -0.6)  | (v_j > 2.0)] = -1
clas[np.isnan(u_v) | np.isnan(v_j)] = -1

zout['u_v'] = u_v
zout['v_j'] = v_j
zout['uvj_class'] = clas

eazy_ok = (zout['z_phot']>0) & np.isfinite(zout['mass']) & (zout['z_phot_chi2'] < 300)
if 'z_ml_edge' in zout.colnames:
    # the numba fork puts failed fits on a z-grid edge (z_phot = 0.01) instead of z_phot = -1, and flags them here
    eazy_ok &= zout['z_ml_edge'] == 0
zout['flag_eazy'] = np.where(eazy_ok, 1, 0)
zout.meta['EZBACKND'] = BACKEND
zout.meta.update(FIT_SETTINGS)   # EZFIXES, EZPRIOR, EZPRFILE, EZPRFILT
zout.meta['EZVERSN'] = str(eazy.__version__)

zout.write(os.path.join(FULLDIR_CATALOGS, zout_name), overwrite=True)

eazy.hdf5.write_hdf5(ez, h5file=ez.param['MAIN_OUTPUT_FILE'] + '.h5')

# Diagnostics

# 1. mod - obs vs. lam; whisker plot
diff = ez.fnu - ez.fmodel
rel_diff = diff / ez.fmodel
ztest = diff / ez.efnu
dmag = -2.5*np.log10(ez.fnu/ez.fmodel)

for test, ylabel, fname in zip((rel_diff, ztest, dmag),
                        ('Relative Flux $\\frac{\\rm{observed}-\\rm{model}}{\\rm{model}}$', '$f$-test $\\frac{\\rm{observed}-\\rm{model}}{\\rm{uncertainty}}$', '$\\Delta$Mag observed - model (AB)'),
                        ('reldiff_wav', 'ztest_wav', 'dmag_wav')
                        ):

    fig, ax = plt.subplots(figsize=(10,5))
    ax.axhline(0, ls='solid', c='grey')

    if test is ztest:
        ax.set_ylim(-3, 3)
        hline = 1
        ax.set_yticks((-2, 0, 2), ('$-2\\sigma$', '$0\\sigma$', '$2\\sigma$'))
    else:
        ax.set_ylim(-0.35, 0.35)
        hline = 0.1
    ax.axhline(hline, ls=(0, (1, 10)), c='grey')
    ax.axhline(-hline, ls=(0, (1, 10)), c='grey')
    axt = ax.twiny()

    test_ls = []
    for i, filt in enumerate(FILTERS):

        mag = TARGET_ZP - 2.5*np.log10(ez.fnu[:,i])
        snr = (ez.fnu/ez.efnu)[:,i]

        depth = TARGET_ZP - 2.5*np.log10( np.median(ez.fnu[:,i][(snr > 2.9) & (snr < 3.1)]) )

        sanity = ez.cat['use_phot'] == 1
        sanity &= snr > 3
        sanity &= ~np.isnan(mag)

        test_ls.append(test[sanity, i])

    axt.boxplot(test_ls, vert=True, positions=ez.pivot*1e-4, widths=0.1, tick_labels=FILTERS, flierprops={'marker':'.', 'markersize':2, 'alpha':0.1})
    axt.set(xlim=(0.05, 5))
    ax.set(xlim=(0.1, 5), xlabel='Observed Wavelength ($\\mu$m)', ylabel=ylabel)

    fig.tight_layout()
    fig.savefig(os.path.join(EAZY_PLOT_DIR, f'{PROJECT}_{VERSION}_{DET_NICKNAME.split("_")[0]}_K{KERNEL}_{nickname}_{is_zpiter}CATALOG_{TEMPLATE_TAG}_{fname}.pdf'))


# 2. mod - obs vs. z, per band
diff = ez.fnu - ez.fmodel
rel_diff = diff / ez.fmodel
ztest = diff / ez.efnu
dmag = -2.5*np.log10(ez.fnu/ez.fmodel)

for test, ylabel, fname in zip((rel_diff, ztest, dmag),
                        ('Relative Flux $\\frac{\\rm{observed}-\\rm{model}}{\\rm{model}}$', '$f$-test $\\frac{\\rm{observed}-\\rm{model}}{\\rm{uncertainty}}$', '$\\Delta$Mag observed - model (AB)'),
                        ('reldiff_z', 'ztest_z', 'dmag_z')
                        ):

    fig, axes = plt.subplots(nrows=int(ez.NFILT/2.), ncols=2, figsize=(10, 2*int(ez.NFILT/2.+1)), sharey=True, sharex=True)
    [ax.set_xlabel('$z_{\\rm phot}$') for ax in axes[-1]]
    axes = axes.flatten()
    axes[-1].set(xlim=(0, 6.3))
    fig.suptitle(ylabel, y=0.99, fontsize=20)

    from webb_tools import histedges_equalN, binned_med

    for i, (filt, ax) in enumerate(zip(FILTERS, axes)):

        ax.axhline(0, ls='solid', c='grey')
        if test is ztest:
            ax.set_ylim(-3, 3)
            hline = 1
            ax.set_yticks((-2, 0, 2), ('$-2\\sigma$', '$0\\sigma$', '$+2\\sigma$'))
        else:
            ax.set_ylim(-0.35, 0.35)
            hline = 0.1
        ax.axhline(hline, ls=(0, (1, 10)), c='grey')
        ax.axhline(-hline, ls=(0, (1, 10)), c='grey')

        ax.text(0.05, 0.8, filt, transform=ax.transAxes, fontsize=15)

        snr = (ez.fnu/ez.efnu)[:,i]

        sanity = ez.cat['use_phot'] == 1
        sanity &= snr > 5

        ebins = histedges_equalN(ez.zbest[sanity], 15)
        nbins, bin_centers, bmed, bstd = binned_med(ez.zbest[sanity], test[sanity, i], bins=ebins)

        ax.scatter(ez.zbest[sanity], test[sanity, i], c='grey', s=1, alpha=0.1)
        ax.plot(bin_centers, bmed, c='royalblue')
        ax.fill_between(bin_centers, bstd[0], bstd[1], color='royalblue', alpha=0.2)

        delta = np.nanmedian(test[sanity,i])
        ax.text(0.65, 0.8, f'$\\Delta={delta:2.3f}$', transform=ax.transAxes, fontsize=15)

    fig.tight_layout()
    fig.savefig(os.path.join(EAZY_PLOT_DIR, f'{PROJECT}_{VERSION}_{DET_NICKNAME.split("_")[0]}_K{KERNEL}_{nickname}_{is_zpiter}CATALOG_{TEMPLATE_TAG}_{fname}.pdf'))



# 3. Same as 2 but with respect to mag
diff = ez.fnu - ez.fmodel
rel_diff = diff / ez.fmodel
ztest = diff / ez.efnu
dmag = -2.5*np.log10(ez.fnu/ez.fmodel)

for test, ylabel, fname in zip((rel_diff, ztest, dmag),
                        ('Relative Flux $\\frac{\\rm{observed}-\\rm{model}}{\\rm{model}}$', '$f$-test $\\frac{\\rm{observed}-\\rm{model}}{\\rm{uncertainty}}$', '$\\Delta$Mag observed - model (AB)'),
                        ('reldiff_mag', 'ztest_mag', 'dmag_mag')
                        ):

    fig, axes = plt.subplots(nrows=int(ez.NFILT/2.), ncols=2, figsize=(10, 2*int(ez.NFILT/2.+1)), sharey=True, sharex=True)
    [ax.set_xlabel('Mag (AB)') for ax in axes[-1]]
    axes = axes.flatten()
    axes[-1].set(xlim=(19, 31))
    fig.suptitle(ylabel, y=0.99, fontsize=20)

    from webb_tools import histedges_equalN, binned_med

    for i, (filt, ax) in enumerate(zip(FILTERS, axes)):

        ax.axhline(0, ls='solid', c='grey')
        if test is ztest:
            ax.set_ylim(-3, 3)
            hline = 1
            ax.set_yticks((-2, 0, 2), ('$-2\\sigma$', '$0\\sigma$', '$+2\\sigma$'))
        else:
            ax.set_ylim(-0.35, 0.35)
            hline = 0.1
        ax.axhline(hline, ls=(0, (1, 10)), c='grey')
        ax.axhline(-hline, ls=(0, (1, 10)), c='grey')

        ax.text(0.05, 0.8, filt, transform=ax.transAxes, fontsize=15)

        mag = TARGET_ZP - 2.5*np.log10(ez.fnu[:,i])
        snr = (ez.fnu/ez.efnu)[:,i]

        # depth = TARGET_ZP - 2.5*np.log10( np.median(ez.fnu[:,i][(snr > 2.9) & (snr < 3.1)]) )

        ax.axvline(depth, ls='dashed', c='royalblue')

        sanity = ez.cat['use_phot'] == 1
        sanity &= snr > 5
        # sanity &= ~np.isnan(mag)

        ebins = histedges_equalN(mag[sanity], 15)
        nbins, bin_centers, bmed, bstd = binned_med(mag[sanity], test[sanity, i], bins=ebins)

        ax.scatter(mag[sanity], test[sanity, i], c='grey', s=1, alpha=0.1)
        ax.plot(bin_centers, bmed, c='royalblue')
        ax.fill_between(bin_centers, bstd[0], bstd[1], color='royalblue', alpha=0.2)

        delta = np.nanmedian(test[sanity,i])
        ax.text(0.65, 0.8, f'$\\Delta={delta:2.3f}$', transform=ax.transAxes, fontsize=15)

    fig.tight_layout()
    fig.savefig(os.path.join(EAZY_PLOT_DIR, f'{PROJECT}_{VERSION}_{DET_NICKNAME.split("_")[0]}_K{KERNEL}_{nickname}_{is_zpiter}CATALOG_{TEMPLATE_TAG}_{fname}.pdf'))

# Basic properties

import numpy as np

fig, axes = plt.subplots(ncols=4, nrows=1, figsize=(4*5, 5))

qg = zout['uvj_class'] == 1
sanity = ez.cat['use_phot'] == 1

# z vs. M
axes[0].scatter(zout['z_phot'][sanity], np.log10(zout['mass'][sanity]), s=3, c='grey', alpha=0.3)
axes[0].scatter(zout['z_phot'][qg & sanity], np.log10(zout['mass'][qg & sanity]), s=3, c='orange')
axes[0].set(xlabel='$z_{\\rm phot}$', ylabel=r'$\log_{10}(\mathcal{M}\/\mathcal{M}_\odot)$')

# M vs. SFR
axes[1].scatter(np.log10(zout['mass'][sanity]), np.log10(zout['sfr']/zout['mass'])[sanity], s=3, c='grey', alpha=0.3)
axes[1].scatter(np.log10(zout['mass'][qg & sanity]), np.log10(zout['sfr'][qg & sanity]/zout['mass'][qg & sanity]), s=3, c='orange')
axes[1].set(xlabel=r'$\log_{10}(\mathcal{M}\/\mathcal{M}_\odot)$', ylabel=r'$\log$_{10}({\\rm sSFR}}/\mathcal{M}_\odot{\rm yr}^{-1})$')

# UVJ
axes[2].scatter(zout['v_j'][sanity], zout['u_v'][sanity], s=3, c='grey', alpha=0.3)
axes[2].scatter(zout['v_j'][qg & sanity], zout['u_v'][qg & sanity], s=3, c='orange')
axes[2].set(xlabel='$V-J$', ylabel='$U-V$', xlim=(-0.6, 2.0), ylim=(0, 2.4))

# MATCH_BAND
bins = np.arange(17, 30, 0.5)
axes[3].hist(TARGET_ZP - 2.5*np.log10(ez.cat['f_'+MATCH_BAND])[sanity], bins=bins, color='grey')
axes[3].hist(TARGET_ZP - 2.5*np.log10(ez.cat['f_'+MATCH_BAND])[qg & sanity], bins=bins, color='orange')
axes[3].set(xlabel=MATCH_BAND.upper())
axes[3].semilogy()

fig.tight_layout()
fig.savefig(os.path.join(EAZY_PLOT_DIR, f'{PROJECT}_{VERSION}_{DET_NICKNAME.split("_")[0]}_K{KERNEL}_{nickname}_{is_zpiter}CATALOG_{TEMPLATE_TAG}_properties_scatter.pdf'))
