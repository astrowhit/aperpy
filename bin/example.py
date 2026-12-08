# Pipeline example

# Load config and hand to aper-py
import os, sys
import subprocess

def run(process):
    subprocess.run(process,shell=True,check=True)

DIR_CONFIG = '/path/to/here/scripts/'
PATH_APERPY = '/path/to/software/aperpy/src'

sys.path.insert(0, DIR_CONFIG)
from config import DETECTION_NICKNAMES, KERNELS, PHOT_APER, TEMPLATE_SETS, ITERATE_ZP
try:
    from config import EAZY_BACKENDS
except ImportError:
    EAZY_BACKENDS = ['standard']

resample = False
subtract = False
make_psf = False
convolve = False
make_detection = False
make_catalogs = False
run_abckron = False   # ABC-Kron tot_cor_abc column on the SUPER catalogs (src/abckron_totcor.py)
run_eazy = False

# Re-sample SW to 40mas
if resample:
    run(f'python {PATH_APERPY}/resample.py {DIR_CONFIG}')

# Subtract Sky or subtract cluster (+ sky)
if subtract:
    run(f'python {PATH_APERPY}/subtract_background.py {DIR_CONFIG}')

# Make PSFs
if make_psf:
    run(f'python {PATH_APERPY}/make_psfs.py {DIR_CONFIG}')

# Convolve images
if convolve:
    for kern in KERNELS:
        run(f'python {PATH_APERPY}/convolve_images.py {DIR_CONFIG} {kern}') 

for det_nickname in DETECTION_NICKNAMES:
    # # Make detection
    if make_detection:
        run(f'python {PATH_APERPY}/build_detection.py {DIR_CONFIG} {det_nickname}')
   
for det_nickname in DETECTION_NICKNAMES:
    # Make and combine catalogs
    if make_catalogs:
        for kern in KERNELS:
            run(f'python {PATH_APERPY}/source_extract.py {DIR_CONFIG} {det_nickname} {kern}')
            run(f'python {PATH_APERPY}/combine_catalogs_kronlike.py {DIR_CONFIG} {det_nickname} {kern}')
            run(f'python {PATH_APERPY}/make_supercatalog.py {DIR_CONFIG} {det_nickname} {kern}')

if run_abckron:
    # ABC-Kron tot_cor_abc on the SUPER catalogs (https://github.com/ivolabbe/abckron). Without a model the field is
    # calibrated first (about 25 min on 8 cores for a 7500 x 7500 px image; cached in <catalog dir>/abckron/).
    # apply: 'none' (only add tot_cor_abc), 'rescale' (correct the totals) or 'aper' (from aperture fluxes)
    # Only noise-equal detections: ABC-Kron needs S/N = optavg / opterr (not chi-mean).
    ABCKRON = dict(model=None, apply='none')
    from config import DETECTION_GROUPS
    for det_nickname in DETECTION_NICKNAMES:
        if DETECTION_GROUPS[det_nickname.split('_')[0]]['method'] != 'noise-equal':
            continue
        for kern in KERNELS:
            opts = f"--apply {ABCKRON['apply']}" + (f" --abckron-model {ABCKRON['model']}" if ABCKRON['model'] else '')
            run(f'python {PATH_APERPY}/abckron_totcor.py {DIR_CONFIG} {det_nickname} {kern} {opts}')

if run_eazy:
    # Run eazy-photoz 
    for det_nickname in DETECTION_NICKNAMES:
        for kern in KERNELS:
            for APER in ['SUPER'] + PHOT_APER:
                for template in TEMPLATE_SETS:
                    for backend in EAZY_BACKENDS:
                        run(f'python {PATH_APERPY}/eazy_photoz.py {DIR_CONFIG} {det_nickname} {kern} {APER} {template} {ITERATE_ZP} {backend}')

