# Pipeline example

# Load config and hand to aper-py
import sys
import subprocess

def run(process):
    subprocess.run(process, shell=True, check=True)

DIR_CONFIG = '/path/to/here/scripts/'
PATH_APERPY = '/path/to/software/aperpy/src'

sys.path.insert(0, DIR_CONFIG)
from config import DETECTION_NICKNAMES, KERNELS, PHOT_APER, TEMPLATE_SETS, ITERATE_ZP

import config
EAZY_APERS = getattr(config, 'EAZY_APERS', ['SUPER'] + PHOT_APER)
EAZY_BACKENDS = getattr(config, 'EAZY_BACKENDS', ['standard'])

resample = False
subtract = False
make_psf = False
convolve = False
make_detection = False
make_catalogs = False
run_eazy = False

# Re-sample SW (or exp files) to 40mas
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
   
    # Make and combine catalogs
    if make_catalogs:
        for kern in KERNELS:
            run(f'python {PATH_APERPY}/source_extract.py {DIR_CONFIG} {det_nickname} {kern}')
            run(f'python {PATH_APERPY}/combine_catalogs_kronlike.py {DIR_CONFIG} {det_nickname} {kern}')
            run(f'python {PATH_APERPY}/make_supercatalog.py {DIR_CONFIG} {det_nickname} {kern}')

if run_eazy:
    # Run eazy-photoz 
    for det_nickname in DETECTION_NICKNAMES:
        for kern in KERNELS:
            for aper in EAZY_APERS:
                for template in TEMPLATE_SETS:
                    for izp in ITERATE_ZP:
                        for backend in EAZY_BACKENDS:
                            print(det_nickname, kern, aper, template, izp, backend)
                            run(f'python {PATH_APERPY}/eazy_photoz.py {DIR_CONFIG} {det_nickname} {kern} {aper} {template} {izp} {backend}')

