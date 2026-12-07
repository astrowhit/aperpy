

import sys, os
import glob
from astropy.io import fits
from astropy.wcs import WCS, utils
from astropy.nddata import block_reduce, block_replicate
import numpy as np

import sys
PATH_CONFIG = sys.argv[1]
sys.path.insert(0, PATH_CONFIG)

from config import DIR_IMAGES, SW_FILTERS, BLOCK_WHT_REPLACE,\
                   BORROW_HEADER_FILE, PIXEL_SCALE, USE_EXPTIME

print(os.path.join(DIR_IMAGES,f'*_sci.fits*'))
SCI_FILENAMES = list(glob.glob(os.path.join(DIR_IMAGES,f'*_sci.fits*')))
BORROW_HEADER = fits.getheader(BORROW_HEADER_FILE)
PIXEL_SCALE_STR = f'{round(1000*PIXEL_SCALE):d}'

os.makedirs(f'{DIR_IMAGES}raw/', exist_ok=True)

for filename in SCI_FILENAMES:

    print(filename)
    is_ok = False
    for band in SW_FILTERS:
        if band.lower() in filename and 'block40' not in filename:
            is_ok = True
    if not is_ok:
        continue

    header = fits.getheader(filename)
    wcs = WCS(header)
    pcs = np.round(utils.proj_plane_pixel_scales(wcs)[0] * 3600, 2)
    if pcs == PIXEL_SCALE: continue

    # print(filename.split('/')[-1])
    sci = fits.getdata(filename)
    wht_filename = filename.replace(*BLOCK_WHT_REPLACE)
    wht = fits.getdata(wht_filename)

    print('Reading from...')
    print(filename)
    print(wht_filename)

    scale = int(round(PIXEL_SCALE/pcs)) # int() alone truncates 0.06/0.02 = 2.9999999999999996 to 2
    assert scale >= 1 and np.isclose(scale * pcs, PIXEL_SCALE), f'{pcs}"/px does not block-sum to {PIXEL_SCALE}"/px'
    block_wht = block_reduce(wht, scale, func=np.sum) / (scale**2)**2
    block_sci = block_reduce(sci*wht, scale, func=np.sum) / block_wht / (scale**2)

    block_sci[~np.isfinite(block_sci)]=0.
    block_wht[~np.isfinite(block_wht)]=0.

    cols = ['CRPIX1',
    'CRPIX2',
    'CDELT1',
    'CDELT2',
    'CUNIT1',
    'CUNIT2',
    'CTYPE1',
    'CTYPE2',
    'CRVAL1',
    'CRVAL2',
    'LONPOLE',
    'LATPOLE']

    if 'CD1_1' in header:
        cols += ['CD1_1', 'CD2_2']
        if 'CD1_2' in header:
            cols += ['CD1_2', 'CD2_1']
            
    if 'PC1_1' in header:
        cols += ['PC1_1', 'PC2_2']
        if 'PC1_2' in header:
            cols += ['PC1_2', 'PC2_1']

    for coln in cols:
        if coln in header:
            header[coln] = BORROW_HEADER[coln]

    if 'bcgs' in filename: # HACK to keep things working smoothly for uncover...
        fits.PrimaryHDU(block_sci, header=header).writeto(filename.replace('_bcgs_sci', f'_block{PIXEL_SCALE_STR}_bcgs_sci'), overwrite=True)
        fits.PrimaryHDU(block_wht, header=header).writeto(filename.replace('_bcgs_sci', f'_block{PIXEL_SCALE_STR}_wht'), overwrite=True)
        print(filename.replace('_bcgs_sci', f'_block{PIXEL_SCALE_STR}_bcgs_sci'))
    else:
        fits.PrimaryHDU(block_sci, header=header).writeto(filename.replace('_sci', f'_block{PIXEL_SCALE_STR}_sci'), overwrite=True)
        fits.PrimaryHDU(block_wht, header=header).writeto(filename.replace('_sci', f'_block{PIXEL_SCALE_STR}_wht'), overwrite=True)
        print(filename.replace('_sci', f'_block{PIXEL_SCALE_STR}_sci'))

    os.rename(filename,filename.replace(DIR_IMAGES,DIR_IMAGES+'raw/'))
    os.rename(wht_filename,wht_filename.replace(DIR_IMAGES,DIR_IMAGES+'raw/'))


if USE_EXPTIME: 
    EXP_FILENAMES = list(glob.glob(DIR_IMAGES+f'/*_exp.fits*'))

    for filename in EXP_FILENAMES:
        if 'block40' in filename: continue

        header = fits.getheader(filename)
        wcs = WCS(header)
        pcs = np.round(utils.proj_plane_pixel_scales(wcs)[0] * 3600, 2)
        print(pcs)
        if pcs == PIXEL_SCALE: continue

        # print(filename.split('/')[-1])
        exp = fits.getdata(filename)

        print('Reading from...')
        print(filename)

        rep = int(round(pcs/PIXEL_SCALE))
        assert rep >= 1 and np.isclose(rep * PIXEL_SCALE, pcs), f'{pcs}"/px exposure map does not replicate to {PIXEL_SCALE}"/px'
        block_exp = block_replicate(exp, rep, conserve_sum=False)
        block_exp[~np.isfinite(block_exp)]=0.

        cols = ['CRPIX1',
        'CRPIX2',
        'CDELT1',
        'CDELT2',
        'CUNIT1',
        'CUNIT2',
        'CTYPE1',
        'CTYPE2',
        'CRVAL1',
        'CRVAL2',
        'LONPOLE',
        'LATPOLE']

        if 'CD1_1' in header:
            cols += ['CD1_1', 'CD2_2']
            if 'CD1_2' in header:
                cols += ['CD1_2', 'CD2_1']
                    
        if 'PC1_1' in header:
            cols += ['PC1_1', 'PC2_2']
            if 'PC1_2' in header:
                cols += ['PC1_2', 'PC2_1']

        for coln in cols:
            header[coln] = BORROW_HEADER[coln]

        if 'bcgs' in filename: # HACK to keep things working smoothly for uncover...
            fits.PrimaryHDU(block_exp, header=header).writeto(filename.replace('_bcgs_exp', f'_block{PIXEL_SCALE_STR}_bcgs_exp'), overwrite=True)
            print(filename.replace('_bcgs_exp', f'_block{PIXEL_SCALE_STR}_bcgs_exp'))
        else:
            fits.PrimaryHDU(block_exp, header=header).writeto(filename.replace('_exp', f'_block{PIXEL_SCALE_STR}_exp'), overwrite=True)
            print(filename.replace('_exp', f'_block{PIXEL_SCALE_STR}_exp'))

        os.rename(filename,filename.replace(DIR_IMAGES,DIR_IMAGES+'raw/'))
