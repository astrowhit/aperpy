import os, sys
from astropy.io import fits
import numpy as np
import glob
from band_files import has_band
from astropy.convolution import convolve, convolve_fft
from scipy.signal import fftconvolve
import time

import sys
PATH_CONFIG = sys.argv[1]
sys.path.insert(0, PATH_CONFIG)

from config import DIR_OUTPUT, DIR_IMAGES, DIR_KERNELS, DIR_OUTPUT, FILTERS, USE_FFT_CONV,\
                   WHT_REPLACE, SKYEXT, IS_COMPRESSED, OVERWRITE
try:
    from config import CONV_MISSING_FRAC
except ImportError:  # older configs predate this option
    CONV_MISSING_FRAC = 0.05

KERNEL = sys.argv[2]
if SKYEXT == '':
    SCI_FILENAMES = list(glob.glob(DIR_IMAGES+f'/*_sci{SKYEXT}.fits*'))
else:
    SCI_FILENAMES = list(glob.glob(DIR_OUTPUT+f'/*_sci{SKYEXT}.fits*'))
# '.fits*' also matches backups such as 'sci.fits.gz.og'; keep only real FITS files
SCI_FILENAMES = [f for f in SCI_FILENAMES if f.endswith(('.fits', '.fits.gz'))]

if USE_FFT_CONV:
    # convolve_func = convolve_fft
    # convolve_kwargs = {'allow_huge': True}
    convolve_func = fftconvolve
    convolve_kwargs = {'mode': 'same'}
else:
    convolve_func = convolve
    convolve_kwargs = {}

def is_stale(out, inputs):
    # rebuild if missing or older than any input (sci, wht, kernel) -- existing maps used to be reused silently
    return (not os.path.exists(out)) or os.path.getmtime(out) < max(os.path.getmtime(p) for p in inputs)

for filename in SCI_FILENAMES:
    outsciname = filename.replace(f'{SKYEXT}.fits', f'{SKYEXT}_{KERNEL}-matched.fits')
    outwhtname = filename.replace(f'_sci{SKYEXT}.fits', f'_wht_{KERNEL}-matched.fits')
    if SKYEXT == '':
        outsciname = outsciname.replace(DIR_IMAGES, DIR_OUTPUT)
        outwhtname = outwhtname.replace(DIR_IMAGES, DIR_OUTPUT)

    # whole band token before '_sci...', any separators ('-f606w_', '_f606w_'); 'f606w' never matches 'f606wu'
    stem = os.path.basename(filename).split(f'_sci{SKYEXT}.fits')[0]
    bands = [b for b in FILTERS if has_band(stem, b)]
    if len(bands) != 1:
        raise ValueError(f'Expected exactly one configured band in filename {filename}, found {bands}.',
                         'Check FILTERS in your config.')
    band = bands[0]

    fn_weight = filename.replace(DIR_OUTPUT, DIR_IMAGES).replace(WHT_REPLACE[0], WHT_REPLACE[1])
    fn_kernel = os.path.join(DIR_KERNELS, f'{band}_kernel.fits')
    inputs = [filename, fn_weight] + ([fn_kernel] if band != KERNEL else [])
    sci_stale = OVERWRITE or is_stale(outsciname, inputs)
    wht_stale = OVERWRITE or is_stale(outwhtname, inputs)
    if not (sci_stale or wht_stale):
        print(outsciname, outwhtname)
        print(f'Convolved images exist and are newer than their inputs, skipping. '
              'Check OVERWRITE param in config if this is not the desired effect.')
        continue

    print(band)
    print('  science image: ', filename)
    print('  weight image: ', fn_weight)
    
    if band != KERNEL:
        print(f'  PSF-matching sci {band} to {KERNEL}')
        tstart = time.time()
        print('  using kernel ', fn_kernel.split('/')[-1])
        kernel = fits.getdata(fn_kernel)
        kernel /= np.sum(kernel)
        # Missing pixels (zero, negative or non-finite weight, non-finite science) enter the convolution as zeros:
        # scipy's fftconvolve would spread a single NaN over the whole image. Zeros pull the science of nearby
        # pixels towards 0 and inflate their weight, so a pixel is unusable if more than CONV_MISSING_FRAC of the
        # absolute kernel weight falls on missing data (Labbe, PR #18), not only if it is missing itself.
        hdul = fits.open(filename)
        hdul_wht = fits.open(fn_weight)  # [-1]: the weight may sit in an extension
        weight = hdul_wht[-1].data
        missing = ~(np.isfinite(weight) & (weight > 0)) | ~np.isfinite(hdul[0].data)
        abskernel = np.abs(kernel) / np.sum(np.abs(kernel))
        unusable = missing | (convolve_func(missing.astype(np.float32), abskernel, **convolve_kwargs) > CONV_MISSING_FRAC)
        print(f'  {np.sum(unusable & ~missing)} pixels next to missing data marked unusable')

        if sci_stale:
            print('Running science image convolution...')
            hdul[0].data = convolve_func(np.where(missing, 0, hdul[0].data), kernel, **convolve_kwargs).astype(np.float32)
            print('convolved...')
            hdul[0].data[unusable] = 0.
            hdul.writeto(outsciname, overwrite=True)
            print('Wrote file to ', outsciname)
        else:
            print(outsciname)
            print(f'{band.upper()} convolved science image exists, I will not overwrite')
        hdul.close()

        if wht_stale:
            print('Running weight image convolution...')
            err = np.where(missing, 0, 1/np.sqrt(np.where(missing, 1, weight)))
            del weight, missing
            err_conv = convolve_func(err, kernel, **convolve_kwargs).astype(np.float32)
            hdul_wht[0].data = np.where(err_conv==0, 0, 1./(err_conv**2))
            hdul_wht[0].data[unusable] = 0.
            hdul_wht.writeto(outwhtname, overwrite=True)
            print('Wrote weight file to ', outwhtname)
            del err
            del err_conv
            hdul_wht.close()
        else:
            print(outwhtname)
            print(f'{band.upper()} convolved weight image exists, I will not overwrite')
            del weight, missing
            hdul_wht.close()

        print(f'Finished in {time.time()-tstart:2.2f}s')

    else:
        if sci_stale:
            hdul = fits.open(filename)
            hdul.writeto(outsciname, overwrite=True)
            # hdul.writeto(filename.replace(DIR_IMAGES, DIR_OUTPUT).replace(f'{SKYEXT}.fits', f'{SKYEXT}_{KERNEL}-matched.fits'), overwrite=True)
            hdul.close()
        if wht_stale:
            hdul_wht = fits.open(fn_weight)
            hdul_wht.writeto(outwhtname, overwrite=True)
            # hdul_wht.writeto(filename.replace(DIR_IMAGES, DIR_OUTPUT).replace(f'_sci{SKYEXT}.fits', f'_wht_{KERNEL}-matched.fits'), overwrite=True)
            hdul_wht.close()
