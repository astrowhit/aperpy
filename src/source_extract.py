
import numpy as np
from astropy.table import Table, Column
from astropy.io import fits
from astropy.wcs import WCS, utils
import astropy.units as u
import sep
import os, sys, glob
from astropy.convolution import Gaussian2DKernel, Tophat2DKernel
from regions import EllipseSkyRegion, Regions
from webb_tools import empty_apertures, fit_apercurve, compute_isofluxes, find_friends, crossmatch
from band_files import find_band_file, find_band_files
import gc
import hashlib, json

import sys
PATH_CONFIG = sys.argv[1]
sys.path.insert(0, PATH_CONFIG)

import config
from config import TARGET_ZP, PHOT_APER, PHOT_AUTOPARAMS, PHOT_FLUXRADIUS, DETECTION_PARAMS, SKYEXT,\
        DIR_IMAGES, PHOT_ZP, FILTERS, DIR_OUTPUT, DIR_CATALOGS, IS_COMPRESSED, PIXEL_SCALE, PHOT_KRONPARAM,\
        USE_COMBINED_KRON_IMAGE, KRON_COMBINED_BANDS, KRON_ZPT, PHOT_EMPTYAPER_DIAMS, USE_EXPTIME, DETECTION_GROUPS,\
        OVERWRITE, ID_FLOOR, XCAT_FILENAMES_MAIN, XCAT_NAME_MAIN, XCAT_RAD_MAIN, FLAG_CLEANED, \
        KRON_SUBAPER_MAX, KRON_MASKBLENDS, GROW_SEGMAP

PHOT_EMPTYAPER_SEED = getattr(config, 'PHOT_EMPTYAPER_SEED', 1)

# MAIN PARAMETERS
DET_NICKNAME = sys.argv[2]
KERNEL = sys.argv[3]

DET_GROUP = DETECTION_GROUPS[DET_NICKNAME.split('_')[0]]
DET_TYPE = DET_GROUP['method']
FULLDIR_CATALOGS = os.path.join(DIR_CATALOGS, f'{DET_NICKNAME}_{DET_TYPE}/{KERNEL}/')
os.makedirs(os.path.join(FULLDIR_CATALOGS, 'figures/'), exist_ok=True)

# SECONDARY PARAMETERS
DETSCI_NAME = f'{DET_NICKNAME}_{DET_TYPE}/{DET_NICKNAME}_{DET_TYPE}.fits'
if IS_COMPRESSED:
     DETSCI_NAME += '.gz'
PATH_DETSCI = os.path.join(DIR_CATALOGS, DETSCI_NAME)
PATH_DETWHT = 'None'
PATH_DETMASK = 'None'


def conv_flux(in_zpt, out_zpt=TARGET_ZP):
    return 10** (-0.4 * (in_zpt - out_zpt))

# 1 DETECTION

# READ IN IMAGES
print('READING DETECTION IMAGES...')
detsci = fits.getdata(PATH_DETSCI)#.byteswap().newbyteorder()
detsci = detsci.astype(detsci.dtype.newbyteorder('='))
print(PATH_DETSCI)
if PATH_DETWHT != 'None':
    detwht = fits.getdata(PATH_DETWHT)#.byteswap().newbyteorder()
    detwht = detwht.astype(detwht.dtype.newbyteorder('='))
    print(PATH_DETWHT)
else:
    detwht = np.ones_like(detsci)
if PATH_DETMASK != 'None':
    detmask =  fits.getdata(PATH_DETMASK)#.byteswap().newbyteorder().astype(float)
    detmask = detmask.astype(detmask.dtype.newbyteorder('=')).astype(float)
    print(PATH_DETMASK)
else:
    detmask = np.zeros_like(detsci)
dethead = fits.getheader(PATH_DETSCI, 0)
detwcs = WCS(dethead)
print(detwcs)

detsci[detmask == 1.0] = 0.
if PATH_DETWHT != 'None':
    deterr = np.where(detwht==0, np.inf, 1./np.sqrt(detwht))
else:
    deterr = None

# SOME BASIC INFO
pixel_scale = utils.proj_plane_pixel_scales(detwcs)[0] * 3600
print(f'Pixel scale: {pixel_scale:.2f}')
area = np.sum((detwht!=0) & (detmask==0) & (~np.isnan(detsci))) * (pixel_scale  / 3600)**2
print(f'Area of detection image: {area:.2g} deg2')

# DETECTION OUTPUTS: the catalog, segmentation map, friends table and region file. A rerun reuses them (and skips
# detection) when all exist and the catalog's DETHASH matches the detection inputs below; OVERWRITE = True redoes it.
SEGMAP_NAME_ORIG = f'{DET_NICKNAME}_SEGMAP_orig.fits'
SEGMAP_NAME = f'{DET_NICKNAME}_SEGMAP.fits'
if IS_COMPRESSED:
     SEGMAP_NAME_ORIG += '.gz'
     SEGMAP_NAME += '.gz'
DETCATALOG_NAME = f'{DET_NICKNAME}_DET_CATALOG.fits'
PATH_SEGMAP = os.path.join(FULLDIR_CATALOGS, SEGMAP_NAME)
PATH_DETCATALOG = os.path.join(FULLDIR_CATALOGS, DETCATALOG_NAME)
PATH_FRIENDS = os.path.join(FULLDIR_CATALOGS, f'{DET_NICKNAME}_K{KERNEL}_friends.pickle')
PATH_OBJREG = os.path.join(FULLDIR_CATALOGS, f'{DET_NICKNAME}_OBJECTS.reg')

def detection_fingerprint():
    # SHA-256 of everything the detection outputs depend on: the detection settings, the ID crossmatch or floor,
    # GROW_SEGMAP (friends), and the size and modification time of each input file
    xcat = XCAT_FILENAMES_MAIN[DET_NICKNAME.split('_')[0]] if isinstance(XCAT_FILENAMES_MAIN, dict) \
        else XCAT_FILENAMES_MAIN
    settings = {'DETECTION_PARAMS': DETECTION_PARAMS, 'ID_FLOOR': ID_FLOOR, 'FLAG_CLEANED': FLAG_CLEANED,
                'GROW_SEGMAP': GROW_SEGMAP, 'XCAT_FILENAMES_MAIN': xcat}
    if 'smooth_fact' in DET_GROUP:
        settings['smooth_fact'] = DET_GROUP['smooth_fact']
    if xcat is not None:
        settings.update(XCAT_NAME_MAIN=XCAT_NAME_MAIN, XCAT_RAD_MAIN=XCAT_RAD_MAIN)
    settings['files'] = {f: [os.path.getsize(f), os.path.getmtime(f)]
                         for f in (PATH_DETSCI, PATH_DETWHT, PATH_DETMASK, xcat) if f not in (None, 'None')}
    return hashlib.sha256(json.dumps(settings, sort_keys=True, default=str).encode()).hexdigest()

DET_FINGERPRINT = detection_fingerprint()
missing = [p for p in (PATH_DETCATALOG, PATH_SEGMAP, PATH_FRIENDS, PATH_OBJREG) if not os.path.exists(p)]
if OVERWRITE:
    REUSE_DETECTION = False
    why = 'OVERWRITE = True'
elif missing:
    REUSE_DETECTION = False
    why = f'missing {[os.path.basename(p) for p in missing]}'
else:
    try:
        REUSE_DETECTION = fits.getheader(PATH_DETCATALOG, 1).get('DETHASH') == DET_FINGERPRINT
    except OSError:
        REUSE_DETECTION = False
    why = ('detection image, detection settings or ID matching changed since '
           f'{DETCATALOG_NAME} was written (or it predates this check)')

if REUSE_DETECTION:
    print(f'Detection outputs exist and match the detection image and settings: reusing {DETCATALOG_NAME}, '
          f'{SEGMAP_NAME}, the friends table and the region file.\n'
          'Check OVERWRITE param in config if this is not the desired effect.')
    segmap = fits.getdata(PATH_SEGMAP, 'SEGMAP')
    segmap = segmap.astype(segmap.dtype.newbyteorder('='))
else:
    print(f'Running detection ({why}).')
    # SOURCE DETECTION
    print('SOURCE DETECTION...')

    from build_detection import detection_kernel, kernel_tag
    kernel = detection_kernel(DETECTION_PARAMS)  # the same kernel build_detection.py smooths with ('smooth': True)
    smoothed = dethead.get('CHISMTH', 'none')

    if smoothed != 'none':
        # a chi-mean image built from per-band S/N images already smoothed with this kernel: no second filtering
        if smoothed != kernel_tag(kernel):
            raise RuntimeError(f'{os.path.basename(PATH_DETSCI)} was smoothed with kernel {smoothed}, but '\
                               f'DETECTION_PARAMS now gives {kernel_tag(kernel)}: rerun build_detection.py')
        if not DET_GROUP.get('smooth', False):
            raise RuntimeError(f'{os.path.basename(PATH_DETSCI)} was smoothed with kernel {smoothed}, but '\
                               f"DETECTION_GROUPS[{DET_NICKNAME.split('_')[0]}] now gives smooth=False: "\
                                'rerun build_detection.py')
        print(f'Detection image was smoothed band by band with the detection kernel ({smoothed}): '
              'sep.extract will not filter it again.')

        correction = DET_GROUP.get('smooth_fact', None)
        if correction is None:
            print('No smoothing factor provided, using sum(K)/np.sqrt(sum(K**2)).')
            correction = np.sum(kernel) / np.sqrt(np.sum(kernel**2))

        print(f'DET_THRESH changed from  {DETECTION_PARAMS["thresh"]:.1f} --> '
              f'{DETECTION_PARAMS["thresh"]*correction:.1f} (smooth_fact={correction:.1f}) '
              'to account for pre-smoothing!')
        DETECTION_PARAMS['thresh'] *= correction

        kernel = None

    elif DET_TYPE == 'chi-mean' and DET_GROUP.get('smooth', False):
        raise RuntimeError(f'{os.path.basename(PATH_DETSCI)} is not smoothed, but DETECTION_GROUPS'
                           f"[{DET_NICKNAME.split('_')[0]}] has smooth=True: rerun build_detection.py")

    sep.set_extract_pixstack(10000000) # big image...
    sep.set_sub_object_limit(10000)
    del DETECTION_PARAMS['kernelfwhm']
    if 'kerneltype' in DETECTION_PARAMS.keys():
        del DETECTION_PARAMS['kerneltype']
    if 'kernelsize' in DETECTION_PARAMS.keys():
        del DETECTION_PARAMS['kernelsize']
    objects, segmap = sep.extract(
                    detsci,
                    err=deterr,
                    filter_type='matched',
                    filter_kernel=kernel,
                    segmentation_map=True,
                    **DETECTION_PARAMS
                    )

    print(f'Detected {len(objects)} objects.')


    hdul = fits.HDUList()
    hdul.append(fits.ImageHDU(name='SEGMAP', data=segmap, header=dethead))
    hdul.writeto(os.path.join(FULLDIR_CATALOGS, SEGMAP_NAME_ORIG), overwrite=True)

    # CLEAN UP
    catalog = Table(objects)
    idlist_init = 1+np.arange(len(catalog))
    catalog.add_column(Column(idlist_init, name='ID'), 0)
    detcoords = detwcs.pixel_to_world(catalog['x'], catalog['y'])
    catalog['RA'] = [c.ra for c in detcoords]
    catalog['DEC'] = [c.dec for c in detcoords]
    catalog['FLAG_DEBLEND'] = catalog['flag'] & sep.OBJ_MERGED

    if FLAG_CLEANED and not DETECTION_PARAMS['clean']:
        print('Finding would-be cleaned sources...')
        DETECTION_PARAMS['clean'] = True

        obj_cleaned, _ = sep.extract(
                    detsci,
                    err=deterr,
                    filter_type='matched',
                    filter_kernel=kernel,
                    segmentation_map=True,
                    **DETECTION_PARAMS
                    )

        clean_cat = Table(obj_cleaned)
        cleancoords = detwcs.pixel_to_world(clean_cat['x'], clean_cat['y'])
        clean_cat['RA'] = [c.ra for c in cleancoords]
        clean_cat['DEC'] = [c.dec for c in cleancoords]

        xmc,_ = crossmatch(catalog, clean_cat, 
                            thresh=[0.08*u.arcsec],
                            unique=True, return_idx=False)

        is_cleaned = ~np.isin(catalog['ID'], xmc['ID'])
        print(f'{np.sum(is_cleaned)} removed by cleaning.')
        catalog['FLAG_CLEAN'] = is_cleaned.astype(int)

        del obj_cleaned
        del clean_cat
        del cleancoords

    try:
        XCAT_FILENAMES_MAIN = XCAT_FILENAMES_MAIN[DET_NICKNAME.split('_')[0]]
    except:
        if XCAT_FILENAMES_MAIN is None:
            pass
        else:
            print('XCAT_FILENAMES_MAIN must be a dict or None, see config')
            raise

    if XCAT_FILENAMES_MAIN is None and ID_FLOOR <= 0:
        os.rename(os.path.join(FULLDIR_CATALOGS, SEGMAP_NAME_ORIG), 
                  os.path.join(FULLDIR_CATALOGS, SEGMAP_NAME))

    else:
        if XCAT_FILENAMES_MAIN is not None:

            print(f'Crossmatching IDs to {os.path.basename(XCAT_FILENAMES_MAIN)}...')

            cat_match = Table.read(XCAT_FILENAMES_MAIN)
            _,_,idx1,idx2 = crossmatch(catalog, cat_match, 
                                    thresh=[XCAT_RAD_MAIN*u.arcsec],
                                    unique=True, return_idx=True)

            new_labels=np.full(len(catalog),-99,dtype=int)
            new_labels[idx1]=cat_match[XCAT_NAME_MAIN][idx2]

            nsources_matched = np.sum(new_labels>0)
            nsources_unmatched = len(new_labels) - nsources_matched

            id_start = max(np.max(new_labels), 0) + 1 # with no match the max is -99: new IDs would include 0 (sky)
            new_labels[new_labels<0] = np.arange(id_start, id_start + nsources_unmatched)
            assert np.all(new_labels > 0) and len(np.unique(new_labels)) == len(new_labels), 'crossmatched IDs not positive and unique'

        else:
            print(f'\n Adding ID floor of {ID_FLOOR}...')
            new_labels = idlist_init + ID_FLOOR

        catalog['ID'] = new_labels.astype(np.int32)
        catalog.sort('ID')

        mapping = Table({'old_ids':idlist_init, 'new_ids':new_labels})
        mapping.write(os.path.join(FULLDIR_CATALOGS, f'{DET_NICKNAME}_NEW_ID_MAPPING.txt'),
                      overwrite=True, format='ascii')

        # label_mapping = {id_o:id_n for id_o,id_n in zip(idlist_init, new_labels)}
        # label_mapping[0] = 0

        # segmap_new = np.vectorize(label_mapping.get)(segmap)
        # segmap = np.copy(segmap_new).astype(np.int32)
        # del segmap_new

        # relabel through a lookup array: old IDs are 1..N and 0 is sky, so lut[segmap] is exact
        # (np.vectorize over a dict took hours on a 1e8-pixel segmap)
        lut = np.zeros(int(np.max(idlist_init)) + 1, dtype=np.int32)
        lut[idlist_init] = new_labels
        segmap = lut[segmap]
        gc.collect()

        hdul['SEGMAP'].data = segmap
        hdul.writeto(os.path.join(FULLDIR_CATALOGS, SEGMAP_NAME), overwrite=True)

    print('CONSTRUCTING ASSOCIATION TABLE OF NEIGHBORS...')
    friends = find_friends(segmap, grow=GROW_SEGMAP)
    import pickle
    with open(PATH_FRIENDS, 'wb') as handle:
        pickle.dump(friends, handle, protocol=pickle.HIGHEST_PROTOCOL)

    print('BUILDING REGION FILE...')
    regs = []
    detcoords = detwcs.pixel_to_world(catalog['x'], catalog['y'])
    for coord, obj in zip(detcoords, catalog):
        width = 2*obj['a'] * pixel_scale / 3600. * u.deg
        height = 2*obj['b'] * pixel_scale / 3600. * u.deg
        angle = np.rad2deg(obj['theta']) * u.deg
        objid = str(obj['ID'])
        regs.append(EllipseSkyRegion(coord, width, height, angle, meta={'label':objid}))
    # regs = np.array(regs) # delete for numpy 2.0 version of regions
    bigreg = Regions(regs)
    bigreg.write(PATH_OBJREG, overwrite=True, format='ds9')


    # WRITE OUT
    print(f'DONE. Writing out detection-only catalog.')
    catalog.meta['DETHASH'] = DET_FINGERPRINT  # what this detection was made from (see above)
    catalog.write(PATH_DETCATALOG, overwrite=True)
    del catalog

segmap[np.isnan(detsci)] = -99
del detsci
del detwht
del detmask
del deterr

if FILTERS is None:
    sys.exit()

def image_files(band, use_kernel):
    # the images that the photometry of `band` is measured on; those that no longer exist are left out
    if use_kernel != 'None':
        files = find_band_files(DIR_OUTPUT, band, f'sci{SKYEXT}_{use_kernel}-matched')
        files += find_band_files(DIR_OUTPUT, band, f'wht_{use_kernel}-matched')
    else:
        files = find_band_files(DIR_IMAGES if SKYEXT == '' else DIR_OUTPUT, band, f'sci{SKYEXT}')
        files += find_band_files(DIR_IMAGES, band, 'wht')
    return files

def is_current(outputs, inputs):
    # all outputs exist and none is older than any input
    return all(os.path.exists(p) for p in outputs) and \
        min(os.path.getmtime(p) for p in outputs) >= max([os.path.getmtime(p) for p in inputs], default=0)

PATH_KRONSCI = None
if (KERNEL != 'None') & (USE_COMBINED_KRON_IMAGE):
    print(f"Constructing a noise-equalized co-add for Kron measurements based on {KRON_COMBINED_BANDS[DET_NICKNAME.split('_')[0]]}")
    outpath = os.path.join(FULLDIR_CATALOGS, f'{DET_NICKNAME}_KRON_K{KERNEL}')
    PATH_KRONSCI = f'{outpath}_optavg.fits'
    PATH_KRONERR = f'{outpath}_opterr.fits' # 1-sigma uncertainty
    if IS_COMPRESSED:
        PATH_KRONSCI += '.gz'
        PATH_KRONERR += '.gz'
    kron_inputs = [p for band in KRON_COMBINED_BANDS[DET_NICKNAME.split('_')[0]] for p in image_files(band, KERNEL)]
    if not OVERWRITE and is_current([PATH_KRONSCI, PATH_KRONERR], kron_inputs):
        print('Kron image exists and is newer than its input images! I will use the existing one...\n'
              'Check OVERWRITE param in config if this is not the desired effect.')
    else:
        from build_detection import noise_equalized
        science_fnames = {}
        weight_fnames = {}

        # gather directories
        for PHOT_NICKNAME in KRON_COMBINED_BANDS[DET_NICKNAME.split('_')[0]]:
            ext=f'_{KERNEL}-matched'
            dir_weight = DIR_OUTPUT
            science_fnames[PHOT_NICKNAME] = find_band_file(DIR_OUTPUT, PHOT_NICKNAME, f'sci{SKYEXT}{ext}')
            weight_fnames[PHOT_NICKNAME] = find_band_file(DIR_OUTPUT, PHOT_NICKNAME, f'wht{ext}')

        print(science_fnames)

        # run it
        noise_equalized(KRON_COMBINED_BANDS[DET_NICKNAME.split('_')[0]], outpath,
                        science_fnames= science_fnames,
                        weight_fnames= weight_fnames,
                        is_compressed=IS_COMPRESSED, overwrite=True)
        print(f'Wrote Kron image to {PATH_KRONSCI}')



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

USE_APERS = list(PHOT_APER)
if (KRON_SUBAPER_MAX is not None) & (KRON_MASKBLENDS):
    USE_APERS.append(KRON_SUBAPER_MAX)


for ind, PHOT_NICKNAME in enumerate(USE_FILTERS):
    for use_kernel in ('None', KERNEL):

        photcatalog_name = os.path.join(FULLDIR_CATALOGS, f'{PHOT_NICKNAME}_{DET_NICKNAME}_K{use_kernel}_PHOT_CATALOG.fits')
        # reuse only a catalog newer than the DET_CATALOG (IDs change when the detection is redone) and than its images
        phot_inputs = [PATH_KRONSCI, PATH_KRONERR] if PHOT_NICKNAME == KRON_MATCH_BAND \
            else image_files(PHOT_NICKNAME, use_kernel)
        phot_exists = os.path.exists(photcatalog_name)
        phot_current = is_current([photcatalog_name], [PATH_DETCATALOG] + phot_inputs)
        if phot_exists and not phot_current:
            print(f'{os.path.basename(photcatalog_name)} is older than {DETCATALOG_NAME} or its images: remaking it.')
        if not OVERWRITE and phot_current:
            print(f'{PHOT_NICKNAME}_{DET_NICKNAME}_K{use_kernel}_PHOT_CATALOG exists, ' 
                  'I will not overwrite.\nCheck OVERWRITE param in config '
                  'if this is not the desired effect.')
            
            ### BAND-AID for the ONE time I messed up ID matching ###
            # catalog = Table.read(os.path.join(FULLDIR_CATALOGS, DETCATALOG_NAME))
            
            # tabtemp = Table.read(photcatalog_name)
            # if not np.all((tabtemp['ID'].data - catalog['ID'].data) == 0):
            #     print('resetting IDs')
            #     tabtemp['ID'] = new_labels.astype(np.int32)
            #     tabtemp.sort('ID')
            #     assert(np.all((tabtemp['ID'].data - catalog['ID'].data) == 0))
            # if 'FLAG_DEBLEND' in tabtemp.colnames:
            #     tabtemp['FLAG_DEBLEND'] = catalog['FLAG_DEBLEND']
            # else:
            #     tabtemp.add_column(catalog['FLAG_DEBLEND'], tabtemp.colnames.index('DEC')+1)
            # if FLAG_CLEANED:
            #     if 'FLAG_CLEAN' in tabtemp.colnames:
            #         tabtemp['FLAG_CLEAN'] = catalog['FLAG_CLEAN']
            #     else:
            #         tabtemp.add_column(catalog['FLAG_CLEAN'], tabtemp.colnames.index('DEC')+2)
            # tabtemp.write(photcatalog_name, overwrite=True)
            continue

        # areas = {}
        # stats = {}

        print(PHOT_NICKNAME)
        if PHOT_NICKNAME != KRON_MATCH_BAND:
            skyext = SKYEXT #'_skysubvar'
            ext = ''
            if use_kernel != 'None':
                ext=f'_{use_kernel}-matched'
                dir_weight = DIR_OUTPUT
                dir_images = DIR_OUTPUT
            else:
                dir_weight = DIR_IMAGES
                
                if SKYEXT == '':
                    dir_images = DIR_IMAGES
                else:
                    dir_images = DIR_OUTPUT
           

            print(dir_images)
            print(f'{PHOT_NICKNAME}: *sci{skyext}{ext}.fits[.gz] and *wht{ext}.fits[.gz]')
            PATH_PHOTSCI = find_band_file(dir_images, PHOT_NICKNAME, f'sci{skyext}{ext}')
            PATH_PHOTHEAD = PATH_PHOTSCI
            PATH_PHOTWHT = find_band_file(dir_weight, PHOT_NICKNAME, f'wht{ext}')
            PATH_PHOTMASK = 'None'

            PHOT_ZPT = PHOT_ZP[PHOT_NICKNAME.lower()] #calc_zpt(PHOT_NICKNAME)
            print(f'Zeropoint for {PHOT_NICKNAME}: {PHOT_ZPT}')

            # 2 FORCED PHOTOMETRY + measurements
            # READ IN IMAGES
            print('READING PHOTOMETRY IMAGES...')
            photsci = fits.getdata(PATH_PHOTSCI)#.byteswap().newbyteorder()
            photsci = photsci.astype(photsci.dtype.newbyteorder('='))
            print(PATH_PHOTSCI)
            photwht = fits.getdata(PATH_PHOTWHT)#.byteswap().newbyteorder()
            photwht = photwht.astype(photwht.dtype.newbyteorder('='))
            photmask = np.where((photwht<=0.)|~np.isfinite(photwht), 1., 0.)
            
            print(PATH_PHOTWHT)
            if PATH_PHOTMASK != 'None':
                photmask_user = fits.getdata(PATH_PHOTMASK)#.byteswap().newbyteorder().astype(float)
                photmask_user = photmask_user.astype(photmask_user.dtype.newbyteorder('=')).astype(float)
                print(PATH_PHOTMASK)
                photmask[photmask_user] = 1.

            if USE_EXPTIME:
                PATH_PHOTEXP = find_band_file(DIR_IMAGES, PHOT_NICKNAME, 'exp')
                photexp = fits.getdata(PATH_PHOTEXP)

            phothead = fits.getheader(PATH_PHOTHEAD, 0)
            photwcs = WCS(phothead)
            print(photwcs)

            with np.errstate(divide='ignore', invalid='ignore'):
                photerr = np.where((photwht==0) | np.isnan(photwht), np.inf, 1./np.sqrt(photwht))
            photerr[~np.isfinite(photerr)] = np.median(photerr[np.isfinite(photerr)]) # HACK fill in holes with median weight.
            # fits.ImageHDU(photerr).writeto('PHOTERR.fits')

        # IMAGE FOR KRON RADII
        # We actually run AUTO fluxes on each band
        # So just do again for each band and take their coverage -- uber consistent this way.)
        elif PHOT_NICKNAME == KRON_MATCH_BAND:
            photsci = fits.getdata(PATH_KRONSCI)#.byteswap().newbyteorder()
            photsci = photsci.astype(photsci.dtype.newbyteorder('='))
            photerr = fits.getdata(PATH_KRONERR)#.byteswap().newbyteorder()
            photerr = photerr.astype(photerr.dtype.newbyteorder('='))
            with np.errstate(divide='ignore', invalid='ignore'):
                photwht = np.where(photerr<=0., 0, 1/(photerr**2))
            phothead = fits.getheader(PATH_KRONSCI, 0)
            photwcs = WCS(phothead)
            print(photwcs)
            PHOT_ZPT = KRON_ZPT
            photmask = np.where((photerr<=0.)|~np.isfinite(photerr), 1., 0.)
            
            if USE_EXPTIME: photexp = None

        # SOME BASIC INFO
        pixel_scale = utils.proj_plane_pixel_scales(photwcs)[0] * 3600
        print(f'Pixel scale: {pixel_scale:.2f}')
        area = np.sum(np.isfinite(photwht) & (photwht > 0.) & (segmap!=-99)) * (pixel_scale  / 3600)**2
        print(f'Usable area of photometry image: {area:.2g} deg2')
        # areas[PHOT_NICKNAME] = area

        catalog = Table.read(os.path.join(FULLDIR_CATALOGS, DETCATALOG_NAME))

        # Compute isophotal fluxes based on segmentation
        # if use_kernel == KERNEL:
        print(f"{PHOT_NICKNAME} :: MEASURING PHOTOMETRY in isophotal segments...")
        isoids, isofluxes = compute_isofluxes(segmap.ravel().astype(np.int32), photsci.ravel())
        assert np.array_equal(isoids, catalog['ID']), 'Catalog IDs do not match the segmentation map!'
        catalog['FLUX_ISO'] = isofluxes * conv_flux(PHOT_ZPT)

        isoids, isoerrors = compute_isofluxes(segmap.ravel(), (photerr**2).ravel())
        assert np.array_equal(isoids, catalog['ID']), 'Catalog IDs do not match the segmentation map!'
        catalog['FLUXERR_ISO'] = np.sqrt(isoerrors) * conv_flux(PHOT_ZPT)

        # Hack the x,y coords
        xphot, yphot = photwcs.wcs_world2pix(catalog['RA'], catalog['DEC'], 0)
        flag_aperdict = {}

        # Compute Kron, flux radii with and without segmap masking
        for seg, seg_id, ext in ((None, None, ''), (segmap, catalog['ID'], '_masked')):
            
            sep_fluxes = {}

             # APERTURE PHOTOMETRY -- NOTE: we DO apply masking here
            for diam in USE_APERS:
                rad = diam / 2. / pixel_scale
                print(f"{PHOT_NICKNAME} :: MEASURING{ext.replace('_',' ').upper()} PHOTOMETRY in {diam:2.2f}\" apertures... ({2*rad:2.1f} px)")
                flux, fluxerr, flag = sep.sum_circle(photsci, xphot, yphot,
                                                    mask = photmask,
                                                    err = photerr, subpix=0,
                                                    r=rad, gain=1.0,
                                                    segmap=seg, seg_id=seg_id)
                if ext == '':
                    flag_aperdict[diam] = flag
                
                flag_apers = flag_aperdict[diam]

                badflux = (flux == 0.) | ~np.isfinite(flux) | (flag_apers > 0)
                badfluxerr = (fluxerr <= 0.) | ~np.isfinite(fluxerr) | (flag_apers > 0)
                pc_badflux = np.sum(badflux) / len(flux)
                pc_badfluxerr = np.sum(badfluxerr) / len(flux)
                pc_ORbad = np.sum(badflux | badfluxerr) / len(flux)
                pc_ANDbad = np.sum(badflux & badfluxerr) / len(flux)
                print(f'{pc_badflux*100:2.5f}% have BAD fluxes')
                print(f'{pc_badfluxerr*100:2.5f}% have BAD fluxerrs')
                print(f'{pc_ORbad*100:2.5f}% have BAD fluxes OR fluxerrs')
                print(f'{pc_ANDbad*100:2.5f}% have BAD fluxes AND fluxerrs')

                bad = badflux | badfluxerr

                flux[bad] = np.nan
                fluxerr[bad] = np.nan
                # flux = np.ma.array(flux, mask=bad, fill_value=np.nan)
                # fluxerr = np.ma.array(fluxerr, mask=bad, fill_value=np.nan)

                sep_fluxes[diam] = (flux, fluxerr, flag)

                # show the first 10 objects results:
                for i in range(3):
                    print("object {:d}: flux = {:f} +/- {:f}".format(i, flux[i], fluxerr[i]))

                catalog[f'FLUX_APER{diam}{ext}'] = flux * conv_flux(PHOT_ZPT)
                catalog[f'FLUXERR_APER{diam}{ext}'] = fluxerr * conv_flux(PHOT_ZPT)
                # catalog[f'FLUX_APER{diam}{ext}'] = MaskedColumn(flux * conv_flux(PHOT_ZPT),
                #                                                 mask=bad, fill_value=np.nan)
                # catalog[f'FLUXERR_APER{diam}{ext}'] = MaskedColumn(fluxerr * conv_flux(PHOT_ZPT),
                #                                                    mask=bad, fill_value=np.nan)
                # catalog[f'MAG_APER{diam}'] = PHOT_ZPT - 2.5*np.log10(flux)
                # catalog[f'MAGERR_APER{diam}'] = 2.5 / np.log(10) / ( flux / fluxerr )
                catalog[f'FLAG_APER{diam}{ext}'] = flag

            if use_kernel == KERNEL:
                # KRON RADII AND MAG_AUTO
                print(f"{PHOT_NICKNAME} :: MEASURING PHOTOMETRY in kron-corrected AUTO apertures...")
                kronrad, krflag = sep.kron_radius(photsci, xphot, yphot,
                                                    catalog['a'], catalog['b'], catalog['theta'], PHOT_KRONPARAM,
                                                    mask=photmask,
                                                    segmap=seg, seg_id=seg_id) # SE uses 6
                kronrad[np.isnan(kronrad)] = 0.
                kronrad *= PHOT_AUTOPARAMS[0]
                kronrad = np.maximum(kronrad, PHOT_AUTOPARAMS[1])
                catalog['theta'][catalog['theta'] > np.pi / 2.] = np.pi / 2. # numerical rounding correction!
                flux, fluxerr, flag = sep.sum_ellipse(photsci, xphot, yphot,
                                                    catalog['a'], catalog['b'], catalog['theta'], kronrad,
                                                    err = photerr, mask=photmask,
                                                    subpix=0, segmap=seg, seg_id=seg_id)

                badflux = (flux == 0.) | ~np.isfinite(flux) #| (flag > 0)
                badfluxerr = (fluxerr <= 0.) | ~np.isfinite(fluxerr) #| (flag > 0)
                pc_badflux = np.sum(badflux) / len(flux)
                pc_badfluxerr = np.sum(badfluxerr) / len(flux)
                pc_ORbad = np.sum(badflux | badfluxerr) / len(flux)
                pc_ANDbad = np.sum(badflux & badfluxerr) / len(flux)
                print(f'{pc_badflux*100:2.5f}% have BAD fluxes')
                print(f'{pc_badfluxerr*100:2.5f}% have BAD fluxerrs')
                print(f'{pc_ORbad*100:2.5f}% have BAD fluxes OR fluxerrs')
                print(f'{pc_ANDbad*100:2.5f}% have BAD fluxes AND fluxerrs')

                bad = badflux | badfluxerr

                flux[bad] = np.nan
                fluxerr[bad] = np.nan
                # flux = np.ma.array(flux, mask=bad, fill_value=np.nan)
                # fluxerr = np.ma.array(fluxerr, mask=bad, fill_value=np.nan)

                flag |= krflag  # combine flags into 'flag'

                kronrad_circ = kronrad * np.sqrt(catalog['a'] * catalog['b'])

                catalog[f'FLUX_AUTO{ext}'] = flux * conv_flux(PHOT_ZPT)
                catalog[f'FLUXERR_AUTO{ext}'] = fluxerr * conv_flux(PHOT_ZPT)
                # catalog[f'FLUX_AUTO{ext}'] = MaskedColumn(flux * conv_flux(PHOT_ZPT),
                #                                           mask=bad, fill_value=np.nan)
                # catalog[f'FLUXERR_AUTO{ext}'] = MaskedColumn(fluxerr * conv_flux(PHOT_ZPT),
                #                                              mask=bad, fill_value=np.nan)
                # catalog[f'MAG_AUTO{ext}'] = PHOT_ZPT - 2.5*np.log10(flux)
                # catalog[f'MAGERR_AUTO{ext}'] = 2.5 / np.log(10) / ( flux / fluxerr )
                catalog[f'KRON_RADIUS{ext}'] = kronrad
                catalog[f'KRON_RADIUS_CIRC{ext}'] = kronrad_circ
                catalog[f'FLAG_AUTO{ext}'] = flag
                catalog[f'FLAG_KRON_RADIUS{ext}'] = krflag


            # FLUX RADIUS
            print(f"{PHOT_NICKNAME} :: MEASURING FLUX RADIUS...")
            """In Source Extractor, the FLUX_RADIUS parameter gives the radius of a circle enclosing a desired fraction of the total flux."""
            r, flag = sep.flux_radius(photsci,  xphot, yphot, 6.*catalog['a'],
                                    PHOT_FLUXRADIUS, mask=photmask,
                                    normflux=flux, subpix=5, segmap=seg, seg_id=seg_id)
            rt = r.T
            for i, fluxfrac in enumerate(PHOT_FLUXRADIUS):
                catalog[f'FLUX_RADIUS_FRAC{fluxfrac}{ext}'] = rt[i]
            catalog[f'FLAG_FLUX_RADIUS{ext}'] = flag


        # SOURCE WEIGHT + MEDIAN WEIGHT
        photwht_corr = photwht / (conv_flux(PHOT_ZPT)**2) # puts all weights (incl. errors later on) in the requested target units!
        srcmedwht = np.nan * np.ones(len(catalog))
        srcmeanwht = np.nan * np.ones(len(catalog))
        if PHOT_NICKNAME != KRON_MATCH_BAND and USE_EXPTIME:
            srcmedexp = np.nan * np.ones(len(catalog))
            srcmeanexp = np.nan * np.ones(len(catalog))

        for i, (ixphot, iyphot) in enumerate(zip(xphot, yphot)):
            intx, inty = int(ixphot), int(iyphot)
            boxwht = photwht_corr[inty-4:inty+5, intx-4:intx+5]
            srcmedwht[i] = np.nanmedian(boxwht[boxwht>0])
            srcmeanwht[i] = np.nanmean(boxwht[boxwht>0])
            
            if PHOT_NICKNAME != KRON_MATCH_BAND and USE_EXPTIME:
                boxexp = photexp[inty-4:inty+5, intx-4:intx+5]
                srcmedexp[i] = np.nanmedian(boxexp[boxexp>0])
                srcmeanexp[i] = np.nanmean(boxexp[boxexp>0])

        srcmeanwht[srcmeanwht<=0.] = np.nan
        srcmedwht[srcmedwht<=0.] = np.nan
        # srcmeanwht = np.ma.array(srcmeanwht, mask=srcmeanwht<=0., 
        #                          fill_value=np.nan)
        # srcmedwht = np.ma.array(srcmedwht, mask=srcmedwht<=0., 
        #                          fill_value=np.nan)
        # catalog['SRC_MEDWHT'] = MaskedColumn(srcmedwht, mask=srcmeanwht<=0.,
        #                                      fill_value=np.nan)
        # catalog['SRC_MEANWHT'] = MaskedColumn(srcmeanwht, mask=srcmedwht<=0.,
        #                                       fill_value=np.nan)
        catalog['SRC_MEDWHT'] = srcmedwht
        catalog['SRC_MEANWHT'] = srcmeanwht
        catalog['MED_WHT'] = np.nanmedian(photwht_corr[photwht_corr>0])
        catalog['MAX_WHT'] = np.nanpercentile(photwht_corr[photwht_corr>0], 99)

        if PHOT_NICKNAME != KRON_MATCH_BAND and USE_EXPTIME:
            srcmeanexp[srcmeanexp<=0.] = np.nan
            srcmedexp[srcmedexp<=0.] = np.nan
            # srcmeanexp = np.ma.array(srcmeanexp, mask=srcmeanexp<=0., 
            #                      fill_value=np.nan)
            # srcmedexp = np.ma.array(srcmedexp, mask=srcmedexp<=0., 
            #                         fill_value=np.nan)
            # catalog['SRC_MEDEXP'] = MaskedColumn(srcmedexp, mask=srcmeanexp<=0.,
            #                                      fill_value=np.nan)
            # catalog['SRC_MEANEXP'] = MaskedColumn(srcmeanexp, mask=srcmedexp<=0.,
            #                                       fill_value=np.nan)
            catalog['SRC_MEDEXP'] = srcmedexp
            catalog['SRC_MEANEXP'] = srcmeanexp

        # COMPUTE EMPTY APERTURE ERRORS + SAVE TO MASTER FILE
        empty_aper = list(PHOT_APER)+list(PHOT_EMPTYAPER_DIAMS)
        empty_aper = np.sort(empty_aper)
        plotname = os.path.join(FULLDIR_CATALOGS, f'figures/{PHOT_NICKNAME}_K{use_kernel}_emptyaper.pdf')
        noise_equal = photsci * np.sqrt(photwht)
        noise_equal[photwht<=0] = 0.
        del photsci
        del photerr
        del photmask
        del photwht_corr


        # WRITE OUT
        print(f'DONE. Writing out {PHOT_NICKNAME}-K{use_kernel} catalog.')
        catalog.write(photcatalog_name, overwrite=True, serialize_method='data_mask')
        del catalog

        if use_kernel==KERNEL:
            stats = empty_apertures(noise_equal, photwht, segmap, N=int(1e4), pixscl=PIXEL_SCALE,
                                    aper=empty_aper, plotname=plotname, seed=PHOT_EMPTYAPER_SEED)
            
            plotname = os.path.join(FULLDIR_CATALOGS, f'figures/aper_{PHOT_NICKNAME}_nmad.pdf')
            p, pcov, sigma1 = fit_apercurve(stats, plotname=plotname, stat_type=['fit_std'], pixelscale=PIXEL_SCALE)
            alpha, beta = p['fit_std']
            sig1 = sigma1['fit_std']
            stats['apercurve'] = {'alpha': alpha, 'beta': beta, 'sigma1': sig1}

            stats_name = os.path.join(FULLDIR_CATALOGS, f'{DET_NICKNAME}_K{KERNEL}_{PHOT_NICKNAME.lower()}_emptyaper_stats.npy')
            # if ind==0 and use_kernel=='None':
            #     stats={}
            # else:
            #     stats=np.load(stats_name,allow_pickle=True).item()
            # stats[PHOT_NICKNAME]=ea_stat
            # del ea_stat
            np.save(stats_name, stats)
            del stats
            
            with open(os.path.join(FULLDIR_CATALOGS, f'{DET_NICKNAME}_K{KERNEL}_{PHOT_NICKNAME.lower()}_AREAS.dat'), 'w') as f:
                # area = areas[PHOT_NICKNAME]
                f.write(f'{PHOT_NICKNAME} {area}')
                f.write('\n')

        del noise_equal
        del photwht
        gc.collect()
