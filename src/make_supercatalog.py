import sys
PATH_CONFIG = sys.argv[1]
sys.path.insert(0, PATH_CONFIG)

import numpy as np
import os, sys
from astropy.table import hstack
import astropy.units as u
from astropy.table import Table
# catalog meta keys longer than 8 characters (APER_DIAM, SHRINK_FACTOR) are written as FITS HIERARCH cards and
# read back under the same names; astropy warns about each one on every write. Silence only that warning.
import warnings
from astropy.io.fits.verify import VerifyWarning
warnings.filterwarnings('ignore', message=r"Keyword name '.*' is greater than 8 characters", category=VerifyWarning)

from config import DIR_CATALOGS, PHOT_APER, VERSION, PROJECT, BLEND_SHRINK_FACTOR, \
                   TARGET_ZP, PIXEL_SCALE, DETECTION_GROUPS, KRON_MASKBLENDS, OVERWRITE

if __name__ == '__main__':
    DET_NICKNAME =  sys.argv[2]
    KERNEL = sys.argv[3]

    DET_TYPE = DETECTION_GROUPS[DET_NICKNAME.split('_')[0]]['method']
    FULLDIR_CATALOGS = os.path.join(DIR_CATALOGS, f'{DET_NICKNAME}_{DET_TYPE}/{KERNEL}/')
    from catalog_meta import read_table   # Table.read that keeps the header cards' comments


    # First determine which set of photometry that object is going to get.
    # Begin by assuming smallest aperture
    straper = f'{np.min(PHOT_APER):2.2f}'.replace('.', '')
    RELEASE = Table.read(os.path.join(FULLDIR_CATALOGS, f"{PROJECT}_{VERSION}_{DET_NICKNAME.split('_')[0]}_K{KERNEL}_D{straper}_CATALOG.fits"))
    use_aper = PHOT_APER[0] * np.ones(len(RELEASE))
    shrink_factor = BLEND_SHRINK_FACTOR

    # If isolated: Use the largest circular aperture that is smaller than iso_area
    # If blended: Determine best aperture by dividing iso_diam by a shrink factor ~2
    # already, blended things have f_XXX set to color apertures and tot_corr = 1!
    for aper in np.sort(PHOT_APER):
        straper = f'{aper:2.2f}'.replace('.', '')
        RELEASE = read_table(os.path.join(FULLDIR_CATALOGS, f"{PROJECT}_{VERSION}_{DET_NICKNAME.split('_')[0]}_K{KERNEL}_D{straper}_CATALOG.fits"))
        if KRON_MASKBLENDS:
            is_blended = RELEASE['flag_kron'] != 0 # blended, or some other detection issue. Don't trust it.
        else:
            is_blended = RELEASE['flag_deblend'] != 0 # blended, or some other detection issue. Don't trust it.
        iso_aper = np.sqrt(RELEASE['iso_area'] / np.pi) * 2.
        use_phot = RELEASE['use_phot'] == 1
        use_aper[(iso_aper > aper) & (use_phot) & (~is_blended)] = aper 
        use_aper[((iso_aper/shrink_factor) > (aper)) & (use_phot) & is_blended] = aper

    # Then loop over 
    for aper in PHOT_APER:
        straper = f'{aper:2.2f}'.replace('.', '')
        CATALOG = Table.read(os.path.join(FULLDIR_CATALOGS, f"{PROJECT}_{VERSION}_{DET_NICKNAME.split('_')[0]}_K{KERNEL}_D{straper}_CATALOG.fits"))
        RELEASE[use_aper == aper] = CATALOG[use_aper == aper]

    # add column
    from astropy.table import Column
    RELEASE.add_column(Column(use_aper*u.arcsec, name='use_aper'), RELEASE.colnames.index('iso_area')+1)
    RELEASE.meta['APER_DIAM'] = 'ADAPTIVE'
    RELEASE.meta['SHRINK_FACTOR'] = str(BLEND_SHRINK_FACTOR)
    import config as _config
    from catalog_meta import run_meta
    RELEASE.meta.update(run_meta(_config, DET_NICKNAME, KERNEL))

    PATH_SUPER = os.path.join(FULLDIR_CATALOGS, f"{PROJECT}_{VERSION}_{DET_NICKNAME.split('_')[0]}_K{KERNEL}_SUPER_CATALOG.fits")
    RELEASE.write(PATH_SUPER, overwrite=True, serialize_method='data_mask')


    from regions import EllipseSkyRegion, Regions, CircleSkyRegion
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    import numpy as np

    detcoords = SkyCoord(RELEASE['ra'], RELEASE['dec'])
    pixel_scale = PIXEL_SCALE
    # mag = TARGET_ZPT - 2.5*np.log10(RELEASE['f_f444w'])

    print('BUILDING REGION FILE...')
    regs = []
    i = 0
    for coord, obj in zip(detcoords, RELEASE):

        objid = str(obj['id'])

        if obj['use_phot'] == 0: continue

        if obj['use_circle'] == 0:
            ellip = obj['b_image'] / obj['a_image']
            kr = obj['kron_radius']
            krcirc = kr * np.sqrt(obj['a_image'] * obj['b_image'])

            width = 2* kr * obj['a_image'] * pixel_scale / 3600. * u.deg
            height = 2* kr * obj['b_image'] * pixel_scale / 3600. * u.deg
            angle = np.rad2deg(obj['theta_J2000']) * u.deg
            regs.append(CircleSkyRegion(coord, obj['use_aper']/2.*u.arcsec))
            regs.append(EllipseSkyRegion(coord, width, height, angle, meta={'text':objid}))


        else:
            regs.append(CircleSkyRegion(coord, obj['use_aper']/2.*u.arcsec, meta={'text':objid}))

    # regs = np.array(regs)
    bigreg = Regions(regs)
    bigreg.write(os.path.join(FULLDIR_CATALOGS, f"{PROJECT}_{VERSION}_{DET_NICKNAME.split('_')[0]}_K{KERNEL}_SUPER_OBJECTS.reg"), overwrite=True, format='ds9')

    print('BUILDING REGION FILE...')
    regs = []
    i = 0
    for coord, obj in zip(detcoords, RELEASE):

        objid = str(obj['id'])

        if obj['use_phot'] == 0: continue

        if obj['use_circle'] == 0:
            ellip = obj['b_image'] / obj['a_image']
            kr = obj['kron_radius']
            krcirc = kr * np.sqrt(obj['a_image'] * obj['b_image'])

            width = 2* kr * obj['a_image'] * pixel_scale / 3600. * u.deg
            height = 2* kr * obj['b_image'] * pixel_scale / 3600. * u.deg
            angle = np.rad2deg(obj['theta_J2000']) * u.deg
            # regs.append(CircleSkyRegion(coord, obj['use_aper']/2.*u.arcsec))
            regs.append(EllipseSkyRegion(coord, width, height, angle, meta={'text':objid}))


        else:
            regs.append(CircleSkyRegion(coord, obj['use_aper']/2.*u.arcsec, meta={'text':objid}))

    # regs = np.array(regs)
    bigreg = Regions(regs)
    bigreg.write(os.path.join(FULLDIR_CATALOGS, f"{PROJECT}_{VERSION}_{DET_NICKNAME.split('_')[0]}_K{KERNEL}_SUPER_OBJECTS_AUTO.reg"), overwrite=True, format='ds9')


    print('BUILDING REGION FILE...')
    minaper = np.nanmin(obj['use_aper'][obj['use_aper']>0])
    regs = []
    i = 0
    for coord, obj in zip(detcoords, RELEASE):

        objid = str(obj['id'])

        if obj['use_aper'] > 0:
            regs.append(CircleSkyRegion(coord, obj['use_aper']/2.*u.arcsec))
        else:
            regs.append(CircleSkyRegion(coord, minaper/2.*u.arcsec, meta={'text':objid}))

    # regs = np.array(regs)
    bigreg = Regions(regs)
    bigreg.write(os.path.join(FULLDIR_CATALOGS, f"{PROJECT}_{VERSION}_{DET_NICKNAME.split('_')[0]}_K{KERNEL}_ALL_OBJECTS.reg"), overwrite=True, format='ds9')

    print('BUILDING REGION FILE...')
    regs = []
    i = 0
    for coord, obj in zip(detcoords, RELEASE):

        objid = str(obj['id'])

        if obj['flag_star'] == 1:
            regs.append(CircleSkyRegion(coord, 0.32/2.*u.arcsec, meta={'text':objid}))

    if len(regs) != 0:
        # regs = np.array(regs)
        bigreg = Regions(regs)
        bigreg.write(os.path.join(FULLDIR_CATALOGS, f"{PROJECT}_{VERSION}_{DET_NICKNAME.split('_')[0]}_K{KERNEL}_STARS_OBJECTS.reg"), overwrite=True, format='ds9')

    # Optional ABC-Kron total-flux correction of the SUPER catalog (config USE_ABCKRON; the code is in abckron_totcor.py)
    import config
    if getattr(config, 'USE_ABCKRON', False) and DET_TYPE == 'noise-equal':
        PATH_KRONCAT = PATH_SUPER.replace('.fits', '_kron.fits')       # abckron_totcor.py's default input
        os.rename(PATH_SUPER, PATH_KRONCAT)
        PATH_ABCKRON = PATH_SUPER.replace('.fits', '_abckron.fits')   # abckron_totcor.py's default output name
        import abckron_totcor
        # reuse an existing ABC-Kron catalog only if it was made with the same ABCKRON_APPLY (header ABCKAPP) from the
        # same photometry (ABCKSRC: fingerprint of the columns of the SUPER catalog it corrected)
        reuse = os.path.exists(PATH_ABCKRON) and not OVERWRITE
        if reuse:
            from astropy.io import fits
            apply_mode = getattr(config, 'ABCKRON_APPLY', 'none')
            try:
                head = fits.getheader(PATH_ABCKRON, 1)
            except (OSError, IndexError):
                head = {}
            if head.get('ABCKAPP') != apply_mode:
                print(f'{os.path.basename(PATH_ABCKRON)} was made with --apply {head.get("ABCKAPP")}, the config asks '
                      f'for {apply_mode}: rerunning ABC-Kron.')
                reuse = False
            elif head.get('ABCKSRC') != abckron_totcor.catalog_fingerprint(Table.read(PATH_KRONCAT)):
                print(f'{os.path.basename(PATH_ABCKRON)} was made from different photometry than this SUPER catalog '
                      '(or predates this check): rerunning ABC-Kron.')
                reuse = False
        if reuse:
            print(f'{os.path.basename(PATH_ABCKRON)} exists and matches this SUPER catalog and ABCKRON_APPLY, '
                  'I will not rerun ABC-Kron.\nCheck OVERWRITE param in config if this is not the desired effect.')
        else:
            abckron_totcor.run_from_config(PATH_CONFIG, DET_NICKNAME, KERNEL)

        del RELEASE
        RELEASE = read_table(PATH_ABCKRON)

        if getattr(config, 'ABCKRON_APPLY', 'none') != 'none':

            # output final catalog with only one tot_cor
            # fluxes already rescaled

            RELEASE['tot_cor'] = np.where(np.isfinite(RELEASE['tot_cor_abc']), RELEASE['tot_cor_abc'],
                                        RELEASE['tot_cor'])
            RELEASE.add_column(RELEASE['tot_cor_abc_err'].data, name='tot_cor_err', 
                               index=RELEASE.colnames.index("tot_cor") + 1)

            RELEASE.remove_column('tot_cor_abc')
            RELEASE.remove_column('tot_cor_abc_err')
            RELEASE.remove_column('flag_abc')
            for col in RELEASE.colnames:
                if 'fauto_' in col:
                    RELEASE.remove_column(col)

        RELEASE.write(PATH_SUPER, overwrite=True, serialize_method='data_mask')

    elif getattr(config, 'USE_ABCKRON', False):
        print(f'USE_ABCKRON = True, but detection {DET_NICKNAME} is {DET_TYPE}: ABC-Kron runs only for '
              'noise-equal detections. Skipping the ABC-Kron step.')

    # summarize stats
    for i in np.array(np.unique(np.array(RELEASE['use_aper']), return_counts=True)).T:
        print(f'N({i[0]}'+'\"'+f') = {int(i[1])} ({100*i[1]/len(RELEASE):2.0f}%)')
    print('------')
    for col in RELEASE.colnames:
        if ('flag' in col) | ('use' in col) & ('use_aper' not in col):
            print(f'N({col}) =  {np.sum(RELEASE[col]!=0)}  ({100*RELEASE[col].sum()/len(RELEASE):2.0f}%)' )

    del RELEASE

    if getattr(config, 'WFC_CORR', False):
        FILTERS_WFC = [f.lower() for f in (getattr(config, 'FILTERS_WFC', None) or [])]
        if not FILTERS_WFC:
            print('WFC_CORR = True, but the config has no FILTERS_WFC: no WFC3/IR correction applied.')
        tag = f"{PROJECT}_{VERSION}_{DET_NICKNAME.split('_')[0]}_K{KERNEL}"
        paths = [os.path.join(FULLDIR_CATALOGS, f"{tag}_D" + f"{aper:2.2f}".replace('.', '') + "_CATALOG.fits")
                 for aper in PHOT_APER] + [PATH_SUPER]
        for path in paths if FILTERS_WFC else []:
            CATALOG = read_table(path)
            if CATALOG.meta.get('WFCCORR', False):        # already corrected (e.g. a rerun of this script)
                continue
            for filt in FILTERS_WFC:
                if f'f_{filt}' not in CATALOG.colnames:
                    continue
                flux = CATALOG[f'f_{filt}']
                pos = np.isfinite(flux) & (flux > 0)
                mag = TARGET_ZP - 2.5 * np.log10(flux[pos])
                fac = 10**(0.4 * 0.0077 * (np.minimum(mag, 23.) - 12.) / 2.5)

                CATALOG[f'f_{filt}'][pos] *= fac
                CATALOG[f'e_{filt}'][pos] *= fac

            CATALOG.meta['WFCCORR'] = (True, 'WFC3/IR count-rate nonlinearity corrected')
            CATALOG.write(path, overwrite=True, serialize_method='data_mask')
            del CATALOG