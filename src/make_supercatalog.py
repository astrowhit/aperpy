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
    import shutil
    from pathlib import Path
    from astropy.io import fits
    import config

    # ABC-Kron (config USE_ABCKRON; noise-equal detections only) corrects the SUPER catalog and every single-aperture
    # catalog. The corrected catalog takes the usual name, and the uncorrected one is kept as <name>_kron.fits.
    USE_ABC = getattr(config, 'USE_ABCKRON', False) and DET_TYPE == 'noise-equal'
    CAT_TAG = f"{PROJECT}_{VERSION}_{DET_NICKNAME.split('_')[0]}_K{KERNEL}"

    def aper_tag(aper):
        return 'SUPER' if aper == 'SUPER' else f'D{aper:2.2f}'.replace('.', '')

    def catalog_path(aper):
        return os.path.join(FULLDIR_CATALOGS, f"{CAT_TAG}_{aper_tag(aper)}_CATALOG.fits")

    def is_abckron_output(path):
        # ABC-Kron's output carries ABCKAPP; a catalog written by combine_catalogs_kronlike.py never does
        return 'ABCKAPP' in fits.getheader(path, 1)

    def uncorrected_path(aper):
        # the single-aperture catalog as combine_catalogs_kronlike.py wrote it: <name>.fits, or <name>_kron.fits
        # once ABC-Kron has replaced <name>.fits with its corrected version. The SUPER catalog is built from these,
        # so a rerun never starts from corrected fluxes.
        path = catalog_path(aper)
        if not is_abckron_output(path):
            return path
        kron = path.replace('.fits', '_kron.fits')
        if not os.path.exists(kron):
            raise FileNotFoundError(f'{os.path.basename(path)} is corrected by ABC-Kron, but the uncorrected '
                                    f'{os.path.basename(kron)} is missing: rerun combine_catalogs_kronlike.py')
        return kron

    def copy_file(src, dst):
        # through a temporary name, so that an interruption never leaves half a file under dst
        shutil.copy2(src, dst + '.part')
        os.replace(dst + '.part', dst)


    # First determine which set of photometry that object is going to get.
    # Begin by assuming smallest aperture
    RELEASE = Table.read(uncorrected_path(np.min(PHOT_APER)))
    use_aper = PHOT_APER[0] * np.ones(len(RELEASE))
    shrink_factor = BLEND_SHRINK_FACTOR

    # If isolated: Use the largest circular aperture that is smaller than iso_area
    # If blended: Determine best aperture by dividing iso_diam by a shrink factor ~2
    # already, blended things have f_XXX set to color apertures and tot_corr = 1!
    for aper in np.sort(PHOT_APER):
        RELEASE = read_table(uncorrected_path(aper))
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
        CATALOG = Table.read(uncorrected_path(aper))
        RELEASE[use_aper == aper] = CATALOG[use_aper == aper]

    # add column
    from astropy.table import Column
    RELEASE.add_column(Column(use_aper*u.arcsec, name='use_aper'), RELEASE.colnames.index('iso_area')+1)
    RELEASE.meta['APER_DIAM'] = 'ADAPTIVE'
    RELEASE.meta['SHRINK_FACTOR'] = str(BLEND_SHRINK_FACTOR)
    import config as _config
    from catalog_meta import run_meta
    RELEASE.meta.update(run_meta(_config, DET_NICKNAME, KERNEL))

    PATH_SUPER = catalog_path('SUPER')
    # with ABC-Kron, the SUPER catalog is first its uncorrected input; PATH_SUPER is written once ABC-Kron succeeded
    RELEASE.write(PATH_SUPER.replace('.fits', '_kron.fits') if USE_ABC else PATH_SUPER, overwrite=True,
                  serialize_method='data_mask')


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
            angle = obj['theta_J2000'] * u.deg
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
            angle = obj['theta_J2000'] * u.deg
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

    # summarize stats
    for i in np.array(np.unique(np.array(RELEASE['use_aper']), return_counts=True)).T:
        print(f'N({i[0]}'+'\"'+f') = {int(i[1])} ({100*i[1]/len(RELEASE):2.0f}%)')
    print('------')
    for col in RELEASE.colnames:
        if ('flag' in col) | ('use' in col) & ('use_aper' not in col):
            print(f'N({col}) =  {np.sum(RELEASE[col]!=0)}  ({100*RELEASE[col].sum()/len(RELEASE):2.0f}%)' )

    del RELEASE

    # Optional ABC-Kron total-flux correction of the SUPER catalog and all single-aperture catalogs (the code is in
    # abckron_totcor.py). The SUPER catalog goes first: its run calibrates ABC-Kron (abckron/abckron.toml), and the
    # single-aperture catalogs reuse that config and model. <name>.fits is replaced only once ABC-Kron has succeeded,
    # so a failure leaves every catalog as it was.
    if USE_ABC:
        import abckron_totcor
        import abckron_inputs
        apply_mode = getattr(config, 'ABCKRON_APPLY', 'none')
        ABC_DIR = os.path.join(FULLDIR_CATALOGS, 'abckron')
        # the calibration settings an ABC-Kron catalog of the SUPER catalog must have been made with (header cards
        # written by abckron_totcor.py); a change of any of them calibrates again
        abc_settings = {'ABCKNINJ': int(getattr(config, 'ABCKRON_N_INJECT', 96000)),
                        'ABCKWRKS': int(getattr(config, 'ABCKRON_WORKERS', 8)),
                        'ABCKMCFG': abckron_totcor.model_setting(getattr(config, 'ABCKRON_MODEL', None))}
        SUPER_MODEL_SHA = None   # the model of the SUPER catalog's ABC-Kron run; the single-aperture ones must match
        for aper in ['SUPER'] + list(PHOT_APER):
            PATH_CATALOG = catalog_path(aper)
            PATH_KRONCAT = PATH_CATALOG.replace('.fits', '_kron.fits') # abckron_totcor.py's default input
            PATH_ABCKRON = PATH_CATALOG.replace('.fits', '_abckron.fits') # abckron_totcor.py's default output name
            if aper != 'SUPER' and not is_abckron_output(PATH_CATALOG):
                copy_file(PATH_CATALOG, PATH_KRONCAT) # fresh from combine_catalogs_kronlike.py: keep it uncorrected

            # reuse an existing ABC-Kron catalog only if it was made with the same ABCKRON_APPLY (header ABCKAPP) from
            # the same photometry (ABCKSRC: fingerprint of the columns of the catalog it corrected). The SUPER catalog's
            # run is redone without its ABC-Kron config, which the single-aperture catalogs need.
            reuse = os.path.exists(PATH_ABCKRON) and not OVERWRITE
            if reuse and aper == 'SUPER' and not os.path.isfile(os.path.join(ABC_DIR, 'abckron.toml')):
                print(f'{os.path.join(ABC_DIR, "abckron.toml")} is missing: rerunning ABC-Kron.')
                reuse = False
            if reuse:
                try:
                    head = fits.getheader(PATH_ABCKRON, 1)
                except (OSError, IndexError):
                    head = {}
                if head.get('ABCKAPP') != apply_mode:
                    print(f'{os.path.basename(PATH_ABCKRON)} was made with --apply {head.get("ABCKAPP")}, the config '
                          f'asks for {apply_mode}: rerunning ABC-Kron.')
                    reuse = False
                elif head.get('ABCKSRC') != abckron_totcor.catalog_fingerprint(Table.read(PATH_KRONCAT)):
                    print(f'{os.path.basename(PATH_ABCKRON)} was made from different photometry than '
                          f'{os.path.basename(PATH_KRONCAT)} (or predates this check): rerunning ABC-Kron.')
                    reuse = False
                elif aper == 'SUPER' and any(head.get(k) != v for k, v in abc_settings.items()):
                    changed = ', '.join(f'{k} {head.get(k)} -> {v}' for k, v in abc_settings.items()
                                        if head.get(k) != v)
                    note = '; None: it predates this check' if any(head.get(k) is None for k in abc_settings) else ''
                    print(f'{os.path.basename(PATH_ABCKRON)} was made with other ABC-Kron settings ({changed}{note}): '
                          'rerunning ABC-Kron.')
                    reuse = False
                elif aper != 'SUPER' and head.get('ABCKMSHA') != SUPER_MODEL_SHA:
                    print(f'{os.path.basename(PATH_ABCKRON)} was made with another calibrated model than the SUPER '
                          'catalog (or predates this check): rerunning ABC-Kron.')
                    reuse = False
            if reuse:
                print(f'{os.path.basename(PATH_ABCKRON)} exists and matches {os.path.basename(PATH_KRONCAT)} and '
                      'ABCKRON_APPLY, I will not rerun ABC-Kron.\nCheck OVERWRITE param in config if this is not the '
                      'desired effect.')
            else:
                print(f'Running ABC-Kron for {os.path.basename(PATH_KRONCAT)}.')
                # the uncompressed image copies are kept between catalogs and removed after the loop
                abckron_totcor.run_from_config(PATH_CONFIG, DET_NICKNAME, KERNEL, aper_tag(aper),
                                               keep_uncompressed=True, reuse_config=(aper != 'SUPER'))

            if aper == 'SUPER':
                SUPER_MODEL_SHA = fits.getheader(PATH_ABCKRON, 1).get('ABCKMSHA')
            CATALOG = read_table(PATH_ABCKRON)

            if apply_mode != 'none':

                # output final catalog with only one tot_cor
                # fluxes already rescaled
                CATALOG['tot_cor'] = np.where(np.isfinite(CATALOG['tot_cor_abc']), CATALOG['tot_cor_abc'],
                                            CATALOG['tot_cor'])
                CATALOG.add_column(CATALOG['tot_cor_abc_err'].data, name='tot_cor_err',
                                index=CATALOG.colnames.index("tot_cor")+1)
                # include flag_abc as a binary flag, don't include in use_phot
                CATALOG['flag_abc'].name = 'flag_abc_bitwise'
                CATALOG.add_column((CATALOG['flag_abc_bitwise'].data>0).astype(int),
                                name='flag_abc', index=CATALOG.colnames.index("use_phot")+1)

                CATALOG.remove_column('tot_cor_abc')
                CATALOG.remove_column('tot_cor_abc_err')
                CATALOG.remove_column('flag_abc_bitwise')
                for col in CATALOG.colnames:
                    if 'fauto_' in col:
                        CATALOG.remove_column(col)

            CATALOG.write(PATH_CATALOG + '.part', overwrite=True, serialize_method='data_mask', format='fits')
            os.replace(PATH_CATALOG + '.part', PATH_CATALOG)

        if not getattr(config, 'ABCKRON_KEEP_UNCOMPRESSED', False):
            abckron_inputs.remove_uncompressed(Path(ABC_DIR) / 'inputs')

    else:
        if getattr(config, 'USE_ABCKRON', False):
            print(f'USE_ABCKRON = True, but detection {DET_NICKNAME} is {DET_TYPE}: ABC-Kron runs only for '
                  'noise-equal detections. Skipping the ABC-Kron step.')
        # ABC-Kron switched off since an earlier run: put the uncorrected single-aperture catalogs back
        for aper in PHOT_APER:
            path = catalog_path(aper)
            if is_abckron_output(path):
                print(f'{os.path.basename(path)} is corrected by ABC-Kron, which is now off: restoring the uncorrected '
                      'catalog.')
                copy_file(uncorrected_path(aper), path)

    if getattr(config, 'WFC_CORR', False):
        FILTERS_WFC = [f.lower() for f in (getattr(config, 'FILTERS_WFC', None) or [])]
        if not FILTERS_WFC:
            print('WFC_CORR = True, but the config has no FILTERS_WFC: no WFC3/IR correction applied.')
        tag = f"{PROJECT}_{VERSION}_{DET_NICKNAME.split('_')[0]}_K{KERNEL}"
        paths = [os.path.join(FULLDIR_CATALOGS, f"{tag}_D" + f"{aper:2.2f}".replace('.', '') + "_CATALOG.fits")
                 for aper in PHOT_APER] + [PATH_SUPER]
        for aper in ['SUPER',] + list(PHOT_APER) if FILTERS_WFC else []:
            PATH_CATALOG = catalog_path(aper)
            CATALOG = read_table(PATH_CATALOG)
            if CATALOG.meta.get('WFCCORR', False): # already corrected (e.g. a rerun of this script)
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
            CATALOG.write(PATH_CATALOG, overwrite=True, serialize_method='data_mask')
            del CATALOG