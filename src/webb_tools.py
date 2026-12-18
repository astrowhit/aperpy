# Compute background
import enum
from typing import OrderedDict
import numpy as np
from sedpy import observate
import sep
import os
import re
from astropy.io import fits, ascii
from astropy.stats import sigma_clipped_stats
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.wcs import WCS, utils
from astropy.table import Table
from astropy.time import Time
from astropy.nddata import Cutout2D
from astropy.utils.exceptions import AstropyUserWarning
from astroquery.mast import Observations
from regions import (Regions, PixCoord, PolygonPixelRegion,
                     CirclePixelRegion, RectanglePixelRegion)
from shapely.geometry import Point, Polygon
from shapely.affinity import rotate as srotate
from shapely.ops import unary_union
from photutils.centroids import centroid_2dg
from scipy.ndimage import (label, rotate, gaussian_filter, 
                           binary_dilation, generate_binary_structure)
from skimage.draw import polygon as sk_polygon
from skimage import measure
import matplotlib.pyplot as plt
from collections import Counter
import glob
from tqdm import tqdm
try:  # run from src/ (pipeline scripts) or with src/ on sys.path
    from band_files import find_band_file
except ImportError:  # imported as a package module, e.g. 'from src.webb_tools import psf_cog'
    from .band_files import find_band_file
import warnings
import sys

script_path = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.normpath(os.path.join(script_path, '../config/'))

PIXEL_SCALE = 0.04

# only filters in EAzY are included
FILTERS_UVIS = ['F218WU','F225WU','F275WU','F336WU','F390WU','F438WU','F475WU','F475XU',
                'F200LPU','F555WU','F350LPU','F606WU','F625WU','F645NU','F657NU','F665NU',
                'F673NU','F600LPU','F775WU','F814WU']
FILTERS_ACS = ['F435W','F475W','F555W','F606W','F625W','F775W','F814W','F850LP']
FILTERS_WFC = ['F098M','F105W','F110W','F125W','F128N','F130N','F132N','F139M','F140W','F160W']
HST_FILTERS = FILTERS_UVIS + FILTERS_ACS + FILTERS_WFC

SW_FILTERS = ['F070W','F090W','F115W','F140M','F150W2','F150W','F162M','F164N','F182M',
              'F187N','F200W','F210M','F212N']
LW_FILTERS = ['F070W','F090W','F115W','F140M','F150W2','F150W','F162M','F164N','F182M',
              'F187N','F200W','F210M','F212N','F250M','F277W','F300M','F322W2','F323N',
              'F335M','F356W','F360M','F405N','F410M','F430M','F444W','F460M','F466N',
              'F470N','F480M']

FILTERS_NIRISS = ['F090WN','F115WN','F140MN','F150WN','F158MN','F200WN','F277WN',
                  'F356WN','F380MN','F430MN','F444WN','F480MN']

WEBB_FILTERS = SW_FILTERS + LW_FILTERS + FILTERS_NIRISS
FILTERS = HST_FILTERS + WEBB_FILTERS
FILTERS = [filt.lower() for filt in FILTERS]

# filterlist = [f'wfc3_uvis_{filt.lower()[:-1]}' for filt in FILTERS_UVIS]
# filterlist += [f'acs_wfc_{filt.lower()}' for filt in FILTERS_ACS]
# filterlist += [f'wfc3_ir_{filt.lower()}' for filt in FILTERS_WFC]
# filterlist += [f'jwst_{filt.lower()}' for filt in WEBB_FILTERS]

# filt_obs = np.array(observate.load_filters(filterlist))
# pivots = {filt: np.round(fo.wave_pivot, 0) for filt, fo 
#           in zip(FILTERS, filt_obs)}

PATH_SW_ENERGY = os.path.join(data_path, 'Encircled_Energy_SW_ETCv2.txt')
PATH_LW_ENERGY = os.path.join(data_path, 'Encircled_Energy_LW_ETCv2.txt')
PATH_WFC_ENERGY = os.path.join(data_path, 'Encircled_Energy_WFC3_ETCv2.txt')
PATH_ACS_ENERGY = os.path.join(data_path, 'Encircled_Energy_ACS_ETCv2.txt')
PATH_UVIS_ENERGY = os.path.join(data_path, 'Encircled_Energy_UVIS_ETCv2.txt')
PATH_NIRISS_ENERGY = os.path.join(data_path, 'Encircled_Energy_NIRISS_ETCv2.txt')
PIVOT_TRANSLATE = os.path.join(data_path, 'pivots.translate')


def to_native_byteorder(arr):
    swapped = arr.byteswap()
    return swapped.view(swapped.dtype.newbyteorder())

def compute_background(raw_img, mask, BACKTYPE, BACKPARAMS, DIR_OUTPUT=None, NICKNAME=None, HEADER=None):
    if BACKTYPE == 'VAR':
        raw_img = raw_img.astype(raw_img.dtype.newbyteorder('='))
        bkg = sep.Background(raw_img, mask=mask, **BACKPARAMS)
        back = bkg.back()
        print(f'    Removing background with variable background')
    if BACKTYPE == 'GLOBAL':
        raw_img = raw_img.astype(raw_img.dtype.newbyteorder('='))
        bkg = sep.Background(raw_img, mask=mask, **BACKPARAMS)
        back = bkg.globalback
        print(f'    Removing background with global background')
    elif BACKTYPE == 'MED':
        mean, med, std = sigma_clipped_stats(raw_img[~mask], sigma=3)
        back = med
        print(f'    Removing background with sigma-clipped median: {med:2.5f}')
    elif BACKTYPE == 'NONE':
        back = np.zeros_like(raw_img)

    if DIR_OUTPUT is not None:
        if BACKTYPE == 'VAR':
            HEADER['BACKTYPE'] = BACKTYPE
            for key in BACKPARAMS:
                HEADER[f'BACK_{key}'] = BACKPARAMS[key]
            hdul = fits.HDUList()
            hdul.append(fits.ImageHDU(name='BACKGROUND', data=back.astype(np.float32), header=HEADER))
            hdul.writeto(os.path.join(DIR_OUTPUT, f'{NICKNAME}_DETBACK.fits'), overwrite=True)

        if BACKTYPE != 'NONE':
            hdu = fits.ImageHDU(name='SCIENCE', data=raw_img, header=HEADER)
            hdu.writeto(os.path.join(DIR_OUTPUT, f'{NICKNAME}_DETECTION_BKGSUB.fits'), overwrite=True)


    return back


# Compute empty aperture curve
def fit_apercurve(stats, plotname=None, pixelscale=PIXEL_SCALE, stat_type=['ksnmad',], init=(1, 5)):
    py = []
    py1 = []
    psizes = []
    for size in stats:
        if size in ('Naper', 'positions', 'medwht', 'apercurve'):
            continue
        if size == -1:
            py1.append([stats[size][stype] for stype in stat_type])
        else:
            py.append([stats[size][stype] for stype in stat_type])
            psizes.append(size)

    psizes = np.array(psizes)
    py = np.array(py)
    py1 = np.array(py1)
    N = np.sqrt(np.pi*(psizes/pixelscale/2.)**2)
    px = np.arange(psizes[0], psizes[-1], 0.001)
    pN = np.sqrt(np.pi*(px/pixelscale/2.)**2)

    from scipy.optimize import curve_fit

    p, pcov, s = {}, {}, {}
    for i, st in enumerate(stat_type):
        def func(N, a, b):
            s = py1[0, i]
            return s * a * N**b
        s[st] = py1[0, i]
        p[st], pcov[st] = curve_fit(func, N, py[:,i], p0=init)

    if plotname is not None:
        import matplotlib.pyplot as plt
        plt.ioff()
        py = np.array(py)
        fig, ax = plt.subplots(figsize=(5, 5))
        for i, st in enumerate(stat_type):
            def func(N, a, b):
                s = py1[0, i]
                return s * a * N**b
            ax.scatter(psizes, py[:,i])

            label=f'{st}: {py1[0,i]:2.2f}$x${p[st][0]:2.2f}$N^{{{p[st][1]:2.2f}}}$'

            plt.plot(px, func(pN, *p[st]), label=label)
    #     print(p)

        # ax.plot(px, func(pN, 0.05, 2.1))
            upper = func(pN, p[st][0], 2)
            ax.plot(px[upper<py[-1,i]], upper[upper<py[-1,i]], ls='dashed', c='grey')
            ax.plot(px, func(pN, p[st][0], 1), ls='dashed', c='grey')

        ax.legend(fontsize=15)
        ax.set(xlim=(0, 1.1*px[-1]))
        ax.set(xlabel='Aperture Diam (arcsec)', ylabel='$\\sigma_{\\rm NMAD}$')
        fig.tight_layout()
        fig.savefig(plotname)

    return p, pcov, s

def hist_points(x, bins=None, weights=None):
    if bins is not None:
        counts, bin_edges = np.histogram(x, bins, weights=weights)
    else:
        counts, bin_edges = np.histogram(x, weights=weights)
    bin_centers = bin_edges[:-1] + np.diff(bin_edges)/2.
    bin_widths = np.diff(bin_edges)
    if weights is not None:
        idx = np.digitize(x, bin_edges[:-1])
        count_unc = np.array([np.sqrt(np.sum(weights[idx==i]**2)) for i in 1+np.arange(len(bin_edges[:-1]))])
    else:
        count_unc = np.sqrt(counts)

    assert(len(counts)==len(count_unc))
    return bin_centers, bin_widths, counts, count_unc

# Empty Apertures
def empty_apertures(img, wht, segmap, N=int(1E6), aper=[0.35, 0.7, 2.0], pixscl=PIXEL_SCALE, plotname=None, zpt_factor=1.,
                    seed=1):
    """Empty-aperture noise statistics; aperture diameters in arcsec, pixscl in arcsec/px.
    seed: RNG seed for the aperture positions (None draws new positions each run)."""
    from alive_progress import alive_bar
    import numpy as np
    import scipy.stats as stats
    import astropy.units as u
    from astropy.stats import mad_std
    from astropy.stats import sigma_clipped_stats, sigma_clip
    from photutils.aperture import CircularAperture, aperture_photometry
    from astropy.modeling import models, fitting

    if pixscl <= 0:
        print("Positive pixel scale required")
        raise

    try:
        from config import TARGET_ZP, SCI_APER
    except:
        TARGET_ZP = 28.9
        SCI_APER = aper[-1]

    img*=zpt_factor

    aper = np.array(aper)
    aperrad = aper / 2. / pixscl # diam sky to rad pix
    print(aperrad)
    maxaper = int(aperrad[aper==SCI_APER][0]) + 1

    size = np.shape(img)
    try:
        segsize = np.shape(segmap)
        assert size == segsize, f'Image size ({size}) != seg size ({segsize})!'
    except:
        return {}

    rng = np.random.default_rng(seed)
    kept = 0
    positions = np.zeros((N, 2))
    medwht = np.zeros(N)
    print(np.shape(segmap), np.shape(img), np.shape(wht))
    checkimg = (segmap == 0) & (~np.isnan(img)) & (wht>0)
    print(f'{np.nansum(checkimg)/np.nansum(checkimg!=-1)*100:2.1f}% of image available for sky measurements...')
    with alive_bar(N) as bar:
        while kept < N:
            px, py = rng.uniform(0, 1, 2)
            x, y = int(px * size[0]), int(py * size[1])
            xlo, xhi, ylo, yhi = x-maxaper,x+maxaper, y-maxaper,y+maxaper
            if (xlo < 0) | (xhi > size[0]) | (ylo < 0) | (yhi > size[1]):
                continue
            # print(x, y)
            if np.all(checkimg[xlo:xhi, ylo:yhi]):
                # print(x, y)
                # print(xlo, xhi, ylo, yhi)
                # print(img[xlo:xhi, ylo:yhi])
                # print()
                positions[kept] = y, x
                intx, inty = int(x), int(y)
                boxwht = wht[intx-4:intx+5, inty-4:inty+5]
                medwht[kept] = np.nanmedian(boxwht[boxwht>0])
                kept += 1
                # print(kept, (y, x), np.sum(checkimg[xlo:xhi, ylo:yhi]))
                bar()

    # now do it in parallel
    print(f'Computing photometry in {len(aperrad)} empty aperture sizes...')
    apertures = [CircularAperture(positions, r=r) for r in aperrad]
    # positions are only checked to be empty out to the SCI_APER radius: in larger apertures, mask segment and
    # no-data pixels and scale to the full area, as sep does for the source photometry (mask + segmap);
    # apertures with more than 5% of their area masked are left out of the statistics below
    output = aperture_photometry(img, apertures, mask=~checkimg)
    maskedarea = aperture_photometry((~checkimg).astype(np.float32), apertures)
    print(f'Done!')

    aperstats = OrderedDict()
    aperstats[-1] = {}
    clean_img = img[(wht>0) & (segmap==0) & (~np.isnan(img))].flatten()
    del img
    del wht

    print('Sigma clipping...')
    klip_clean_img = sigma_clip(clean_img,masked=False)
    print('Done. Saving statistics...')
    kmean, kmed, kstd = np.mean(klip_clean_img), np.median(klip_clean_img), np.std(klip_clean_img)
    ksnmad = mad_std(klip_clean_img)
    aperstats[-1]['ksnmad'] = ksnmad
    aperstats[-1]['kmean'] = kmean
    aperstats[-1]['kmed'] = kmed
    aperstats[-1]['kstd'] = kstd
    aperstats[-1]['sigma'] = np.nanstd(clean_img)
    aperstats[-1]['snmad'] = mad_std(clean_img)

    aperstats['Naper'] = N
    aperstats['positions'] = positions
    aperstats['medwht'] = medwht

    # Define the Gaussian function
    from scipy.stats import norm

    print('Fitting Gaussians...')
    pc = np.nanpercentile(klip_clean_img, q=(5, 95))
    bins = np.linspace(pc[0], pc[1], 20)
    px = np.linspace(pc[0], pc[1], 1000)
    bin_centers, bin_widths, counts, count_unc = hist_points(klip_clean_img, bins=bins)
    g_init = models.Gaussian1D(amplitude=np.max(counts), mean=kmean, stddev=kstd)
    fit_g = fitting.LevMarLSQFitter()
    gmodel = fit_g(g_init, bin_centers, counts)

    aperstats[-1]['fit_mean'] = gmodel.mean.value
    aperstats[-1]['fit_std'] = gmodel.stddev.value

    if plotname is not None:
        import matplotlib.pyplot as plt
        plt.ioff()
        ncols = 5
        nrows = int((len(aper)+1)/ncols) + 1
        fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(5*ncols, 5*nrows))
        axes = axes.flatten()
        # ax.set(xlab)
        axes[0].errorbar(bin_centers, counts, xerr=bin_widths/2., yerr=count_unc, fmt='o', c='grey')
        # # axes[0].hist(clean_img_neg, bins=bins, color='grey', histtype='step', density=True, label=f'1px kstd_neg:{aperstats[-1]["kstd_neg"]:2.2f}')
        # print(gmodel.stddev.value, type(gmodel.stddev.value))
        axes[0].plot(px, gmodel(px), c='k', label=f'1px std: {gmodel.stddev.value:2.2f}  ksnmad: {ksnmad:2.2f}')

        axes[0].legend(loc='upper left')
        # ax.axvline(-aperstats['sigma'], color='k', ls='dashed')
        # ax.axvline(aperstats['sigma'], color='k', ls='dashed')
        colors = plt.get_cmap('rainbow', len(aper))

        fig2, axes2 = plt.subplots(ncols=2, figsize=(10,5))
        axes2[0].set(xlabel='aperture diameter (arcsec)', ylabel='Depth (AB; $\\sigma_{\\rm NMAD}$)')
        axes2[1].set(xlabel='aperture diameter (arcsec)', ylabel='Sky (Flux; median)')

        fig3, ax3 = plt.subplots()
        ax3.scatter(positions.T[0], positions.T[1], s=2, alpha=0.3, c='grey')


    # measure moments + percentiles; AD test
    for i, diam in enumerate(aper):
        area = np.pi * aperrad[i]**2  # pix^2
        phot = output[f'aperture_sum_{i}'] * area / (area - maskedarea[f'aperture_sum_{i}'])
        aperstats[diam] = {}

        aperstats[diam]['phot'] = phot

        phot = phot[~(np.isnan(phot) | (phot==0) | (maskedarea[f'aperture_sum_{i}'] > 0.05 * area))]
        print(f'Running statistics on {len(phot)} good measurements')

        snmad = mad_std(phot)
        med = np.nanmedian(phot)

        print('Sigma clipping...')
        klip_phot = sigma_clip(phot,masked=False)

        pc = np.nanpercentile(klip_phot, q=(5, 95))
        bins = np.linspace(pc[0], pc[1], 20)
        px = np.linspace(pc[0], pc[1], 1000)

        print('Fitting Gaussians...')
        from scipy.optimize import curve_fit
        kmean, kmed, kstd = sigma_clipped_stats(phot, sigma=3.)
        ksnmad = mad_std(klip_phot)
        bin_centers, bin_widths, counts, count_unc = hist_points(klip_phot, bins=bins)
        g_init = models.Gaussian1D(amplitude=np.max(counts), mean=kmean, stddev=kstd)
        fit_g = fitting.LevMarLSQFitter()
        gmodel = fit_g(g_init, bin_centers, counts)
        aperstats[diam]['fit_mean'] = gmodel.mean.value
        aperstats[diam]['fit_std'] = gmodel.stddev.value

        aperstats[diam]['mean'] = np.mean(phot)
        aperstats[diam]['std'] = np.std(phot)
        aperstats[diam]['snmad'] = snmad
        aperstats[diam]['norm'] = stats.normaltest(phot)
        aperstats[diam]['median'] = med

        aperstats[diam]['ksnmad'] = ksnmad
        aperstats[diam]['kmean'] = kmean
        aperstats[diam]['kmed'] = kmed
        aperstats[diam]['kstd'] = kstd
        pc = np.percentile(phot, q=(5, 16, 84, 95))
        aperstats[diam]['pc'] = pc
        aperstats[diam]['interquart_68'] = pc[2] - pc[1] # 68pc

        if plotname is not None:
            ax = axes[i+1]
            ax.errorbar(bin_centers, counts, xerr=bin_widths/2., yerr=count_unc, fmt='o', c='grey')
            # # ax.hist(clean_img_neg, bins=bins, color='grey', histtype='step', density=True, label=f'1px kstd_neg:{aperstats[-1]["kstd_neg"]:2.2f}')
            ax.plot(px, gmodel(px), c=colors(i), label=f'{diam:2.2f}\" std: {gmodel.stddev.value:2.2f} ksnmad: {ksnmad:2.2f}')
            # ax.hist(sigma_clip(phot), bins=bins, color='k' , histtype='step', density=True, )

            # ax.plot(px, norm.pdf(px, *p), c=colors(i), )
            ax.legend(loc='upper left')

            # ax.axvline(-p[1], color=colors(i), ls='dashed')
            # ax.axvline(p[1], color=colors(i), ls='dashed')


        # for key in aperstats[radius]:
        #     print(key, aperstats[radius][key])
        # print()

    if plotname is not None:

        fig.tight_layout()
        fig.savefig(plotname)

        aper_fitstd = [aperstats[diam]['fit_std'] for diam in aper]
        aper_mean = [aperstats[diam]['fit_mean'] for diam in aper]

        # aper_fitstd_neg = [aperstats[diam]['snmad_neg'] for diam in aper]
        # aper_mean_neg = [aperstats[diam]['median_neg'] for diam in aper]
        axes2[0].plot(aper, TARGET_ZP - 2.5*np.log10(aper_fitstd), marker='o', c='k')
        axes2[1].plot(aper, aper_mean, marker='o', c='k')
        # axes2[0].plot(aper, TARGET_ZP - 2.5*np.log10(aper_fitstd_neg), marker='o')
        # axes2[1].plot(aper, aper_mean_neg, marker='o')

        fig2.tight_layout()
        fig2.savefig(plotname.replace('emptyaper', 'depth'))
        fig3.savefig(plotname.replace('emptyaper', 'aperpos'))


    return aperstats

def new_workingspace(version, path='.'):
    trypath = os.path.join(path, version)
    if os.path.exists(trypath):
        raise RuntimeError(f'Path already exists! {trypath}')
    os.mkdir(trypath)
    for dirname in ('external', 'intermediate', 'output', 'catalogs'):
        os.mkdir(os.path.join(path, f'{version}/{dirname}'))

def reuse_images(version_old, version_new, path_old, path_new=None,
                 raw=True, output=True, star_masks=False, psfs=True,
                 det=True, kron=True):
    """
    Symlink existing images from one version to another to save storage space between versions when images wouldn't otherwise change.

    Args:
        version_old: source version for symlink images
        version_new: destination version for symlink images
        path_old: root directory that contains `version_old`
        path_new: root directory that contains `version_new`, defaults to `path_old` if not given
        raw: if True, symlink all images in version_old/external
        output: if True, symlink all images in version_old/output
        star_masks: if True, symlink all auto star masks in version_old/output/star_masks
        psfs: if True, symlink all PSF *directories* in version_old/intermediate
        det: if True, symlink all detection images in version_old/catalogs/{DET_NAME} for all DET_NAME
        kron: if True, symlink all KRON images in version_old/catalogs/{DET_NAME}/{KERNEL} for all DET_NAME
    Raises:
        FileNotFoundError: the full path to `version_old` does not exist
    """
    trypath_old = os.path.join(path_old, version_old)
    if not os.path.exists(trypath_old):
        raise FileNotFoundError(f'Old path does not exist! {trypath_old}')

    if path_new is None: path_new = path_old # assume paths are same if not provided
    else: os.makedirs(path_new, exist_ok=True) # make path_new if it doesn't exist
    trypath_new = os.path.join(path_new, version_new)
    try:
        new_workingspace(version=version_new, path=path_new)
    except RuntimeError:
        print(f'New path already exists ({trypath_new})!',
              'Symlinking images only!')

    if raw:
        images = glob.glob(os.path.join(trypath_old, 'external/*.fits*'))
        # also grab WCS tables if they exist
        images += glob.glob(os.path.join(trypath_old, 'external/*.csv'))
        for image in images:
            image_new = image.replace(trypath_old, trypath_new)
            if not os.path.exists(image_new):
                os.symlink(image, image_new)

    if output:
        images = glob.glob(os.path.join(trypath_old, 'output/*.fits*'))
        for image in images:
            # don't symlink the gaia table if not symlinking star_masks too
            if 'gaia' in image and not star_masks: 
                continue
            image_new = image.replace(trypath_old, trypath_new)
            if not os.path.exists(image_new):
                os.symlink(image, image_new)

    if star_masks:
        os.makedirs(os.path.join(trypath_new, 'output/star_masks/'), exist_ok=True)
        images = glob.glob(os.path.join(trypath_old, 'output/star_masks/*'))
        for image in images:
            image_new = image.replace(trypath_old, trypath_new).replace(version_old, version_new)
            if not os.path.exists(image_new):
                os.symlink(image, image_new)

    if psfs:
        dirs_old = glob.glob(os.path.join(trypath_old, 'intermediate/*'))
        for dir_old in dirs_old:
            dir_new = dir_old.replace(trypath_old, trypath_new)
            if not os.path.exists(dir_new):
                os.symlink(dir_old, dir_new)

    if det or kron:
        det_paths_old = glob.glob(os.path.join(trypath_old, 'catalogs/*/'))
        for det_path_old in det_paths_old:
            det_path_new = det_path_old.replace(trypath_old, trypath_new)
            os.makedirs(det_path_new, exist_ok=True)
            if det:
                images = glob.glob(os.path.join(det_path_old, '*.fits*'))
                for image in images:
                    image_new = image.replace(det_path_old, det_path_new)
                    if not os.path.exists(image_new):
                        os.symlink(image, image_new)

            if kron:
                FILTER_TOKEN = re.compile(r"^f\d{3,4}[a-z]{1,2}\d?$", re.IGNORECASE)
                kron_paths_old = [os.path.join(det_path_old, f)
                                  for f in os.listdir(det_path_old)
                                  if FILTER_TOKEN.match(f)]
                for kron_path_old in kron_paths_old:
                    kron_path_new = kron_path_old.replace(trypath_old, trypath_new)
                    os.makedirs(kron_path_new, exist_ok=True)
                    kernel = os.path.basename(kron_path_old)
                    images = glob.glob(os.path.join(kron_path_old, f'*_KRON_K{kernel}*.fits*'))
                    for image in images:
                        image_new = image.replace(kron_path_old, kron_path_new)
                        if not os.path.exists(image_new):
                            os.symlink(image, image_new)
    
from photutils.aperture import aperture_photometry, CircularAperture
def measure_cog(sci_cutout, pos):
    # make COG by apertures
    radii = np.arange(1, np.shape(sci_cutout)[0]/2., 0.1)
    apertures = [CircularAperture(pos, r) for r in radii]
    phot_tab = aperture_photometry(sci_cutout, apertures)
    cog = np.array([[phot_tab[coln][0] for coln in phot_tab.colnames[3:]]][0])

    return radii, cog


def get_pivots(filters, dir_config='None', translate_fname='None'):
    # allow it to run if a single filter is given as a str
    filters = filters if isinstance(filters, (list, tuple, np.ndarray)) else [filters]

    from eazy.filters import FilterFile
    from eazy.param import TranslateFile
    # Symlink templates & filters from the eazy-code repository
    import eazy
    from eazy.utils import path_to_eazy_data
    envpath = os.getenv('EAZYCODE')
    if envpath is None:
        envpath = os.path.join(path_to_eazy_data(), 'eazy-photoz')
    print('EAZYCODE = '+envpath)
    try:
        eazy.symlink_eazy_inputs()
    except:
        Warning('Could not add symlinks...might be OK.')

    try:
        tr = TranslateFile(os.path.join(dir_config, translate_fname))
    except:
        if dir_config == 'None' or translate_fname == 'None':
            msg = 'no path provided'
        else:
            msg = f'{os.path.join(dir_config, translate_fname)}'

        print(f'WARNING: Cannot load config translate file ({msg}). '
              'Using default!')
        tr = TranslateFile(PIVOT_TRANSLATE)
    res = FilterFile()
    
    filter_pwav = OrderedDict()
    print('Building directory of pivot wavelengths')
    for filter in filters:
        filter_pwav[filter] = np.nan # ensures the order: atten_factor below is matched to FILTERS by position
        for tryfilt in tr.trans:
            if 'F' not in tr.trans[tryfilt]:
                continue
            if tryfilt.endswith(filter):
                num = int(tr.trans[tryfilt][1:])
                filter_pwav[filter] = res[num].pivot
                print(filter, tryfilt, filter_pwav[filter])
                break

    if any(np.isnan(list(filter_pwav.values()))):
        print(f'WARNING: {sum(np.isnan(list(filter_pwav.values())))} filters have missing pivot wavelengths '
              f'({np.asarray(filters)[np.isnan(list(filter_pwav.values()))]})!')
        
    return filter_pwav

def get_ee(filt, dir_config=None):
    IMPORT_NAMES = ("SW_FILTERS", "LW_FILTERS", "FILTERS_WFC", "FILTERS_ACS", "FILTERS_UVIS",
                        "FILTERS_NIRISS", "PATH_SW_ENERGY", "PATH_LW_ENERGY", "PATH_WFC_ENERGY",
                        "PATH_ACS_ENERGY", "PATH_UVIS_ENERGY", "PATH_NIRISS_ENERGY")
    
    if dir_config is not None:
        sys.path.append(dir_config)
        import config
        g = globals()
        for name in IMPORT_NAMES:
            if hasattr(config, name):
                g[name] = getattr(config, name)
            # else:
            #     print(f'WARNING: {name} is missing from config, falling back to default!')

    from astropy.io import ascii
    filt = filt.upper()
    # Check if filter is valid and get correction term
    if filt in SW_FILTERS:
        encircled = ascii.read(PATH_SW_ENERGY)
    elif filt in LW_FILTERS:
        encircled = ascii.read(PATH_LW_ENERGY)
    elif filt in FILTERS_WFC:
        encircled = ascii.read(PATH_WFC_ENERGY)
    elif filt in FILTERS_ACS:
        encircled = ascii.read(PATH_ACS_ENERGY)
    elif filt in FILTERS_UVIS:
        filt = filt[:-1]
        encircled = ascii.read(PATH_UVIS_ENERGY)
    elif filt in FILTERS_NIRISS:
        filt = filt[:-1]
        encircled = ascii.read(PATH_NIRISS_ENERGY)
    else:
        print(f'{filt} is NOT a valid filter!')
        encircled = None

    # filt is now the table's column name: upper case, without the U/N instrument suffix
    return encircled, filt

# Compute COG for PSF
def psf_cog(psfmodel, filt, nearrad=None, fix_extrapolation=True, pixel_scale=None, norm_rad=1.0, dir_config=None):
    if pixel_scale is None: pixel_scale = PIXEL_SCALE

    pos = np.shape(psfmodel)[0]//2,  np.shape(psfmodel)[1]//2  # PSF peak pixel (odd stamps); shape/2 was half a pixel off
    radii, cog = measure_cog(psfmodel, pos)
    radii *= pixel_scale

    if fix_extrapolation:
        encircled, ee_col = get_ee(filt, dir_config)

        if encircled is None:
            raise ValueError(f'No encircled-energy table for {filt}')

        large_rad = encircled['aper_radius'] # arcsec
        large_ee =  encircled[ee_col]

        ok = radii<norm_rad
        radii = radii[ok]
        cog = cog[ok]
        # anchor at norm_rad itself: the NIRCam/WFC3/ACS tables have a 1.0" row, the NIRISS and UVIS ones do not
        cog *= np.interp(norm_rad, large_rad, large_ee) / cog[-1]
        radii = np.array(list(radii)+list(large_rad[large_rad>norm_rad]))
        cog_norm = np.array(list(cog)+list(large_ee[large_rad>norm_rad]))
    else:
        cog_norm = 1. * cog

    import scipy.interpolate
    modcog_norm = scipy.interpolate.interp1d(radii, cog_norm, fill_value = 'extrapolate')

    if nearrad is None:
        return radii, cog_norm, modcog_norm

    else:
        output = modcog_norm(nearrad)
        output[output>1] = 1.0
        return output

def compute_isofluxes(seg_flat, sci_flat):
    # idlist = np.sort(np.unique(seg_flat))
    # idlist = idlist[idlist>0]
    # index = np.arange(len(idlist))
    # isofluxes = np.zeros(len(idlist), dtype=np.float32)
    # mapping = {ID:ind for ID,ind in zip(idlist, index)}
    # for idl, val in zip(tqdm(seg_flat), sci_flat):
    #     if idl <= 0: continue
    #     idx = mapping[idl]
    #     isofluxes[idx] += val
    # return isofluxes

    """Sum sci_flat over the pixels of each segment ID > 0, in ascending ID order.

    Vectorised with np.bincount; the per-pixel Python loop it replaces took hours on a
    1e8-pixel segmap. Returns (ids, sums); ids = np.unique(seg_flat[seg_flat > 0]),
    which source_extract.py checks against the catalog IDs.
    """
    src = seg_flat > 0
    if not src.any():
        raise ValueError('No positive segment IDs!')
    ids, inv = np.unique(seg_flat[src].astype(np.int64),
                         return_inverse=True)
    sums = np.bincount(inv, weights=sci_flat[src])
    return ids, sums.astype(np.float32)

def find_friends(seg, grow=False):
    segmask = np.where(seg > 0, 1, 0)
    if grow:
        struct = generate_binary_structure(2, 2)
        segmask = binary_dilation(segmask, struct, 1)
    groups, ngroups = label(segmask)
    ids, idx = np.unique(seg.ravel(), return_index=True)
    idx = idx[ids>0]
    ids = ids[ids>0]
    group_assoc = groups.ravel()[idx]
    friends = {}
    for id in ids:
        group_id = group_assoc[ids==id]
        fr = ids[group_assoc==group_id]
        friends[id] = fr[fr!=id]
    return friends

def segment_overlap(seg, x, y, r, ids, min_frac=None):
    """Fraction of each circular aperture that falls on pixels of OTHER segments.

    seg: segmentation map (2-d, 0 = sky); x, y: 0-indexed aperture centres (px); r: aperture radii (px);
    ids: each source's own segment ID. Returns frac (NaN where x, y or r is not usable) and a dict
    {id: IDs of the other segments inside its aperture}, filled only for sources with frac > min_frac.
    The aperture area is clipped at the image edge, so frac is relative to the area inside the image.
    """
    seg = np.ascontiguousarray(seg, dtype=np.int32)
    x, y, r = (np.asarray(v, dtype=float) for v in (x, y, r))
    ids = np.asarray(ids, dtype=np.int32)
    frac = np.full(len(x), np.nan)
    good = np.isfinite(x) & np.isfinite(y) & np.isfinite(r) & (r > 0)
    ones = np.ones(seg.shape, dtype=np.float32)
    # positive seg_id: sep drops pixels of other segments and does not rescale the sum
    kept = sep.sum_circle(ones, x[good], y[good], r[good], segmap=seg, seg_id=ids[good], subpix=0)[0]
    full = sep.sum_circle(ones, x[good], y[good], r[good], subpix=0)[0]
    del ones
    frac[good] = np.where(full > 0, 1. - kept / np.where(full > 0, full, 1.), np.nan)

    neighbours = {}
    if min_frac is not None:
        ny, nx = seg.shape
        for i in np.flatnonzero(np.nan_to_num(frac) > min_frac):
            x0, x1 = max(int(np.floor(x[i] - r[i])), 0), min(int(np.ceil(x[i] + r[i])) + 1, nx)
            y0, y1 = max(int(np.floor(y[i] - r[i])), 0), min(int(np.ceil(y[i] + r[i])) + 1, ny)
            yy, xx = np.mgrid[y0:y1, x0:x1]
            stamp = seg[y0:y1, x0:x1][(xx - x[i])**2 + (yy - y[i])**2 <= r[i]**2] # pixel centres inside
            others = np.unique(stamp)
            neighbours[ids[i]] = others[(others != 0) & (others != ids[i])]
    return frac, neighbours

def get_date():
    from datetime import datetime
    now = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    print(now)
    return now

# Make and rotate PSF
def get_webbpsf(filt, field='uncover', angle=None, fov=4, og_fov=10, pixscl=None, date=None, output='', jitter_kernel='gaussian', jitter_sigma=None):
    # makes the PSF at og_fov and clips down to fov. Tested with 0.04 "/px
    import webbpsf

    from config import SW_FILTERS, LW_FILTERS, PATH_SW_ENERGY, PATH_LW_ENERGY

    print(f'{filt} at {fov}" FOV')

    if pixscl is None:
        from config import PIXEL_SCALE
        pixscl = PIXEL_SCALE

    # Check if filter is valid and get correction term
    if filt in SW_FILTERS:
        detector = 'NCRA5'
        # 17 corresponds with 2" radius (i.e. 4" FOV)
        energy_table = ascii.read(PATH_SW_ENERGY)
        row = np.argmin(abs(fov/2. - energy_table['aper_radius']))
        encircled = energy_table[row][filt]
        norm_fov = energy_table['aper_radius'][row] * 2
        print(f'Will normalize PSF within {norm_fov}" FOV to {encircled}')
    elif filt in LW_FILTERS:
        detector = 'NCRA1'
        energy_table = ascii.read(PATH_LW_ENERGY)
        row = np.argmin(abs(fov/2. - energy_table['aper_radius']))
        encircled = energy_table[row][filt]
        norm_fov = energy_table['aper_radius'][row] * 2
        print(f'Will normalize PSF within {norm_fov}" FOV to {encircled}')
    else:
        print(f'{filt} is NOT a valid NIRCam filter!')
        return

    # Observed PA_V3 for fields
    angles = {'ceers': 130.7889803307112, 'smacs': 144.6479834976019, 'glass': 251.2973235468314, 'uncover': 41.3,
          'primer-cosmos': 292., 'primer-uds': 70.}
    if angle is None:
        angle = angles[field]
    nc = webbpsf.NIRCam()
    nc.options['parity'] = 'odd'
    if jitter_sigma is not None:
        nc.options['jitter'] = jitter_kernel   # jitter model name or None
        nc.options['jitter_sigma'] = jitter_sigma  # in arcsec per axis, default 0.007

    outname = os.path.join(output, 'psf_'+field+'_'+filt+'_'+str(fov)+'arcsec_'+str(angle)) # what to save as?

    # make an oversampled webbpsf
    # nc.detector = detector
    nc.filter = filt
    nc.pixelscale = pixscl
    if date is not None:
        nc.load_wss_opd_by_date(date, plot=False)
    psfraw = nc.calc_psf(oversample=4, fov_arcsec=og_fov, normalize='exit_pupil')
    psf = psfraw['DET_SAMP'].data

    newhdu = fits.PrimaryHDU(psfraw[0].data)
    newhdu.writeto(outname+'_orig.fits', overwrite=True)

    # rotate and handle interpolation internally; keep k = 1 to avoid -ve pixels
    rotated = rotate(psf, -angle, reshape=False, order=1, mode='constant', cval=0.0)

    clip = int((og_fov - fov) / 2 / nc.pixelscale)
    rotated = rotated[clip:-clip, clip:-clip]

    # Normalize to correct for missing flux
    # Has to be done encircled! Ensquared were calibated to zero angle...
    w, h = np.shape(rotated)
    Y, X = np.ogrid[:h, :w]
    r = norm_fov / 2. / nc.pixelscale
    center = [w/2., h/2.]
    dist_from_center = np.sqrt((X - center[0])**2 + (Y-center[1])**2)
    rotated /= np.sum(rotated[dist_from_center < r])
    rotated *= encircled # to get the missing flux accounted for
    print(f'Final stamp normalization: {rotated.sum()}')

    # and save
    newhdu = fits.PrimaryHDU(rotated)
    newhdu.writeto(outname+'.fits', overwrite=True)


    return rotated

def create_circular_mask(h, w, center=None, radius=None):

    if center is None: # use the middle of the image
        center = [int(w/2), int(h/2)]
    if radius is None: # use the smallest distance between the center and image walls
        radius = min(center[0], center[1], w-center[0], h-center[1])

    Y, X = np.ogrid[:h, :w]
    dist_from_center = np.sqrt((X - center[0])**2 + (Y-center[1])**2)

    mask = np.zeros((h, w), dtype=int)
    mask[dist_from_center <= radius] = 1
    return mask

def make_cutout(ra, dec, size, nickname, filters, dir_images, precomp=None, row=None, plot=True, write=True, target_zp=28.9, include_rgb=False, rgb=['f444w', 'f277w', 'f115w'], redshift=-99, matched_pattern='', dir='.'):
    from matplotlib.colors import SymLogNorm
    np.seterr(all="ignore")

    coord = SkyCoord(ra=ra*u.deg, dec=dec*u.deg)
    hdul = fits.HDUList()

    if include_rgb:
        from astropy.visualization import make_lupton_rgb

    if plot:
        if len(filters) > 7:
            fig, axes = plt.subplots(ncols=10, nrows=2, figsize=(3*10, 3*3))
        else:
            fig, axes = plt.subplots(ncols=len(filters), figsize=(3*len(filters), 3))

    for filt, ax in zip(filters, axes.flatten()):
        print(filt)

        if precomp is None:
            try:  # whole band token: 'f606w' never matches an 'f606wu' image
                fn = find_band_file(dir_images, filt, '_skysubvar')
            except FileNotFoundError as e:
                print(f'WARNING -- {e}. Skipping {filt}!')
                continue
            hdu = fits.open(fn)[0]
            img = hdu.data
            wcs = WCS(hdu.header)
        else:
            hdu, img, head = precomp[filt]
            wcs = WCS(head)

        if not wcs.footprint_contains(coord):
            print(f'CRITICAL -- {coord} is not within the image footprint!')
            # sys.exit()
        try:
            cutout = Cutout2D(img, position=coord, size=size*u.arcsec, wcs=wcs)
        except:
            ax.axes.xaxis.set_visible(False)
            ax.axes.yaxis.set_visible(False)
            continue

        if plot: # get these from the big mosaic!
            img = cutout.data
            mean, median, rms = sigma_clipped_stats(img[img!=0], sigma=3)
            img -= median * 0
            if np.isnan(rms):
                rms = 0.002

        if write:
            hdu_out = fits.ImageHDU(cutout.data, header=hdu.header)
            hdu_out.header.update(cutout.wcs.to_header())
            hdu_out.name = filt
            hdul.append(hdu_out)

        if plot: # nice stamp pdfs scaled optimally to show noise + structure

            if filt == rgb[0]:
                r = img * 1.4
            if filt == rgb[1]:
                g = img * 1
            if filt == rgb[2]:
                b = img * 0.35

            if row is None:
                flux, fluxerr = -99, -99
                mag, magerr = -99, -99
                snr = -99

            if f'faper_{filt}' in row.colnames:
                flux, fluxerr = row[f'faper_{filt}'], row[f'eaper_{filt}']
                snr = flux / fluxerr
            elif f'f_{filt}' not in row.colnames:
                mag, magerr = -99, -99
                flux, fluxerr = -99, -99
                snr = -99
            else:
                flux, fluxerr = row[f'f_{filt}'], row[f'e_{filt}']
                snr = flux / fluxerr

                mag = target_zp - 2.5*np.log10(flux)
                magerr = 2.5 / np.log(10) / (flux/fluxerr)

                if flux <=0:
                    mag, magerr = -1, flux/fluxerr

            scale = np.nanmax(img)
            if scale <= 0:
                scale = 0.02
            elif np.isnan(scale):
                scale = 1
            ax.imshow(img, cmap='RdGy', norm=SymLogNorm(3*rms, 1, -scale, scale))
            # print(flux, fluxerr, snr)
            ax.text(0.05, 1.05, f'{filt}\n{flux:2.2f}+/-{fluxerr:2.2f}\n10*nJy (S/N:{snr:2.2f})', transform=ax.transAxes)
            ax.axes.xaxis.set_visible(False)
            ax.axes.yaxis.set_visible(False)


    if (plot & include_rgb):
        from astropy.visualization import make_lupton_rgb
        img = make_lupton_rgb(r, g, b, stretch=0.1, minimum=-0.01)
        fig_rgb, ax_rgb = plt.subplots(figsize=(5,5))
        ax_rgb.imshow(img)
        ax_rgb.text(0.01, 0.01, f'{rgb[0]}+{rgb[1]}+{rgb[2]}', transform=ax_rgb.transAxes, color='w', fontsize=15)
        ax_rgb.text(0.01, 0.90, f'{nickname} $z$ = {redshift:2.2f}', transform=ax_rgb.transAxes, color='w', fontsize=20)
        ax_rgb.axes.xaxis.set_visible(False)
        ax_rgb.axes.yaxis.set_visible(False)
        if write:
            fig_rgb.savefig(os.path.join(dir, f'{nickname}_z{redshift:2.1f}_RGB.pdf'), dpi=300)

    fig.tight_layout()
    if plot & write:
        fig.savefig(os.path.join(dir, f'{nickname}_z{redshift:2.1f}.pdf'), dpi=300)
    if write:
        hdul.writeto(os.path.join(dir, f'{nickname}_z{redshift:2.1f}.fits'), overwrite=True)


def histedges_equalN(x, nbin):
    npt = len(x)
    return np.interp(np.linspace(0, npt, nbin + 1),
                     np.arange(npt),
                     np.sort(x))

def binned_med(X, Y, xrange=None, dbins=1.0, bins=None, use_scott=False):
    if use_scott:
        from astropy.stats import scott_bin_width
        __, bins = scott_bin_width(X, return_bins=True)
    elif bins is not None:
        bins = bins
    else:
        bins = np.arange(xrange[0], xrange[1], dbins)

    Y = Y[X<bins[-1]]
    X = X[X<bins[-1]]
    idx  = np.digitize(X,bins[:-1])
    foo = np.array([median_confidence_interval(Y[idx==k]) for k in range(1, len(bins))])
    binned_median, running_std = foo[:,0], np.array((foo[:,1], foo[:,2]))
    Nbins = np.array([np.sum(idx==k) for k in range(1, len(bins))])
    bin_centers = bins[:-1] + np.diff(bins)/2.
    return Nbins, bin_centers, binned_median, running_std

def median_confidence_interval(data, confidence=0.34):
    if len(data) == 0:
        return np.nan, np.nan, np.nan

    m = np.nanmedian(data)
    sdata = np.sort(data)
    hdata = sdata[sdata > m]
    ldata = sdata[sdata <= m]
    n_hdata = len(hdata)
    n_ldata = len(ldata)
    try:
        hmax = hdata[(np.arange(n_hdata) / n_hdata) < confidence][-1]
    except:
        hmax = m
    try:
        hmin = ldata[::-1][(np.arange(n_ldata) / n_ldata) < confidence][-1]
    except:
        hmin = m
    return m, hmin, hmax

def get_gaia_radec_at_time(gaia_tbl, date=2015.5, format='decimalyear'):
    """
    Use `~astropy.coordinates.SkyCoord.apply_space_motion` to compute GAIA positions at a specific observation date
    Parameters
    ----------
    gaia_tbl : `~astropy.table.Table`
        GAIA table query, e.g., provided by `get_gaia_DR2_catalog`.
    date : e.g., float
        Observation date that can be parsed with `~astropy.time.Time`
    format : str
        Date format, see `~astropy.time.Time.FORMATS`.
    Returns
    -------
    coords : `~astropy.coordinates.SkyCoord`
        Projected sky coordinates.
    """
    from astropy.time import Time
    from astropy.coordinates import SkyCoord
    import astropy.units as u

    # Distance and radial_velocity are dummy numbers needed
    # to get the space motion correct

    try:
        # Try to use pyia
        import pyia
        g = pyia.GaiaData(gaia_tbl)
        coord = g.get_skycoord(distance=1*u.kpc, frame='icrs',
                               radial_velocity=0.*u.km/u.second)
    except:
        # From table itself
        if 'ref_epoch' in gaia_tbl.colnames:
            ref_epoch = Time(gaia_tbl['ref_epoch'].data,
                             format='decimalyear')
        else:
            ref_epoch = Time(2015.5, format='decimalyear')

        coord = SkyCoord(ra=gaia_tbl['ra'], dec=gaia_tbl['dec'],
                         pm_ra_cosdec=gaia_tbl['pmra'],
                         pm_dec=gaia_tbl['pmdec'],
                         obstime=ref_epoch,
                         frame='icrs',
                         distance=1*u.kpc, radial_velocity=0.*u.km/u.second)

    new_obstime = Time(date, format=format)
    coord_at_time = coord.apply_space_motion(new_obstime=new_obstime)
    return(coord_at_time)


def crossmatch(cat1, cat2, thresh=[1*u.arcsec,], verbose=1, plot=False, col1=None, col2=None, return_idx=False, checkmask=True, unique=False, return_sep=False):
    """Quick crossmatching of catalogs, including debug plots.

    Parameters
    ----------
    cat1 : Astropy Table
        Primary catalog containing recognized coordinates (e.g. RA, Dec) in decimal degrees.
    cat2 : Astropy Table
        Catalog to match with, containing recognized coordinates (e.g. RA, Dec) in decimal degrees.
    thresh : float, optional
        Sky threshold, assumes arcsec untis, by default 1*u.arcsec
    verbose : int, optional
        Verbosity parameter (0=None, 1=Normal, 2=Full), by default 0
    plot : bool, optional
        Plotting switch, by default False
    """

    # allow it to run if a single thresh is given
    thresh = thresh if isinstance(thresh, (list, tuple, np.ndarray)) else [thresh]

    if verbose > 0: print('catalog_tools.crossmatch :: Beginning catalog crossmatch.')

    # See if cats have coordinates
    if verbose > 0: print('catalog_tools.crossmatch :: Starting search for coordinate columns in primary catalog...')
    if col1 is not None:
        trials = zip((col1[0], 'RA', 'ra', 'ALPHA_J2000', 'alpha'), (col1[1], 'DEC', 'dec', 'DELTA_J2000', 'delta'))
    else:
        trials = zip(('RA', 'ra', 'ALPHA_J2000', 'alpha'), ('DEC', 'dec', 'DELTA_J2000', 'delta'))
    for i, (col_ra, col_dec) in enumerate(trials):
        try:
            if verbose > 1: print(f'catalog_tools.crossmatch :: Looking for coordinates under {col_ra}, {col_dec}')
            ra, dec = cat1[col_ra], cat1[col_dec]
            if verbose > 0: print(f'catalog_tools.crossmatch :: Found coordinates under {col_ra}, {col_dec}')
            break
        except:
            if verbose > 1: print(f'catalog_tools.crossmatch :: WARNING -- Could not find coordinates under {col_ra}, {col_dec}')
            if i == 3:
                raise ValueError('catalog_tools.crossmatch :: ERROR -- RA and DEC could not be found in primary catalog.')
    if checkmask:
        mask1 = (ra > 0) & (ra < 360) & (dec >= -90) & (dec <= 90)
    else:
        mask1 = np.ones_like(ra, dtype=bool)
    coord_primary = SkyCoord(ra = ra[mask1], dec = dec[mask1], unit=u.deg)

    if verbose > 0: print('catalog_tools.crossmatch :: Starting search for coordinate columns in match catalog...')
    if col2 is not None:
        trials = zip((col2[0], 'RA', 'ra', 'ALPHA_J2000', 'alpha'), (col2[1], 'DEC', 'dec', 'DELTA_J2000', 'delta'))
    else:
        trials = zip(('RA', 'ra', 'ALPHA_J2000', 'alpha'), ('DEC', 'dec', 'DELTA_J2000', 'delta'))
    for i, (col_ra, col_dec) in enumerate(trials):
        try:
            if verbose > 1: print(f'catalog_tools.crossmatch :: Looking for coordinates under {col_ra}, {col_dec}')
            ra, dec = cat2[col_ra], cat2[col_dec]
            if verbose > 0: print(f'catalog_tools.crossmatch :: Found coordinates under {col_ra}, {col_dec}')
            break
        except:
            if verbose > 1: print(f'catalog_tools.crossmatch :: WARNING -- Could not find coordinates under {col_ra}, {col_dec}')
            if i == 3:
                raise ValueError('catalog_tools.crossmatch :: ERROR -- RA and DEC could not be found in match catalog.')
    if checkmask:
        mask2 = (ra > 0) & (ra < 360) & (dec >= -90) & (dec <= 90)
    else:
        mask2 = np.ones_like(ra, dtype=bool)
    ra.unit = u.deg
    dec.unit = u.deg
    coord_match = SkyCoord(ra=ra[mask2], dec=dec[mask2], unit=u.deg)


    print(f'catalog_tools.crossmatch :: Results')
    print(f'        Size of primary catalog:    {len(cat1)} ({np.sum(~mask1)} masked)')
    print(f'        Size of match catalog:      {len(cat2)} ({np.sum(~mask2)} masked)')

    # if until_convergence is None:
    for i, iter_thresh in enumerate(thresh):

        # Perform crossmatch
        idx, d2d, d3d = coord_primary.match_to_catalog_sky(coord_match)
        d2d = d2d.to(u.arcsec)

        sel_thresh = d2d < iter_thresh
        mcoord_primary = coord_primary[sel_thresh]
        mcoord_match = coord_match[idx[sel_thresh]]

        dra = np.median(mcoord_primary.ra - mcoord_match.ra)
        ddec = np.median(mcoord_primary.dec - mcoord_match.dec)
        dsky = np.hypot(dra, ddec)

        coord_primary = SkyCoord(coord_primary.ra - dra, coord_primary.dec - ddec)

        if unique:
            element_counts = Counter(idx[sel_thresh])
            non_unique_elements = {element for element, count in element_counts.items() if count > 1}

            non_unique_indices = []
            for i, item in enumerate(idx):
                if item in non_unique_elements:
                    non_unique_indices.append(i)

            sel_thresh[non_unique_indices]=False


        if verbose > 0:
            Nthresh = np.sum(sel_thresh)
            pc = Nthresh / len(cat1) * 100
            print(f'        Iteration:                  {i+1}')
            print(f'        Threshold:                  {iter_thresh}')
            print(f'        Number of matches:          {Nthresh} ({pc:2.2f}%) ({len(np.unique(idx[sel_thresh]))} unique within threshold)')
            print(f'        dRA, dDec, dSky:            {dra.to(u.arcsec):3.3f}, {ddec.to(u.arcsec):3.3f}, {dsky.to(u.arcsec):3.3f}')

    # If plot, plot some stuff
    if plot:
        pthresh = 1.5*thresh[-1].value
        bins = np.linspace(0, pthresh, 50)
        fig, ax = plt.subplots(ncols=2, figsize=(22,10))
        ax[0].hist(d2d[sel_thresh].value, bins=bins, color='royalblue')
        ax[0].hist(d2d[~sel_thresh].value, bins=bins, color='grey', alpha=0.4)
        ax[0].axvline(thresh[-1].value, color='k', ls='dotted')
        ax[0].set(xlabel='Separation (arcsec)', xlim=(0, pthresh))

        mcoord_primary = coord_primary
        mcoord_match = coord_match[idx]
        dx = mcoord_primary.ra - mcoord_match.ra
        dy = mcoord_primary.dec - mcoord_match.dec

        dx = dx.to(u.arcsec)
        dy = dy.to(u.arcsec)
        ax[1].scatter(dx[~sel_thresh], dy[~sel_thresh], c='grey', s=1, alpha=0.4)
        ax[1].scatter(dx[sel_thresh], dy[sel_thresh], c='royalblue', s=1, alpha=0.7)
        ax[1].axvline(0, ls='dotted', c='k')
        ax[1].axhline(0, ls='dotted', c='k')
        ax[1].set(xlim=(-pthresh, pthresh), ylim=(-pthresh, pthresh), xlabel='arcsec')
        plt.close()


    idx1 = np.arange(len(cat1))
    idx1 = idx1[mask1][sel_thresh]
    idx2 = np.arange(len(cat2))
    idx2 = idx2[mask2][idx[sel_thresh]]

    print(f'idx1: {len(np.unique(idx1))} unique entires out of {len(idx1)}')
    print(f'idx2: {len(np.unique(idx2))} unique entires out of {len(idx2)}')

    if return_idx:
        if return_sep:
            # separation of each matched pair after the median offset was removed, arcsec, aligned with idx1
            return cat1[idx1], cat2[idx2], idx1, idx2, d2d[sel_thresh].to(u.arcsec).value
        return cat1[idx1], cat2[idx2], idx1, idx2

    return cat1[idx1], cat2[idx2]


def randomize_segments(fn, ext=0):
    hdul = fits.open(fn)
    seg = hdul[ext].data



    hdul.writeto(fn.replace('.fits', '_rand.fits'))



def build_wcs(row):

    h = fits.Header()
    h['NAXIS']  = 2
    h['NAXIS1'] = int(row['NAXIS1'])
    h['NAXIS2'] = int(row['NAXIS2'])
    h['CRPIX1'] = row['CRPIX1'];  h['CRPIX2'] = row['CRPIX2']
    h['CRVAL1'] = row['CRVAL1'];  h['CRVAL2'] = row['CRVAL2']
    h['CD1_1']  = row['CD1_1'];   h['CD1_2']  = row['CD1_2']
    h['CD2_1']  = row['CD2_1'];   h['CD2_2']  = row['CD2_2']
    h['CTYPE1'] = 'RA---TAN';     h['CTYPE2'] = 'DEC--TAN'
    return WCS(h)

def get_corners_sky(wcs, naxis1, naxis2):
    """Four corners of the detector in sky coords, in order (for a valid polygon)."""
    pix = np.array([[0,0], [naxis1-1,0], [naxis1-1,naxis2-1], [0,naxis2-1]], dtype=float)
    return wcs.all_pix2world(pix, 0)   # shape (4,2): [[ra,dec], ...]

def get_pas(rows):
    """Get position angles using CD matrix for each row in WCS table"""
    pas = np.full(len(rows), np.nan, dtype=float)
    for i, row in enumerate(rows):
        pas[i] = np.round((np.rad2deg(np.arctan2(-row['CD1_2'], row['CD1_1'])) + 360.0) % 360.0, 1)
    
    return pas

def get_epoch(row, filt):
    if filt.upper() in WEBB_FILTERS:
        epoch = Time(row['DATE-AVG'])

    else:
        if filt.upper() in FILTERS_WFC:
            inst = 'WFC3/IR'
            prov = 'CALWF3'
        elif filt.upper() in FILTERS_UVIS:
            inst = 'WFC3/UVIS'
            prov = 'CALWF3'
            filt = filt[:-1]
        elif filt.upper() in FILTERS_ACS:
            inst = 'ACS/WFC'
            prov = 'CALACS'

        # obs_id = f'{row['FILE'].split('_')[0][:-3]}{extension}'
        obs_id = f'{row["FILE"]}*'
        try:
            obs_table = Observations.query_criteria(obs_collection='HST', instrument_name=inst, 
                                                    provenance_name=prov, filters=filt.upper(),
                                                    obs_id=obs_id)
        except:
            print(obs_id)
            raise
        epoch = Time(np.mean([np.min(obs_table['t_min']), 
                              np.max(obs_table['t_max'])]), 
                     format='mjd')
    
    return epoch
    


def build_master_wcs(df, wcss, pixel_scale_arcsec=2.0):
    """
    Tangent-plane WCS covering all exposures.
    pixel_scale_arcsec: resolution of the coverage map.
    2"/px is usually fine — you only need footprint accuracy, not science accuracy.
    """
    all_corners = []
    for row, wcs in zip(df, wcss):
        corners = get_corners_sky(wcs, int(row['NAXIS1']), int(row['NAXIS2']))
        all_corners.append(corners)
    all_corners = np.vstack(all_corners)   # (4*N, 2)

    ra_all, dec_all = all_corners[:, 0], all_corners[:, 1]

    # Handle RA wrap-around (fields straddling 0/360)
    if ra_all.max() - ra_all.min() > 180:
        ra_all = np.where(ra_all > 180, ra_all - 360, ra_all)

    ra0  = (ra_all.min()  + ra_all.max())  / 2
    dec0 = (dec_all.min() + dec_all.max()) / 2
    ps   = pixel_scale_arcsec / 3600.0    # degrees per pixel

    # Field size with 5% padding
    dra  = (ra_all.max()  - ra_all.min())  * np.cos(np.radians(dec0)) / ps
    ddec = (dec_all.max() - dec_all.min()) / ps
    nx   = int(np.ceil(dra  * 1.05))
    ny   = int(np.ceil(ddec * 1.05))

    h = fits.Header()
    h['NAXIS']  = 2
    h['NAXIS1'] = nx;    h['NAXIS2'] = ny
    h['CRPIX1'] = nx/2;  h['CRPIX2'] = ny/2
    h['CRVAL1'] = ra0 % 360;  h['CRVAL2'] = dec0
    h['CD1_1']  = -ps;   h['CD1_2']  = 0.0
    h['CD2_1']  = 0.0;   h['CD2_2']  = ps
    h['CTYPE1'] = 'RA---TAN';  h['CTYPE2'] = 'DEC--TAN'
    return WCS(h), nx, ny


def build_coverage_map(df, pixel_scale_arcsec=2.0, verbose=False):
    """
    Returns:
        combo_map  : 2D int array (ny, nx)
        combo_dict : {combo_id: [exp_idx, ...]}
        master_wcs : WCS of the output grid
    """
    wcss = [build_wcs(row) for row in df]
    master_wcs, nx, ny = build_master_wcs(df, wcss, pixel_scale_arcsec)

    combo_map = np.zeros((ny, nx), dtype=np.int32)
    combo_dict = {0: []}                    # combo 0 = no coverage
    combo_inv = {(): 0}                    # reverse: tuple --> id
    next_id = [1]                        

    def get_or_create(exp_list_tuple):
        if exp_list_tuple not in combo_inv:
            cid = next_id[0]
            combo_inv[exp_list_tuple] = cid
            combo_dict[cid] = list(exp_list_tuple)
            next_id[0] += 1
        return combo_inv[exp_list_tuple]

    for exp_idx, row in enumerate(df):
        wcs= wcss[exp_idx]
        sky = get_corners_sky(wcs, int(row['NAXIS1']), int(row['NAXIS2']))

        # Project corners to master pixel coords
        pix = master_wcs.all_world2pix(sky, 0)
        cols = pix[:, 0].astype(float)    # x = column
        rows = pix[:, 1].astype(float)    # y = row

        # Rasterize the polygon
        rr, cc = sk_polygon(rows, cols, shape=(ny, nx))
        if rr.size == 0:
            continue

        # For each unique combo_id currently in the footprint,
        # append this exposure index and assign a new combo_id
        current_ids = np.unique(combo_map[rr, cc])
        for cid in current_ids:
            mask = combo_map[rr, cc] == cid
            old_tuple = tuple(combo_dict[cid])
            new_tuple = old_tuple + (exp_idx,)    # already sorted by construction
            new_id    = get_or_create(new_tuple)
            combo_map[rr[mask], cc[mask]] = new_id

        if exp_idx % 50 == 0 and verbose:
            print(f"  {exp_idx}/{len(df)} exposures, {next_id[0]} unique combinations")

    return combo_map, combo_dict, master_wcs

class CoverageMap:
    def __init__(self, combo_map, combo_dict, master_wcs, df):
        self.combo_map = combo_map
        self.combo_dict = combo_dict
        self.wcs = master_wcs
        self.df = df

    def at_pixel(self, col, row):
        """Return list of exposure indices covering pixel (col, row)."""
        r = int(round(row));  c = int(round(col))
        if not (0 <= r < self.combo_map.shape[0] and
                0 <= c < self.combo_map.shape[1]):
            return []
        return self.combo_dict[self.combo_map[r, c]]

    def at_sky(self, ra, dec):
        """Return list of exposure indices covering sky position (ra, dec)."""
        col, row = self.wcs.all_world2pix([[ra, dec]], 0)[0]
        return self.at_pixel(col, row)

    def exposure_rows(self, ra, dec):
        """Return the CSV rows for exposures covering a sky position."""
        idx = self.at_sky(ra, dec)
        return self.df[idx]
    
    def at_sky_radius(self, ra, dec, radius_arcsec=5.0):
        """
        Return the union of exposure indices whose footprint overlaps
        any combo_map pixel within radius_arcsec of (ra, dec).
        """
        col, row = self.wcs.all_world2pix([[ra, dec]], 0)[0]

        scale_deg = utils.proj_plane_pixel_scales(self.wcs)[0]   # deg/pixel
        radius_px = radius_arcsec / (scale_deg * 3600.0)

        ny, nx = self.combo_map.shape
        r0 = max(0, int(np.floor(row - radius_px)))
        r1 = min(ny, int(np.ceil(row + radius_px)) + 1)
        c0 = max(0, int(np.floor(col - radius_px)))
        c1 = min(nx, int(np.ceil(col + radius_px)) + 1)

        if r0 >= r1 or c0 >= c1:
            return []

        sub = self.combo_map[r0:r1, c0:c1]
        yy, xx = np.mgrid[r0:r1, c0:c1]
        dist = np.sqrt((xx - col)**2 + (yy - row)**2)
        circ_mask = dist <= radius_px

        combo_ids = np.unique(sub[circ_mask])
        exp_set = set()
        for cid in combo_ids:
            exp_set.update(self.combo_dict[cid])

        return sorted(exp_set)

    def exposure_rows_radius(self, ra, dec, radius_arcsec=5.0):
        idx = self.at_sky_radius(ra, dec, radius_arcsec)
        return self.df[idx]

    def depth_map(self):
        """2D array of exposure count per pixel — useful sanity check."""
        return np.vectorize(lambda cid: len(self.combo_dict[cid]))(self.combo_map)



def transform_polygon_ordered(polygon_region, scale, pa_deg=0, target_xy=None, original_center=None):
    """
    Transforms a polygon region by explicitly scaling FIRST, then rotating, 
    and finally translating to the mosaic canvas.
    
    Parameters:
        polygon_region: The template PolygonPixelRegion.
        target_xy: tuple (x, y) target pixel coordinates on the final mosaic.
        scale: float, scaling factor applied to the template size.
        pa_deg: float, position angle rotation in degrees (counter-clockwise).
        original_center: tuple (x, y) of the source PSF's core pixel.
    """

    x = np.array(polygon_region.vertices.x)
    y = np.array(polygon_region.vertices.y)
    
    # 1. Shift to local origin (0, 0)
    if original_center is None:
        orig_x, orig_y = np.mean(x), np.mean(y)
    else:
        orig_x, orig_y = original_center
        
    x_local = x - orig_x
    y_local = y - orig_y
    
    # 2. RESCALE SIZE FIRST
    # This adjusts the baseline size of the star core and spikes before rotation
    x_rescaled = x_local * scale
    y_rescaled = y_local * scale
    
    # 3. ROTATE
    rad = np.radians(pa_deg)
    cos_a, sin_a = np.cos(rad), np.sin(rad)
    
    x_final = x_rescaled * cos_a - y_rescaled * sin_a
    y_final = x_rescaled * sin_a + y_rescaled * cos_a
    
    # 4. TRANSLATE TO MOSAIC COORDINATES
    if target_xy is not None:
        x_final += target_xy[0]
        y_final += target_xy[1]
    
    return PolygonPixelRegion(vertices=PixCoord(x=x_final, y=y_final))


# def make_default_masks(thresh=7e-10, psf_path=None, overwrite=True):
#     if psf_path is None:
#         psf_path = os.path.join(data_path, 'scattered_light_psfs/')
    
#     # Get all scattered light PSFs
#     psfs = glob.glob(os.path.join(psf_path, f'*.fits'))
#     for psfname in psfs:
#         wl = float(os.path.basename(psfname.split('_')[-1].split('micron')[0]))
#         if 0.6 < wl < 5.0:
#             regname = os.path.join(psf_path, f'jwst_polygon_mask_{wl:.1f}micron.reg')
#             if os.path.exists(regname) and not overwrite:
#                 continue

#             psf = fits.getdata(psfname)
#             psf = gaussian_filter(psf, sigma=5.0)
#             psf = psf/psf.sum()

#             # Find contours given threshold
#             contours = measure.find_contours(psf, thresh)

#             if not contours:
#                 raise ValueError("No contours found at this threshold. Try lowering the flux_threshold.")

#             main_contour = max(contours, key=len)

#             # Simplify the polygon
#             simplified_contour = measure.approximate_polygon(main_contour, tolerance=5)
#             y_coords = simplified_contour[:, 0]
#             x_coords = simplified_contour[:, 1]

#             vertices = PixCoord(x=x_coords, y=y_coords)
#             polygon_reg = PolygonPixelRegion(vertices=vertices)

#             polygon_reg.visual['color'] = 'magenta'
#             polygon_reg.visual['width'] = 2
#             polygon_reg.meta['text'] = f'{psf.shape[0]/2},{psf.shape[1]/2}'
#             polygon_reg.meta['text'] += f',thresh = {thresh:.1e}'

#             regions_list = Regions([polygon_reg])
#             regions_list.write(regname, format='ds9', overwrite=True)


# def make_default_mask(thresh=3e-9, wav='2.6', psf_path=None, overwrite=True,
#                       extend=True, r_core=500, r_trans=1000, extra_length=400):
#     if psf_path is None:
#         psf_path = os.path.join(data_path, 'scattered_light_psfs/')
    
#     # Get scattered light PSF
#     psfname = os.path.join(psf_path, f'PSF+scatlight_{wav}micron.fits')

#     regname = os.path.join(data_path, f'jwst_polygon_mask.reg')
#     if os.path.exists(regname) and not overwrite:
#         return

#     psf = fits.getdata(psfname)
#     psf = gaussian_filter(psf, sigma=5.0)
#     psf = psf/psf.sum()
#     psf = np.where(psf>=thresh, 1, 0)
#     bs = generate_binary_structure(2, 2)
#     psf = binary_dilation(psf, bs, iterations=7).astype(np.int8)
#     psf = np.pad(psf, pad_width=1, mode='constant', constant_values=0)

#     # Find contours given threshold
#     contours = measure.find_contours(psf, thresh)

#     if not contours:
#         raise ValueError("No contours found at this threshold. Try lowering the flux_threshold.")

#     main_contour = max(contours, key=len)

#     # Simplify the polygon
#     simplified_contour = measure.approximate_polygon(main_contour, tolerance=5)
#     y_coords = simplified_contour[:, 0]
#     x_coords = simplified_contour[:, 1]

#     if extend:
#         # extend star spikes
#         dx = x_coords - psf.shape[1]/2
#         dy = y_coords - psf.shape[0]/2
#         r = np.hypot(dx, dy)
#         theta = np.arctan2(dy, dx)

#         ramp = np.clip((r - r_core) / (r_trans - r_core), 0, 1)
#         r_new = r + (extra_length * ramp)

#         x_coords = psf.shape[1]/2 + r_new * np.cos(theta)
#         y_coords = psf.shape[0]/2 + r_new * np.sin(theta)

#     vertices = PixCoord(x=x_coords, y=y_coords)
#     polygon_reg = PolygonPixelRegion(vertices=vertices)

#     polygon_reg.visual['color'] = 'magenta'
#     polygon_reg.visual['width'] = 2
#     polygon_reg.meta['text'] = f'{psf.shape[0]/2},{psf.shape[1]/2}'
#     polygon_reg.meta['text'] += f',thresh = {thresh:.1e}'

#     regions_list = Regions([polygon_reg])
#     regions_list.write(regname, format='ds9', overwrite=True)
    
    
# def get_mask(filter, psf_path=None):
#     if filter.upper() not in WEBB_FILTERS:
#         raise ValueError("`get_mask` only works with JWST filters.") 
#     pivot_wav = pivots[filter.lower()] / 1e4 # convert to um
#     if psf_path is None:
#             psf_path = data_path

#     # Get all scattered light PSFs
#     pregs = glob.glob(os.path.join(psf_path, f'*.reg'))

#     if len(pregs) == 0:
#         raise FileNotFoundError('Default Regions do not exist, run `make_default_masks` first.')

#     wls = np.zeros(len(pregs), dtype=float)
#     for ii, reg in enumerate(pregs):
#         wls[ii] = float(os.path.basename(reg.split('_')[-1].split('micron')[0]))
    
#     print(pregs[np.argmin(np.abs(pivot_wav-wls))])
#     preg = Regions.read(pregs[np.argmin(np.abs(pivot_wav-wls))], format='ds9')[0]
#     center = [float(cc) for cc in preg.meta['text'].split(',')[:-1]]
#     return preg, center


def build_star_mask(sciname, whtname, gaia_table, wcs_table, outname='', cutout_size=151, 
                    delta=None, gamma=None, spike_width=None, rank=2, conn=2, niter=None, filt=None):
    # filt: band name, used for the instrument settings and the output names '{outname}_{filt}_*'. Pass it
    # (combine_catalogs_kronlike.py does); without it the band is read from the image's file name (not its
    # folders): the first whole token like f444w, f150w2, f606wu, with any separators around it
    if filt is None:
        rs = re.search(r'(?<![a-z0-9])f\d{3,4}[a-z]{1,2}\d?(?![a-z0-9])', os.path.basename(sciname), re.IGNORECASE)
        if not rs:
            raise ValueError(f"no filter name found in '{os.path.basename(sciname)}': pass filt=")
        filt = rs.group(0)
    filt = filt.lower()

    if gamma is None:
        if filt.upper() in FILTERS_WFC:
            gamma = 0.3
        elif filt.upper() in FILTERS_ACS + FILTERS_UVIS:
            gamma = 0.4
        else:
            gamma = 0.3

    if delta is None:
        if filt.upper() in FILTERS_WFC:
            delta = 0.2
        elif filt.upper() in FILTERS_ACS + FILTERS_UVIS:
            delta = 0.4
        else:
            delta = 0.2

    if spike_width is None:
        if filt.upper() in FILTERS_WFC:
            spike_width = 40
        else:
            spike_width = 30

    if niter is None:
        if filt.upper() in HST_FILTERS:
            niter = 10
        else:
            niter = 4
    
    hdr = fits.getheader(sciname)
    wcs = WCS(hdr)
    img = fits.getdata(sciname)
    wht = fits.getdata(whtname)
    neq = np.where(wht<=0, 0., img*np.sqrt(wht))
    neq = neq.astype(neq.dtype.newbyteorder('='))
    del wht

    ### Source extract with very little deblending, keep stars together
    sep.set_extract_pixstack(10000000) # big image...
    sep.set_sub_object_limit(10000)

    objects, seg = sep.extract(neq, thresh=1.2, deblend_cont=0.9,
                               deblend_nthresh=4, minarea=200,
                               segmentation_map=True)
    del neq

    fits.writeto(f'{outname}_{filt}_seg.fits.gz', seg, header=hdr, overwrite=True)
    del seg
    
    objects = Table(objects)
    objects['id'] = 1 + np.arange(len(objects), dtype=int)

    detcoords = wcs.pixel_to_world(objects['x'], objects['y'])
    objects['RA'] = [c.ra for c in detcoords]
    objects['DEC'] = [c.dec for c in detcoords]

    pixel_scale = utils.proj_plane_pixel_scales(wcs)[0] * 3600

    ### Build WCS lookup object
    wcstab = Table.read(wcs_table)
    for key in wcstab.colnames:
        wcstab.rename_column(key, key.upper())
    wcstab['EPOCH'] = np.empty(len(wcstab), dtype=object)
    wcstab['FILE'] = [str(f)[:-12] for f in wcstab['FILE']] # as np.strings.slice(FILE, -12), which needs numpy >= 2.3
    epochdict = dict()
    
    for rr, row in enumerate(wcstab):
        if row['FILE'] not in epochdict.keys():
            epochdict[row['FILE']] = get_epoch(row, filt).iso
        
        wcstab['EPOCH'][rr] = epochdict[row['FILE']]


    combo_map, combo_dict, master_wcs = build_coverage_map(wcstab, pixel_scale_arcsec=2.0)
    cmap = CoverageMap(combo_map, combo_dict, master_wcs, wcstab)
    

    ### Get normalization of mask for largest star in the field
    span = np.max([objects['ymax']-objects['ymin'], objects['xmax']-objects['xmin']], axis=0)
    idx_sorted = np.argsort(span)[::-1]
    ind = 0
    bigstar = objects[idx_sorted[ind]]
    dist = np.hypot((bigstar['RA'] - gaia_table['ra']) * np.cos(np.deg2rad(bigstar['DEC'])),
                    (bigstar['DEC'] - gaia_table['dec'])) * 3600
    
    mag_ref = gaia_table['phot_g_mean_mag'][np.argmin(dist)]
    while np.min(dist) > 2 or np.ma.is_masked(mag_ref): 
        print('No Gaia stars within 2 arcsec. You may have selected a big galaxy.')
        ind += 1
        bigstar = objects[idx_sorted[ind]]
        dist = np.hypot((bigstar['RA']-gaia_table['ra'])*np.cos(np.deg2rad(bigstar['DEC'])),
                        (bigstar['DEC'] - gaia_table['dec'])) * 3600
        mag_ref = gaia_table['phot_g_mean_mag'][np.argmin(dist)]

    print(bigstar['id'])
    # print(np.min(dist))

    rows = cmap.exposure_rows(bigstar['RA'], bigstar['DEC'])
    exp_ref = max(rows['EXPTIME'])

    if filt.upper() in WEBB_FILTERS:
        pg_reg = Regions.read(os.path.join(data_path, 'jwst_polygon_mask.reg'))[0]
        mask_center = [float(cc) for cc in pg_reg.meta['text'].split(',')[:-1]]

        spmax = span[idx_sorted[ind]]
        scale = spmax / np.ptp(pg_reg.vertices.y)
        # print(spmax)

    elif filt.upper() in HST_FILTERS:
        pa_ref = get_pas(rows)[np.argmax(rows['EXPTIME'])]
        if filt.upper() in FILTERS_WFC + FILTERS_UVIS:
            pa_offset = 45.
        else:
            pa_offset = 0.
        spmax = span[idx_sorted[ind]] / np.cos(np.deg2rad(45 - abs((pa_ref+pa_offset) % 90 - 45)))  # angle to the nearest pixel axis

        if filt.upper() not in FILTERS_WFC + FILTERS_UVIS:
            spmax *= 2
        else:
            spmax *= 1.5

        # isophotal radius
        core_size = np.sqrt(bigstar['npix'] / np.pi)
        mask_center = [spmax/2, spmax/2]

        core = Point(spmax/2, spmax/2).buffer(core_size)

        corners = [(spmax/2 - spike_width/2, spmax/2 - spmax/2),
                   (spmax/2 + spike_width/2, spmax/2 - spmax/2),
                   (spmax/2 + spike_width/2, spmax/2 + spmax/2),
                   (spmax/2 - spike_width/2, spmax/2 + spmax/2)]
        spike = Polygon(corners)
        spike1 = srotate(spike, 0.+pa_offset, (spmax/2, spmax/2))
        spike2 = srotate(spike, 90.+pa_offset, (spmax/2, spmax/2))

        xv, yv = unary_union([core, spike1, spike2]).exterior.coords.xy
        pg_reg = PolygonPixelRegion(PixCoord(xv, yv))

        scale = 1

    # pos = np.array(wcs.wcs_world2pix(gaia_table['ra']*u.deg, 
    #                                  gaia_table['dec']*u.deg, 0)).T
    
    # pos = np.array([gaia_table['ra']*u.deg, gaia_table['dec']*u.deg])
    
    master_mask = np.zeros(img.shape, dtype=bool)
    regs = []

    for ii, obj in enumerate(tqdm(gaia_table, f'Processing {filt} star mask')):
        if (obj['phot_g_mean_mag'] > 19) or np.ma.is_masked(obj['phot_g_mean_mag']): 
            continue
        fscale = 10 ** (-0.4 * (obj['phot_g_mean_mag'] - mag_ref))

        # target_center = pos[ii]

        # if (0<target_center[0]<img.shape[1]) and (0<target_center[1]<img.shape[0]):
        #     cutout = Cutout2D(img, target_center, cutout_size, mode='partial', fill_value=0).data
        #     if ~np.all((cutout==0) | np.isnan(cutout)):
        #         with warnings.catch_warnings():
        #             warnings.simplefilter("error", category=AstropyUserWarning)
        #             try:
        #                 x0, y0 = centroid_2dg(cutout)
        #                 xsh = x0 - (cutout_size / 2) 
        #                 ysh = y0 - (cutout_size / 2)
        #             except (ValueError, AstropyUserWarning):
        #                 xsh = 0 ; ysh = 0

        scl_init = spmax * (max(wcstab['EXPTIME'])/exp_ref) ** delta * fscale ** gamma

        rows = cmap.exposure_rows_radius(obj['ra'], obj['dec'], 
                                         0.25 * scl_init * pixel_scale)

        if len(rows) == 0: continue
        pas = get_pas(rows)

        used_pas = []
        for row, pa in zip(rows, pas):
            if pa in used_pas: continue
            ee = row['EXPTIME']

            # if ~np.isfinite(obj['pmra']): obj['pmra'] = 0
            # if ~np.isfinite(obj['pmdec']): obj['pmdec'] = 0
            if np.ma.is_masked(obj['pmra']): obj['pmra'] = 0
            if np.ma.is_masked(obj['pmdec']): obj['pmdec'] = 0
            epoch = Time(row['EPOCH'])           
            star_epoch = Time(obj['ref_epoch'], format='decimalyear')
            # if np.all(np.isfinite([obj['pmra'], obj['pmdec']])):

                # get shift in star RA and Dec using PM from Gaia and observation epochs
                # epoch = Time(row['EPOCH'])           
                # star_epoch = Time(f'{obj['ref_epoch']:.0f}-01-01T00:00:00')
                # dt = (epoch - star_epoch).to(u.yr).value

                # xsh = -1 * dt * (obj['pmra']/1000) / pixel_scale
                # ysh = dt * (obj['pmdec']/1000) / pixel_scale

                # if obj['phot_g_mean_mag'] < 10.5:
                #     print(epoch, dt)
                #     print(xsh, ysh)


                # target_center[0] += xsh
                # target_center[1] += ysh

            coord = SkyCoord(ra=obj['ra']*u.deg, dec=obj['dec']*u.deg,
                    pm_ra_cosdec=obj['pmra']*(u.mas/u.yr),
                    pm_dec=obj['pmdec']*(u.mas/u.yr),
                    obstime=star_epoch,
                    frame='icrs',
                    distance=1*u.kpc, radial_velocity=0.*u.km/u.second)

            coord_at_time = coord.apply_space_motion(new_obstime=epoch)
            target_center = utils.skycoord_to_pixel(coord_at_time, wcs)

            escale = ee / exp_ref
            scl = scale * (escale ** delta) * (fscale ** gamma)

            sreg = transform_polygon_ordered(pg_reg, scl, pa, target_center,
                                             original_center=mask_center)
            regs.append(sreg)
            smask = sreg.to_mask(mode='center')
            sll, sls = smask.bbox.get_overlap_slices(shape=master_mask.shape)
            if sll is not None:
                master_mask[sll] |= smask.data.astype(bool)[sls]

            used_pas.append(pa)


    bigreg = Regions(regs)
    bigreg.write(f'{outname}_{filt}.reg', overwrite=True, format='ds9')

    fits.writeto(f'{outname}_{filt}_starmask_raw.fits.gz', master_mask.astype(np.int8),
                 header=hdr, overwrite=True)

    struct = generate_binary_structure(rank, conn)
    dilated_mask = binary_dilation(master_mask, struct, niter).astype(np.int8)

    fits.writeto(f'{outname}_{filt}_starmask_dilated.fits.gz', dilated_mask,
                header=hdr, overwrite=True)
    
    del master_mask
    del dilated_mask
    del objects