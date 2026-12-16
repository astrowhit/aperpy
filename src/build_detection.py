import os, time
from astropy.io import fits
import numpy as np
from scipy.stats import chi
from scipy.special import gamma, factorial, comb
import matplotlib.pyplot as plt
from astropy.modeling.models import custom_model, Gaussian1D
from astropy.modeling.fitting import LevMarLSQFitter
from astropy.stats import sigma_clipped_stats
from astropy.nddata import block_reduce
from skimage.filters import threshold_multiotsu
from astropy.convolution import Gaussian2DKernel, Tophat2DKernel
from scipy.ndimage import convolve, convolve1d
import hashlib

import sys


def detection_kernel(params):
    """The detection filter of source_extract.py (sep.extract filter_kernel), from DETECTION_PARAMS.

    kerneltype 'gauss' (default): Gaussian2DKernel with x_stddev = kernelfwhm / 2.35; 'tophat': Tophat2DKernel with
    radius = kernelfwhm; kernelsize, if given, sets the array size. Sampled at pixel centres (factor = 1).
    """
    kerneltype = params.get('kerneltype', 'gauss')
    kw = {'factor': 1}
    if kerneltype == 'gauss':
        func = Gaussian2DKernel
        kw['x_stddev'] = params['kernelfwhm'] / 2.35
    elif kerneltype == 'tophat':
        func = Tophat2DKernel
        kw['radius'] = params['kernelfwhm']
    else:
        raise ValueError(f"DETECTION_PARAMS kerneltype {kerneltype!r}: expected 'gauss' or 'tophat'")
    if 'kernelsize' in params:
        kw['x_size'] = kw['y_size'] = params['kernelsize']
    return np.array(func(**kw))


def kernel_tag(kernel):
    """Short identifier of a smoothing kernel for FITS headers ('none' without one): shape and a hash of the values."""
    if kernel is None:
        return 'none'
    k = np.ascontiguousarray(kernel, dtype=np.float64)
    return f'{k.shape[0]}x{k.shape[1]}-{hashlib.sha1(k.tobytes()).hexdigest()[:12]}'


def smooth_snr(snr, covered, kernel):
    """Smooth an S/N image with `kernel` and keep its noise level: conv(snr, K) / sqrt(conv(covered, K^2)).

    For uncorrelated noise of std s, the result has std s everywhere, also near coverage edges, where only covered
    pixels count (any remaining difference, e.g. from correlated noise, is taken out by the per-region noise fit).
    Pixels outside `covered` are 0. The kernel's normalization does not matter. A separable kernel (the Gaussian) is
    applied as two 1D convolutions.
    """
    x = np.where(covered, snr, 0).astype(np.float32)
    c = covered.astype(np.float32)
    kernel = np.asarray(kernel, dtype=np.float64)
    u, s, vt = np.linalg.svd(kernel)
    if s[1:].max(initial=0.) <= 1e-6 * s[0]:          # rank 1: kernel = outer(kc, kr)
        kc, kr = u[:, 0] * np.sqrt(s[0]), vt[0] * np.sqrt(s[0])
        sep_conv = lambda a, k0, k1: convolve1d(convolve1d(a, k0, axis=0, mode='constant'), k1, axis=1,
                                               mode='constant')
        num = sep_conv(x, kc, kr)
        var = sep_conv(c, kc**2, kr**2)
    else:
        num, var = convolve(x, kernel, mode='constant'), convolve(c, kernel**2, mode='constant')
    del x, c
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(covered & (var > 0), num / np.sqrt(var), 0.).astype(np.float32)

# chi-mean, noise-equalized, stack
def simple_chi_mean(bands, outname, science_fnames, weight_fnames, is_compressed=True):
    # sum (S / N) -- but why add sigma linearly
    print(f'Building chi-mean image from {bands}')
    for i, band in enumerate(bands):
        fn_sci = science_fnames[band]
        fn_wht = weight_fnames[band]
        print(f'{i+1}/{len(bands)} ', band, fn_sci.split('/')[-1], fn_wht.split('/')[-1])
        if i == 0:
            head = fits.getheader(fn_sci, 0)
            raw_img = fits.getdata(fn_sci)
            raw_img = (raw_img)**2 * fits.getdata(fn_wht)
            img = raw_img
            n = (raw_img != 0).astype(int)
            del raw_img
        else:
            raw_img = fits.getdata(fn_sci)
            raw_img = (raw_img)**2 * fits.getdata(fn_wht)
            img += raw_img
            n += (raw_img != 0).astype(int)
            del raw_img

    mu = np.zeros_like(img)
    for ni in np.unique(n):
        mu[n == ni] = chi.stats(df=ni, moments='m')
    img = ( np.sqrt(img) - mu ) / np.sqrt( n - mu**2 )

    chiout = f'{outname}_chimean.fits'
    if is_compressed:
        chiout += '.gz'
    fits.PrimaryHDU(data=img.astype(np.float32), header=head).writeto(chiout, overwrite=True)

def opt_stack_weighting(pivots):
    # placeholder for possible more complex function?
    weights = np.full_like(pivots, 1e-3)
    weights[pivots > 1e4] = 1.
    return weights
    

# optimum average, so "noise equalized"
def noise_equalized(bands, outname, science_fnames, weight_fnames, 
                    weighting='flat', dir_config='None', translate_fname='None',
                    is_compressed=True, overwrite=False):

    # flat fnu SED weighting (= noise-equalized stack)
    if weighting == 'flat':
        hb = np.ones(len(bands), dtype=float)

    else:
        from webb_tools import get_pivots
        filter_pwav = get_pivots(bands, dir_config, translate_fname)

        # "opt" stack
        if weighting == 'opt':
            weighting_func = opt_stack_weighting
        else:
            raise RuntimeError(f'{weighting} weighting not implemented! Edit code at your own risk...')

        hb = weighting_func(np.array(list(filter_pwav.values())))

    assert len(hb) == len(bands), 'Number of bands and weights are unequal!'
    if hb.sum() == 0:
        raise ValueError('At least one filter needs weight!')

    avgout = f'{outname}_optavg.fits'
    errout = f'{outname}_opterr.fits'
    neqout = f'{outname}_noise-equal.fits'
    if is_compressed:
        avgout += '.gz'
        errout += '.gz'
        neqout += '.gz'

    out_files = [avgout, errout, neqout]
    if not overwrite and all(os.path.exists(path) for path in out_files):
        print('Noise-equalized detection image already exists, I will not remake.\n'
              'Check OVERWRITE param in config if this is not the desired effect.')
        return

    # SUM(H * SCI * WHT) / SUM(H^2 * WHT)
    print(f'Building noise equalized image from {bands} with {weighting} weighting.')
    if np.isscalar(bands):
        bands = [bands,]
    for i, band in enumerate(bands):
        fn_sci = science_fnames[band]
        fn_wht = weight_fnames[band]
        print(fn_sci)
        print(fn_wht)
        print(f'{i+1}/{len(bands)} ', band, fn_sci.split('/')[-1], fn_wht.split('/')[-1])

        raw_img = fits.getdata(fn_sci)
        wht = fits.getdata(fn_wht)
        raw_img = (raw_img) * wht * hb[i]
        wht = (wht) * hb[i]**2

        if i == 0:
            head = fits.getheader(fn_sci, 0)
            top = raw_img
            bot = wht
            del raw_img
            del wht
        else:
            top += raw_img
            bot += wht
            del raw_img
            del wht

    with np.errstate(divide='ignore', invalid='ignore'):
        optavg = np.where(bot==0., 0., top / bot)
        opterr = np.sqrt(np.where(bot<=0, 0., 1. / bot))
        comb = optavg / opterr # signal / noise
    del top
    del bot

    fits.PrimaryHDU(data=optavg.astype(np.float32), header=head).writeto(avgout, overwrite=True)
    del optavg
    fits.PrimaryHDU(data=opterr.astype(np.float32), header=head).writeto(errout, overwrite=True)
    del opterr
    fits.PrimaryHDU(data=comb.astype(np.float32), header=head).writeto(neqout, overwrite=True)
    del comb


def sumstack(bands, outname, science_fnames, weight_fnames, is_compressed=True):
    print(f'Building simple stack image from {bands}')
    for i, band in enumerate(bands):
        fn_sci = science_fnames[band]
        fn_wht = weight_fnames[band]
        print(f'{i+1}/{len(bands)} ', band, fn_sci.split('/')[-1], fn_wht.split('/')[-1])
        if i == 0:
            head = fits.getheader(fn_sci, 0)
            wht = fits.getdata(fn_wht)
            raw_img = fits.getdata(fn_sci)
            img = raw_img
            wht = fits.getdata(fn_wht)
            del raw_img
        else:
            raw_img = fits.getdata(fn_sci)
            img += raw_img
            wht += fits.getdata(fn_wht)
            del raw_img

    sciout = f'{outname}_sumstack_sci.fits'
    whtout = f'{outname}_sumstack_wht.fits'
    if is_compressed:
        sciout += '.gz'
        whtout += '.gz'
    fits.PrimaryHDU(data=img.astype(np.float32), header=head).writeto(sciout, overwrite=True)
    fits.PrimaryHDU(data=wht.astype(np.float32), header=head).writeto(whtout, overwrite=True)

    
@custom_model
def p_dist_chi_mean(x, amplitude=1, N=6):
    mu = np.sqrt(2) * gamma((N + 1) / 2) / \
                               gamma(N / 2)
    g = (x*np.sqrt(N-mu**2) + mu)**2.
    fd = 2 * (x * np.sqrt(N - mu**2.) + mu) * np.sqrt(N-mu**2.)
    return amplitude * fd / (2.**(N/2.) * factorial(N/2. - 1)) * \
            np.exp(- 0.5 * g) * (g)**(N/2. - 1.)


def chi_mean_moments(k, positive_only=False):
    """Mean and standard deviation of sqrt(sum of k squared per-band S/N) for pure noise (NaN, NaN for k = 0).

    Standard chi-mean: sqrt of a sum of k squared unit normals, a chi distribution with k degrees of freedom.
    Positive-only: each band's S/N is clipped at 0 first, so a band adds z^2 with probability 1/2 and 0 otherwise;
    the sum has j ~ Binomial(k, 1/2) squared normals, mean = sum_j C(k, j) / 2^k * chi_mean(j) and
    E[sum] = k / 2.
    """
    k = int(k)
    if k <= 0:
        return np.nan, np.nan
    if not positive_only:
        mean = float(chi.mean(k))
        return mean, np.sqrt(k - mean**2)
    w = comb(k, np.arange(k + 1)) / 2.**k
    mean = float(sum(w[j] * chi.mean(j) for j in range(1, k + 1)))
    return mean, np.sqrt(k / 2. - mean**2)


@custom_model
def p_dist_pos_chi_mean(x, amplitude=1, N=6):
    # noise distribution of the positive-only chi-mean image (continuous part; the pixels where every band is
    # clipped to 0 sit at x = -mean / std and are left out of the fit)
    k = int(np.round(np.ravel(N)[0]))
    mean, sd = chi_mean_moments(k, positive_only=True)
    s = x * sd + mean
    w = comb(k, np.arange(k + 1)) / 2.**k
    return amplitude * sd * sum(w[j] * chi.pdf(s, j) for j in range(1, k + 1))


def scaled_chi_mean(bands, outname, science_fnames, weight_fnames, outpath='', nreg=3, 
                    positive_only=False, is_compressed=True, save_reg=False, save_plots=True,
                    overwrite=False, smooth_kernel=None):
    # positive_only: clip each band's S/N at 0 before squaring, so negative pixels (noise or artifacts) never add
    # to the detection signal; the image is standardized with the matching noise moments (chi_mean_moments).
    # smooth_kernel: smooth each band's S/N image with this kernel (detection_kernel(DETECTION_PARAMS)) before
    # stacking, which raises faint, extended signal above the noise before it is squared; the per-region noise fit
    # then runs on the smoothed image. source_extract.py does not filter such an image again.
    # The output header records both choices (CHIPOS, CHISMTH); an existing image made otherwise is rebuilt.

    plotpath = os.path.join(outpath, 'detection_figures/')
    if save_plots:
        if not os.path.exists(plotpath):
                os.mkdir(plotpath)
    
    chiout = f'{outname}_chi-mean.fits'
    nout = f'{outname}_nbands.fits'
    if is_compressed:
        chiout += '.gz'
        nout +='.gz'

    out_files = [chiout, nout]
    mode = 'positive-only chi-mean' if positive_only else 'chi-mean'
    if smooth_kernel is not None:
        mode += f' (S/N smoothed per band, kernel {kernel_tag(smooth_kernel)})'
    reuse = not overwrite and all(os.path.exists(path) for path in out_files)
    if reuse:
        h = fits.getheader(chiout)
        if (bool(h.get('CHIPOS', False)) != bool(positive_only)
                or h.get('CHISMTH', 'none') != kernel_tag(smooth_kernel)):
            print(f'Existing detection image {os.path.basename(chiout)} was not made as a {mode} image: remaking it.')
            reuse = False
    if reuse:
        print(f'{mode.capitalize()} detection image already exists, I will not remake.\n'
              'Check OVERWRITE param in config if this is not the desired effect.')
        img=fits.getdata(chiout)
        n=fits.getdata(nout)

    else:
        print(f'Building {mode} image from {bands}')

        # loop through filters
        for i, band in enumerate(bands):
            tstart = time.time()
            fn_sci = science_fnames[band]
            fn_wht = weight_fnames[band]
            print(f'{i+1}/{len(bands)} ', band, fn_sci.split('/')[-1], fn_wht.split('/')[-1])

            head = fits.getheader(fn_sci, 0)
            wht = fits.getdata(fn_wht)

            # Split weight maps into Nreg noise threshold regions
            print('Finding Noise Regions')
            thresholds = threshold_multiotsu(wht[wht!=0.], nreg) 

            fn_save = os.path.join(plotpath,f'{band}_noise_regions.pdf')
            fig1, (ax1, ax2) = plt.subplots(1, 2, figsize = (10,5))
            ax1.hist(wht[wht!=0.])
            for threshold in thresholds:
                ax1.axvline(threshold)

            regions = np.digitize(wht, bins=thresholds) + 1
            regions[wht==0.] = 0
            ax2.imshow(block_reduce(regions,2,np.min), origin='lower')
            ax2.set_title(band)
            ax2.axis('off')
            if save_plots:
                fig1.savefig(fn_save)

            if save_reg:
                wreg_file = os.path.join(outpath,f'{band}_weight_regions.fits')
                if is_compressed: wreg_file += '.gz'
                print(f'Saving {band} weight regions file')
                fits.writeto(wreg_file,regions.astype(int), header=head, overwrite=True)

            # scale noise regions to have gaussian noise
            print('Scaling noise regions...')
            with np.errstate(divide='ignore', invalid='ignore'):
                rms = np.where((wht==0) | np.isnan(wht), np.inf, 1./np.sqrt(wht))
            del wht
            rms_norm_value = np.min(rms[regions!=0])
            rms_norm = rms / rms_norm_value
            del rms

            sci = fits.getdata(fn_sci)
            sci_norm = sci / rms_norm
            del sci
            # pixels with data in this band: nonzero weight (region != 0) and a finite science value. A NaN
            # science pixel counts as missing (S/N 0, not in n), so the pixel uses the other bands
            covered = (regions != 0) & np.isfinite(sci_norm)
            if smooth_kernel is not None:
                sci_norm = smooth_snr(sci_norm, covered, smooth_kernel)    # noise level kept

            corr_ratio_rms_list = []
            fig1, axes = plt.subplots(nreg, 1)
                
            for i_noise_reg, ax in zip(range(1,nreg+1), axes):
                
                m_reg = regions == i_noise_reg

                mean_est, median_est, std_est = sigma_clipped_stats(sci_norm[m_reg])

                hist1, bins, _ = ax.hist(sci_norm[m_reg], bins=200, range=[-6*std_est, 6*std_est])
                bin_centers = (bins[1:] + bins[:-1]) / 2.

                model_g1 = Gaussian1D(amplitude=np.max(hist1)*0.9, mean=0, stddev=1.0*std_est)

                if i_noise_reg == 1:
                    model_g1.mean.fixed = True
                ins_fit = LevMarLSQFitter()
                m_fit = bin_centers < 0.05*std_est 
                fit_g1 = ins_fit(model_g1, bin_centers[m_fit], hist1[m_fit])

                ax.plot(bin_centers, fit_g1(bin_centers))
                ax = ax.axvline(0, color='red')
                fig1.suptitle(band)
                
                corr_ratio_rms = fit_g1.stddev / rms_norm_value 
                
                print(corr_ratio_rms)
                
                corr_ratio_rms_list.append(corr_ratio_rms)
            
            if save_plots:
                fig1.savefig(os.path.join(plotpath,f'{band}_gaussian_noise_regions.pdf'))

            del rms_norm

            # per-band S/N for the chi-mean image: sci_norm (= sci / rms * rms_norm_value, smoothed or not) divided by
            # the fitted noise of its region, i.e. sci / (rms * corr_ratio_rms); 0 where the band has no data
            raw_img = np.zeros_like(sci_norm)
            for i_noise_reg in range(1,nreg+1):
                m = regions == i_noise_reg
                raw_img[m] = sci_norm[m] / (float(corr_ratio_rms_list[i_noise_reg - 1]) * rms_norm_value)
            raw_img[~covered] = 0.
            del sci_norm
            
            if positive_only:
                raw_img = np.maximum(raw_img, 0.)

            raw_img = raw_img**2
            if i == 0:
                img = raw_img
                n = covered.astype(int)
            else:
                img += raw_img
                n += covered.astype(int)
            del raw_img
            del covered

            print(f'{band.upper()} added in {time.time()-tstart:2.2f}s')

        # standardize with the noise mean and std for the number of covered bands (n counts coverage, not
        # nonzero S/N: a band clipped to 0 in positive-only mode is still a measurement)
        img = np.sqrt(img)
        for ni in np.unique(n):
            mean, sd = chi_mean_moments(ni, positive_only)
            m = n == ni
            img[m] = (img[m] - mean) / sd

        head['CHIPOS'] = (bool(positive_only), 'chi-mean of max(S/N, 0) per band')
        head['CHISMTH'] = (kernel_tag(smooth_kernel), 'S/N smoothed per band with this kernel, or none')
        fits.PrimaryHDU(data=img.astype(np.float32), header=head).writeto(chiout, overwrite=True)
        fits.PrimaryHDU(data=n, header=head).writeto(nout, overwrite=True)

    # check results
    m_stat = ~np.isnan(img)  
    m_stat &= (n == np.max(n))

    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 4))
    for ax in [ax1, ax2]:
        hist1, bin_edges, _ = ax.hist(img[m_stat], bins=200,
                    range=[-3,5], alpha=0.5,
                    color='blue', histtype='bar', label='data')
        bin_centers = (bin_edges[1:] + bin_edges[:-1])/2.

        # Fit the noise distribution of the chi-mean (or positive-only chi-mean) image
        if positive_only:
            model_dist = p_dist_pos_chi_mean(amplitude=np.sum(hist1) * (bin_edges[1] - bin_edges[0]), N=np.max(n))
        else:
            model_dist = p_dist_chi_mean(amplitude=10E5, N=np.max(n))
        model_dist.N.fixed = True

        ins_fit = LevMarLSQFitter()
        m_fit = (bin_centers < 0.) & (bin_centers > -2.)
        if positive_only:  # leave out the spike of all-clipped pixels at x = -mean / std
            mean, sd = chi_mean_moments(np.max(n), True)
            m_fit &= np.abs(bin_centers + mean / sd) > 1.5 * (bin_edges[1] - bin_edges[0])

        fit_dist = ins_fit(model_dist, bin_centers[m_fit], hist1[m_fit])

        ax.plot(bin_centers, fit_dist(bin_centers), label='model')
        ax.plot(bin_centers, hist1 - fit_dist(bin_centers), label='data-model')

    ax1.legend()
    ax1.set_xlim(-3, 3)

    ax2.set_ylim(1, 8E5)
    ax2.set_xlim(-3, 9)
    ax2.set_yscale('log')
    fn_save = os.path.join(plotpath,'final_noise_regions.png')
    if save_plots:
        fig1.savefig(fn_save)


if __name__ == "__main__":
    PATH_CONFIG = sys.argv[1]
    sys.path.insert(0, PATH_CONFIG)

    from config import DIR_CATALOGS, DETECTION_GROUPS, DETECTION_IMAGES,\
        DIRWHT_REPLACE, IS_COMPRESSED, WHT_REPLACE, OVERWRITE

    DET_NICKNAME = sys.argv[2]
    DET_TYPE = DETECTION_GROUPS[DET_NICKNAME.split('_')[0]]['method']
    outpath = os.path.join(DIR_CATALOGS, f'{DET_NICKNAME}_{DET_TYPE}')
    if not os.path.exists(outpath):
        os.mkdir(outpath)
    bands = DETECTION_GROUPS[DET_NICKNAME.split('_')[0]]['filters']
    print(bands)
    science_fnames = DETECTION_IMAGES
    weight_fnames = {}
    for band in bands:
        weight_fnames[band] = DETECTION_IMAGES[band].replace(WHT_REPLACE[0], WHT_REPLACE[1]).replace(DIRWHT_REPLACE[0], DIRWHT_REPLACE[1])

    if DET_TYPE == 'noise-equal':
        if 'weighting' not in DETECTION_GROUPS[DET_NICKNAME.split('_')[0]].keys():
            weighting = 'flat'
            print(f'WARNING: No weighting provided for {DET_TYPE} detection. '
                  f'Assuming {weighting}!')
        else:
            weighting = DETECTION_GROUPS[DET_NICKNAME.split('_')[0]]['weighting']
        try:
            from config import TRANSLATE_FNAME
        except ImportError:
            TRANSLATE_FNAME = 'None'
        noise_equalized(bands, os.path.join(outpath, f'{DET_NICKNAME}'),
                        science_fnames=science_fnames,
                        weight_fnames=weight_fnames,
                        weighting=weighting,
                        dir_config=PATH_CONFIG,
                        translate_fname=TRANSLATE_FNAME,
                        is_compressed=IS_COMPRESSED,
                        overwrite=OVERWRITE)
        
    elif DET_TYPE == 'chi-mean':
        if 'n_regions' not in DETECTION_GROUPS[DET_NICKNAME.split('_')[0]].keys():
            nreg = 2
            print(f'WARNING: No number of noise regions provided for {DET_TYPE} detection. '
                  f'Assuming {nreg}!')
        else:
            nreg = DETECTION_GROUPS[DET_NICKNAME.split('_')[0]]['n_regions']

        if 'positive_only' not in DETECTION_GROUPS[DET_NICKNAME.split('_')[0]].keys():
            positive_only = False
            print(f'WARNING: No positive_only check for {DET_TYPE} detection. '
                  f'Assuming False!')
        else:
            positive_only = bool(DETECTION_GROUPS[DET_NICKNAME.split('_')[0]]['positive_only'])

        if 'smooth' not in DETECTION_GROUPS[DET_NICKNAME.split('_')[0]].keys():
            smooth_kernel = None
            print(f'WARNING: No pre-smoothing check for {DET_TYPE} detection. '
                  f'Assuming None!')
        else:
            smooth = DETECTION_GROUPS[DET_NICKNAME.split('_')[0]]['smooth']
            if smooth:
                from config import DETECTION_PARAMS
                smooth_kernel = detection_kernel(DETECTION_PARAMS)
            else:
                smooth_kernel = False

        scaled_chi_mean(bands, os.path.join(outpath, f'{DET_NICKNAME}'),
                        science_fnames=science_fnames,
                        weight_fnames=weight_fnames,
                        nreg=nreg, outpath=outpath,
                        is_compressed=IS_COMPRESSED,
                        overwrite=OVERWRITE,
                        positive_only=positive_only,
                        smooth_kernel=smooth_kernel)

    else:
        sys.exit('Other detection choices are deprecated! Edit code at your own risk...')