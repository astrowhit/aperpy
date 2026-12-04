### Welcome to the documentation for Aperpy!
(Another aPERture Photometry code in pYthon)

![alt text](https://media1.tenor.com/m/mLLwCJYYRrgAAAAd/we-are-open-sponge.gif)

Aperpy is a front-to-back aperture photometry pipeline written in python aimed at deep space-based galaxy fields. It uses pythonic Source Extractor (SEP, [Barbary et al. 2016](https://ui.adsabs.harvard.edu/abs/2016JOSS....1...58B/abstract)) to detect sources in a noise-equalized (i.e. inverse variance weighted) detection image, resamples images to a common pixel scale, builds emperical PSFs from point sources and corresponding matching kernels, measures photometry in a number of apertures including Kron-like 'AUTO' ellipses, auto-selects the most suitable aperture for a given source size, flags stars and artifacts, prepares ready-to-use output catalogs, and even run EAZY ([Brammer et al. 2008](https://ui.adsabs.harvard.edu/abs/2008ApJ...686.1503B/abstract)). A number of diagnostic figures are provided as output. 

Methodology was adapted mainly from [Whitaker et al. 2011](https://ui.adsabs.harvard.edu/abs/2011ApJ...735...86W/abstract) and [Labbe et al. 2003](https://ui.adsabs.harvard.edu/abs/2003AJ....125.1107L/abstract). Currently it is designed for use with JWST and HST data, although extensions are possible. 

This software is being actively developed. Comments, questions, and pull requests are welcome. We strongly recommend that interested users get in touch with us before diving in: [john.weaver.astro@gmail.com](mailto:john.weaver.astro@gmail.com). Install is as simple as downloading this repository and installing dependecies as necessary. Please see the 'requirements.txt' file for dependecies. The 'bin/examples.py' file provides an example of how aperpy may be used, with user configuration hosted in 'config/config.py'.

#### Band names

Bands are named as in the instrument documentation, lower case in `FILTERS` and in image file names. Two instruments share band names with others, so they carry a suffix: WFC3/UVIS bands end in `u` (`f606wu`) and NIRISS imaging bands end in `n` (`f444wn`, `f158mn`). List them in `FILTERS_UVIS` and `FILTERS_NIRISS` in the config; the EAZY translate file should map NIRISS bands to the `jwst_niriss_*` curves (`FILTER.RES.latest` 350–361).

Total-flux corrections extend each PSF's curve of growth beyond 1" with tabulated encircled energies in `config/`, one table per instrument (NIRCam SW and LW, WFC3/IR, ACS, WFC3/UVIS, NIRISS); `webb_tools.get_ee` picks the table from the band and strips the suffix to find its column. `Encircled_Energy_NIRISS_ETCv2.txt` is built by `bin/make_niriss_ee_table.py` from the JDox `NIRISS_EEdata.txt`. The build relabels the five medium bands that the JDox file calls `...W`, converts radii from pixels to arcsec at 0.0656"/px, continues the F444W curve beyond 1.2" with the shape of its F430M and F480M neighbours, and makes every curve non-decreasing. `Encircled_Energy_UVIS_ETCv2.txt` is built by `bin/make_uvis_ee_table.py` from the STScI UVIS2 table `wfc3uvis2_aper_007_syn.csv`: STScI's values, except one point each in F475X (0.40") and in F814W, F845M, F850LP and F953N (0.51"), which decrease with radius and are interpolated from their neighbours. Both points lie inside 1", where aperpy does not read the table. `tests/test_encircled_energy.py` checks the tables and the band lookup.

If you use the software, please cite [Weaver et al. 2023](https://ui.adsabs.harvard.edu/abs/2023arXiv230102671W/abstract):

> @ARTICLE{Weaver2023,
       author = {{Weaver}, John R. and {Cutler}, Sam E. and {Pan}, Richard and {Whitaker}, Katherine E. and {Labbe}, Ivo and {Price}, Sedona H. and {Bezanson}, Rachel and {Brammer}, Gabriel and {Marchesini}, Danilo and {Leja}, Joel and {Wang}, Bingjie and {Furtak}, Lukas J. and {Zitrin}, Adi and {Atek}, Hakim and {Coe}, Dan and {Dayal}, Pratika and {van Dokkum}, Pieter and {Feldmann}, Robert and {Forster Schreiber}, Natascha and {Franx}, Marijn and {Fujimoto}, Seiji and {Fudamoto}, Yoshinobu and {Glazebrook}, Karl and {de Graaff}, Anna and {Greene}, Jenny E. and {Juneau}, Stephanie and {Kassin}, Susan and {Kriek}, Mariska and {Khullar}, Gourav and {Maseda}, Michael and {Mowla}, Lamiya A. and {Muzzin}, Adam and {Nanayakkara}, Themiya and {Nelson}, Erica J. and {Oesch}, Pascal A. and {Pacifici}, Camilla and {Papovich}, Casey and {Setton}, David and {Shapley}, Alice E. and {Smit}, Renske and {Stefanon}, Mauro and {Taylor}, Edward N. and {Weibel}, Andrea and {Williams}, Christina C.},
>        title = "{The UNCOVER Survey: A first-look HST+JWST catalog of 50,000 galaxies near Abell 2744 and beyond}",
>      journal = {arXiv e-prints},
>     keywords = {Astrophysics - Astrophysics of Galaxies},
>         year = 2023,
>        month = jan,
>          eid = {arXiv:2301.02671},
>        pages = {arXiv:2301.02671},
>          doi = {10.48550/arXiv.2301.02671},
>archivePrefix = {arXiv},
>       eprint = {2301.02671},
> primaryClass = {astro-ph.GA},
>       adsurl = {https://ui.adsabs.harvard.edu/abs/2023arXiv230102671W},
>      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
>}
