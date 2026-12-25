# Code and data for "Three transiting planet candidates around M dwarfs in TESS full-frame images"

Fatima Kaleem, version 1.1, 25 December 2026. The paper is on Zenodo: https://doi.org/10.5281/zenodo.25626857. Zenodo has version 1.0 of the paper and code. The correction below is not there yet. The code was written by Claude Opus 5.6 (Anthropic).

The candidates are TIC 237217148, TIC 367855461 and TIC 272751709. They are planet candidates, not confirmed planets.

## Correction to version 1.0 of the paper

For TIC 367855461, the paper gives a radius of about 10.6 Earth radii if the host is two equal stars. **It should be about 8.2 Earth radii.** Version 1.0 kept each star as large as a single star, but each star of an equal pair would be smaller, about 0.39 solar radii (Mann et al. 2015, ApJ, 804, 64, doi:10.1088/0004-637X/804/1/64). The radius for a single host, 7.5 ± 0.8 Earth radii, is unchanged.

New tests since version 1.0, in the order TIC 237217148, TIC 367855461, TIC 272751709:

| Test | 237217148 | 367855461 | 272751709 |
|---|---|---|---|
| Depth of odd transits (%) | 1.26 ± 0.09 | 1.76 ± 0.11 | 1.16 ± 0.11 |
| Depth of even transits (%) | 1.27 ± 0.09 | 1.71 ± 0.10 | 1.11 ± 0.11 |
| Depth at phase 0.5 (%), negative = brighter | 0.09 ± 0.07 | -0.02 ± 0.07 | -0.17 ± 0.08 |
| Dip position, east (arcsec) | +0.9 ± 0.9 | +1.9 ± 0.6 | -1.5 ± 1.1 |
| Dip position, north (arcsec) | +3.0 ± 1.0 | -0.6 ± 0.9 | -2.8 ± 0.7 |
| Twice the period, Δχ², pixel photometry | 27 ± 14 | 22 ± 11 | 17 ± 8 |
| Twice the period, Δχ², TGLC | 32 ± 8 | 14 ± 9 | 12 ± 6 |

A positive Δχ² favours a planet over two equal stars eclipsing at twice the period. The preference is only about 2σ for TIC 367855461 and TIC 272751709, so two eclipsing stars are disfavoured but not excluded.

## Quick start

Needs Python 3.12 or newer. The versions in `requirements.txt` are the ones used for the paper.

    pip install -r requirements.txt
    python3 1_make_figure.py       # seconds: draws Figure 1
    python3 2_check_signals.py     # under a minute on 4 cores: blind period search, depths and significances
    python3 3_fit_transits.py      # about 2 minutes on 4 cores: fits the transits again
    python3 4_twice_the_period.py  # seconds: tests two equal stars at twice the period

These four scripts need only the files in `data/`, with no download.

- `1_make_figure.py` writes `figure1.pdf` and `figure1.png`. After step 3 it can also draw the new fit: `python3 1_make_figure.py fit_parameters_refit.csv`.
- `2_check_signals.py` gives the "second analysis" row of Table 2, and the depths of odd and even transits and at phase 0.5.
- `3_fit_transits.py` prints each result beside the published one. The sampler is random, so results differ slightly from the published values, by much less than their errors. In the paper, the period and mid-transit time come from the `pixel` fit, and the duration and impact parameter are averages of the two fits.
- `4_twice_the_period.py` gives the test at twice the period, and the planet radius if a host is an equal pair.
- The dip positions were measured with `original_code/first_analysis/dip_positions.py`, which needs pixel files that are not included.

## Starting from the TESS images

    cd from_images
    python3 1_download_cutouts.py    # about 800 MB from MAST TESScut
    python3 2_make_light_curves.py   # writes second_analysis_light_curves.csv.gz

The result is the same table as `data/second_analysis_light_curves.csv.gz`.

## Data files

Times are BJD (TDB) minus 2457000. Fluxes named `rel_flux` are relative to the star, with 0 as the level outside transit.

| File | Contents |
|---|---|
| `three_candidates.csv` | The three signals, as in Table 1 of the paper |
| `transit_windows.csv.gz` | The points around each transit that were fitted and are shown in Figure 1. `method` is `pixel` (first analysis, from the images) or `TGLC` |
| `fit_parameters.csv` | Medians and standard deviations of the published fits. `ln_density` is the natural log of the stellar density in solar units |
| `second_analysis_light_curves.csv.gz` | Full light curves of the second analysis, in 30-minute steps, with slow trends removed |
| `tglc_light_curves.csv.gz` | The TGLC light curves used, PSF and aperture flux, from Han & Brandt (2023) |

## Original code

`original_code/` holds the main scripts as they were run for the paper: the search and fits (`first_analysis/`) and the repeat with separate code (`second_analysis/`). They are a record, not a finished program. They contain folder names from the computer they ran on and need catalogue files that are not included. Two lines that named stars outside this paper were edited, with no effect on these three stars, and scripts that list other stars were left out.

## Credits

The data come from the TESS mission, through MAST and TESScut, and from TGLC (Han & Brandt 2023, AJ, 165, 71, doi:10.3847/1538-3881/acaaa7). Please cite them if you use these files.

## Licence

Code and data are shared under the Creative Commons Attribution 4.0 International licence (CC BY 4.0), the same as the Zenodo record. The TGLC light curves and TESS data belong to their original authors.
