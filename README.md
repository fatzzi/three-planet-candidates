# Code and data for "Three transiting planet candidates around M dwarfs in TESS full-frame images"

Fatima Kaleem, version 1.0, 25 December 2026. The paper is on Zenodo: https://doi.org/10.5281/zenodo.25626857. The code was written by Claude Opus 5.6 (Anthropic).

The candidates are TIC 237217148, TIC 367855461 and TIC 272751709. They are planet candidates, not confirmed planets.

## Quick start

Needs Python 3.12 or newer. The versions in `requirements.txt` are the ones used for the paper.

    pip install -r requirements.txt
    python3 1_make_figure.py       # seconds: draws Figure 1
    python3 2_check_signals.py     # under a minute on 4 cores: blind period search, depths and significances
    python3 3_fit_transits.py      # about 2 minutes on 4 cores: fits the transits again

These three scripts need only the files in `data/`, with no download.

- `1_make_figure.py` writes `figure1.pdf` and `figure1.png`. After step 3 it can also draw the new fit: `python3 1_make_figure.py fit_parameters_refit.csv`.
- `2_check_signals.py` gives the "second analysis" row of Table 2.
- `3_fit_transits.py` prints each result beside the published one. The sampler is random, so results differ slightly from the published values, by much less than their errors. In the paper, the period and mid-transit time come from the `pixel` fit, and the duration and impact parameter are averages of the two fits.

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
