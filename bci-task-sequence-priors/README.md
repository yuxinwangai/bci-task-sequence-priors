# Task-sequence priors and generalization in brain–computer interface benchmarks

Analysis code, derived inputs and numerical source data accompanying the manuscript
"Task-sequence priors and generalization in brain–computer interface benchmarks".

The repository contains the staged analysis scripts, the saved prediction and audit archives for
PhysioNet, Pan2023 and BCI Competition IV 2b, figure-source CSVs and numerical reference tables.
It contains no original EEG recordings and does not represent a new network training run.

## Environment

Python 3.13.8 with numpy 2.5.5, pandas, scipy, scikit-learn, matplotlib and threadpoolctl.
The scripts that recompute waveform contrasts from saved predictions need only these packages;
no GPU is used and no network is retrained. The original training scripts in `code/v8`, `code/v9`
and `code/v10` additionally require PyTorch and MNE; they are not needed for the checks below. The original training scripts in `code/v8`, `code/v9`
and `code/v10` additionally require PyTorch and MNE; they are not needed for the checks below.

```
pip install -r requirements_numerical.txt
```

## Quick numerical verification

Run from the repository root:

```
python code/v14_reproduce.py --waveform-only
python code/v13/recheck_robustness.py
```

The first command checks cohort flow, position-specific and overall waveform scores and contrasts,
history prediction and the outer splits, from the saved predictions. The second computes
seed-specific and influence summaries, shuffle retention and QC summaries. Uncertainty is
conditional on the fitted models. Neither command retrains a network.

## Data sources

All source EEG datasets are public and are identified in the manuscript by DOI or accession:
PhysioNet EEGMMIDB (https://doi.org/10.13026/C28G6P), OpenBMI (https://doi.org/10.5524/100542),
Pan2023 (https://doi.org/10.7910/DVN/251NOW), BCI Competition IV 2b
(https://bbci.de/competition/iv/download/) and the converted event datasets held on NEMAR.
Raw recordings must be retrieved from those repositories under their own terms and are not
redistributed here. Pan2023 is analysed in released array order, not independently verified
acquisition chronology.

## Other analyses

Scripts and reference CSVs for the earlier event and feature analyses are included. The larger
derived-input archives, including the OpenBMI feature archive, are not bundled here because of
file-size limits; rerunning `python code/v14_reproduce.py` without `--waveform-only` requires that
archive and its directory layout.

## Contents

- `code/`: staged analysis scripts, ordered by the stage at which each analysis was performed
- `audit/`: recomputed audit tables, QC summaries and provenance records
- `reproduction_inputs/`: saved prediction archives for the three waveform datasets
- `source_data/`: numerical values underlying each main-text figure and Table 1

Figure layout was adjusted during production, so the plotting scripts are not included;
every numerical value needed to redraw Figures 1-6 and Table 1 is provided in `source_data/`.

## Contact

Questions about the code should be directed to the lead contact named in the manuscript.
