# Classical and neural classifiers on handwritten characters under scarce labels, corruptions and a shifted test split: code and results

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25169740.svg)](https://doi.org/10.5281/zenodo.25169740)

This package holds the code, the predicted labels of every evaluation image, the result files, tables and figures for the article "Scarce labels, corrupted inputs and a shifted test split: a controlled robustness study of classical and neural classifiers for handwritten characters". The authors are Erik Jose Vera Mercado and Johann Vera. The article is under peer review; its text is not part of this release.

## Contents

| Folder or file | What it holds |
|---|---|
| `code/` | Data loading and corruptions, models, experiment drivers, metrics, bootstrap, split diagnostics, analyses behind the corruption results, tables, figures and the statement checks |
| `results/` | Result files (CSV and JSON): one row per fitted model with its cost and training log, metrics of every run, bootstrap intervals, tuning logs, selected configurations and the diagnostics |
| `predictions/` | `preds/<dataset>__<experiment>__s<seed>__<tag>.npz` (tag: training fraction, corruption or fold): the predicted label of every evaluation image for every model of every run; `labels.npz`: the true labels of every evaluation set and the positions of the stress subsets in their test sets. Numbers only, no images |
| `figures/` | The eight figures of the article (PNG) |
| `manuscript/` | The result macros (`results_macros.tex`) and the tables (`table_*.tex`) that `code/img_report.py` writes; the LaTeX source of the article is not part of this release |
| `shared/` | `download_data.py` and the SHA-256 manifest of the input files |
| `check_numbers.py`, `check_numbers_B.py` | Check of every number in the article against the result macros (needs the LaTeX source of the article), and an independent recomputation from the saved predictions |

## Data

The images are not redistributed. `shared/download_data.py` downloads the files from the Hugging Face Hub at pinned revisions and checks their SHA-256 sums:

* KMNIST (Kuzushiji-MNIST), `tanganke/kmnist`, revision `6b345be`.
  * Licence: CC BY-SA 4.0 ("KMNIST Dataset" created by CODH, adapted from "Kuzushiji Dataset" created by NIJL and others, doi:10.20676/00000341).
* EMNIST-Balanced, `Royc30ne/emnist-balanced`, revision `e6fd360`. This copy holds the files of the original distribution (Cohen et al., 2017).

```
python shared/download_data.py <work_dir> hf
export CS_WORKDIR=<work_dir>      # data and predictions live in <work_dir>/.cache/paperB
```

`code/img_provenance.py` checks that both copies carry the official splits (Appendix A of the article).

The code regenerates every image set, training subset, stress subset and corrupted image from these files and the seeds (`code/img_data.py`, `code/img_experiments.py`). The study uses three sets from each official training split:
* a training set;
* a validation set;
* an in-distribution test set, which no model sees in training.

The official test split is analysed whole, as a second test set.

## Environment

`requirements.txt` pins the packages, with Python 3.13:
* NumPy 2.5.3, SciPy 1.18.1, pandas 3.0.5, Pillow 13.0.0;
* scikit-learn 1.9.1, PyTorch 2.15.0 (CPU);
* matplotlib 3.11.2, threadpoolctl 3.7.0, pyarrow 26.0.1, huggingface-hub 2.7.0.

All results were computed on a cloud virtual machine with two virtual CPUs and 8 GB of memory, without a GPU. Every process used one thread: `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, and for PyTorch `B_THREADS`, default 1.

## Reproducing the results

Run the steps from the package root, in this order. The drivers write their result files to `results/` and the predicted labels to `$CS_WORKDIR/.cache/paperB/preds`. Finished cells are skipped, so a driver can be stopped and started again. The drivers marked `DATASET=` run one dataset per process, `kmnist` or `emnist`.

1. `python code/img_provenance.py`: checks of the two dataset copies.
2. `DATASET=<dataset> python code/run_images.py`: hyperparameter search at the reference setting, learning curves (E1), test-only corruption on the stress subsets (E2), the k ablation of kNN, and the re-tuning of C and k at every training fraction.
3. `DATASET=<dataset> python code/run_images_retune.py`: the MLP architecture re-tuned at every training fraction (control).
4. `DATASET=<dataset> python code/run_images_e3.py`: train-and-test corruption (E3) and the MLP depth ablation.
5. `DATASET=<dataset> python code/run_images_split.py`: the cross-split experiment (E5).
6. `DATASET=<dataset> python code/run_strong.py`: the residual network used as a stronger reference. Then `DATASET=<dataset> python code/run_strong_bn.py`: the same network of seed 0 trained again, and every corrupted stress subset classified with the stored batch-normalisation statistics and with statistics re-estimated on the corrupted images (`results/strong_bn_<dataset>.csv`).
7. `DATASET=<dataset> python code/run_images_e3_retune.py`: the control of E3. kNN at all six values of k, LR at all six values of C, and k, C and the MLP architecture re-tuned on the corrupted validation images (`results/retune_traintest_<dataset>.csv`). A refit of LR with an unchanged C agrees with the original fit on more than 99.5 % of the images but not bit for bit (L-BFGS); the residual network of `run_strong_bn.py`, by contrast, reproduces its stored predictions exactly.
8. `python code/img_analysis.py`: accuracy and macro-F1 of every run from the predicted labels (`results/metrics.csv`, `results/summary.csv`).
9. `python code/img_bootstrap.py`: bootstrap over evaluation images for every cell, contrast and error ratio (`results/boot_cells.csv`, `results/boot_contrasts.csv`, `results/boot_ratios.csv`, `results/boot_info.json`; 10,000 replicates, generator seed 20261212). Set `IMG_BOOT_R` to a smaller number for a quick test. The resampling is done with integer-valued matrices in float64 arithmetic, which is exact, so a rerun reproduces the bootstrap files bit for bit whatever the number of threads; it takes well under a minute on one core.
10. `DATASET=<dataset> python code/img_shift.py`, `DATASET=<dataset> python code/img_variants.py` and `DATASET=<dataset> python code/img_mechanisms.py`: the diagnostics of the split and the analyses behind the corruption results. `DATASET=<dataset> python code/img_variants_init.py` repeats the glyph-variant standardisation with ten further k-means initialisations (`results/variants_init.csv`). They need the images.
11. `python code/img_report.py`: the result macros (`manuscript/results_macros.tex`), the tables (`manuscript/table_*.tex`) and the check of the statements of the article that can be checked mechanically. It stops if a statement is not supported or if the text uses a macro that does not exist.
12. `python code/img_figures.py`: the figures. The published figures were drawn with a styling helper of the authoring environment. Stand-alone, the script uses plain matplotlib settings with the same sizes, so fonts and spacing can differ slightly.
13. `python check_numbers.py . B`: checks every number in the article against the macros (this part needs the LaTeX source of the article, which is not part of this release). It also runs an independent recomputation by `check_numbers_B.py`, which shares no code with `code/`. From the saved predictions and labels it recomputes:
    * the learning curves and the contrasts between the two test sets;
    * the losses under test-only corruption, and the train-and-test results;
    * the depth ablation, the residual network and the cross-split experiment.

Steps 8, 9, 11 and 13 run from the package alone, without the images. The scripts read `predictions/` when it is present, and step 11 uses the result files of steps 1, 6, 7 and 10 as shipped.

## Result files

| File | Content |
|---|---|
| `runs_<dataset>.csv` | One row per fitted model: experiment, fraction, seed, configuration, corruption, sizes, CPU seconds and training log |
| `tuning_<dataset>.csv`, `selected_<dataset>.json`, `retune_<dataset>.csv` | Hyperparameter search at the reference setting, the selected configurations, and the MLP re-tuned at every fraction |
| `metrics.csv`, `summary.csv` | Accuracy and macro-F1 of every run and evaluation set, and their means and standard deviations over seeds |
| `boot_cells.csv`, `boot_contrasts.csv`, `boot_ratios.csv`, `boot_info.json` | Bootstrap estimates and 95 % intervals of every cell, contrast and error ratio, with bootstrap p-values of the contrasts |
| `primary_contrasts.csv` | The primary family of contrasts with Holm-adjusted p-values |
| `per_class.csv` | Recall of every class on both test sets |
| `shift_domain.csv`, `shift_novelty.csv`, `shift_distance_*.csv`, `shift_score_*.csv` | Domain classifier between the official test split and the training split, nearest-neighbour novelty, and accuracy by distance and by domain score |
| `descriptors.csv`, `variants_*.csv` | Image descriptors and what differs between the splits |
| `retune_traintest_<dataset>.csv` | Control of E3: validation accuracy on corrupted images of every k, C and MLP architecture, and the selected ones |
| `strong_bn_<dataset>.csv` | Residual network (seed 0) on the corrupted stress subsets with stored and with re-estimated batch-normalisation statistics |
| `variants_init.csv` | Part of the gap explained by the glyph-variant mixture under eleven k-means initialisations |
| `pred_concentration.csv`, `knn_neighbours.csv`, `occlusion_ink.csv` | Concentration of the predictions under corruption, the neighbours of kNN, and the ink removed by occlusion |
| `provenance.json`, `environment.json` | Checks of the dataset copies, and the versions of the software |

## Seeds

* Data seed: 2026 (`DATA_SEED` in `code/img_data.py`), used for the training, validation and in-distribution test sets and the stress subsets.
* Seeds 0 to 2: for every condition. They draw the training subset, the validation subset and the corruption pattern, and initialise the networks. The generators are offset by fixed numbers in `code/img_data.py`.
* Folds 0 to 4: in the cross-split experiment.
* Configurations: selected once per dataset with seed 0 on the full training set.
* Bootstrap: generator seed 20261212.

## Licences

* Code: MIT (`LICENSE`).
* Result files and predicted labels: CC BY 4.0.
* The labels in `predictions/labels.npz` are taken from the datasets. Those of KMNIST are under CC BY-SA 4.0.
* The images are not redistributed.

## How to cite

Please cite the version archived on Zenodo:

> Vera Mercado, E. J., & Vera, J. (2026). *Scarce labels, corrupted inputs and a shifted test split: a controlled robustness study of classical and neural classifiers for handwritten characters. Code and results* (Version 1.0.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25169740

```bibtex
@software{vera_mercado_2026_25169740,
  author    = {Vera Mercado, Erik Jose and Vera, Johann},
  title     = {{Scarce labels, corrupted inputs and a shifted test split: a controlled robustness study of classical and neural classifiers for handwritten characters. Code and results}},
  year      = {2026},
  publisher = {Zenodo},
  version   = {1.0.0},
  doi       = {10.5281/zenodo.25169740},
  url       = {https://doi.org/10.5281/zenodo.25169740}
}
```

The DOI [10.5281/zenodo.25169739](https://doi.org/10.5281/zenodo.25169739) refers to all versions and always resolves to the latest one. `CITATION.cff` holds the same information for the "Cite this repository" button of GitHub.
