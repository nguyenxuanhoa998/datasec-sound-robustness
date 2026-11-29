# DataSEC – Environmental Sound Classification under Acoustic Noise (Project P03, Group 01)

22-class Sound Event Classification (SEC) from log-Mel spectrograms with three models (small CNN, MobileNetV3-Small,
CRNN). **Midterm**: baseline. **Final (RQ1)**: robustness of the three Midterm models to six test-time corruptions,
three severity levels each. **Extensions**: RQ2 (SpecAugment), RQ3 (hierarchical multi-task), RQ4 (Pareto analysis) and RQ5 (transfer to DataSED).

GitHub repository: https://github.com/nguyenxuanhoa998/datasec-sound-robustness

## 1. Install

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
Google Colab (T4) also works; the notebooks detect Colab. A GPU is recommended for notebook 01 (training ~70 min per model);
notebooks 02 and 03 run in under 10 minutes (03 needs a GPU for speed but works on CPU).

## 2. Data (not included in the zip)

- DataSEC, pinned version: DOI `10.5281/zenodo.17033970` – https://zenodo.org/records/17033970 (file `DATASEC.zip`, about 7 GB unzipped).
  Original paper: Fredianelli et al., Sci. Data 12, 1712 (2025), doi `10.1038/s41597-025-05991-w`.
- Terms: the Zenodo record is released under **CC BY-NC-SA 4.0**; the paper reports that the source files carry Creative Commons licences
  (CC0 / CC BY / CC BY-NC / CC BY-SA) and that the Voices and Music classes come from MTG-Jamendo and the CLIPS corpus. Use for
  non-commercial research and cite the paper and the record. We do **not** redistribute the dataset; the only audio included is a small number of
  clips embedded as listening examples in the saved outputs of notebook 01 (error audit) and notebook 03 (Section 15). They come from DataSEC
  (Fredianelli et al., 2025, doi 10.5281/zenodo.17033970) and are shared under the same CC BY-NC-SA 4.0 terms.
- The pinned download has **5,048** wav files (22 classes), not the 4,292 quoted in the paper and brief. The difference is the
  Music class (1,001 files here vs 245 in the paper's Table 2: +756); the other 21 classes match the paper exactly.
  All 5,048 files are used. Unzip so that the class folders are in `<DATA>/DATASEC/<class>/`.
- Set the location with `DATASEC_ROOT` (folder that holds the 22 class folders), e.g. `export DATASEC_ROOT=/content/DataSEC/DATASEC`.
- RQ5 only: DataSED, DOI `10.5281/zenodo.15346092` (https://zenodo.org/records/15346092, 4.5 GB zip, CC BY-NC-SA 4.0). Unzip and set
  `DATASED_ROOT` to the folder that contains `SED_wav/` and `SED_ground_truth/`. This version has 717 recordings (the paper reports 712).
- Model checkpoints (31 files, about 125 MB) are not in the zip:
  `{small_cnn,mobilenetv3_small,crnn}_seed{42,43,44}.pt` (RQ1), `{model}_local_seed42.pt` and `{model}_specaug_seed{42,43,44}.pt` (RQ2),
  `{model}_hier_seed{42,43,44}.pt` (RQ3), `mobilenetv3_small_undersample_seed42.pt` (Midterm check).
  Download link: https://drive.google.com/drive/folders/1hcJl5FMqjtp1qJcuQD944RNtiAxlzIwO?usp=sharing – put the files in `checkpoints_local/` (or set `CKPT_DIR`).
  Alternatively retrain: notebook 01 trains seed 42 (Colab); with `DATASEC_ROOT` set, run `python src/train_seeds.py 43 44`,
  `python src/train_seeds.py --local 42`, `--specaug 42 43 44` and `--hier 42 43 44` (about 1.5 hours on an RTX 3050 in total).

## 3. Run order

| # | Notebook | Needs | Produces |
|---|---|---|---|
| 1 | `notebooks/01_midterm_baseline.ipynb` (Colab T4, trains the 3 seed-42 models and the undersampling model) | data | splits, config, `results/tables/{baseline_results,per_class_f1,f1_by_duration,dataset_summary,undersample_*}.csv`, `results/predictions/predictions_clean.csv`, Midterm figures, checkpoints |
| 2 | `notebooks/02_leakage_check.ipynb` | data, `splits/` | `results/tables/leakage/*.csv` and a block-grouped split (copy kept in `splits/grouped_split/`) |
| 3 | `notebooks/03_rq1_robustness.ipynb` | data, `splits/split_test.csv`, all checkpoints (9 + undersampling) | `results/tables/rq1_*.csv`, `clean_by_duration_3seeds.csv`, `results/figures/fig_rq1_*.png`, `fig_report_*.png`, `results/predictions/predictions_rq1*`, `predictions_undersample_seed42.csv`; audio examples |
| 4 | `notebooks/04_rq2_rq4.ipynb` (after notebook 3) | data, RQ1, local and SpecAugment checkpoints, `results/tables/train_log_*.csv` | `results/tables/rq2_*.csv`, `rq4_*.csv`, `fig_rq2_specaug_gain.png`, `fig_rq4_pareto.png`, `results/predictions/predictions_rq2_*` |
| 5 | `notebooks/05_rq3_hierarchical.ipynb` | data, flat control and `_hier_` checkpoints | `results/tables/rq3_*.csv`, `results/predictions/predictions_rq3*` |
| 6 | `notebooks/06_rq5_datased.ipynb` (after notebooks 3 and 4) and `src/check_datased_overlap.py` (run first) | DataSEC, DataSED, control and SpecAugment checkpoints | `results/tables/rq5_*.csv`, `fig_rq5_per_class.png`, `results/predictions/predictions_rq5_*.csv.gz` |

Notebook 1 writes to a Google Drive folder on Colab (`MyDrive/ATI_DataSEC`); its outputs were copied into `results/`, `splits/` and `configs/`.
Notebooks 2 to 6 were run locally (see `results/environment.md`). Saved copies keep their outputs.
Shared code (models, log-Mel, corruptions) is in `src/datasec_lib.py` and follows the Midterm definitions.

### Which file produces which item of the report

| Report item | Source |
|---|---|
| Table 1 (research questions), Table 3 (corruptions) | protocol; `src/datasec_lib.py` (`PERTURBATIONS`) |
| Table 2 (split sizes) | `splits/split_*.csv` |
| Table 4 (baseline recap) | `baseline_results.csv`, `rq1_sanity_clean_reproduction.csv`, `rq1_results_all_seeds_all_draws.csv` |
| Table 5, Figure 2 (RQ1) | `rq1_results_by_condition.csv`, `rq1_results_by_seed.csv`, `rq1_mean_over_levels.csv`, `fig_rq1_degradation_curves.png` |
| Table 6, Figure 7 (RQ2) | `rq2_by_seed.csv`, `rq2_overall.csv`, `rq2_summary_by_perturbation.csv`, `fig_rq2_specaug_gain.png` (notebook 4) |
| Table 7 (RQ3) | `rq3_by_seed.csv`, `rq3_overall.csv`, `rq3_gain_vs_flat.csv`, `rq3_leaf_clean.csv` (notebook 5) |
| Table 8, Figure 8 (RQ4) | `rq4_cost.csv`, `rq4_points.csv`, `rq4_pareto_sets.csv`, `fig_rq4_pareto.png` (notebook 4) |
| Table 9, Figure 9 (RQ5) | `rq5_summary.csv`, `rq5_by_seed.csv`, `rq5_transfer.csv`, `rq5_per_class.csv`, `rq5_top_confusions.csv`, `rq5_exact_copies_datasec_in_datased.csv` (notebook 6) |
| Figure 1 (class distribution) | `fig_report_class_dist.png` (notebook 3) |
| Table 10, Figure 3 (flip examples) | `rq1_flip_examples.csv`, `fig_rq1_flip_examples.png`, notebook 3 Section 15 |
| Table 12 (training configuration) | `configs/config.json`, `*_history.csv`, `baseline_results.csv` |
| Table 13 (per-class statistics), Midterm Q3 | `dataset_summary.csv`, `per_class_f1.csv`, `clean_by_duration_3seeds.csv` |
| Table 14 (full RQ1 results) | `rq1_results_by_condition.csv` |
| Table 15, Figure 6 (confusion transitions) | `rq1_top_confusion_transitions.csv`, `rq1_flip_counts_severity3.csv`, `rq1_whitenoise_*.csv`, `fig_rq1_confusion_transition.png` |
| Figure 4 (clean confusion matrix) | `fig_report_cm_clean.png` (notebook 3, Midterm counts) |
| Figure 5 (per-class degradation) | `rq1_per_class_degradation.csv`, `fig_rq1_per_class_degradation.png` |
| Interferer analysis (Section 6.1) | `rq1_mix_other_interferer_analysis.csv` |
| Section 3.3 (leakage) | `results/tables/leakage/*.csv`, notebook 2 |
| Error audit (Section 6.1) | `results/error_audit.md`, `error_audit*.csv` |

Table files without a path are in `results/tables/`, figures in `results/figures/`.

## 4. Pipeline and configuration

Hyperparameters of every experiment: `configs/config.json` (features, seed-42 training) and `configs/experiments.json` (all experiments).

```
wav -> mono -> resample 22.05 kHz -> crop/pad to 4 s -> log-Mel (128 bins) -> per-clip normalisation -> network
```
n_fft = win = 1024, hop = 256, 128 Mel bins, f_min 20 Hz, f_max 11,025 Hz, power 2, top_db 80 (`configs/config.json`).
Training: AdamW (lr 1e-3, weight decay 1e-2), cosine schedule, batch 32, up to 30 epochs, early stopping (patience 6) on
validation Macro-F1, seed 42. Val/test use the centre 4 s; training uses a random 4 s crop.

## 5. RQ1 protocol (notebook 03)

- Test set: the Midterm clean test set (758 clips, `splits/split_test.csv`), labels unchanged; corruption at test time only.
- Models: three architectures x three training seeds (42, 43, 44); checkpoints are not retrained or tuned for the corruptions.
- Perturbations (3 severity levels each; severity 1 = first value listed):

| name | what is done | levels |
|---|---|---|
| `white_noise` | add Gaussian white noise at a given SNR (measured on the non-padded part of the clip) | 20, 10, 0 dB |
| `gain` | multiply the waveform | -12, -6, +6 dB |
| `time_shift` | circular shift of the 4 s waveform | 0.5, 1, 2 s |
| `time_mask` | zero 4 random intervals, total length = fraction of the 4 s | 10 %, 25 %, 50 % |
| `freq_mask` | zero 2 random Mel bands (after normalisation), total width = level | 16, 32, 64 of 128 bins |
| `mix_other` | add a random test clip of a **different class** at a given SNR | 10, 5, 0 dB |

- Random corruptions use 3 independent draws (fixed seeds); the same corrupted audio is given to all three models.
  Within a seed the draws are averaged; `rq1_results_by_condition.csv` reports mean and std over the three seeds,
  `rq1_results_by_seed.csv` the per-seed values. `results/predictions/predictions_rq1_seed{42,43,44}.csv` hold draw 0 and
  `predictions_rq1_extra_draws_seed*.npz` hold draws 1 and 2 (probabilities, float16).
  The per-class, confusion, flip, interferer and duration analyses and the bootstrap intervals (`*_seed42.csv`) use seed 42 only.
- `predictions_rq1_seed*.csv` columns: `sample_id, true_class, pred_class, probabilities, duration, model, split, perturbation, severity`
  plus `seed` and `level_value` (the actual dB / s / fraction / bins). `severity` is 0 for `clean` and 1-3 otherwise; `duration` is the original clip length in seconds.
- The brief's ambient street/rain mixing is **not** used (no ambient recordings were added to the project); `mix_other` replaces it
  with interfering DataSEC clips of another class.

## 5b. Large files

The extra random draws (`results/predictions/predictions_rq*_extra_draws_*.npz`, needed only to recompute means over draws) and the RQ5 per-event
predictions of the SpecAugment models (`predictions_rq5_specaug.csv.gz`) are kept in the GitHub repository but left out of the submission zip
to keep it below 50 MB.

## 6. Known limitations

- Three training seeds per model. Seed 42 was trained on Colab; seeds 43 and 44 locally (same recipe, cached audio, GPU log-Mel), so the seeds are not strictly independent of the hardware. Seed-to-seed std reaches 0.12 in corrupted scores.
- Possible leakage in the random split: 9 groups of byte-identical files (18 files) sit in different splits and 99.8 % of the test
  clips that have a file number have a numbered neighbour (±2) in train (`results/tables/leakage/`). A block-grouped split is in
  `splits/grouped_split/`; the models were **not** retrained on it because the Final must reuse the Midterm clean test set.
- Local re-evaluation of the clean test set reproduces 97.4–99.3 % of the Midterm predictions (different audio loader / hardware);
  ΔF1 values use the clean score of the same local pipeline.
- Zero-masking produces digital silence, which the log-Mel floor (top_db = 80) turns into a very strong artefact; gain changes have no
  effect because of the per-clip normalisation.
