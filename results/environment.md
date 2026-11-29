# Environment and seeds

Two machines were used.

| Part | Machine | Software |
|---|---|---|
| Midterm training (3 models + undersampling), clean test predictions (`01_midterm_baseline.ipynb`) | Google Colab, NVIDIA Tesla T4 GPU, Python 3.13.16 (recorded in the output of notebook 01); full freeze in `requirements_freeze_colab.txt` | torch 2.11.0+cu130, torchaudio 2.11.0+cu130, torchvision 0.26.0, librosa 0.11.0, numpy 2.1.3, pandas 2.2.3, scikit-learn 1.6.1 |
| Leakage check (`02_leakage_check.ipynb`) and RQ1 (`03_rq1_robustness.ipynb`) | Local Windows 11 laptop, NVIDIA GeForce RTX 3050 6 GB Laptop GPU, driver 581.86, CUDA 12.8 | Python 3.11.9, torch 2.11.0+cu128, torchaudio 2.11.0+cu128, torchvision 0.26.0+cu128, numpy 2.4.6, pandas 3.0.6, scipy 1.17.1, matplotlib 3.11.2, seaborn 0.13.2, soundfile 0.14.0 |

## Seeds

| Item | Seed |
|---|---|
| Train/val/test split (stratified 70/15/15) | 42 |
| Model training (all three models) | 42 (Midterm, Colab), 43, 44 (local) |
| RQ1 random corruptions (noise, time mask, frequency mask, interferer choice) | `SEED0 + 1000*perturbation_index + 100*level_index + draw` with `SEED0 = 20260101`, `draw` in {0, 1, 2} |
| Bootstrap confidence intervals | `RandomState(0)`, 1000 resamples |

## Notes

- RQ1 uses 9 checkpoints (3 architectures x training seeds 42, 43, 44) without any retraining for the corruptions. Seed 42 is the Midterm
  run (Colab); seeds 43 and 44 were trained locally with `src/train_seeds.py` (same recipe; resampled audio cached as int16, log-Mel on the GPU;
  86-203 s per model on the RTX 3050). Tables report mean and std over the three seeds; the std includes training-run variation.
- Audio is read with `soundfile` locally (`torchaudio.load` needs `torchcodec` in torchaudio >= 2.9). Re-evaluating the clean
  test set with this pipeline reproduces 97.4 % / 98.6 % / 99.3 % of the Midterm predictions (small CNN / CRNN / MobileNetV3-Small);
  see `results/tables/rq1_sanity_clean_reproduction.csv`. All RQ1 deltas use the clean score of the same local pipeline.
- Wall-clock times in `results/tables/baseline_results.csv` (about 70-75 min per model) were measured on Colab. The RQ1 evaluation of
  all 43 conditions x 3 models took about 40 s per training seed on the RTX 3050.
- Re-evaluating the saved undersampling checkpoint locally gives Macro-F1 0.865 / Top-1 0.935 (Colab: 0.913 / 0.955). The cause of this larger gap
  was not identified; per-sample predictions are in `results/predictions/predictions_undersample_seed42.csv`.
- RQ2/RQ4 (`04_rq2_rq4.ipynb`, `src/train_seeds.py --local 42` and `--specaug 42 43 44`) ran on the same RTX 3050 laptop with the same software.
  SpecAugment mask generator seed: `10000 + training seed`. Training times and peak memory per run: `results/tables/train_log_*.csv`.
- RQ3 (`train_seeds.py --hier 42 43 44`, notebook 05) and RQ5 (`src/check_datased_overlap.py`, notebook 06) ran on the same laptop with the same
  software. RQ5 involves no random numbers; DataSED zip MD5 `44e093f675fc44cfb8a11b68456b72d7`.
