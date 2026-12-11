# MS-BiAMRNet

Automatic modulation recognition (AMR) at low SNR on RadioML 2016.10a and 2016.10b.
MS-BiAMRNet (called `HybridAMRNet` in the code) has two input branches, raw I/Q and derived amplitude / differential phase. Each branch goes through a multi-scale convolutional stem with squeeze-and-excitation blocks. The branches are concatenated and passed to a BiLSTM with additive attention, and the classifier head is conditioned on an SNR embedding. A small 1D-CNN estimates the SNR from raw I/Q when ground-truth SNR is not available.

This repository contains the training and analysis notebooks, trained weights, saved metrics and the settings needed to rerun them.

## Repository layout

```
.
├── notebooks/
│   ├── rml2016_10a/
│   │   ├── initial_submission/   first training runs: full model + 4 ablations
│   │   └── revision_1/           retrained full model + extra analyses, XAI notebook
│   └── rml2016_10b/
│       ├── initial_submission/   first training runs: full model + 4 ablations
│       └── revision_1/           retrained full model + extra analyses
├── weights/
│   ├── rml2016_10a/              checkpoint + normalisation statistics (.npy)
│   └── rml2016_10b/
├── results/
│   ├── rml2016_10a/revision_1/   metrics saved by the revision_1 training notebook
│   └── rml2016_10b/revision_1/
├── configs/ms_biamrnet_config.json   all hyperparameters, split and seed settings
├── data/README.md                    dataset download and preparation
└── requirements.txt
```

### Notebooks

Every notebook is self-contained: it loads the data, builds the split, trains, evaluates and (where listed) runs further analyses. Outputs are saved inside the notebooks, so the results can be read without rerunning anything.

| Notebook | Dataset | What it does | Test acc. / macro-F1 (%) |
|---|---|---|---|
| `initial_submission/01_train_full_model` | 10a, 10b | Full model, two-stage training, evaluation, plots, XAI figures | 10a: 67.54 / 68.42, 10b: 69.15 / 69.99 |
| `initial_submission/02_ablation_wo_multiscale` | 10a, 10b | Multi-scale blocks replaced by a single-kernel stem | 10a: 67.72 / 67.47, 10b: 69.21 / 69.85 |
| `initial_submission/03_ablation_wo_se` | 10a, 10b | Squeeze-and-excitation blocks removed | 10a: 67.54 / 67.97, 10b: 69.19 / 68.93 |
| `initial_submission/04_ablation_wo_ap_branch` | 10a, 10b | I/Q branch only | 10a: 67.91 / 68.37, 10b: 69.40 / 70.30 |
| `initial_submission/05_ablation_wo_snr_embedding` | 10a, 10b | SNR embedding replaced by zeros | 10a: 63.41 / 65.70, 10b: 65.76 / 66.55 |
| `revision_1/01_train_full_model_and_revision_analyses` | 10a, 10b | Retrained full model (seed 42), then: complexity and latency profiling (10a), SNR-error sensitivity with the classical M2M4 estimator, blind SNR estimator with fine-tuning, dilated-TCN and Transformer temporal variants (10a), w/o-AP comparison and channel-impairment stress test (10a), three-seed repeat (10a) | 10a: 68.43 / 68.50, 10b: 69.44 / 69.26 |
| `rml2016_10a/revision_1/02_xai_and_snr_input_probe` | 10a | Retrains the full model, then probes the SNR input and runs integrated-gradients analysis with deletion controls | 10a: 68.30 / 68.19 |

The numbers in the last column are the test-set values printed in each notebook's own output. The initial-run weights were not kept, so only the `revision_1` weights are in this repository (see below).

### Trained weights

| File | Dataset | Notebook that produced it | Best epoch (stage) | Parameters | SHA-256 |
|---|---|---|---|---|---|
| `weights/rml2016_10a/ms_biamrnet_rml2016_10a_best.pth` | 10a | `rml2016_10a/revision_1/01_...` | 20 (stage 1) | 2,461,723 | `59dbad12f1e552b16cd3006b66468945d61fc631453830dbd2bea1b76fac6bb9` |
| `weights/rml2016_10b/ms_biamrnet_rml2016_10b_best.pth` | 10b | `rml2016_10b/revision_1/01_...` | 22 (stage 1) | 2,461,626 | `33a46556c72992108f02f3d8546de1d5bae22b4197de2a270daaf50b817e8f0c` |

Each checkpoint is a dictionary with `model_state`, `best_score`, `best_epoch`, `best_stage`, `cfg` (the hyperparameters used) and `train_log`.

Test results of these checkpoints (also in `results/<dataset>/revision_1/summary.json`):

| | Accuracy | Macro-F1 | Mean acc. -20 to -6 dB | Mean acc. +4 to +18 dB |
|---|---|---|---|---|
| 10a | 68.43% | 68.50% | 32.78% | 93.85% |
| 10b | 69.44% | 69.26% | 34.90% | 93.70% |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # install a CUDA build of torch from pytorch.org if you have a GPU
jupyter lab
```

The notebooks were run on Kaggle (Python 3.12 and 3.13) with a CUDA GPU. The revision notebooks record an NVIDIA Tesla T4 and took about 6 hours each, including the extra analyses. Exact package versions on Kaggle were not logged, so `requirements.txt` gives minimum versions only.

## Running the notebooks

1. Download the dataset and note the file path (see `data/README.md`).
2. Open a notebook and edit two variables in the first code cell:
   - `DATA_PATH`: path to `RML2016.10a_dict.pkl` or `RML2016.10b.dat`.
   - `OUTDIR`: folder where checkpoints, normalisation statistics and metric files are written.
3. Delete the line `print("Kaggle input dirs:", os.listdir("/kaggle/input"))` in the same cell. It only works on Kaggle.
4. Run all cells from the top. Training uses two stages (22 + 30 epochs at most, early stopping with patience 12).

To evaluate a shipped checkpoint without retraining, open `revision_1/01_train_full_model_and_revision_analyses.ipynb` for the matching dataset, run every cell up to and including the one that defines `train_one_stage`, skip the two cells that call it, and copy the checkpoint to `OUTDIR/best_hybrid_amrnet2016.pth`, the file name the notebook loads. Then continue from the cell that loads the best checkpoint.

The checkpoints contain numpy scalars in `train_log`, so `torch.load(..., weights_only=False)` is used in the notebooks. Only load checkpoints from sources you trust.

## Reproducibility notes

- **Seed.** `SEED = 42` is set for `random`, `numpy` and `torch` (CPU and CUDA) at the top of every notebook. The train / validation / test split uses `random_state=42`, so the split is the same in every run. The three-seed repeat uses 42, 101 and 202 with the split held fixed. Some analyses use their own fixed generators (seed 42 for SNR perturbations and channel impairments, seed 0 for the SNR-input probe).
- **Not bit-reproducible.** `cudnn.deterministic` is `False` and `cudnn.benchmark` is `True`, and mixed precision is on. Retraining with seed 42 gives different results from run to run. The 10a test accuracy of the full model with seed 42 was 67.54% (initial run), 68.43% (revision run), 67.84% (inside the three-seed loop) and 68.30% (XAI notebook). The three-seed repeat gave 67.94 +/- 0.11% (mean +/- std over seeds 42, 101, 202), which is smaller than the spread between repeated seed-42 runs, so expect about one point of variation when you retrain.
- **Settings.** `configs/ms_biamrnet_config.json` lists all hyperparameters. They are identical in all 13 notebooks, except the I/Q-only switch in the w/o-AP notebooks and `num_workers` (4 instead of 2 in two of the 10b ablation notebooks). The notebooks do not read this file, so edit the `CFG` dictionary in the notebook if you change a setting.
- **Weights.** Only the weights of the `revision_1` runs exist. The checkpoints of the initial runs and of the retraining inside the XAI notebook were not saved, so those numbers can be reproduced only by retraining.

## Known issues in the notebooks

These were found while preparing the repository. Only comments were edited in the notebooks. Code and recorded outputs are as they were when the notebooks ran.

- In the w/o-AP and w/o-SNR notebooks (both datasets), the cell that reloads the checkpoint for the XAI section raises `FileNotFoundError`. `BESTPATH` points to `hybrid_amr_icrnn/ablation_*.pth`, but the checkpoint was saved under `OUTDIR`. Training and test results are recorded before this cell and are unaffected. The three XAI cells after it did not run in those four notebooks.
- `rml2016_10a/revision_1/02_xai_and_snr_input_probe` contains the same analysis cell twice, and `rml2016_10b/revision_1/01_...` contains the blind-SNR cell twice. The repeats were executed separately and their printed numbers differ slightly (for example blind fine-tuned accuracy 65.41% and 65.42% on 10b). The 10b blind-SNR cells use a shortened schedule (10 estimator epochs, 6 fine-tuning epochs) instead of the 20 and 12 used on 10a.
- In the 10b ablation notebooks the default `num_classes` of `mixup_batch` and `HybridAMRNet` is 11. Both are always called with `num_classes=len(CLASSNAMES)` (10), so results are not affected.
