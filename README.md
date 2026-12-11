# MS-BiAMRNet

Automatic modulation recognition at low SNR on RadioML 2016.10a and 2016.10b.

The model (`HybridAMRNet` in the code) has two input branches, raw I/Q and derived amplitude / differential phase. Each branch goes through a multi-scale convolutional stem with squeeze-and-excitation blocks. The branches are joined and passed to a BiLSTM with additive attention, and the classifier is conditioned on an SNR embedding. A small 1D-CNN can estimate the SNR from raw I/Q when the true SNR is not available.

## Repository layout

```
notebooks/
  rml2016_10a/, rml2016_10b/
    initial_submission/   full model and four ablations (01 to 05)
    revision_1/           retrained full model with extra analyses
weights/                  trained checkpoints and normalisation statistics
results/                  metrics saved by the revision_1 notebooks
configs/                  hyperparameters, split and seed settings
data/                     dataset download and preparation notes
```

Results (accuracy, per-SNR tables, plots) are stored in the notebook outputs and in `results/`. You can read them without rerunning anything.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # install a CUDA build of torch if you have a GPU
```

The notebooks were run on Kaggle with a GPU (Python 3.12 / 3.13). Exact package versions were not logged, so `requirements.txt` lists minimum versions.

## Running

1. Download the dataset (see `data/README.md`).
2. In the first code cell of a notebook, set `DATA_PATH` and `OUTDIR`, and delete the line that lists `/kaggle/input` (it only works on Kaggle).
3. Run all cells. Training has two stages, 22 + 30 epochs at most.

To use a shipped checkpoint without retraining, run the `revision_1/01_...` notebook up to the cell that defines `train_one_stage`, skip the two cells that call it, and copy the checkpoint to `OUTDIR/best_hybrid_amrnet2016.pth`. Then continue from the cell that loads the best checkpoint. Checkpoints are loaded with `weights_only=False`, so only use files you trust.

## Reproducibility

- Seed 42 is set for `random`, `numpy` and `torch`, and the data split uses `random_state=42`. Seeds 42, 101 and 202 are used for the multi-seed repeat.
- Runs are not bit-identical: cuDNN benchmarking and mixed precision are on. Expect about one point of accuracy variation between repeated runs.
- All hyperparameters are in `configs/ms_biamrnet_config.json`. The notebooks do not read this file, so change the `CFG` dictionary inside the notebook.
- Only the weights of the `revision_1` runs are available. The initial runs and the retraining inside the XAI notebook were not saved.

SHA-256 of the checkpoints:

| File | SHA-256 |
|---|---|
| `weights/rml2016_10a/ms_biamrnet_rml2016_10a_best.pth` | `59dbad12f1e552b16cd3006b66468945d61fc631453830dbd2bea1b76fac6bb9` |
| `weights/rml2016_10b/ms_biamrnet_rml2016_10b_best.pth` | `33a46556c72992108f02f3d8546de1d5bae22b4197de2a270daaf50b817e8f0c` |

## Known issues

Only comments were edited in the notebooks. Code and recorded outputs are as they were when the notebooks ran.

- In the w/o-AP and w/o-SNR notebooks, the cell that reloads the checkpoint for the XAI section fails with `FileNotFoundError` (wrong checkpoint path). Training and test results come before it and are unaffected.
- The 10a XAI notebook and the 10b revision notebook each contain one analysis cell twice, with slightly different printed numbers.

## License

Code, notebooks and weights are released under the MIT License (see `LICENSE`). The datasets are not included and are licensed separately by DeepSig under CC BY-NC-SA 4.0.
