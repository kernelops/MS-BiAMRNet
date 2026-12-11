# Data

The datasets are not stored in this repository. Both are public RadioML benchmarks from DeepSig.

| Dataset | File read by the notebooks | Samples | Classes | Sequence shape |
|---|---|---|---|---|
| RadioML 2016.10a | `RML2016.10a_dict.pkl` | 220,000 | 11 | 2 x 128 (I/Q) |
| RadioML 2016.10b | `RML2016.10b.dat` | 1,200,000 | 10 (no AM-SSB) | 2 x 128 (I/Q) |

Source: <https://www.deepsig.ai/datasets/> (archives `RML2016.10a.tar.bz2` and `RML2016.10b.tar.bz2`).
DeepSig releases these datasets under CC BY-NC-SA 4.0 and notes that they contain known errata.

The reported runs read the files from these Kaggle mirrors, not directly from DeepSig:

| Dataset | Kaggle path used in the notebooks |
|---|---|
| 10a | `/kaggle/input/datasets/nolasthitnotomorrow/radioml2016-deepsigcom/RML2016.10a_dict.pkl` |
| 10b | `/kaggle/input/datasets/marwanabudeeb/rml201610b/RML2016.10b.dat` |

I did not record checksums of the files used for the runs. Check your copy against the counts below instead.

## Layout of the raw files

Each file is a Python pickle of a dictionary. A key is `(modulation, snr)` and the value is a float array of shape `(n, 2, 128)`, where row 0 is I and row 1 is Q.

| | 10a | 10b |
|---|---|---|
| Keys (class x SNR) | 220 | 200 |
| Samples per key | 1,000 | 6,000 |
| SNR values (dB) | -20 to +18 in steps of 2 (20 values) | same |

The notebooks open the pickle with `pickle.load(f, encoding="latin1")` (cell 1). Only load pickle files from a source you trust, because unpickling can execute code.

## Preparation steps (performed inside every training notebook, cells 1 to 7)

1. Load the dictionary and concatenate all `(modulation, snr)` arrays into `X` (N, 2, 128), labels `Y` and SNR `S`.
2. Split 70 / 15 / 15 into train, validation and test with `train_test_split(random_state=42)`, stratified on the joint key `class + SNR`. The split is therefore identical in every run.
3. Compute amplitude and differential phase from I/Q to form the second input branch, shape (2, 128).
4. Compute per-channel mean and standard deviation on the training split only, apply z-score normalisation to both branches, and map SNR linearly from [-20, 18] dB to [-1, 1].
5. Augmentation (phase rotation, time shift, Gaussian noise) is applied to training samples only.

Expected sizes (printed by the notebooks):

| | Train | Validation | Test |
|---|---|---|---|
| 10a | 154,000 | 33,000 | 33,000 |
| 10b | 840,000 | 180,000 | 180,000 |

The normalisation statistics of the shipped checkpoints are saved next to the weights in `weights/<dataset>/` (`IQ_MEAN.npy`, `IQ_STD.npy`, `AP_MEAN.npy`, `AP_STD.npy`).

## Where to put the files

The notebooks use absolute Kaggle paths. To run them elsewhere, edit `DATA_PATH` and `OUTDIR` in the first code cell. Placing the downloaded files under `data/` is the suggested local layout. This folder is git-ignored apart from this README.
