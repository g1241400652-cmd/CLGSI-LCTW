# When Does Near-Zero Weighting Help? Localized Gradient Reweighting for Multimodal Sentiment Analysis

This repository provides the CLGSI implementation of **Localized Classification-oriented Training Weighting (LCTW)** and compact numerical summaries for multimodal sentiment analysis.

LCTW assigns extra regression weight to predictions near the zero-polarity boundary. The weight tapers linearly with distance to zero and is held fixed during backpropagation. In this CLGSI implementation, a zero-forward surrogate adds the regression correction to the gradient. Inference uses the original CLGSI model.

The implementation supports the primary CLGSI comparisons on CMU-MOSI and CMU-MOSEI. See [the numerical summaries](results/README.md) for the scope, units, and aggregation level of the included results. The remaining backbone comparisons and evaluation protocols are documented in the manuscript and supplementary material. Obtain the benchmark data and pretrained text encoder from their providers.

## Scope and checks

The training commands below run the primary CLGSI protocol and evaluate the selected checkpoint on the test split. For a read-only consistency check, run `python results/verify_results.py` instead. It uses existing summaries and requires no model files. The public results include three author-reported test groups from Table I. The current CMU-MOSI LCTW test row is withheld while a discrepancy between the author-checked summary and a checkpoint-linked historical evaluation is reviewed. [Result provenance](results/README.md) describes the scope and the preserved historical file.

## Environment

The experiments used Linux, Python 3.8.10, PyTorch 2.4.1 with CUDA 12.1, Transformers 4.36.2, NumPy 1.24.4 and scikit-learn 1.3.2. Use a separate environment:

```bash
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

Training uses float32 without automatic mixed precision. The default device is `cuda:0`; `--device cpu` is available for small implementation checks. CPU checks do not reproduce the GPU experiments.

## Data and pretrained text encoder

Obtain the processed, unaligned MOSI or MOSEI features through the [MMSA data instructions](https://github.com/thuiar/MMSA), subject to the dataset provider's terms. The dataset pickle must contain `train`, `valid`, and `test` splits. Each split needs `text_bert`, `audio`, `vision`, `audio_lengths`, `vision_lengths`, and `regression_labels`.

`text_bert` has shape `[N, 3, L]` and stores token IDs, attention masks, and token-type IDs. Audio/visual feature dimensions are 5/20 for MOSI and 74/35 for MOSEI. The processed features and split membership must match the experimental setup; substituting a different feature release changes the experiment.

Download [bert-base-uncased](https://huggingface.co/google-bert/bert-base-uncased) to a local directory containing its configuration, tokenizer and weights. Pass that directory with `--bert`. The code loads it locally and does not distribute those weights.

## Training and evaluation

Run the baseline and LCTW with the same dataset, text-encoder files and seeds:

```bash
python train.py --dataset mosi --data datasets/mosi.pkl --bert checkpoints/bert-base-uncased --method clgsi
python train.py --dataset mosi --data datasets/mosi.pkl --bert checkpoints/bert-base-uncased --method lctw
python train.py --dataset mosei --data datasets/mosei.pkl --bert checkpoints/bert-base-uncased --method clgsi
python train.py --dataset mosei --data datasets/mosei.pkl --bert checkpoints/bert-base-uncased --method lctw
```

The calculation in `metrics.py` retains full metric precision until aggregation. The historical utility `utils/metricsTop.py` rounds some values earlier and is not used by this entry point. The defaults use seeds `10111 10112 10113`, at most 40 epochs, and early stopping after eight epochs without improvement. Checkpoint selection minimizes validation MAE rounded to four decimal places and retains the earliest checkpoint on ties. Test metrics are evaluated after selection. The training batch sizes are 64 for MOSI and 128 for MOSEI. LCTW uses `tau=0.25` and `rho=0.10`; the contrastive-loss coefficients are 0.95 and 0.48 respectively. Other hyperparameters are in `config/config_regression.py`.

On MOSI, the final four training samples are merged into the preceding batch: 1,284 samples form 19 batches of 64 and one batch of 68. Loss normalization uses the actual batch size. Both methods use the same seeded sample order and batch partition. The cosine schedule spans 40 nominal epochs: 800 updates with 80 warm-up updates on MOSI, and 5,120 updates with 512 warm-up updates on MOSEI. Early stopping can end training before the schedule is exhausted.

Each run saves its configuration, local input paths, split sizes, selected checkpoint and validation/test metrics under `outputs/<dataset>/<method>/<seed>/`. A separate file reports the arithmetic mean and sample standard deviation across the requested seeds in native metric units. For one seed the sample standard deviation is undefined. Keep local output folders private. Existing run directories and batch summaries are preserved. Use a new `--output` directory to repeat a run.

Acc-2, weighted F1 and Acc-7 are stored as fractions; multiply by 100 to express percentages. Has0 includes zero targets and uses `>= 0` for positive predictions and labels. Non0 excludes zero targets and uses `> 0`. MAE and correlation are reported without percentage scaling. Acc-7 clips predictions and targets to `[-3, 3]` and rounds them to integer classes.

## Implementation

- `lctw.py`: zero-forward surrogate and contrastive-loss adapter.
- `models/`: CLGSI network and contrastive loss.
- `config/`: dataset-specific model and optimizer settings.
- `data/load_data.py`: processed feature loader.
- `train.py`: training, validation-based selection and final evaluation.
- `metrics.py`: unrounded evaluation metrics.

The training entry point consolidates the experimental training procedure into a standalone script. Randomness, hardware, libraries and input features can affect the resulting metrics; running the script does not guarantee identical rounded scores.

## Numerical results

The [`results/`](results/README.md) directory provides validation run metrics, training settings, analysis counts, and reported test/component summaries. Its README identifies the source, aggregation level and units of each file.

## Acknowledgments

The backbone is based on [CLGSI](https://github.com/AZYoung233/CLGSI), commit `c1070c8267f255a772fa889493eab2d9e3c19c91`, introduced in [CLGSI: Contrastive Learning Guided by Sentiment Intensity for Multimodal Sentiment Analysis](https://aclanthology.org/2024.findings-naacl.135/). Its code also acknowledges [Self-MM](https://github.com/thuiar/Self-MM). The upstream MIT copyright and permission notice are retained in `LICENSE`. LCTW is the extension provided by this work; CLGSI is not a newly proposed backbone here.
