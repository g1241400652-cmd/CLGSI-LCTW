# When Does Near-Zero Weighting Help? Localized Gradient Reweighting for Multimodal Sentiment Analysis

This repository provides **Localized Classification-oriented Training Weighting (LCTW)** in CLGSI, including training and evaluation code for CMU-MOSI and CMU-MOSEI. Experimental scores are provided with the manuscript and its supplementary source data.

## Setup

The experiments used Python 3.8.10 and PyTorch 2.4.1 with CUDA 12.1.

```bash
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

Obtain the processed, unaligned features from the [MMSA data instructions](https://github.com/thuiar/MMSA) and download [bert-base-uncased](https://huggingface.co/google-bert/bert-base-uncased) locally. The data loader expects train, validation, and test splits with BERT inputs, audio and visual features, sequence lengths, and regression labels.

## Run the CLGSI comparison

```bash
python train.py --dataset mosi --data datasets/mosi.pkl --bert checkpoints/bert-base-uncased --method clgsi
python train.py --dataset mosi --data datasets/mosi.pkl --bert checkpoints/bert-base-uncased --method lctw
```

For MOSEI, set `--dataset mosei` and use its feature file. The commands select a checkpoint by validation MAE and evaluate that checkpoint. See [dataset settings](config/config_regression.py) and [metric definitions](metrics.py).

The backbone is based on [CLGSI](https://github.com/AZYoung233/CLGSI/tree/c1070c8267f255a772fa889493eab2d9e3c19c91), which also acknowledges [Self-MM](https://github.com/thuiar/Self-MM). See [LICENSE](LICENSE) for the upstream MIT notice.
