# Predicting LLM Attention with Classical and Neural Models

CS 464 term project, Bilkent University, Section 2, Group 24.

Sparse attention lets each token attend to a small set of earlier tokens chosen by a small indexer. This repository studies how well that set can be predicted. We record the attention of frozen Qwen3-0.6B and Qwen3-1.7B models on PG-19 books across early, middle and late layers (layers 2, 14 and 26) and train models to predict, for each query token, the 32 earlier tokens it attends to most.

The models are a nearest-k baseline, logistic regression, linear SVM and random forest on hand-designed features, and a small neural indexer modeled on DeepSeek's lightning indexer, trained with KL divergence or with binary top-32 labels (BCE). Models are compared by recall@32 on fixed query positions, and by a 44-example passkey test that hides a 5-digit number at different depths of a 2048-token text.

## Install

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

If the default PyTorch build does not match your hardware, install the right one from pytorch.org. `scikit-learn==1.6.1` is pinned so the saved classical `.joblib` models load without version warnings.

## Data

The Qwen3-0.6B dataset is about 9.3 GB and is shared through Google Drive. Put its contents in `data/` at the repository root so that `data/manifest.csv`, `data/queries_validation.json`, `data/queries_test.json` and `data/{train,validation,test,passkey}/*.pt` exist. There are 99 usable training windows, 50 validation windows, 50 test windows and 44 passkey examples.

Each file holds one 2048-token window. For layers 2, 14 and 26 it stores the hidden states entering the layer (2048 × 1024 for 0.6B, 2048 × 2048 for 1.7B) and the attention averaged over the 16 heads (2048 × 2048). Load files with the functions in `shared/data.py`, which skip the files the manifest marks as excluded. See [dataset/README.md](dataset/README.md) for the format and how the dataset was built.

The Qwen3-1.7B dataset (`data_1_7b/`, about 12.2 GB) is built locally from the exact same windows and token IDs in BF16 using `notebooks/qwen3_1_7b.ipynb` (train and validation) and `notebooks/final_evaluation.ipynb` (test and passkey). Both data folders and `cache/` are not tracked in git.

## Layout

```text
shared/
  config.py          model, window length, layers, k, seed
  data.py            manifest, usable_files, load_window, load_queries
  metrics.py         causal_mask, recall_at_k and the nearest-k baseline
dataset/             builds the dataset from PG-19 with Qwen3-0.6B
classical/           pair features, CPU cache builder, tuning and score()
indexer/             Indexer model, score(), KL training, BCE training and Optuna tuning
qwen17b/             Qwen3-1.7B hook extraction, BF16 check and transferred training
evaluation/          model freeze gate, final test/passkey runner and figure/table scripts
notebooks/
  dataset_stats.ipynb     dataset statistics and attention share plots
  indexer.ipynb           progress-report KL indexer
  classical.ipynb         progress-report classical tuning
  indexer_final.ipynb     0.6B verification, BCE tuning/training and Optuna KL tuning
  classical_final.ipynb   CPU sampling fix, log key norm check and wider RF search
  qwen3_1_7b.ipynb        BF16 precision check, 1.7B extraction and transferred models
  final_evaluation.ipynb  model freeze and single-pass test and passkey evaluation
  final_figures.ipynb     final tables and figures
models/              trained neural weights and classical model metadata
results/             tuning logs, final_models.csv, final_eval/, tables/ and figures/
```

## Reproducing the results

Run everything from the repository root (`python -m ...` or Jupyter notebooks):

1. Check the 0.6B dataset with `python -m dataset.check_data --out data`.
2. Run `notebooks/indexer_final.ipynb` for 0.6B BCE tuning/training and Optuna KL tuning.
3. Run `notebooks/classical_final.ipynb` for the CPU sampling fix, log key norm check and wider random forest search. Set `CLASSICAL_N_JOBS` or `N_JOBS` in the first cell to limit CPU cores.
4. Run `notebooks/qwen3_1_7b.ipynb` for the BF16 precision check and Qwen3-1.7B train/validation runs.
5. Run the first two cells of `notebooks/final_evaluation.ipynb` to write `results/final_models.csv`, review the table and set `confirmed` to `true` on every row, then run the remaining cells once for the test and passkey evaluation.
6. Run `notebooks/final_figures.ipynb` to generate the tables in `results/tables/` and figures in `results/figures/`.

## Final test results

Test recall@32 is evaluated once across 50 held-out test windows (3,200 fixed queries per layer, mean ± standard deviation across windows). Full per-window, paired-test and passkey CSVs are in `results/final_eval/` and `results/tables/`.

### Qwen3-0.6B

| Model | Features | Layer 2 | Layer 14 | Layer 26 |
|---|---|---:|---:|---:|
| Nearest-k | -- | 0.508 ± 0.018 | 0.591 ± 0.028 | 0.358 ± 0.044 |
| LogReg (pos) | positional | 0.508 ± 0.018 | 0.615 ± 0.027 | 0.384 ± 0.043 |
| Linear SVM (pos) | positional | 0.508 ± 0.018 | 0.615 ± 0.027 | 0.384 ± 0.043 |
| Random Forest (pos) | positional | 0.509 ± 0.018 | 0.615 ± 0.027 | 0.385 ± 0.043 |
| LogReg (all) | all | 0.598 ± 0.020 | 0.636 ± 0.023 | 0.396 ± 0.043 |
| Linear SVM (all) | all | 0.598 ± 0.020 | 0.636 ± 0.023 | 0.391 ± 0.040 |
| Random Forest (all) | all | 0.625 ± 0.023 | 0.642 ± 0.024 | 0.402 ± 0.042 |
| KL Indexer | hidden states | 0.769 ± 0.012 | 0.794 ± 0.021 | 0.764 ± 0.020 |
| BCE Indexer | hidden states | **0.782 ± 0.012** | **0.806 ± 0.017** | **0.795 ± 0.017** |

### Qwen3-1.7B

| Model | Features | Layer 2 | Layer 14 | Layer 26 |
|---|---|---:|---:|---:|
| Nearest-k | -- | 0.503 ± 0.021 | 0.582 ± 0.028 | 0.366 ± 0.038 |
| Random Forest | all | 0.640 ± 0.025 | 0.632 ± 0.024 | 0.414 ± 0.037 |
| KL Indexer | hidden states | 0.763 ± 0.012 | **0.790 ± 0.020** | 0.712 ± 0.022 |
| BCE Indexer | hidden states | **0.783 ± 0.013** | 0.781 ± 0.020 | **0.755 ± 0.021** |

On the 44 passkey examples, nearest-k and every classical model have 0.000 digit recall in every layer. At Qwen3-0.6B layer 26, KL reaches 0.500 and BCE reaches 0.409 (Qwen attention: 0.868), while at layer 14 BCE reaches 0.614 (Qwen attention: 0.545). On Qwen3-1.7B layer 26, BCE reaches 0.255 and KL reaches 0.223 (Qwen attention: 0.614).
