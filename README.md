# Biomedical Abbreviation and Long-Form Detection

Reproducible benchmarks for token-level detection of biomedical abbreviations and their long forms on [`surrey-nlp/PLOD-CW-25`](https://huggingface.co/datasets/surrey-nlp/PLOD-CW-25).

This repository is a cleaned technical implementation derived from an academic NLP project. The maintained workflow is script-based, reproducible, and centered on newly rerun results rather than legacy notebook/report claims.

This repo exists to provide a clean, inspectable benchmark for biomedical abbreviation and long-form detection with corrected label semantics, reproducible reruns, and explicit dataset-quality disclosure.

## Dataset

The benchmark uses the public Hugging Face dataset `surrey-nlp/PLOD-CW-25` with the original `train`, `validation`, and `test` splits.

Labels:

- `B-AC`: abbreviation or acronym token
- `B-LF`: beginning of a long form
- `I-LF`: continuation token inside a long form
- `O`: outside any annotated span

Script-generated dataset summaries are in [`results/dataset_summary.csv`](results/dataset_summary.csv) and [`docs/dataset.md`](docs/dataset.md).
The split-overlap audit is documented in [`docs/dataset_quality.md`](docs/dataset_quality.md).

## Methods Compared

- CRF with basic lexical/context features
- CRF with richer features and POS/context cues
- Linear-SVC token classifier
- BiLSTM token classifier
- Transformer token classification with BERT and RoBERTa
- Optimizer comparisons for CRF and transformer reruns

## Key Rerun Results

The main benchmark table below uses newly rerun, traceable outputs. `micro_f1` is entity-level `seqeval` F1. `weighted_f1` is token-level weighted F1.

| Experiment | System | micro_f1 | weighted_f1 |
| --- | --- | ---: | ---: |
| CRF baseline | CRF-basic | 0.734 | 0.857 |
| CRF baseline | CRF-rich | 0.802 | 0.904 |
| Architecture | System A: CRF + rich features | 0.802 | 0.904 |
| Architecture | System B: Linear-SVC | 0.623 | 0.880 |
| Architecture | System C: BiLSTM | 0.639 | 0.884 |
| Transformer baseline | BERT | 0.823 | 0.938 |
| Transformer baseline | RoBERTa | 0.875 | 0.948 |

System A corresponds to the same rich-feature CRF configuration already reported under the CRF baseline block.

Best entity-level rerun: RoBERTa with AdamW in the optimizer comparison (`micro_f1=0.878`). Token-weighted F1 for the same run was `0.948`.

Best lightweight/interpretable rerun: CRF with rich features (`micro_f1=0.802`, `weighted_f1=0.904`).

Best speed/quality trade-off in this repo: the rich-feature CRF. It trains in seconds on CPU and stays materially competitive with heavier systems.

Full result tables are in [`results/results_summary.csv`](results/results_summary.csv) and explained in [`docs/results.md`](docs/results.md).

## Error Analysis

The corrected error analysis is built from rerun prediction files, not from the mislabeled legacy report narrative.

Main pattern across systems:

- long-form continuation confusions dominate (`I-LF -> O` and `O -> I-LF`)
- abbreviation misses and false abbreviation predictions remain secondary
- wrong entity-type confusions are relatively rare once the stronger models are used

Outputs:

- [`results/error_analysis_summary.csv`](results/error_analysis_summary.csv)
- [`docs/error_analysis.md`](docs/error_analysis.md)

## Repository Structure

```text
biomedical-abbreviation-ner/
├── app/
├── archive/
├── configs/
├── docs/
├── results/
├── scripts/
└── src/biomed_ner/
```

## How To Run

Install the package:

```bash
python -m pip install -e .
```

Install the optional demo dependency:

```bash
python -m pip install -e ".[demo]"
```

Run the main analyses:

```bash
python scripts/run_dataset_analysis.py
python scripts/audit_dataset_overlap.py
python scripts/run_crf_experiment.py --save-models
python scripts/run_architecture_experiment.py
python scripts/run_crf_optimizer_experiment.py
python scripts/run_transformer_experiment.py --models bert roberta
python scripts/run_transformer_optimizer_experiment.py --runs bert:adamw bert:adafactor roberta:adamw roberta:sgd
python scripts/run_error_analysis.py --predictions results/predictions/crf_basic_predictions.csv results/predictions/crf_rich_predictions.csv results/predictions/system_a_crf_plus_rich_features.csv results/predictions/system_b_linear_svc.csv results/predictions/system_c_bilstm.csv results/predictions/transformer_bert.csv results/predictions/transformer_roberta.csv
python scripts/build_results_tables.py
```

Use `--smoke-test` on the experiment scripts for a short validation run.

Prediction CSVs referenced below are generated locally by the experiment scripts and are intentionally git-ignored because they contain token-level dataset content.

Optional sensitivity analysis:

```bash
python scripts/run_decontaminated_sensitivity.py
```

Launch the optional demo:

```bash
python scripts/run_crf_experiment.py --feature-modes rich --save-models
python app/gradio_app.py
```

The convenience pipeline `python scripts/run_all.py` can regenerate local ignored artefacts such as prediction CSVs during a full rerun. A full run may require meaningful GPU time for transformer experiments.

`python scripts/run_all.py --smoke-test` is intended for interface validation only and may overwrite local result CSVs with smoke-test outputs.

## Limitations

- Token-weighted F1 is inflated by the dominant `O` class, so entity-level `micro_f1` is the more important comparison metric.
- A split-overlap audit found a small number of exact duplicate/overlap artefacts in the public dataset: 10 duplicate train rows, 2 train-test exact overlaps, and 1 train-validation exact overlap. The repository reports original-split results for comparability and documents this in `docs/dataset_quality.md`.
- Transformer baseline and optimizer experiments are kept separate on purpose. They are different clean runs and should not be merged into a single narrative number.
- The optional biomedical-domain transformer extension is not included in the main rerun table.
- Legacy report values are archived for transparency, but the repo treats rerun outputs as the source of truth.

## Provenance

See [`docs/provenance.md`](docs/provenance.md) for the cleaning policy and [`REPO_AUDIT.md`](REPO_AUDIT.md) for what was kept, removed, corrected, and rerun.
