# Biomedical Abbreviation and Long-Form Detection

Reproducible benchmarks for token-level detection of biomedical abbreviations and their long forms on [`surrey-nlp/PLOD-CW-25`](https://huggingface.co/datasets/surrey-nlp/PLOD-CW-25).

This repository is a cleaned technical implementation derived from an academic NLP project. The maintained workflow is script-based. Versioned result tables preserve the published rerun record; new runs are isolated under `runs/` and do not replace that record automatically.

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

## Archived Rerun Results

The table below transcribes the versioned rerun outputs. It is not a claim that all models were retrained in the latest maintenance pass. `micro_f1` is entity-level `seqeval` F1. `weighted_f1` is token-level weighted F1.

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

The rich-feature CRF provides an inspectable CPU baseline. Speed comparisons depend on hardware and workload; archived training times are recorded alongside the metrics.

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

## Run and verify

Python 3.12 is used by the lightweight checks. From the repository root:

```bash
python -m venv .venv
# Activate the environment for your shell.
python -m pip install -r requirements-checks.txt
python -m unittest discover -s tests -v
python scripts/run_all.py --classical-only --smoke-test --dry-run
python scripts/run_all.py --classical-only --smoke-test --output-root runs/first-smoke
```

The checks need no GPU, dataset download or paid service. The actual smoke pipeline downloads the public PLOD dataset and runs small CRF experiments on CPU. A smoke score is an interface check, not a benchmark result. `--classical-only` excludes BiLSTM and transformer training.

For all model families, install `python -m pip install -e .` and run `python scripts/run_all.py --output-root runs/full-comparison`. Transformer training normally requires CUDA; `--allow-cpu` explicitly permits slower execution. Dependencies are version-constrained but not yet a fully locked research environment.

### Output isolation

Every standalone script defaults to a fresh `runs/<mode>-<time>-<id>/` directory. The pipeline propagates one shared directory to all children. Versioned `results/` and `docs/` are reference artefacts. To run individual steps on the same experiment, pass the **same** `--output-root` every time:

```bash
python scripts/run_crf_experiment.py --save-models --output-root runs/crf-study
python scripts/run_error_analysis.py --output-root runs/crf-study
python scripts/build_results_tables.py --output-root runs/crf-study
python scripts/audit_dataset_overlap.py --output-root runs/overlap-audit
python scripts/run_decontaminated_sensitivity.py --output-root runs/decontaminated
```

The decontaminated sensitivity command includes RoBERTa and is not a lightweight smoke check. A deliberately reused run directory may replace that run's files; choose a new name for a distinct experiment. Prediction CSVs contain dataset tokens and remain ignored, as do checkpoints and local model files.

### Optional feature-inspection demo

```bash
python -m pip install -e ".[demo]"
python scripts/run_crf_experiment.py --feature-modes rich --save-models --output-root runs/demo
python app/gradio_app.py
```

The CRF was trained with dataset POS tags. The demo therefore requires whitespace-tokenized text **and one matching POS tag per token**. It does not silently substitute `X` tags or present benchmark scores as raw-text deployment quality. An automated tokenizer/POS pipeline needs a separate end-to-end evaluation before that claim is defensible. Only token counts, predicted labels and timing are logged; input text is not logged.

Set `BIOMED_NER_MODEL_PATH` for an alternative trusted local `joblib` model. Never load an untrusted pickle/joblib file. The demo has not been deployed as a public service.

See [evaluation protocol](docs/evaluation_protocol.md) and [licensing status](LICENSE_STATUS.md).

## Limitations

- Token-weighted F1 is inflated by the dominant `O` class, so entity-level `micro_f1` is the more important comparison metric.
- A split-overlap audit found a small number of exact duplicate/overlap artefacts in the public dataset: 10 duplicate train rows, 2 train-test exact overlaps, and 1 train-validation exact overlap. The repository reports original-split results for comparability and documents this in `docs/dataset_quality.md`.
- The optional biomedical-domain transformer extension is not included in the main rerun table.

- The published decontaminated sensitivity table is already present; it must not be described as an unperformed plan. It is not a substitute for document/family-level independence or repeated-seed uncertainty.
- The older `0.9501 F1` claim has no established run/metric mapping here. Use the named entity-level results above instead.
