# Reproducibility

## Environment Used For The Reruns

- OS: `Windows-10-10.0.26200-SP0`
- Python: `3.9.11`
- GPU: `NVIDIA GeForce RTX 4070 Laptop GPU`
- GPU VRAM: `8188 MiB`
- NVIDIA driver: `610.47`
- PyTorch: `2.5.1+cu121`
- `torch.cuda.is_available()`: `True`
- PyTorch CUDA version: `12.1`
- `transformers`: `4.55.4`
- `datasets`: `4.5.0`
- `scikit-learn`: `1.6.1`
- `pandas`: `2.3.1`
- `numpy`: `2.0.2`

All experiment scripts use a fixed seed of `42` by default.

## Install

Core install:

```bash
python -m pip install -e .
```

Optional demo install:

```bash
python -m pip install -e ".[demo]"
```

## Exact Commands Used For The Main Reruns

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

Optional sensitivity analysis:

```bash
python scripts/run_decontaminated_sensitivity.py
```

## Smoke Tests

Every experiment script supports `--smoke-test` for quick validation. Example:

```bash
python scripts/run_crf_experiment.py --smoke-test
python scripts/run_architecture_experiment.py --smoke-test
python scripts/run_transformer_experiment.py --models bert --smoke-test
```

## Notes

- Transformer scripts require CUDA by default and fail clearly when it is unavailable. Use `--allow-cpu` only for intentionally slow fallback runs.
- Transformer baselines and transformer optimizer comparisons are separate clean reruns.
- Generated model checkpoints and local trained model files are excluded from version control and are not part of the public artefact set.
