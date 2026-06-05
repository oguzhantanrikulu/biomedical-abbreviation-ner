# Optimizer Comparison

Every optimizer run starts from the original pretrained checkpoint. No optimizer run in this cleaned repo continues from weights trained by a different optimizer.

## Transformer Optimizers

| Model | Optimizer | micro_f1 | weighted_f1 |
| --- | --- | ---: | ---: |
| BERT | AdamW | 0.846 | 0.941 |
| BERT | Adafactor | 0.848 | 0.941 |
| RoBERTa | AdamW | 0.878 | 0.948 |
| RoBERTa | SGD | 0.036 | 0.237 |

Interpretation:

- BERT is stable under both AdamW and Adafactor on this setup.
- RoBERTa remains strongest with AdamW.
- RoBERTa + SGD collapses under this configuration, which is important because the legacy workflow appeared to mix optimizer states across runs.

## CRF Optimizers

| Optimizer setup | micro_f1 | weighted_f1 |
| --- | ---: | ---: |
| `lbfgs_default` | 0.802 | 0.904 |
| `l2sgd_default` | 0.758 | 0.869 |
| `ap` | 0.795 | 0.906 |
| `pa` | 0.810 | 0.910 |
| `lbfgs_c1_0_5_c2_0_05` | 0.799 | 0.903 |

The rerun ranking differs from the legacy report narrative. The public repo keeps the rerun outputs as the source of truth and leaves the old ranking in the legacy audit notes only.

Source tables:

- [`../results/optimizer_results.csv`](../results/optimizer_results.csv)
- [`../results/crf_optimizer_results.csv`](../results/crf_optimizer_results.csv)
