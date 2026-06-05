# Transformer Results

Every transformer run in this repo starts from the original pretrained checkpoint. Optimizer comparison runs are separate experiments and are reinitialized independently.

## Baseline Token-Classification Reruns

| System | Model | micro_f1 | ac_f1 | lf_f1 | weighted_f1 |
| --- | --- | ---: | ---: | ---: | ---: |
| BERT | `bert-base-cased` | 0.823 | 0.881 | 0.732 | 0.938 |
| RoBERTa | `roberta-base` | 0.875 | 0.900 | 0.837 | 0.948 |

## Notes

- RoBERTa is the strongest reproduced transformer baseline in this repo.
- The cleaned reruns do not support the old unsupported claim that BERT exceeded `0.90 F1`.
- An optional biomedical-domain transformer extension was left out of the main benchmark table rather than reported partially.

The baseline CSV is [`../results/transformer_results.csv`](../results/transformer_results.csv).
