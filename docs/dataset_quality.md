# Dataset Quality

This repository includes an explicit overlap audit for the public dataset `surrey-nlp/PLOD-CW-25`.

## Key Findings

- `train` has `2000` rows but `1990` unique sentence strings.
- `train` contains `10` within-split duplicate rows.
- `train-test` has `2` exact overlaps.
- `train-validation` has `1` exact overlap.
- `validation-test` has `0` exact overlaps.

These are small public-dataset artefacts, not a bug in the repository workflow.

## Exact Overlap Definitions

The audit measures two forms of overlap:

- exact token-string overlap: same token sequence
- exact full-example overlap: same token sequence and same labels

For this dataset, the cross-split counts are the same under both definitions:

| Split pair | Exact token-string overlap | Exact full-example overlap |
| --- | ---: | ---: |
| train / validation | 1 | 1 |
| train / test | 2 | 2 |
| validation / test | 0 | 0 |

## Interpretation

The main benchmark keeps the original public splits for comparability with prior work and with the public dataset as released. Results should still be interpreted with this limitation in mind, especially for small gains near the top of the table.

## Sensitivity Check

A decontaminated-train sensitivity run removed:

- `10` duplicate train rows
- `3` exact train examples that also appeared in validation or test

This reduced the training split from `2000` to `1987` rows.

Rerun summary:

| System | Original-split micro_f1 | Decontaminated micro_f1 | Original-split weighted_f1 | Decontaminated weighted_f1 |
| --- | ---: | ---: | ---: | ---: |
| CRF-rich | 0.8017 | 0.8020 | 0.9042 | 0.9037 |
| RoBERTa baseline | 0.8754 | 0.8609 | 0.9477 | 0.9429 |

The ranking does not materially change: RoBERTa remains the strongest transformer baseline and CRF-rich remains the strongest lightweight classical system. The decontaminated run slightly lowers RoBERTa, which is directionally consistent with removing exact train/test artefacts.

Machine-readable outputs:

- [`../results/dataset_overlap_audit.csv`](../results/dataset_overlap_audit.csv)
- [`../results/decontaminated_results.csv`](../results/decontaminated_results.csv)
