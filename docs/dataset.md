# Dataset

This repository uses the Hugging Face dataset `surrey-nlp/PLOD-CW-25` through the `datasets` library rather than vendoring local copies.

## Label Semantics

- `B-AC`: abbreviation or acronym token
- `B-LF`: beginning token of a long form
- `I-LF`: continuation token inside a long form
- `O`: outside any annotated span

## Split Summary

| Split | Sentences | Tokens | Avg. sentence length |
| --- | ---: | ---: | ---: |
| train | 2000 | 82548 | 41.27 |
| validation | 150 | 6004 | 40.03 |
| test | 250 | 10257 | 41.03 |

## Label Distribution

Test split proportions:

- `O`: 0.7557
- `B-AC`: 0.0777
- `B-LF`: 0.0470
- `I-LF`: 0.1196

The token distribution is highly imbalanced toward `O`, so token-weighted F1 alone is not sufficient for model comparison. The maintained benchmark reports both entity-level `seqeval` F1 and token-level weighted F1.

The full script-generated summary is stored in [`../results/dataset_summary.csv`](../results/dataset_summary.csv).
Dataset overlap and duplicate artefacts are disclosed in [`dataset_quality.md`](dataset_quality.md).
