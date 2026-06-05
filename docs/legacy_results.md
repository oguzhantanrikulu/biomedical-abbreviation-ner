# Legacy Results Notes

This file keeps legacy report claims as historical context only. It is not the maintained source of truth for the public benchmark.

## Legacy Items

| Legacy item | Status in cleaned repo | Note |
| --- | --- | --- |
| CRF basic weighted F1 `0.54` | legacy only | clean rerun is materially higher |
| CRF advanced weighted F1 `0.75` | legacy only | clean rerun rich-feature CRF is materially higher |
| BERT embeddings + FFNN weighted F1 `0.85` | legacy only | not rerun in the maintained script suite |
| Architecture table with System B/System C confusion | corrected | public repo uses corrected naming |
| Transformer token-classification BERT `78.6%` | legacy only | superseded by clean rerun table |
| Transformer token-classification RoBERTa `79.7%` | legacy only | superseded by clean rerun table |
| BERT `>0.90 F1` | discarded | unsupported by clean traceable evidence |
| Legacy optimizer narrative favoring L2SGD | legacy only | cleaned CRF reruns do not reproduce that ranking |
| Legacy RoBERTa SGD figure | legacy only | old workflow appeared unreliable; cleaned rerun reinitializes correctly and performs poorly |

## Policy

- If a number is not backed by a clean rerun, notebook output, CSV, or trustworthy log, it is not promoted into the README.
- Legacy numbers are preserved only to explain why the cleaned repo made different reporting decisions.
