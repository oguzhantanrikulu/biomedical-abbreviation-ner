# Architecture Comparison

The cleaned repository uses the corrected system names throughout:

- System A: CRF + rich features
- System B: Linear-SVC
- System C: BiLSTM

## Rerun Results

| System | Model type | Feature setup | micro_f1 | weighted_f1 |
| --- | --- | --- | ---: | ---: |
| System A | CRF | rich_features | 0.802 | 0.904 |
| System B | Linear-SVC | rich_features | 0.623 | 0.880 |
| System C | BiLSTM | learned_embeddings | 0.639 | 0.884 |

## Notes

- System A is the strongest classical architecture in the cleaned reruns.
- System B reaches respectable token-weighted F1, but its entity-level F1 is much lower because span boundaries remain brittle.
- System C improves over the linear baseline in entity coherence only modestly on this setup and still trails the rich-feature CRF.

The full table is in [`../results/architecture_results.csv`](../results/architecture_results.csv).
