# Results

This document explains which results are used as the maintained source of truth and which legacy claims were excluded from the public benchmark narrative.

## Source Of Truth

Primary source:

- newly rerun, script-generated CSV outputs under `results/`

Secondary or audit-only source:

- legacy notebook/report numbers that could not be cleanly rerun or traced to reliable logs

Metrics reported throughout the repo:

- `micro_f1`: entity-level `seqeval` F1
- `weighted_f1`: token-level weighted F1

Because `O` dominates the dataset, `weighted_f1` can look strong even when entity span quality is weaker. The repo therefore reports both metrics.

## Main Benchmark Reruns

| Group | System | micro_f1 | weighted_f1 | Source |
| --- | --- | ---: | ---: | --- |
| CRF baseline | CRF-basic | 0.734 | 0.857 | rerun |
| CRF baseline | CRF-rich | 0.802 | 0.904 | rerun |
| Architecture | System A: CRF + rich features | 0.802 | 0.904 | rerun |
| Architecture | System B: Linear-SVC | 0.623 | 0.880 | rerun |
| Architecture | System C: BiLSTM | 0.639 | 0.884 | rerun |
| Transformer baseline | BERT | 0.823 | 0.938 | rerun |
| Transformer baseline | RoBERTa | 0.875 | 0.948 | rerun |

## Optimizer Experiments Kept Separate

These are separate clean experiments, not extensions of the baseline table.

| Group | System | Optimizer | micro_f1 | weighted_f1 |
| --- | --- | --- | ---: | ---: |
| Transformer optimizer | BERT | AdamW | 0.846 | 0.941 |
| Transformer optimizer | BERT | Adafactor | 0.848 | 0.941 |
| Transformer optimizer | RoBERTa | AdamW | 0.878 | 0.948 |
| Transformer optimizer | RoBERTa | SGD | 0.036 | 0.237 |
| CRF optimizer | CRF rich | `lbfgs_default` | 0.802 | 0.904 |
| CRF optimizer | CRF rich | `pa` | 0.810 | 0.910 |

## Dataset Sensitivity Analysis

The repository also includes a decontaminated-train sensitivity check that removes:

- duplicate train rows
- exact train examples that also appear in validation or test

Summary:

| System | Original-split micro_f1 | Decontaminated micro_f1 | Delta |
| --- | ---: | ---: | ---: |
| CRF-rich | 0.8017 | 0.8020 | +0.0003 |
| RoBERTa baseline | 0.8754 | 0.8609 | -0.0145 |

This does not materially change the model ranking, but it is worth disclosing because the public dataset contains a small number of exact duplicate and overlap artefacts. See [`dataset_quality.md`](dataset_quality.md).

## Recommended Interpretation

- Best performance-oriented model: RoBERTa with AdamW in the optimizer comparison.
- Best classical baseline: CRF with rich features.
- Best lightweight/interpretable deployment option: CRF with rich features.
- Best transformer baseline: RoBERTa.
- Best practical speed/quality trade-off: CRF with rich features.

## Discarded Or Separated Legacy Claims

### Unsupported BERT `>0.90 F1`

This claim was removed from the maintained results narrative because the audited raw artefacts did not provide a clean, traceable basis for it, and the cleaned reruns do not reproduce that level.

### BERT Experiment Separation

The repo keeps these apart:

- BERT embeddings + FFNN feature extraction
- BERT token classification baseline
- BERT optimizer comparison

They are different experiment families and should not be merged into a single BERT headline number.

### Legacy Architecture Naming

The public repo corrects the old System B/System C confusion:

- System A = CRF + rich features
- System B = Linear-SVC
- System C = BiLSTM

### Legacy CRF Optimizer Interpretation

The old report narrative preferred L2SGD. The cleaned rerun table does not reproduce that ranking. The public repo therefore reports the rerun outputs directly and leaves the old table as legacy-only context.

### RoBERTa SGD

The old workflow appeared to risk optimizer-state contamination. In the cleaned repo, every optimizer run reinitializes from the pretrained checkpoint. Under that controlled rerun, RoBERTa + SGD performs very poorly, so the repo does not treat the legacy SGD result as reliable evidence.

For the underlying machine-readable summary, see [`../results/results_summary.csv`](../results/results_summary.csv).
