# Error Analysis

Source: rerun-generated prediction CSVs.

This repo uses the corrected biomedical abbreviation taxonomy:

- missed long-form starts: `B-LF -> O`
- missed long-form continuations: `I-LF -> O`
- false long-form continuations: `O -> I-LF`
- missed abbreviations: `B-AC -> O`
- false abbreviation predictions: `O -> B-AC`
- boundary errors: `B-LF <-> I-LF`
- wrong entity-type confusions: `B-AC <-> B-LF/I-LF`

## Headline Findings

- Long-form continuation errors are the dominant failure mode for every system family.
- Stronger transformer models reduce missed long-form continuations sharply, but they still over-predict `I-LF` on some outside tokens.
- Wrong entity-type confusions are uncommon compared with entity-versus-outside mistakes.
- Boundary mistakes (`B-LF <-> I-LF`) remain visible even in the best systems, but at much smaller counts than `entity <-> O` confusions.

## Snapshot By System

| System | Top error 1 | Top error 2 | Top error 3 |
| --- | --- | --- | --- |
| CRF-basic | `O -> I-LF` (427) | `I-LF -> O` (394) | `B-LF -> O` (202) |
| CRF-rich | `I-LF -> O` (285) | `O -> I-LF` (207) | `B-LF -> O` (128) |
| Linear-SVC | `I-LF -> O` (321) | `O -> I-LF` (318) | `B-LF -> O` (165) |
| BiLSTM | `O -> I-LF` (267) | `B-AC -> O` (250) | `I-LF -> O` (221) |
| BERT | `O -> I-LF` (228) | `O -> B-AC` (137) | `I-LF -> O` (69) |
| RoBERTa | `O -> I-LF` (222) | `O -> B-AC` (121) | `B-AC -> O` (41) |

## Interpretation

- CRF-rich markedly reduces long-form boundary mistakes compared with CRF-basic.
- The BiLSTM baseline is relatively weak on abbreviations, with many `B-AC -> O` misses.
- BERT and RoBERTa are much better at recovering abbreviations and long-form starts than the classical baselines.
- Even the best transformer runs still produce a non-trivial number of false `I-LF` predictions, suggesting that long-form continuation spans remain the hardest structure to model cleanly.

Machine-readable outputs:

- [`../results/error_analysis_summary.csv`](../results/error_analysis_summary.csv)
- [`../results/error_confusion_pairs.csv`](../results/error_confusion_pairs.csv)
