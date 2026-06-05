# Repository Audit

## Scope

The project was recovered from a local raw artefact folder into a separate clean public repository workspace.

The raw artefact folder was treated as read-only during cleanup.

## Raw Folder Inventory

Top-level raw artefacts found during audit included duplicate notebook variants, one distinct architecture notebook, report PDFs, an error-analysis CSV, a small auxiliary CSV, a zip archive, and OS metadata junk.

Duplicate findings:

- The five `main*.ipynb` files are byte-identical duplicates.
- Two report PDF variants were byte-identical duplicates.
- `._main (1)2.ipynb` is Mac metadata junk and has no project value.

Notebook finding:

- One notebook variant was the distinct architecture-comparison notebook.

## What Was Kept

- Clean Python modules under `src/biomed_ner/`
- CLI experiment scripts under `scripts/`
- Script-generated rerun tables under `results/`
- Public-facing documentation under `docs/`
- Optional Gradio demo scaffold under `app/gradio_app.py`

## What Was Excluded From The Public Repo

- Raw notebooks in the maintained workflow
- Duplicate notebooks
- Raw report PDFs in the public root
- Raw coursework/instruction PDF
- Raw zip archive
- Submission metadata, student identifiers, URNs, and coursework wording
- Hardcoded Google Drive or Colab paths
- Dataset files
- Trained model binaries and transformer checkpoints
- Unsupported or untraceable legacy result claims

## Semantic Corrections Applied

Correct label meanings:

- `B-AC`: abbreviation or acronym token
- `B-LF`: beginning of long form
- `I-LF`: continuation of long form
- `O`: outside any entity span

Incorrect legacy interpretations such as drug/brand/active-compound labels were removed from the maintained repo.

## Reporting Corrections Applied

- The unsupported legacy claim that BERT achieved `>0.90 F1` was discarded and is not used in the README or main result tables.
- BERT experiments are kept separate:
  - BERT embeddings + FFNN feature extraction
  - BERT token classification baseline
  - BERT optimizer comparison
- Architecture naming is corrected:
  - System A = CRF + rich features
  - System B = Linear-SVC
  - System C = BiLSTM
- Error analysis uses biomedical abbreviation labels and a corrected taxonomy.
- No single contradictory “best model” claim is made.
- Legacy RoBERTa SGD reporting was treated as unreliable because the old workflow appeared to continue from a prior AdamW run. The cleaned optimizer script reinitializes from pretrained weights for every run.

## Rerun Status

New script-based reruns completed:

- dataset analysis
- CRF basic and rich baselines
- architecture comparison
- CRF optimizer comparison
- transformer baselines for BERT and RoBERTa
- transformer optimizer comparison for BERT and RoBERTa
- rerun-based error analysis from generated prediction CSVs

Legacy-only or audit-only items:

- BERT embeddings + FFNN feature extraction result from the old project
- raw report tables not backed by a rerun or clean log
- the discarded `BERT > 0.90 F1` claim

## Reproducibility Environment

Verified local hardware used for reruns:

- GPU: `NVIDIA GeForce RTX 4070 Laptop GPU`
- VRAM: `8188 MiB`
- Driver: `610.47`
- PyTorch: `2.5.1+cu121`
- `torch.cuda.is_available()`: `True`
- CUDA runtime reported by PyTorch: `12.1`

See [`docs/reproducibility.md`](docs/reproducibility.md) for full commands and environment details.

## Outcome

The public repo now uses rerun-generated CSV outputs as the main source of truth. Legacy report numbers are retained only as transparent historical context in [`docs/legacy_results.md`](docs/legacy_results.md), not as the headline benchmark.
