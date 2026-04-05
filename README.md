# Pathway-Guided Target Module Discovery

This repository contains the codebase for KEGG pathway-guided target module discovery on protein interaction networks.
It includes:

- the original full-network training pipeline (`train_pathway_guided.py`, `run_pathway_training.py`)
- the benchmark script (`benchmark_methods.py`)
- the refactored package (`pathway_guided_refactor/`)
- case-study utilities with search-based `k` selection
- compact result summaries, figures, and the experiment record used to document the project

## What is included

- source code and runnable entry points
- lightweight config files with relative paths
- KEGG pathway gene sets
- reduced STRING graph (`data/9606.protein.links.v12.0.min700.txt`)
- ID mapping (`id_mapping.csv`)
- aligned index (`aligned_out/aligned_index.tsv`)
- PascalX supervision table (`outputs/gene_pascalx_physchem_new.csv`)
- selected summary results and figures

## What is intentionally excluded

The original working directory contained several GB of local artifacts. These are not published here:

- aligned embedding arrays (`aligned_out/*.npy`)
- the large full STRING edge file used for full-network training
- trained checkpoints and raw run outputs under `outputs/`
- temporary caches, notebook checkpoints, and unrelated legacy folders

## Repository layout

```text
.
├─ README.md
├─ requirements.txt
├─ configs/
├─ data/
├─ aligned_out/
├─ outputs/
├─ docs/
├─ results_summary/
├─ src/
├─ tests/
├─ train_pathway_guided.py
├─ run_pathway_training.py
├─ benchmark_methods.py
└─ pathway_guided_refactor/
```

## Environment

Recommended Python version: 3.10+

Install the core dependencies:

```bash
pip install -r requirements.txt
```

Optional benchmark dependencies:

```bash
pip install -r requirements-optional.txt
```

## Data setup

Before running the full pipeline, place the missing local data files into the expected locations:

- `aligned_out/sequence_aligned_512.npy`
- `aligned_out/struct_aligned_512.npy`
- `aligned_out/network_aligned_512.npy`
- optionally the large full-network STRING file if you want the original full-scale configuration

The public `configs/default.yaml` uses the lighter `min700` PPI file and relative paths so the project layout is GitHub-friendly.

## Script roles

- `train_pathway_guided.py`: core implementation entry point. Use this when you want the basic train-and-discover flow with fewer side effects. It loads data, trains the pathway-guided model, runs module discovery, and writes `modules.tsv`.
- `run_pathway_training.py`: monitored experiment runner. Use this for full experiments when you want training history, curves, checkpoints, best-model selection, and final module export under `outputs/pathway_guided/`.
- In practice: if you only want the method to run once, start with `train_pathway_guided.py`; if you want a reproducible experiment run, start with `run_pathway_training.py`.

## Main commands

Full-network training (original script):

```bash
python run_pathway_training.py
```

Refactored training entry point:

```bash
python pathway_guided_refactor/cli.py \
  --config-path configs/default.yaml \
  --pathway-dir data/pathway_genes \
  --pascalx-path outputs/gene_pascalx_physchem_new.csv \
  --output-dir outputs/pathway_guided_refactor \
  --device cuda
```

Benchmark:

```bash
python benchmark_methods.py
```

Case study:

```bash
python pathway_guided_refactor/case_study/run_case_study.py \
  --case-dir pathway_guided_refactor/case_study \
  --output-root outputs/case_study_runs \
  --device cuda
```

Search-based `k` selection for case studies:

```bash
python pathway_guided_refactor/case_study/search_k_and_run.py \
  --case-names 446_504,446_OCE,MS,OCE,446_protein \
  --output-root outputs/case_study_k_search \
  --device cuda
```

## Documentation and summaries

- framework note: `docs/pathway_guided_framework.md`
- experiment record: `docs/experiment_record.md`
- benchmark summary: `results_summary/benchmark/results.csv`
- ablation summary: `results_summary/ablation/ablation_summary_seed42.tsv`
- case-study summaries: `results_summary/case_study/`

## Minimal test suite

```bash
pytest tests/test_data_loading.py tests/test_fusion.py
```
# target_module
