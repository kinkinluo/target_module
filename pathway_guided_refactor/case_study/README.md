# Case Study Inputs

This directory keeps the reusable case-study scripts and a small set of example input tables.

Input format:
- first column: gene symbol
- second column: UniProt accession

Main entry points:
- `run_case_study.py`: run pretrained inference and/or scratch training on induced subgraphs
- `search_k_and_run.py`: search case-specific `k` on pretrained embeddings, then run the final partitioning
