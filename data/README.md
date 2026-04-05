# Data Notes

Included in this repository:
- `pathway_genes/`: KEGG pathway gene sets used by the pathway-guided model.
- `9606.protein.links.v12.0.min700.txt`: reduced STRING PPI edge file used for lighter public runs.

Not included due to size or local-data constraints:
- full STRING edge file used in the full-scale experiments (`9606.protein.links.v12.0 (1).txt`)
- other private/local data artifacts

If you want to reproduce the full-network experiments, place the full STRING file here and update
`configs/full_network.local.example.yaml` or your local copy of `configs/default.yaml`.
