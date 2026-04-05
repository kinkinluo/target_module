from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
import torch


class PathwayDatabase:
    """Utility for loading and querying KEGG pathway membership."""

    def __init__(self, pathway_dir: Path):
        self.pathway_dir = Path(pathway_dir)
        self.pathways: Dict[str, Set[str]] = {}
        self.gene_to_pathways: Dict[str, List[str]] = {}
        self.pathway_list: List[str] = []
        self._load()

    def _load(self) -> None:
        if not self.pathway_dir.exists():
            raise FileNotFoundError(f"Pathway directory not found: {self.pathway_dir}")

        for filepath in sorted(self.pathway_dir.glob("*.txt")):
            pathway_id = filepath.stem
            genes: Set[str] = set()
            with open(filepath) as f:
                for line in f:
                    gene = line.strip().upper()
                    if not gene:
                        continue
                    genes.add(gene)
                    self.gene_to_pathways.setdefault(gene, []).append(pathway_id)
            if genes:
                self.pathways[pathway_id] = genes
                self.pathway_list.append(pathway_id)

        print(f"[PathwayDB] Loaded {len(self.pathways)} pathways, "
              f"{len(self.gene_to_pathways)} unique genes")

    def get_positive_pairs(
        self,
        gene_list: List[str],
        max_pairs_per_pathway: int = 100,
        seed: int = 42,
    ) -> List[Tuple[int, int]]:
        """Return index pairs of genes that co-occur in the same pathway."""
        rng = random.Random(seed)
        gene_to_idx = {g.upper(): i for i, g in enumerate(gene_list)}
        pairs: List[Tuple[int, int]] = []

        for pathway_id, members in self.pathways.items():
            valid_genes = [g for g in members if g in gene_to_idx]
            if len(valid_genes) < 2:
                continue

            pathway_pairs: List[Tuple[int, int]] = []
            for i, g1 in enumerate(valid_genes):
                for g2 in valid_genes[i + 1 :]:
                    pathway_pairs.append((gene_to_idx[g1], gene_to_idx[g2]))

            if len(pathway_pairs) > max_pairs_per_pathway:
                pathway_pairs = rng.sample(pathway_pairs, max_pairs_per_pathway)

            pairs.extend(pathway_pairs)

        print(f"[PathwayDB] Positive pairs: {len(pairs)}")
        return pairs

    def get_membership_matrix(self, gene_list: List[str]) -> torch.Tensor:
        """Return [N, P] membership tensor."""
        N = len(gene_list)
        P = len(self.pathway_list)
        matrix = torch.zeros(N, P)

        pathway_index = {pid: i for i, pid in enumerate(self.pathway_list)}
        for i, gene in enumerate(gene_list):
            gene_upper = gene.upper()
            for pathway_id in self.gene_to_pathways.get(gene_upper, []):
                j = pathway_index.get(pathway_id)
                if j is not None:
                    matrix[i, j] = 1.0

        coverage = (matrix.sum(dim=1) > 0).float().mean()
        print(f"[PathwayDB] Coverage: {coverage:.2%} genes annotated")
        return matrix


def load_pascalx_scores(filepath: Path, gene_list: List[str]) -> torch.Tensor:
    """Load PascalX scores and align to provided gene list."""
    df = pd.read_csv(filepath)
    if "Gene" not in df.columns:
        df = df.rename(columns={"Entry Name": "Gene"})

    gene_to_score: Dict[str, float] = {}
    for _, row in df.iterrows():
        gene = str(row["Gene"]).strip().upper()
        pval = row.get("Community_Pvalue")
        if gene and not pd.isna(pval) and float(pval) > 0:
            gene_to_score[gene] = -np.log10(float(pval))

    scores = torch.tensor(
        [gene_to_score.get(g.upper(), 0.0) for g in gene_list],
        dtype=torch.float32,
    )

    if scores.max() > 0:
        scores = scores / scores.max() * 10.0

    coverage = (scores > 0).float().mean()
    print(f"[PascalX] min={scores.min():.2f} max={scores.max():.2f} "
          f"mean={scores.mean():.2f} coverage={coverage:.2%}")
    return scores
