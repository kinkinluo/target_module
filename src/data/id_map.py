"""Utilities for handling protein ID mappings."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Optional

import pandas as pd


@dataclass(frozen=True)
class IDMapping:
    """Simple container for ENSP ⇄ UniProt ⇄ gene name mappings."""

    dataframe: pd.DataFrame
    from_col: str = "From"
    to_col: str = "Entry"
    name_col: str = "Entry Name"

    def to_dict(self) -> Dict[str, str]:
        return dict(zip(self.dataframe[self.from_col], self.dataframe[self.to_col], strict=False))

    def to_name_dict(self) -> Dict[str, str]:
        return dict(zip(self.dataframe[self.from_col], self.dataframe[self.name_col], strict=False))

    def entry_to_name_dict(self) -> Dict[str, str]:
        return dict(zip(self.dataframe[self.to_col], self.dataframe[self.name_col], strict=False))

def filter(self, ids: Iterable[str]) -> "IDMapping":
        ids_set = set(ids)
        filtered = self.dataframe[self.dataframe[self.from_col].isin(ids_set)].copy()
        return IDMapping(filtered, self.from_col, self.to_col, self.name_col)


def load_id_mapping(
    path: str | Path,
    from_col: str = "From",
    to_col: str = "Entry",
    name_col: str = "Entry Name",
    encoding: Optional[str] = None,
) -> IDMapping:
    """Load the CSV mapping exported by UniProt/STRING."""
    mapping_df = pd.read_csv(path, encoding=encoding)
    expected = {from_col, to_col, name_col}
    missing = expected.difference(mapping_df.columns)
    if missing:
        raise ValueError(f"Missing columns in mapping file: {missing}")
    mapping_df = mapping_df[[from_col, to_col, name_col]].dropna()
    return IDMapping(mapping_df, from_col, to_col, name_col)
