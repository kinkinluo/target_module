"""Loading and fusion utilities for multi-modal protein embeddings."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class EmbeddingTable:
    data: pd.DataFrame
    modality: str

    def rename_with_prefix(self) -> pd.DataFrame:
        prefixes = {col: f"{self.modality}_{col}" for col in self.data.columns}
        return self.data.rename(columns=prefixes)


def load_embedding_table(
    path: str | Path,
    modality: str,
    id_col: int | str = 0,
    sep: Optional[str] = None,
    header: int | None = 0,
    encoding: Optional[str] = None,
    index_override: Optional[Sequence[str]] = None,
) -> EmbeddingTable:
    """Read embeddings from CSV/TSV or numpy files."""
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix in {".npy", ".npz"}:
        array = np.load(path)
        if isinstance(array, np.lib.npyio.NpzFile):
            raise ValueError("NPZ with multiple arrays unsupported without explicit key.")
        df = pd.DataFrame(array)
        if index_override is not None:
            if len(index_override) != len(df):
                raise ValueError(
                    f"index_override length {len(index_override)} does not match rows {len(df)} for {path}"
                )
            df.index = index_override
        else:
            df.index = range(len(df))
    else:
        df = pd.read_csv(path, sep=sep, header=header, encoding=encoding)
        if isinstance(id_col, int):
            index_col = df.columns[id_col]
        else:
            index_col = id_col
        if index_col not in df.columns:
            raise ValueError(f"ID column {index_col} missing in {path}")
        df = df.set_index(index_col)
        if index_override is not None:
            if len(index_override) != len(df):
                raise ValueError(
                    f"index_override length {len(index_override)} does not match rows {len(df)} for {path}"
                )
            df.index = index_override

    numeric_df = df.select_dtypes(include=["number"])
    if numeric_df.shape[1] != df.shape[1]:
        raise ValueError(f"Non-numeric columns present in embedding file {path}")
    return EmbeddingTable(numeric_df, modality)


def fuse_embeddings(
    tables: Iterable[EmbeddingTable],
    join: str = "inner",
    fill_value: Optional[float] = None,
) -> pd.DataFrame:
    """Merge embeddings across modalities using the specified join strategy."""
    fused: Optional[pd.DataFrame] = None
    for table in tables:
        prefixed = table.rename_with_prefix()
        if fused is None:
            fused = prefixed
        else:
            fused = fused.join(prefixed, how=join)
    if fused is None:
        raise ValueError("No embeddings provided for fusion.")
    if fill_value is not None:
        fused = fused.fillna(fill_value)
    return fused.sort_index()


def select_embeddings(fused: pd.DataFrame, ids: Iterable[str]) -> pd.DataFrame:
    """Pick a subset of rows from the fused table."""
    ids = list(ids)
    missing = [pid for pid in ids if pid not in fused.index]
    if missing:
        raise KeyError(f"Missing embeddings for IDs: {missing[:5]}{'...' if len(missing) > 5 else ''}")
    return fused.loc[ids]
