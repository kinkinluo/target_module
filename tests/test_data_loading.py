from pathlib import Path

import numpy as np

from src.data.dataset import load_protein_graph_dataset
from src.data.embeddings import fuse_embeddings, load_embedding_table
from src.data.graph import load_ppi_edges
from src.data.id_map import load_id_mapping


def _write_csv(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")


def test_id_mapping_and_ppi_loading(tmp_path):
    id_csv = "From,Entry,Entry Name\n9606.A,UA,GeneA\n9606.B,UB,GeneB\n"
    _write_csv(tmp_path / "id_mapping.csv", id_csv)

    ppi_content = "protein1 protein2 combined_score\n9606.A 9606.B 900\n"
    _write_csv(tmp_path / "ppi.txt", ppi_content)

    mapping = load_id_mapping(tmp_path / "id_mapping.csv").to_dict()
    edges = load_ppi_edges(tmp_path / "ppi.txt", mapping=mapping)
    assert edges.iloc[0]["source"] == "UA"
    assert edges.iloc[0]["target"] == "UB"
    assert edges.iloc[0]["weight"] == 900


def test_embedding_fusion(tmp_path):
    emb_a = "id,feat1,feat2\n9606.A,0.1,0.2\n9606.B,0.3,0.4\n"
    emb_b = "id,featX\n9606.A,1.0\n9606.B,2.0\n"
    _write_csv(tmp_path / "emb_a.csv", emb_a)
    _write_csv(tmp_path / "emb_b.csv", emb_b)

    table_a = load_embedding_table(tmp_path / "emb_a.csv", modality="seq", id_col="id")
    table_b = load_embedding_table(tmp_path / "emb_b.csv", modality="struct", id_col="id")
    fused = fuse_embeddings([table_a, table_b])

    assert list(fused.columns) == ["seq_feat1", "seq_feat2", "struct_featX"]
    np.testing.assert_allclose(fused.loc["9606.A"].to_numpy(), np.array([0.1, 0.2, 1.0]))


def test_full_dataset_loader(tmp_path):
    _write_csv(
        tmp_path / "id_mapping.csv",
        "From,Entry,Entry Name\n9606.A,UA,GeneA\n9606.B,UB,GeneB\n",
    )
    _write_csv(
        tmp_path / "emb.csv",
        "id,feat1,feat2\nUA,0.5,0.6\nUB,0.7,0.8\n",
    )
    _write_csv(
        tmp_path / "ppi.txt",
        "protein1 protein2 combined_score\n9606.A 9606.B 800\n",
    )

    dataset = load_protein_graph_dataset(
        id_mapping_path=tmp_path / "id_mapping.csv",
        embedding_paths={"seq": tmp_path / "emb.csv"},
        ppi_path=tmp_path / "ppi.txt",
        embedding_id_col="id",
        map_ppi_ids=True,
    )

    assert dataset.features.shape == (2, 2)
    assert dataset.display_ids == ["GeneA", "GeneB"]
    assert "seq" in dataset.modal_features
    assert dataset.modal_features["seq"].shape == (2, 2)
    assert dataset.edge_index.shape[1] == 1
    np.testing.assert_allclose(dataset.edge_weight, np.array([800], dtype=np.float32))
