#!/usr/bin/env python3
"""
Module Detection Methods Benchmark
===================================

比较多种模块划分方法：
1. Pathway-Guided GNN (本方法)
2. Louvain (Modularity Optimization)
3. Leiden (Improved Modularity)
4. Spectral Clustering (Kernel-based)
5. Label Propagation (Local Method)
6. Infomap (Random Walk)
7. Walktrap (Random Walk)
8. MCL (Markov Clustering)
9. K-Means on graph embeddings
10. Node2Vec + KMeans (Random Walk Embedding)
11. Ensemble Method

运行方式:
    python benchmark_methods.py

输出:
    - outputs/benchmark/results.csv
    - outputs/benchmark/comparison_*.png
"""

import os
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Tuple, Any
from collections import defaultdict
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import sparse
from scipy.stats import pearsonr
from sklearn.cluster import KMeans, SpectralClustering
from sklearn.decomposition import TruncatedSVD

warnings.filterwarnings('ignore')

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent))

from train_pathway_guided import PathwayDatabase, load_pascalx_scores
from src.data.dataset import load_protein_graph_dataset
from src.utils.config import load_config

# 尝试导入可选依赖
try:
    import igraph as ig
    HAS_IGRAPH = True
except ImportError:
    HAS_IGRAPH = False
    print("Warning: igraph not found. Install with: pip install python-igraph")

try:
    import leidenalg
    HAS_LEIDEN = True
except ImportError:
    HAS_LEIDEN = False

# node2vec相关依赖
try:
    from node2vec import Node2Vec
    import networkx as nx
    HAS_NODE2VEC = True
except ImportError:
    HAS_NODE2VEC = False
    print("Warning: node2vec/networkx not found. Install with: pip install node2vec networkx")


# =============================================================================
# 评估指标
# =============================================================================

class ModuleEvaluator:
    """模块评估器"""

    def __init__(
        self,
        gene_list: List[str],
        pascalx_scores: np.ndarray,
        pathway_db: PathwayDatabase,
        edge_index: np.ndarray,
    ):
        self.gene_list = gene_list
        self.pascalx_scores = pascalx_scores
        self.pathway_db = pathway_db
        self.num_nodes = len(gene_list)

        # 构建邻接矩阵
        self.adj_matrix = sparse.coo_matrix(
            (np.ones(edge_index.shape[1]), (edge_index[0], edge_index[1])),
            shape=(self.num_nodes, self.num_nodes)
        ).tocsr()

    def evaluate(self, labels: np.ndarray, method_name: str) -> Dict[str, float]:
        """评估聚类结果"""
        results = {'method': method_name}

        unique_labels = np.unique(labels[labels >= 0])
        results['num_modules'] = len(unique_labels)

        if len(unique_labels) == 0:
            return results

        # 模块统计
        module_sizes = []
        module_scores = []
        module_enrichments = []
        module_conductances = []

        for label in unique_labels:
            mask = labels == label
            size = mask.sum()

            if size < 3 or size > 500:
                continue

            module_sizes.append(size)

            # PascalX分数
            scores = self.pascalx_scores[mask]
            valid_scores = scores[scores > 0]
            if len(valid_scores) > 0:
                module_scores.append((np.mean(valid_scores), size))

            # Pathway富集
            genes = [self.gene_list[i] for i in np.where(mask)[0]]
            enrichment = self._compute_pathway_enrichment(genes)
            module_enrichments.append(enrichment)

            # Conductance
            conductance = self._compute_conductance(mask)
            module_conductances.append(conductance)

        if not module_sizes:
            return results

        results['num_valid_modules'] = len(module_sizes)
        results['avg_module_size'] = np.mean(module_sizes)
        results['std_module_size'] = np.std(module_sizes)

        # PascalX指标
        if module_scores:
            all_scores = [s for s, _ in module_scores]
            results['avg_pascalx'] = np.mean(all_scores)
            sorted_scores = sorted(module_scores, key=lambda x: -x[0])[:10]
            results['top10_pascalx'] = np.mean([s for s, _ in sorted_scores])
            total_size = sum(sz for _, sz in module_scores)
            results['weighted_pascalx'] = sum(s * sz for s, sz in module_scores) / total_size

        # Pathway富集
        results['avg_pathway_enrichment'] = np.mean(module_enrichments)
        results['max_pathway_enrichment'] = np.max(module_enrichments)

        # Conductance
        results['avg_conductance'] = np.mean(module_conductances)

        # 覆盖率
        results['coverage'] = sum(module_sizes) / self.num_nodes

        return results

    def _compute_pathway_enrichment(self, genes: List[str]) -> float:
        """计算模块的pathway富集度"""
        gene_set = set(g.upper() for g in genes)
        max_overlap = 0.0

        for pathway_genes in self.pathway_db.pathways.values():
            if len(pathway_genes) < 5:
                continue
            overlap = len(gene_set & pathway_genes)
            if overlap > 0:
                ratio = overlap / min(len(gene_set), len(pathway_genes))
                max_overlap = max(max_overlap, ratio)

        return max_overlap

    def _compute_conductance(self, mask: np.ndarray) -> float:
        """计算模块的电导率"""
        internal = self.adj_matrix[mask][:, mask].sum()
        total = self.adj_matrix[mask].sum()
        if total == 0:
            return 1.0
        return (total - internal) / total


# =============================================================================
# 模块划分方法
# =============================================================================

def run_louvain(adj_matrix: sparse.csr_matrix, **kwargs) -> np.ndarray:
    """Louvain算法 (Modularity Optimization)"""
    if not HAS_IGRAPH:
        return None

    rows, cols = adj_matrix.nonzero()
    edges = list(zip(rows.tolist(), cols.tolist()))
    g = ig.Graph(n=adj_matrix.shape[0], edges=edges, directed=False)
    g.simplify()

    partition = g.community_multilevel()
    return np.array(partition.membership)


def run_leiden(adj_matrix: sparse.csr_matrix, **kwargs) -> np.ndarray:
    """Leiden算法 (Improved Modularity)"""
    if not HAS_IGRAPH or not HAS_LEIDEN:
        return None

    rows, cols = adj_matrix.nonzero()
    edges = list(zip(rows.tolist(), cols.tolist()))
    g = ig.Graph(n=adj_matrix.shape[0], edges=edges, directed=False)
    g.simplify()

    partition = leidenalg.find_partition(g, leidenalg.ModularityVertexPartition)
    return np.array(partition.membership)


def run_infomap(adj_matrix: sparse.csr_matrix, **kwargs) -> np.ndarray:
    """Infomap算法 (Random Walk)"""
    if not HAS_IGRAPH:
        return None

    rows, cols = adj_matrix.nonzero()
    edges = list(zip(rows.tolist(), cols.tolist()))
    g = ig.Graph(n=adj_matrix.shape[0], edges=edges, directed=False)
    g.simplify()

    partition = g.community_infomap()
    return np.array(partition.membership)


def run_walktrap(adj_matrix: sparse.csr_matrix, **kwargs) -> np.ndarray:
    """Walktrap算法 (Random Walk)"""
    if not HAS_IGRAPH:
        return None

    rows, cols = adj_matrix.nonzero()
    edges = list(zip(rows.tolist(), cols.tolist()))
    g = ig.Graph(n=adj_matrix.shape[0], edges=edges, directed=False)
    g.simplify()

    dendrogram = g.community_walktrap(steps=4)
    partition = dendrogram.as_clustering()
    return np.array(partition.membership)


def run_label_propagation(adj_matrix: sparse.csr_matrix, **kwargs) -> np.ndarray:
    """Label Propagation (Local Method)"""
    if not HAS_IGRAPH:
        return None

    rows, cols = adj_matrix.nonzero()
    edges = list(zip(rows.tolist(), cols.tolist()))
    g = ig.Graph(n=adj_matrix.shape[0], edges=edges, directed=False)
    g.simplify()

    partition = g.community_label_propagation()
    return np.array(partition.membership)


def run_spectral_clustering(adj_matrix: sparse.csr_matrix, n_clusters: int = 200, **kwargs) -> np.ndarray:
    """Spectral Clustering (Kernel-based)"""
    n = adj_matrix.shape[0]

    # 使用SVD近似
    degrees = np.array(adj_matrix.sum(axis=1)).flatten()
    D_inv_sqrt = sparse.diags(1.0 / np.sqrt(degrees + 1e-10))
    L_norm = sparse.eye(n) - D_inv_sqrt @ adj_matrix @ D_inv_sqrt

    svd = TruncatedSVD(n_components=min(100, n_clusters), random_state=42)
    U = svd.fit_transform(L_norm)

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=3)
    return kmeans.fit_predict(U)


def run_svd_kmeans(adj_matrix: sparse.csr_matrix, n_clusters: int = 200, **kwargs) -> np.ndarray:
    """SVD + K-Means (Embedding-based)"""
    svd = TruncatedSVD(n_components=64, random_state=42)
    embeddings = svd.fit_transform(adj_matrix)

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=3)
    return kmeans.fit_predict(embeddings)


def run_node2vec(
    adj_matrix: sparse.csr_matrix,
    n_clusters: int = 200,
    embedding_dim: int = 128,
    walk_length: int = 80,
    num_walks: int = 10,
    p: float = 1.0,
    q: float = 1.0,
    workers: int = 4,
    **kwargs
) -> np.ndarray:
    """Node2Vec嵌入 + KMeans聚类"""
    if not HAS_NODE2VEC:
        return None

    # 构建NetworkX图
    rows, cols = adj_matrix.nonzero()
    G = nx.Graph()
    G.add_nodes_from(range(adj_matrix.shape[0]))
    G.add_edges_from(zip(rows.tolist(), cols.tolist()))

    node2vec = Node2Vec(
        G,
        dimensions=embedding_dim,
        walk_length=walk_length,
        num_walks=num_walks,
        p=p,
        q=q,
        workers=workers,
        quiet=True,
    )
    model = node2vec.fit(window=10, min_count=1, batch_words=4)

    # 提取节点嵌入（Node2Vec将节点保存为字符串键）
    embeddings = np.zeros((adj_matrix.shape[0], embedding_dim))
    for i in range(adj_matrix.shape[0]):
        key = str(i)
        if key in model.wv:
            embeddings[i] = model.wv[key]

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=3)
    return kmeans.fit_predict(embeddings)


def run_ensemble(adj_matrix: sparse.csr_matrix, **kwargs) -> np.ndarray:
    """Ensemble Method"""
    all_labels = []

    methods = [
        ('louvain', run_louvain),
        ('label_prop', run_label_propagation),
        ('infomap', run_infomap),
    ]

    for name, method in methods:
        try:
            labels = method(adj_matrix)
            if labels is not None:
                all_labels.append(labels)
        except:
            pass

    if not all_labels:
        return None

    # 共现矩阵
    n = adj_matrix.shape[0]
    cooccurrence = np.zeros((n, n))

    for labels in all_labels:
        for i in range(n):
            same_cluster = labels == labels[i]
            cooccurrence[i, same_cluster] += 1

    cooccurrence /= len(all_labels)

    # 对共现矩阵聚类
    svd = TruncatedSVD(n_components=64, random_state=42)
    embeddings = svd.fit_transform(cooccurrence)

    kmeans = KMeans(n_clusters=200, random_state=42, n_init=3)
    return kmeans.fit_predict(embeddings)


# =============================================================================
# 可视化
# =============================================================================

def plot_comparison(results_df: pd.DataFrame, output_dir: Path):
    """绘制比较图表"""
    plt.style.use('seaborn-v0_8-whitegrid')

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    methods = results_df['method'].tolist()
    colors = sns.color_palette("husl", len(methods))

    # 1. PascalX分数比较
    ax1 = axes[0, 0]
    metrics = ['avg_pascalx', 'top10_pascalx']
    x = np.arange(len(methods))
    width = 0.35

    for i, metric in enumerate(metrics):
        if metric in results_df.columns:
            values = results_df[metric].fillna(0).values
            ax1.bar(x + i * width, values, width, label=metric.replace('_', ' ').title())

    ax1.set_ylabel('PascalX Score', fontsize=12)
    ax1.set_title('Disease Relevance (PascalX Scores)', fontsize=14, fontweight='bold')
    ax1.set_xticks(x + width / 2)
    ax1.set_xticklabels(methods, rotation=45, ha='right', fontsize=10)
    ax1.legend(fontsize=10)
    ax1.grid(axis='y', alpha=0.3)

    # 2. Pathway富集度
    ax2 = axes[0, 1]
    if 'avg_pathway_enrichment' in results_df.columns:
        values = results_df['avg_pathway_enrichment'].fillna(0).values
        bars = ax2.bar(methods, values, color=colors)
        ax2.set_ylabel('Enrichment Score', fontsize=12)
        ax2.set_title('Pathway Enrichment', fontsize=14, fontweight='bold')
        ax2.set_xticklabels(methods, rotation=45, ha='right', fontsize=10)
        for bar, val in zip(bars, values):
            if val > 0:
                ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f'{val:.2f}', ha='center', va='bottom', fontsize=9)
    ax2.grid(axis='y', alpha=0.3)

    # 3. 模块数量
    ax3 = axes[0, 2]
    if 'num_valid_modules' in results_df.columns:
        values = results_df['num_valid_modules'].fillna(0).values
        bars = ax3.bar(methods, values, color=colors)
        ax3.set_ylabel('Number of Modules', fontsize=12)
        ax3.set_title('Valid Modules Count', fontsize=14, fontweight='bold')
        ax3.set_xticklabels(methods, rotation=45, ha='right', fontsize=10)
    ax3.grid(axis='y', alpha=0.3)

    # 4. 模块大小分布
    ax4 = axes[1, 0]
    if 'avg_module_size' in results_df.columns:
        avg_sizes = results_df['avg_module_size'].fillna(0).values
        std_sizes = results_df['std_module_size'].fillna(0).values
        bars = ax4.bar(methods, avg_sizes, yerr=std_sizes, capsize=5, color=colors)
        ax4.set_ylabel('Module Size', fontsize=12)
        ax4.set_title('Average Module Size (±std)', fontsize=14, fontweight='bold')
        ax4.set_xticklabels(methods, rotation=45, ha='right', fontsize=10)
    ax4.grid(axis='y', alpha=0.3)

    # 5. Conductance
    ax5 = axes[1, 1]
    if 'avg_conductance' in results_df.columns:
        values = results_df['avg_conductance'].fillna(1).values
        bars = ax5.bar(methods, values, color=colors)
        ax5.set_ylabel('Conductance (lower is better)', fontsize=12)
        ax5.set_title('Module Conductance', fontsize=14, fontweight='bold')
        ax5.set_xticklabels(methods, rotation=45, ha='right', fontsize=10)
    ax5.grid(axis='y', alpha=0.3)

    # 6. 综合比较
    ax6 = axes[1, 2]
    radar_metrics = ['avg_pascalx', 'avg_pathway_enrichment', 'coverage']
    radar_metrics = [m for m in radar_metrics if m in results_df.columns]

    if radar_metrics:
        normalized = results_df[radar_metrics].copy()
        for col in radar_metrics:
            max_val = normalized[col].max()
            if max_val > 0:
                normalized[col] = normalized[col] / max_val

        x = np.arange(len(radar_metrics))
        width = 0.8 / len(methods)

        for i, (method, row) in enumerate(zip(methods, normalized.values)):
            ax6.bar(x + i * width, row, width, label=method, alpha=0.8)

        ax6.set_ylabel('Normalized Score', fontsize=12)
        ax6.set_title('Overall Comparison (Normalized)', fontsize=14, fontweight='bold')
        ax6.set_xticks(x + width * len(methods) / 2)
        ax6.set_xticklabels([m.replace('_', '\n') for m in radar_metrics], fontsize=10)
        ax6.legend(loc='upper right', fontsize=8, ncol=2)
    ax6.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / 'comparison_metrics.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_dir / 'comparison_metrics.png'}")


def plot_ranking(results_df: pd.DataFrame, output_dir: Path):
    """绘制方法排名图"""
    score_cols = ['avg_pascalx', 'top10_pascalx', 'avg_pathway_enrichment']
    score_cols = [c for c in score_cols if c in results_df.columns]

    rankings = pd.DataFrame()
    rankings['method'] = results_df['method']

    for col in score_cols:
        rankings[col + '_rank'] = results_df[col].rank(ascending=False)

    rank_cols = [c for c in rankings.columns if c.endswith('_rank')]
    rankings['avg_rank'] = rankings[rank_cols].mean(axis=1)
    rankings = rankings.sort_values('avg_rank')

    fig, ax = plt.subplots(figsize=(12, 6))
    colors = sns.color_palette("RdYlGn_r", len(rankings))
    bars = ax.barh(rankings['method'], rankings['avg_rank'], color=colors)

    ax.set_xlabel('Average Rank (lower is better)', fontsize=12)
    ax.set_title('Method Ranking', fontsize=14, fontweight='bold')
    ax.invert_yaxis()

    for bar, rank in zip(bars, rankings['avg_rank']):
        ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2,
                f'{rank:.1f}', va='center', fontsize=10)

    plt.tight_layout()
    plt.savefig(output_dir / 'method_ranking.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_dir / 'method_ranking.png'}")

    return rankings


def plot_summary_table(results_df: pd.DataFrame, output_dir: Path):
    """绘制结果汇总表格"""
    display_cols = ['method', 'num_valid_modules', 'avg_module_size',
                    'avg_pascalx', 'top10_pascalx', 'avg_pathway_enrichment', 'avg_conductance']
    display_cols = [c for c in display_cols if c in results_df.columns]

    display_df = results_df[display_cols].copy()

    col_names = {
        'method': 'Method',
        'num_valid_modules': '# Modules',
        'avg_module_size': 'Avg Size',
        'avg_pascalx': 'Avg PascalX',
        'top10_pascalx': 'Top10 PascalX',
        'avg_pathway_enrichment': 'Pathway Enrich',
        'avg_conductance': 'Conductance'
    }
    display_df = display_df.rename(columns=col_names)

    for col in display_df.columns:
        if col not in ['Method', '# Modules']:
            display_df[col] = display_df[col].apply(lambda x: f'{x:.3f}' if pd.notna(x) else '-')

    fig, ax = plt.subplots(figsize=(14, len(display_df) * 0.6 + 2))
    ax.axis('off')

    table = ax.table(
        cellText=display_df.values,
        colLabels=display_df.columns,
        cellLoc='center',
        loc='center',
        colColours=['#4472C4'] * len(display_df.columns),
    )

    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.2, 2.0)

    for i in range(len(display_df.columns)):
        table[(0, i)].set_text_props(color='white', fontweight='bold')

    plt.title('Benchmark Results Summary', fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(output_dir / 'results_table.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_dir / 'results_table.png'}")


# =============================================================================
# 主函数
# =============================================================================

def main():
    """运行benchmark"""
    output_dir = Path("outputs/benchmark")
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("Module Detection Methods Benchmark")
    print("=" * 80)

    # 1. 加载数据
    print("\n[1/4] Loading data...")
    cfg = load_config(Path("configs/default.yaml"))

    dataset = load_protein_graph_dataset(
        id_mapping_path=cfg["data"].get("id_mapping"),
        embedding_paths=cfg["data"].get("embeddings", {}),
        ppi_path=cfg["data"]["ppi_edges"],
        min_score=cfg["data"].get("min_score"),
        aligned_index_config=cfg["data"].get("aligned_index"),
    )

    gene_list = dataset.display_ids
    edge_index = dataset.edge_index
    num_nodes = len(gene_list)

    print(f"  Nodes: {num_nodes:,}")
    print(f"  Edges: {edge_index.shape[1]:,}")

    adj_matrix = sparse.coo_matrix(
        (np.ones(edge_index.shape[1]), (edge_index[0], edge_index[1])),
        shape=(num_nodes, num_nodes)
    ).tocsr()

    pathway_db = PathwayDatabase(Path("data/pathway_genes"))
    print(f"  Pathways: {len(pathway_db.pathways)}")

    pascalx_scores = load_pascalx_scores(
        Path("outputs/gene_pascalx_physchem_new.csv"), gene_list
    ).numpy()
    print(f"  PascalX coverage: {(pascalx_scores > 0).sum() / len(pascalx_scores):.2%}")

    # 2. 运行各方法
    print("\n[2/4] Running clustering methods...")
    evaluator = ModuleEvaluator(gene_list, pascalx_scores, pathway_db, edge_index)

    methods = [
        ("Louvain", run_louvain, {}),
        ("Leiden", run_leiden, {}),
        ("Infomap", run_infomap, {}),
        ("Walktrap", run_walktrap, {}),
        ("LabelProp", run_label_propagation, {}),
        ("Spectral", run_spectral_clustering, {"n_clusters": 200}),
        ("SVD+KMeans", run_svd_kmeans, {"n_clusters": 200}),
        ("Node2Vec", run_node2vec, {"n_clusters": 200}),
        ("Ensemble", run_ensemble, {}),
    ]

    results = []

    for name, method, kwargs in methods:
        print(f"\n  Running {name}...", end=" ", flush=True)
        try:
            start_time = time.time()
            labels = method(adj_matrix, **kwargs)
            elapsed = time.time() - start_time

            if labels is None:
                print("SKIPPED")
                continue

            print(f"done ({elapsed:.1f}s)")

            metrics = evaluator.evaluate(labels, name)
            metrics['time'] = elapsed
            results.append(metrics)

            print(f"    Modules: {metrics.get('num_valid_modules', 0)}, "
                  f"PascalX: {metrics.get('avg_pascalx', 0):.3f}, "
                  f"Enrichment: {metrics.get('avg_pathway_enrichment', 0):.3f}")

        except Exception as e:
            print(f"FAILED: {e}")

    # 加载Pathway-Guided结果
    pg_dir = Path("outputs/pathway_guided")
    if (pg_dir / 'modules.tsv').exists():
        print(f"\n  Loading PathwayGNN results...")
        modules_df = pd.read_csv(pg_dir / 'modules.tsv', sep='\t')

        labels = np.full(num_nodes, -1)
        gene_to_idx = {g: i for i, g in enumerate(gene_list)}

        for _, row in modules_df.iterrows():
            for gene in row['genes'].split(','):
                if gene in gene_to_idx:
                    labels[gene_to_idx[gene]] = row['module_id']

        metrics = evaluator.evaluate(labels, "PathwayGNN")
        results.append(metrics)
        print(f"    Modules: {metrics.get('num_valid_modules', 0)}, "
              f"PascalX: {metrics.get('avg_pascalx', 0):.3f}, "
              f"Enrichment: {metrics.get('avg_pathway_enrichment', 0):.3f}")

    # 3. 保存结果
    print("\n[3/4] Saving results...")
    results_df = pd.DataFrame(results)
    results_df.to_csv(output_dir / 'results.csv', index=False)
    print(f"  Saved: {output_dir / 'results.csv'}")

    # 4. 可视化
    print("\n[4/4] Generating visualizations...")
    plot_comparison(results_df, output_dir)
    rankings = plot_ranking(results_df, output_dir)
    plot_summary_table(results_df, output_dir)

    # 打印排名
    print("\n" + "=" * 80)
    print("Final Rankings")
    print("=" * 80)
    for i, (_, row) in enumerate(rankings.iterrows(), 1):
        print(f"  {i}. {row['method']}: avg_rank = {row['avg_rank']:.2f}")

    print(f"\nResults saved to {output_dir}")


if __name__ == "__main__":
    main()
