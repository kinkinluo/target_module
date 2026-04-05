from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import pandas as pd


@dataclass(frozen=True)
class RunRecord:
    run: str
    out_dir: Path
    modalities: str
    fusion_type: str
    lambda_contrast: float
    lambda_pathway: float
    best_corr: float
    best_epoch: int
    final_corr: float
    modules: int


def _read_history(out_dir: Path) -> pd.DataFrame:
    path = out_dir / "training_history.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing training history: {path}")
    return pd.read_csv(path)


def _read_config(out_dir: Path) -> dict:
    path = out_dir / "config.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing config: {path}")
    return json.loads(path.read_text())


def _count_modules(out_dir: Path) -> int:
    path = out_dir / "modules.tsv"
    if not path.exists():
        return 0
    with path.open() as f:
        return max(sum(1 for _ in f) - 1, 0)


def _summarize_run(out_dir: Path) -> RunRecord:
    cfg = _read_config(out_dir)
    hist = _read_history(out_dir)

    best_idx = int(hist["correlation"].idxmax())
    best_corr = float(hist.loc[best_idx, "correlation"])
    best_epoch = int(hist.loc[best_idx, "epoch"])
    final_corr = float(hist.loc[hist.index.max(), "correlation"])

    return RunRecord(
        run=out_dir.name,
        out_dir=out_dir,
        modalities=(cfg.get("modalities") or "ALL"),
        fusion_type=str(cfg.get("fusion_type")),
        lambda_contrast=float(cfg.get("lambda_contrast")),
        lambda_pathway=float(cfg.get("lambda_pathway")),
        best_corr=best_corr,
        best_epoch=best_epoch,
        final_corr=final_corr,
        modules=_count_modules(out_dir),
    )


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _savefig(path: Path) -> None:
    _ensure_dir(path.parent)
    plt.savefig(path, bbox_inches="tight", dpi=200)
    plt.close()


def _plot_best_corr_all(runs: list[RunRecord], out_path: Path) -> None:
    df = pd.DataFrame(
        {
            "run": [r.run for r in runs],
            "best_corr": [r.best_corr for r in runs],
            "modalities": [r.modalities for r in runs],
        }
    ).sort_values("best_corr", ascending=True)

    is_modality = df["modalities"].ne("ALL")
    colors = ["#4C78A8" if m else "#F58518" for m in is_modality]  # blue=modality, orange=arch

    plt.figure(figsize=(10, 6))
    plt.barh(df["run"], df["best_corr"], color=colors)
    plt.xlabel("Best Pearson r (importance vs PascalX, score>0)")
    plt.title("Ablation Overview (seed=42, epochs=300)")
    plt.xlim(0, 1.0)
    plt.grid(axis="x", alpha=0.3)
    _savefig(out_path)


def _modality_label(modalities: str) -> str:
    if modalities == "ALL":
        return "seq+struct+net"
    parts = [p.strip() for p in modalities.split(",") if p.strip()]
    mapping = {"sequence": "seq", "structure": "struct", "network": "net"}
    parts = [mapping.get(p, p) for p in parts]
    return "+".join(parts)


def _plot_modality_ablation(runs: list[RunRecord], out_path: Path) -> None:
    mod_runs = [r for r in runs if r.modalities != "ALL" or r.run.endswith("_full")]
    rows = []
    for r in mod_runs:
        rows.append(
            {
                "subset": _modality_label(r.modalities),
                "k": 3 if r.modalities == "ALL" else len([p for p in r.modalities.split(",") if p.strip()]),
                "best_corr": r.best_corr,
            }
        )
    df = pd.DataFrame(rows).drop_duplicates(subset=["subset"]).sort_values(
        ["k", "best_corr"], ascending=[True, False]
    )

    plt.figure(figsize=(10, 4.5))
    plt.bar(df["subset"], df["best_corr"], color="#4C78A8")
    plt.ylabel("Best Pearson r")
    plt.xlabel("Modality subset")
    plt.title("Modality Ablation (seed=42, transformer fusion unless noted)")
    plt.ylim(0, 1.0)
    plt.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=30, ha="right")
    _savefig(out_path)


def _structure_label(r: RunRecord) -> str:
    if r.run.endswith("_full"):
        return "Full"
    if r.fusion_type == "mean":
        return "Mean fusion"
    if r.lambda_contrast == 0.0 and r.lambda_pathway == 0.0:
        return "Importance only"
    if r.lambda_contrast == 0.0:
        return "No contrastive"
    if r.lambda_pathway == 0.0:
        return "No pathway"
    return r.run


def _plot_structure_ablation(runs: list[RunRecord], out_path: Path) -> None:
    rows = []
    for r in runs:
        if r.modalities != "ALL":
            continue
        rows.append({"setting": _structure_label(r), "best_corr": r.best_corr})
    df = pd.DataFrame(rows).drop_duplicates(subset=["setting"])
    order = ["Full", "No pathway", "No contrastive", "Importance only", "Mean fusion"]
    df["setting"] = pd.Categorical(df["setting"], categories=order, ordered=True)
    df = df.sort_values("setting")

    plt.figure(figsize=(9, 4.2))
    plt.bar(df["setting"].astype(str), df["best_corr"], color="#F58518")
    plt.ylabel("Best Pearson r")
    plt.xlabel("Architecture setting")
    plt.title("Architecture Ablation (ALL modalities, seed=42)")
    plt.ylim(0, 1.0)
    plt.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=20, ha="right")
    _savefig(out_path)


def _plot_learning_curves(
    runs: list[RunRecord],
    out_path: Path,
    *,
    arch_keys: Iterable[str],
    modality_keys: Iterable[str],
) -> None:
    run_by_name = {r.run: r for r in runs}

    def load_curve(name: str) -> pd.DataFrame:
        return _read_history(run_by_name[name].out_dir)

    plt.figure(figsize=(10, 7))

    # (A) Architecture ablations
    ax1 = plt.subplot(2, 1, 1)
    for key in arch_keys:
        df = load_curve(key)
        ax1.plot(df["epoch"], df["correlation"], label=_structure_label(run_by_name[key]))
    ax1.set_title("(A) Architecture ablations (correlation vs epoch)")
    ax1.set_ylabel("Pearson r")
    ax1.set_ylim(0, 1.0)
    ax1.grid(alpha=0.3)
    ax1.legend(ncol=3, fontsize=9)

    # (B) Modality ablations (single modalities + full)
    ax2 = plt.subplot(2, 1, 2)
    for key in modality_keys:
        df = load_curve(key)
        label = _modality_label(run_by_name[key].modalities) if key != "abl_e300_full" else "all"
        ax2.plot(df["epoch"], df["correlation"], label=label)
    ax2.set_title("(B) Modality ablations (correlation vs epoch)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Pearson r")
    ax2.set_ylim(0, 1.0)
    ax2.grid(alpha=0.3)
    ax2.legend(ncol=4, fontsize=9)

    plt.tight_layout()
    _savefig(out_path)


def _plot_loss_importance_curves(
    runs: list[RunRecord],
    out_path: Path,
    *,
    keys: Iterable[str],
) -> None:
    run_by_name = {r.run: r for r in runs}
    plt.figure(figsize=(10, 4.8))
    for key in keys:
        df = _read_history(run_by_name[key].out_dir)
        plt.plot(df["epoch"], df["loss_importance"], label=_structure_label(run_by_name[key]))
    plt.title("Importance loss (MSE) vs epoch (ALL modalities)")
    plt.xlabel("Epoch")
    plt.ylabel("MSE loss (importance)")
    plt.grid(alpha=0.3)
    plt.legend(ncol=3, fontsize=9)
    _savefig(out_path)


def _write_markdown_report(
    out_path: Path,
    runs: list[RunRecord],
    *,
    figures_dir: Path,
) -> None:
    summary = pd.DataFrame(
        {
            "run": [r.run for r in runs],
            "modalities": [r.modalities for r in runs],
            "fusion": [r.fusion_type for r in runs],
            "lambda_contrast": [r.lambda_contrast for r in runs],
            "lambda_pathway": [r.lambda_pathway for r in runs],
            "best_r": [r.best_corr for r in runs],
            "best_epoch": [r.best_epoch for r in runs],
            "final_r": [r.final_corr for r in runs],
            "modules": [r.modules for r in runs],
        }
    ).sort_values("best_r", ascending=False)

    baseline = summary[summary["run"] == "abl_e300_full"].iloc[0]
    summary["delta_vs_full"] = summary["best_r"] - float(baseline["best_r"])

    def to_md_table(df: pd.DataFrame) -> str:
        cols = list(df.columns)
        lines = []
        lines.append("| " + " | ".join(cols) + " |")
        lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
        for _, row in df.iterrows():
            values = []
            for col in cols:
                val = row[col]
                if val is None:
                    values.append("—")
                    continue
                if isinstance(val, float):
                    if pd.isna(val):
                        values.append("—")
                        continue
                    if abs(val - round(val)) < 1e-9 and abs(val) >= 1:
                        values.append(str(int(round(val))))
                    else:
                        values.append(f"{val:.4f}")
                    continue
                values.append(str(val))
            lines.append("| " + " | ".join(values) + " |")
        return "\n".join(lines)

    md_table = to_md_table(summary)

    fig1 = (figures_dir / "best_corr_all.png").relative_to(out_path.parent)
    fig2 = (figures_dir / "modality_ablation.png").relative_to(out_path.parent)
    fig3 = (figures_dir / "structure_ablation.png").relative_to(out_path.parent)
    fig4 = (figures_dir / "learning_curves_corr.png").relative_to(out_path.parent)
    fig5 = (figures_dir / "loss_importance_curves.png").relative_to(out_path.parent)

    # Convergence speed table (focus on ALL-modality architecture runs)
    def first_epoch_at(hist: pd.DataFrame, threshold: float) -> int | None:
        mask = hist["correlation"] >= threshold
        if not mask.any():
            return None
        return int(hist.loc[mask, "epoch"].iloc[0])

    run_by_name = {r.run: r for r in runs}
    arch_run_names = [
        "abl_e300_full",
        "abl_e300_no_pathway",
        "abl_e300_no_contrast",
        "abl_e300_imp_only",
        "abl_e300_mean_fusion",
    ]
    speed_rows = []
    for name in arch_run_names:
        if name not in run_by_name:
            continue
        hist = _read_history(run_by_name[name].out_dir)
        speed_rows.append(
            {
                "setting": _structure_label(run_by_name[name]),
                "epoch@r>=0.5": first_epoch_at(hist, 0.5),
                "epoch@r>=0.8": first_epoch_at(hist, 0.8),
                "epoch@r>=0.9": first_epoch_at(hist, 0.9),
                "r@50": float(hist.loc[hist["epoch"] == 50, "correlation"].iloc[0]),
                "r@100": float(hist.loc[hist["epoch"] == 100, "correlation"].iloc[0]),
                "r@200": float(hist.loc[hist["epoch"] == 200, "correlation"].iloc[0]),
            }
        )
    speed_df = pd.DataFrame(speed_rows)
    speed_md = to_md_table(speed_df)

    text = f"""# 消融实验科研分析报告（seed=42）

本报告对 `pathway_guided_refactor/` 中的 **模态消融** 与 **算法结构消融** 结果进行整理、可视化与机制解读（固定随机种子、CPU 训练）。

## 1. 实验设置（Methods）

### 1.1 数据与图结构
- PPI 边：使用过滤后的 STRING 边表 `data/9606.protein.links.v12.0.min700.txt`（`combined_score ≥ 700`）。
- 实际进入训练的图（与多模态嵌入取交集后）：**N = 18,654 nodes**，**E = 434,624 edges**。
- 可用模态：`sequence`、`structure`、`network`（均为对齐后的 embedding）。
- KEGG Pathway：**369 条通路**，通路库中 **8,680 个 unique genes**。
- KEGG 覆盖率：该图节点中约 **21.0%** 的基因具有 ≥1 条通路标签。
- PascalX 监督覆盖率：约 **42.4%** 的基因满足 PascalX score > 0（用于 importance 回归监督）。

### 1.2 模型与目标函数（框架概览）
整体为：**多模态融合 → GNN 编码 → 多任务头**：
- Importance head：回归 PascalX（MSE）。
- Pathway head：多标签通路预测（BCE-with-logits），权重 `lambda_pathway`。
- Projection head：通路正样本对比学习（InfoNCE），权重 `lambda_contrast`。

### 1.3 训练配置
- 设备：CPU（本运行环境 CUDA 不可用）。
- 训练：epochs=300，lr=1e-3，hidden_dim=128，GNN layers=3。
- 随机种子：42。

## 2. 指标定义与关键注意事项（Validity）

报告中的核心指标为：在 **PascalX score > 0 的节点集合上**，预测 importance 与 PascalX 的 **Pearson 相关系数 r**。

重要 caveat：
- 该 r 是在 **训练过程中同一批被监督节点上计算的拟合指标**，严格意义上属于 *training-fit*，不等同于泛化性能。
- 因此，本报告更适用于回答：
  - “哪些模态/结构更容易拟合 PascalX 监督信号？”
  - “辅助目标是否干扰了 importance 回归？”
- 若要用于论文级结论，建议补充：
  - PascalX 的 train/val/test 切分（或 cross-validation），
  - 多随机种子（均值±标准差），
  - 以及外部/下游任务验证。

## 3. 消融设计（Ablations）

### 3.1 模态消融
对 3 个模态的 7 种组合进行对比：
- 单模态：`sequence` / `structure` / `network`
- 双模态：`sequence+structure` / `sequence+network` / `structure+network`
- 三模态：`sequence+structure+network`

### 3.2 算法结构消融（固定三模态）
对以下结构变化进行对比：
- Full baseline（多任务全目标）。
- 去 pathway supervision：`lambda_pathway=0`。
- 去 contrastive：`lambda_contrast=0`。
- Importance-only：`lambda_contrast=0 且 lambda_pathway=0`。
- 去 Transformer 融合：`fusion_type=mean`（mean pooling fusion）。

## 4. 结果（Results）

### 4.1 总览表（Best r）
{md_table}

### 4.2 收敛速度（ALL modalities）
下表展示不同结构达到阈值相关系数的速度（越早越快）：
{speed_md}

### 4.3 可视化图表

#### 图 1｜全部实验的 best r 概览
![Best correlation across runs]({fig1.as_posix()})

#### 图 2｜模态消融 best r
![Modality ablation]({fig2.as_posix()})

#### 图 3｜结构消融 best r（固定三模态）
![Architecture ablation]({fig3.as_posix()})

#### 图 4｜学习曲线：相关系数 r 随 epoch 的变化
![Learning curves]({fig4.as_posix()})

#### 图 5｜学习曲线：importance 回归 MSE 随 epoch 的变化
![Importance loss]({fig5.as_posix()})

## 5. 结果解读与机制分析（Discussion）

### 5.1 模态贡献：谁在驱动 PascalX 拟合？

结合表 4.1 与图 2，可得（seed=42）：
- **`sequence` 单模态最佳（best r ≈ 0.8739）**，非常接近三模态 baseline（≈ 0.8847）。
- **`structure` 单模态显著较弱（best r ≈ 0.6244）**，且收敛更慢（图 4 单模态曲线对比明显）。
- **`network` 单模态中等（best r ≈ 0.7998）**。
- 对 `sequence` 叠加其它模态 **未带来提升**：
  - `sequence+structure` ≈ 0.8673（略低于 sequence）
  - `sequence+network` ≈ 0.8450（低于 sequence）

可能原因（待进一步验证）：
1. **监督信号偏好**：PascalX 分数可能与序列相关特征更强相关，导致 sequence embedding 已覆盖主要可学习信号。
2. **模态噪声/尺度差异**：structure embedding 在当前任务下可能噪声更大或与标签弱相关；简单融合会把噪声“带入”主表示。
3. **融合/权重未调优**：固定 `lambda_contrast`/`lambda_pathway` 下，多模态未必能带来增益；可能需要针对多模态重新调参。

### 5.2 多任务是否“帮忙”还是“打架”？

从表 4.1 与图 3 可见：
- 去 contrastive（No contrastive）**反而提升**：0.8847 → **0.9128**。
- Importance-only 也很高：**0.9061**。
- 去 pathway supervision（No pathway）略降/近似不变：**0.8725**。

一个合理解释是：在当前权重（`lambda_contrast=0.5`, `lambda_pathway=0.1`）下，辅助任务对表示的约束与 importance 回归目标存在 **梯度竞争**，从而降低对 PascalX 的拟合上限。

此外还存在实现层面的潜在干扰：
- 当前 contrastive 负采样为随机抽取，可能产生 **false negatives**（负样本实际与 anchor 共享通路），为对比目标注入噪声，进而影响主任务优化。

### 5.3 融合结构：为何 mean fusion > Transformer fusion（在此指标上）？

mean fusion 达到最高 best r（**0.9479**），并显著加速收敛（表 4.2：`epoch@r>=0.8` 仅 72，而 Full 需要 185）。

可能机制：
1. **模态数很少（M=3）**：Transformer 在“模态维度”做自注意力可能过参数化，优化更难、方差更大。
2. **mean pooling 强归纳偏置**：更偏向学习稳定的平均信号，有利于拟合回归监督。
3. **指标偏置**：该指标为训练拟合 r，结构简化往往更易获得更高拟合；是否更好泛化需验证集支持。

## 6. 结论（Conclusions）

在 seed=42、训练拟合指标 r 下：
- 模态贡献：`sequence` > `network` >> `structure`；多模态未显著优于 sequence。
- 结构贡献：当前权重下，contrastive/pathway 辅助目标并未提升 importance 拟合；mean fusion 在该指标上最强且收敛最快。

以上结论需通过 **多 seed + 验证集拆分** 进行稳健性检验后，才能用于论文主张。

## 7. 后续实验建议（Next Steps）

1. **多随机种子复现**：至少 seed=42/43/44，报告 mean±std，并在图 3/图 2 中加入误差条。
2. **加入 PascalX 验证集**：节点级 split（例如 80/10/10），以 val r 做 early stopping，避免把 training-fit 当成泛化结论。
3. **调参建议（网格）**：
   - `lambda_contrast` ∈ (0.0, 0.1, 0.3, 0.5, 1.0)
   - `lambda_pathway` ∈ (0.0, 0.05, 0.1, 0.2)
4. **改进对比学习采样**：
   - 避免采到与 anchor 共享任何 pathway 的 negatives；
   - 采用 supervised contrastive（多正样本）降低方差。
5. 若论文目标是“模块发现/生物学解释”，建议引入更匹配的评估：
   - 模块富集显著性（最好在 held-out pathway set 上），
   - 聚类稳定性（不同 seed 的一致性），
   - 与已知复合物/通路（非 KEGG）的一致性。

## 8. 复现信息（Reproducibility）

- 结果汇总：`outputs/ablation_summary_seed42.tsv`
- 本报告与图表：`{out_path.parent.as_posix()}/`
- 每个 run 目录包含：
  - `config.json`（超参/路径/seed）
  - `training_history.csv`（学习曲线）
  - `best_model.pt`
  - `modules.tsv`（若发现模块）
"""

    _ensure_dir(out_path.parent)
    out_path.write_text(text, encoding="utf-8")


def main() -> None:
    runs_dirs = [
        Path("outputs/abl_e300_full"),
        Path("outputs/abl_e300_mean_fusion"),
        Path("outputs/abl_e300_no_contrast"),
        Path("outputs/abl_e300_no_pathway"),
        Path("outputs/abl_e300_imp_only"),
        Path("outputs/abl_e300_seq"),
        Path("outputs/abl_e300_structure"),
        Path("outputs/abl_e300_network"),
        Path("outputs/abl_e300_seq_struct"),
        Path("outputs/abl_e300_seq_network"),
        Path("outputs/abl_e300_struct_network"),
    ]

    runs = [_summarize_run(p) for p in runs_dirs if p.exists()]
    runs = sorted(runs, key=lambda r: r.best_corr, reverse=True)

    report_dir = Path("outputs/ablation_report_seed42")
    figures_dir = report_dir / "figures"

    plt.style.use("seaborn-v0_8-whitegrid")
    _plot_best_corr_all(runs, figures_dir / "best_corr_all.png")
    _plot_modality_ablation(runs, figures_dir / "modality_ablation.png")
    _plot_structure_ablation(runs, figures_dir / "structure_ablation.png")
    _plot_learning_curves(
        runs,
        figures_dir / "learning_curves_corr.png",
        arch_keys=[
            "abl_e300_full",
            "abl_e300_no_pathway",
            "abl_e300_no_contrast",
            "abl_e300_imp_only",
            "abl_e300_mean_fusion",
        ],
        modality_keys=[
            "abl_e300_full",
            "abl_e300_seq",
            "abl_e300_network",
            "abl_e300_structure",
        ],
    )
    _plot_loss_importance_curves(
        runs,
        figures_dir / "loss_importance_curves.png",
        keys=[
            "abl_e300_full",
            "abl_e300_no_contrast",
            "abl_e300_imp_only",
            "abl_e300_mean_fusion",
        ],
    )

    _write_markdown_report(
        report_dir / "report.md",
        runs,
        figures_dir=figures_dir,
    )

    print(f"[OK] Wrote report: {(report_dir / 'report.md').as_posix()}")


if __name__ == "__main__":
    main()
