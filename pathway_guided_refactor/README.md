# Pathway-Guided Refactor

工程化拆分后的 KEGG Pathway 引导训练流水线，保持原有功能（训练 + 模块发现），但模块化、可配置、输出集中。

## 目录结构
```
pathway_guided_refactor/
├─ README.md
├─ configs/               # 示例/默认配置放置处
└─ pathway_guided_refactor/
   ├─ __init__.py         # 包入口
   ├─ cli.py              # 命令行入口
   ├─ config.py           # 超参/路径配置 dataclass
   ├─ data.py             # Pathway 数据 + PascalX 载入
   ├─ discovery.py        # 模块聚类/注释
   ├─ losses.py           # 对比学习损失
   ├─ model.py            # PathwayGuidedGNN（多模态融合 + GNN）
   └─ trainer.py          # 训练主循环、监控、结果保存
```

## 依赖数据（复用原仓库）
- `configs/default.yaml`：数据路径（PPI、对齐索引、多模态嵌入、id_mapping）
- `data/pathway_genes/*.txt`：369 个 KEGG pathway 成员
- `outputs/gene_pascalx_physchem_new.csv`：PascalX/理化打分

## 运行
在项目根目录：
```bash
python pathway_guided_refactor/cli.py \
  --config-path configs/default.yaml \
  --pathway-dir data/pathway_genes \
  --pascalx-path outputs/gene_pascalx_physchem_new.csv \
  --output-dir outputs/pathway_guided_refactor \
  --device cuda \
  --epochs 300 \
  --hidden-dim 128 \
  --lambda-contrast 0.5 \
  --lambda-pathway 0.1
```

可选参数：
- `--modalities sequence,structure,network`：仅使用指定模态子集（逗号分隔）；默认使用 YAML 中全部模态
- `--fusion-type transformer|mean`：多模态融合方式（Transformer 自注意力 或 mean pooling）

默认使用 `configs/default.yaml` 中的多模态嵌入与 PPI；输出集中在 `outputs/pathway_guided_refactor/`：
- `best_model.pt`：最佳相关性的模型权重
- `modules.tsv`：过滤后的模块列表（score/size/pathway overlap/genes）
- `training_history.csv`：loss/相关性曲线
- `checkpoints/`：周期性检查点

## 消融建议
- 模态消融：固定其它超参不变，分别运行 `--modalities sequence` / `structure` / `network`，以及两两组合与三模态组合，比较 `Best correlation`。
- 结构消融：固定三模态输入不变（不传 `--modalities` 或显式指定三模态），用 `--lambda-pathway 0` 去掉 pathway 监督、`--lambda-contrast 0` 去掉对比损失、`--fusion-type mean` 对比无自注意力融合。

## 变化亮点
- 明确的包结构与 CLI，训练/发现逻辑拆分成独立模块
- dataclass 配置，参数与路径集中管理，可持久化 `config.json`
- 监控历史与模型/模块输出统一放在 `outputs/pathway_guided_refactor`
