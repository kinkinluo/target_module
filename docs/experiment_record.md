# 基于 KEGG Pathway 引导的全网络靶标模块发现与 Case Study 实验记录

**记录日期**：2026-03-28  
**项目目录**：`/root/autodl-tmp`  
**记录说明**：本文件为 Markdown 版实验记录，已按常见 Word 文档习惯调整标题层级、图表位置和图表编号，便于后续继续整理为 Word 文档。

## 目录
- [1. 项目背景与研究目标](#1-项目背景与研究目标)
- [2. 数据资源与预处理](#2-数据资源与预处理)
- [3. 全网络部分：算法开发与实现思路](#3-全网络部分算法开发与实现思路)
- [4. Benchmark 评测](#4-benchmark-评测)
- [5. 消融实验](#5-消融实验)
- [6. Case Study：子图模块划分实验](#6-case-study子图模块划分实验)
- [7. 工程化整理与可复用流程](#7-工程化整理与可复用流程)
- [8. 问题与思考](#8-问题与思考)
- [附录：关键文件与结果目录](#附录关键文件与结果目录)

---

## 1. 项目背景与研究目标

本项目的工作起点是全网络层面的靶标模块发现。目标是在全基因网络上识别一组同时满足以下条件的候选模块：一是与疾病相关信号具有较强关联，二是能够对应到较清晰的生物学功能解释，三是模块规模适中，便于后续分析与使用。

传统无监督图划分方法通常以拓扑结构或切分质量为主要目标，能够给出一组图分区，但难以直接回答两个问题：

1. 哪些模块与疾病信号关联更强；
2. 哪些模块在功能上更容易解释。

如果只依赖 PPI 图结构，容易得到连通性较好但疾病信号较弱的模块；如果只依赖 GWAS 或 PascalX 分数，又容易丢失图结构提供的邻域约束。因此，本项目采用“图结构 + 疾病分数 + pathway 弱监督”的联合思路：

1. 以 STRING PPI 作为图结构骨架；
2. 以 PascalX 基因分数作为节点级疾病相关监督；
3. 以 KEGG pathway 作为功能模块先验和弱监督信号；
4. 在学习到的节点表示空间中进行聚类、模块筛选与 pathway 注释。

项目推进路线如下：

```text
全网络算法开发
    -> 模型训练与模块发现
    -> benchmark 评测
    -> 消融实验
    -> case study 子图迁移
    -> 工程化重构与流程复用
```

到当前阶段，项目已经形成两条比较清晰的主线：

- 原始方法开发主线：以 `train_pathway_guided.py` 为核心，完成全网络模型设计、训练与模块发现；
- 工程化复用主线：以 `pathway_guided_refactor/` 为核心，完成 case study 复用流程、`k` 搜索与结果整理。

---

## 2. 数据资源与预处理

### 2.1 数据资源概览

表 2-1 列出当前项目中真正参与方法开发和实验复现的主要数据资源。

**表 2-1 主要数据资源及其作用**

| 数据类型 | 当前文件 | 当前规模 | 主要作用 |
|---|---|---:|---|
| STRING PPI | `data/9606.protein.links.v12.0 (1).txt` | 全网络主训练载入后 `edge_index` 为 `12,696,992` 条记录 | 作为全网络图结构骨架 |
| 过滤版 STRING PPI | `data/9606.protein.links.v12.0.min700.txt` | 消融实验有效图为 `18,654` 个节点、`434,624` 条边 | 用于 seed=42 的消融实验 |
| 多模态序列嵌入 | `aligned_out/sequence_aligned_512.npy` | `18,654` 个节点，`512` 维 | 提供序列层面的节点特征 |
| 多模态结构嵌入 | `aligned_out/struct_aligned_512.npy` | `18,654` 个节点，`512` 维 | 提供结构层面的节点特征 |
| 多模态网络嵌入 | `aligned_out/network_aligned_512.npy` | `18,654` 个节点，`512` 维 | 提供网络层面的节点特征 |
| 对齐索引 | `aligned_out/aligned_index.tsv` | `18,654` 行 | 对齐三类 embedding 与 STRING/ENSP 节点 |
| ID 映射表 | `id_mapping.csv` | `19,109` 行 | 在 case study 中完成 UniProt -> ENSP 映射 |
| KEGG pathway 库 | `data/pathway_genes/*.txt` | `369` 条 pathway，`8,680` 个唯一基因 | 作为功能先验与弱监督标签 |
| PascalX / 理化综合分数 | `outputs/gene_pascalx_physchem_new.csv` | `18,406` 个基因 | 作为节点级疾病相关监督信号 |

从当前结果看，项目的统一有效节点空间为 `18,654` 个节点。也就是说，模型训练和模块发现不是直接在原始 STRING 全集上运行，而是在与多模态特征、PascalX 分数和 pathway 标签均可对齐的节点集合上运行。

### 2.2 预处理与对齐逻辑

本项目的预处理重点不是表达矩阵质控，而是多源异构数据的节点对齐。其逻辑如下。

```text
STRING PPI 节点
    + sequence embedding
    + structure embedding
    + network embedding
    + PascalX gene score
    + KEGG pathway membership
    + UniProt <-> ENSP mapping
    -> 统一后的有效节点空间
```

其中：

1. `aligned_index.tsv` 负责统一三类 embedding 的节点顺序，并将其映射到 STRING/ENSP 节点；
2. `id_mapping.csv` 负责在 case study 阶段将 UniProt accession 映射回 ENSP/STRING 节点；
3. KEGG pathway 基因集在训练阶段被转换为 pathway membership matrix 和正样本对；
4. PascalX 分数既用于训练阶段的重要性回归，也用于后续模块打分。

之所以必须保留 `aligned_index.tsv` 和 `id_mapping.csv`，原因在于：

- `aligned_index.tsv` 决定了哪些节点真正同时拥有三类模态特征；
- `id_mapping.csv` 决定了 case study 的外部输入是否能够回到当前图节点空间；
- 缺少其中任一环节，都会导致节点无法进入训练或无法进入 case 子图。

### 2.3 数据流转框图

```text
原始数据层
├─ STRING PPI
├─ sequence / structure / network embeddings
├─ KEGG pathway gene sets
├─ PascalX gene scores
└─ UniProt <-> ENSP mapping

对齐层
├─ aligned_index.tsv 统一三模态节点顺序
└─ id_mapping.csv 完成 UniProt -> ENSP 映射

训练层
├─ 构造多模态节点特征
├─ 构造 PPI 图 edge_index
├─ 构造 pathway membership matrix
└─ 载入 PascalX 分数

输出层
├─ best_model.pt
├─ modules.tsv
├─ training_history.csv
└─ case study 各子图结果目录
```

---

## 3. 全网络部分：算法开发与实现思路

### 3.1 问题定义

在全网络部分，图可定义为：

- 节点：蛋白/基因节点；
- 边：STRING PPI 边；
- 节点特征：sequence、structure、network 三类 embedding；
- 节点监督：PascalX 分数；
- 弱监督标签：KEGG pathway 成员关系；
- 输出：一组候选疾病相关模块及其 pathway 注释。

本项目的目标不是单纯把图切成若干均匀簇，而是得到同时满足“表示相近、疾病相关、功能可解释”的模块。

### 3.2 方法设计

#### 3.2.1 PathwayDatabase：pathway 成员关系与正样本对构造

在原始实现中，`PathwayDatabase` 负责加载 `data/pathway_genes/*.txt`，并建立：

- `pathway -> genes`
- `gene -> pathways`

该模块的主要作用有两点：

1. 构造 pathway membership matrix，用于多标签监督；
2. 在同一 pathway 内生成正样本对，用于对比学习。

因此，KEGG pathway 在本项目中不是训练后的附加注释，而是训练阶段直接参与表示学习的弱监督信息。

#### 3.2.2 PathwayGuidedGNN：多模态融合 + GNN 编码 + 多任务输出

模型主体由三部分构成：

1. 多模态融合层：融合 sequence / structure / network 三类 embedding；
2. GNN 编码层：在 PPI 图上传播邻域信息；
3. 多任务输出头：同时输出 importance、pathway 预测和 contrastive projection。

模型的关键输出包括：

- `embeddings`：用于后续聚类；
- `importance`：用于逼近 PascalX 分数；
- `pathway_logits`：用于 pathway membership 预测；
- `projection`：用于 pathway-guided contrastive learning。

其主干结构可概括如下。

```python
# 模型主干结构示意
stacked_modalities = stack(sequence, structure, network)
fused = MultiModalFusion(stacked_modalities)

x = fused
for layer in gnn_layers:
    x = GNN(layer, x, edge_index) + x

importance = importance_head(x)
pathway_logits = pathway_head(x)
projection = projection_head(x)
```

#### 3.2.3 三重监督与联合优化

训练过程中同时使用三类信号：

1. PascalX importance 回归；
2. pathway 对比学习；
3. pathway membership 预测。

总损失函数写为：

\[
L = L_{importance} + \lambda_{contrast} L_{contrast} + \lambda_{pathway} L_{pathway}
\]

当前全网络输出目录 `outputs/pathway_guided/config.json` 中记录的主要参数如下。

**表 3-1 全网络主要训练参数**

| 参数 | 取值 |
|---|---:|
| `hidden_dim` | 128 |
| `num_layers` | 3 |
| `dropout` | 0.1 |
| `lr` | 0.001 |
| `lambda_contrast` | 0.5 |
| `lambda_pathway` | 0.1 |
| `temperature` | 0.1 |
| `max_pairs_per_pathway` | 100 |
| `n_clusters` | 200 |
| `min_module_size` | 5 |
| `max_module_size` | 100 |
| `score_threshold` | 0.3 |
| `device` | cuda |

训练主循环可以概括如下。

```python
# 训练主循环伪代码
for epoch in range(E):
    embeddings, importance, pathway_logits, projection = model(features, edge_index)

    loss_imp = MSE(importance[mask], pascalx_scores[mask])
    loss_contrast = InfoNCE(projection, positive_pairs)
    loss_pathway = BCEWithLogits(pathway_logits[pathway_mask], pathway_matrix[pathway_mask])

    loss = loss_imp + 0.5 * loss_contrast + 0.1 * loss_pathway
    loss.backward()
    optimizer.step()
```

### 3.3 模块发现流程

模块发现不是训练阶段直接产出的，而是在训练完成后对学到的节点嵌入再做一次聚类和筛选。流程如下：

1. 提取训练后的节点嵌入；
2. 对节点嵌入进行 KMeans 聚类；
3. 将每个 cluster 视为一个候选模块；
4. 按模块大小和模块分数进行过滤；
5. 对保留模块计算 pathway overlap，并记录 top pathway。

模块分数的实际计算方式为：

\[
Score(M) = \frac{1}{|M|} \sum_{v \in M} PascalX(v)
\]

即：**模块内节点 PascalX 分数的均值**。

模块发现流程可简化表示为：

```python
# 模块发现伪代码
embeddings = model.encode(all_nodes)
labels = KMeans(n_clusters=200).fit_predict(embeddings)
clusters = labels_to_modules(labels)

for module in clusters:
    size = len(module)
    module_score = mean(pascalx_scores[module])

    if 5 <= size <= 100 and module_score >= 0.3:
        keep(module)
        annotate_with_top_pathway(module)
```

### 3.4 全网络部分当前结果

根据 `outputs/pathway_guided/` 的当前稳定结果：

- 保存的模型权重为 `best_model.pt`；
- 保存了完整训练历史 `training_history.csv`；
- 当前训练历史共有 `20,000` 条 epoch 记录；
- 训练过程中记录到的最高相关系数为 `0.9891`；
- 最终模块输出为 `78` 个模块；
- 模块大小分布为：中位数 `76.0`，四分位区间 `64.25 ~ 86.5`，最小值 `35`，最大值 `100`。

这一结果说明，训练后的模型能够在全网络上输出一组规模适中、疾病相关性较强、且可进行 pathway 注释的模块，为后续 benchmark、消融和 case study 提供了基础。

![图 3-1 全网络训练曲线](assets/training_curves.png)

*图 3-1 全网络训练过程的损失与相关系数变化。图片来源：`outputs/pathway_guided/training_curves.png`。*

### 3.5 工程实现落点

从代码组织上看，全网络方法有两个层次：

- `train_pathway_guided.py`：原始主实现，集中体现方法开发过程；
- `pathway_guided_refactor/`：工程化拆分后的实现，用于后续维护和 case study 复用。

实验记录中涉及“方法主线”时以前者为准；涉及“复用流程”和“批量 case 运行”时以后者为准。

---

## 4. Benchmark 评测

### 4.1 评测目的

benchmark 的目的不是单纯比较模块个数或运行时间，而是回答一个更具体的问题：与典型图划分方法相比，Pathway-Guided GNN 所得到的模块，是否更符合“疾病相关且具有功能解释性”的任务目标。

因此，benchmark 主要比较以下几类指标：

- 模块数与有效模块数；
- 模块大小分布；
- PascalX 聚合得分；
- pathway enrichment；
- conductance 与 coverage。

### 4.2 方法池

`benchmark_methods.py` 中设计的方法池包括：

- Pathway-Guided GNN（本方法）
- Louvain
- Leiden
- Spectral Clustering
- Label Propagation
- Infomap
- Walktrap
- MCL
- KMeans / SVD + KMeans
- Node2Vec + KMeans
- Ensemble Method

当前 `outputs/benchmark/results.csv` 中已有稳定汇总结果的方法主要包括：

- PathwayGNN
- Louvain
- Leiden
- Infomap
- Walktrap
- LabelProp
- Spectral
- SVD+KMeans
- Ensemble

其中 MCL、Node2Vec + KMeans 在当前稳定汇总表中尚未形成最终结果，本记录仅保留方法设计，不做定量展开。

### 4.3 代表性结果

**表 4-1 Benchmark 代表性结果**

| 方法 | 有效模块数 | 平均模块大小 | avg_pathway_enrichment | weighted_pascalx | coverage |
|---|---:|---:|---:|---:|---:|
| PathwayGNN | 78 | 74.76 | **0.2758** | **1.6036** | 0.3126 |
| Spectral | 197 | 94.67 | 0.0722 | 1.2308 | **0.9998** |
| SVD+KMeans | 197 | 69.49 | 0.1824 | 1.2103 | 0.7338 |
| Infomap | 6 | 82.67 | 0.1781 | 1.2092 | 0.0266 |
| Leiden | 1 | 480.00 | 0.0357 | 1.1850 | 0.0257 |
| Ensemble | 8 | 62.00 | 0.2567 | 1.1591 | 0.0266 |

此外，PathwayGNN 的 `avg_pascalx = 1.6168`、`top10_pascalx = 4.0213`，也是当前结果表中的最高值。说明本方法在优先捕获高疾病相关信号模块方面具有明显优势。

### 4.4 Benchmark 结果解读

从当前结果可以得到以下几点观察。

1. **本方法在疾病相关性指标上更强。** `avg_pascalx`、`top10_pascalx` 和 `weighted_pascalx` 均处于结果表最高水平，说明模型学到的表示更有利于聚焦高 PascalX 信号模块。
2. **本方法在平均 pathway enrichment 上更强。** `avg_pathway_enrichment = 0.2758` 为当前结果表最高，说明利用 KEGG pathway 弱监督后，所得模块整体上更容易对应到已有功能模块。
3. **高 coverage 并不等于更适合本任务。** Spectral 和 SVD+KMeans 的 coverage 更高，但 pathway enrichment 和 PascalX 聚合得分均低于本方法。说明“覆盖全图”不等于“更符合疾病相关模块发现目标”。
4. **图划分指标与任务目标之间存在偏差。** conductance、coverage 等结构指标仍有参考价值，但不能替代疾病相关性和功能解释性指标。

![图 4-1 Benchmark 指标对比](assets/benchmark_comparison_metrics.png)

*图 4-1 各 benchmark 方法的指标对比。图片来源：`outputs/benchmark/comparison_metrics.png`。*

![图 4-2 Benchmark 方法排序](assets/benchmark_method_ranking.png)

*图 4-2 Benchmark 方法综合排序。图片来源：`outputs/benchmark/method_ranking.png`。*

---

## 5. 消融实验

### 5.1 实验目的与说明

除 benchmark 外，项目还进行了针对模型结构和输入模态的消融实验。该部分结果集中保存在 `outputs/abl*` 目录以及汇总文件 `outputs/ablation_summary_seed42.tsv`、`outputs/ablation_report_seed42/report.md` 中。

需要单独说明的是：本节消融实验采用的是单独的 seed=42、CPU、300 epoch 训练配置，并使用过滤后的 `min700` 图。其主要用途是做**相对比较**，即分析不同模态和不同辅助目标对训练拟合指标及模块发现结果的影响；不应将其与 `outputs/pathway_guided/` 中最终长程训练得到的全网络结果直接等同。

本节报告中的核心指标为：在 `PascalX score > 0` 的监督节点集合上，importance 预测与 PascalX 分数的 Pearson 相关系数 `r`。该指标更接近 training-fit，而不完全等于泛化性能。

### 5.2 消融设计

本项目进行了两类消融。

1. **模态消融**：对 `sequence`、`structure`、`network` 的不同组合进行比较；
2. **结构消融**：固定全模态输入，比较 contrastive、pathway supervision 和 fusion 方式的变化。

### 5.3 结构消融结果

**表 5-1 结构消融结果（固定全模态）**

| 设置 | 对应目录 | best_corr | best_epoch | modules | 备注 |
|---|---|---:|---:|---:|---|
| Full baseline | `abl_e300_full` | 0.8847 | 294 | 1 | 三目标、Transformer 融合 |
| 去 pathway supervision | `abl_e300_no_pathway` | 0.8725 | 299 | 1 | `lambda_pathway = 0` |
| 去 contrastive | `abl_e300_no_contrast` | 0.9128 | 299 | 1 | `lambda_contrast = 0` |
| Importance only | `abl_e300_imp_only` | 0.9061 | 295 | 2 | 仅保留 importance 回归 |
| Mean fusion | `abl_e300_mean_fusion` | **0.9479** | 297 | 0 | 拟合最高，但未得到满足筛选条件的模块 |

从表 5-1 可以看出，若只看 training-fit 指标，去掉 contrastive 或直接改为 mean fusion 都会提高 `best_corr`。但与此同时，模块发现结果并未同步改善，甚至出现 `0` 个有效模块的情况。这说明：**训练拟合更高，不必然意味着更适合模块发现任务。**

### 5.4 模态消融结果

**表 5-2 模态消融结果**

| 模态组合 | 对应目录 | best_corr | best_epoch | modules |
|---|---|---:|---:|---:|
| 全模态（ALL） | `abl_e300_full` | 0.8847 | 294 | 1 |
| sequence | `abl_e300_seq` | 0.8739 | 296 | 1 |
| structure | `abl_e300_structure` | 0.6244 | 299 | 0 |
| network | `abl_e300_network` | 0.7998 | 296 | 1 |
| sequence + structure | `abl_e300_seq_struct` | 0.8673 | 299 | 1 |
| sequence + network | `abl_e300_seq_network` | 0.8450 | 296 | 1 |
| structure + network | `abl_e300_struct_network` | 0.8237 | 296 | 2 |

从表 5-2 可以看到：

- 单模态中 `sequence` 最强，`network` 次之，`structure` 最弱；
- 现有配置下，多模态组合并未在 training-fit 上明显超过 `sequence` 单模态；
- `structure` 模态单独使用时效果明显偏弱，说明该模态在当前任务中的直接监督关联较弱，或者当前融合与调参方式尚不能充分发挥其作用。

### 5.5 消融实验结果解读

结合表 5-1 和表 5-2，本阶段得到如下结论。

1. **若只按拟合相关系数选模型，容易把问题简化为“谁更容易回归 PascalX”。** 例如 `mean fusion` 的 `best_corr` 最高，但没有得到有效模块，因此不能直接作为最终方法配置。
2. **contrastive 与 pathway supervision 对模块发现仍有意义。** 去掉辅助目标后，importance 拟合可能更高，但并没有形成更稳定、更丰富的模块输出。对当前任务而言，模型选择不能只看相关系数，还需要同时看模块数量、模块大小和功能解释性。
3. **sequence 模态对当前监督信号最敏感。** 该结论在单模态和双模态比较中都比较稳定。`structure` 模态则需要进一步分析其表示质量和融合方式。
4. **消融实验支持一个更实际的判断。** 本项目的最终目标不是仅做节点回归，而是做“疾病相关模块发现”。因此，最终模型配置仍应综合考虑拟合性能、模块发现结果和 pathway 可解释性。

![图 5-1 模态消融结果](assets/ablation_modality.png)

*图 5-1 模态消融下的 best Pearson `r` 比较。图片来源：`outputs/ablation_report_seed42/figures/modality_ablation.png`。*

![图 5-2 结构消融结果](assets/ablation_structure.png)

*图 5-2 结构消融下的 best Pearson `r` 比较。图片来源：`outputs/ablation_report_seed42/figures/structure_ablation.png`。*

![图 5-3 消融实验学习曲线](assets/ablation_learning_curves.png)

*图 5-3 不同消融设置下相关系数随 epoch 的变化。图片来源：`outputs/ablation_report_seed42/figures/learning_curves_corr.png`。*

---

## 6. Case Study：子图模块划分实验

### 6.1 实验目的

在全网络模型训练完成后，后续工作不是重新设计另一套方法，而是将已有流程迁移到多个实际 case 上，检验该方法在子图场景下是否仍能完成合理的模块划分。

case study 与全网络实验的主要区别在于：

- 全网络实验直接在统一对齐后的全图上运行；
- case study 面对的是用户给定的一组基因，需要先映射回全网络节点；
- 在子图上既可以直接使用全网络预训练权重推理，也可以重新从头训练。

### 6.2 case 输入形式与映射规则

当前 case 输入主要采用新的 `tsv` 格式：

- 第一列：gene symbol；
- 第二列：UniProt accession。

当前复用流程中的映射优先级为：

1. `UniProt accession -> id_mapping.csv -> ENSP 节点`；
2. 若失败，再尝试 `gene symbol -> 图中 display_id`。

映射成功后，从全网络中抽取诱导子图，再运行两种模式：

- `pretrained inference`：直接加载全网络预训练权重并聚类；
- `scratch e2e`：在子图上重新训练，再做聚类。

### 6.3 missing 的来源

在 case study 中，`missing` 主要来源于以下三类情况：

1. 输入的 UniProt accession 不在 `id_mapping.csv` 中；
2. 虽然可映射到 ENSP，但该 ENSP 不在当前 `aligned_index.tsv` 的有效节点集合中；
3. 多个输入基因映射到同一个图节点，构造诱导子图时只能保留一个节点，其余记为重复映射。

因此，解释 case 结果时不能只看最终模块，还必须同时报告：

- `genes_total`
- `mapped_genes`
- `missing_genes`
- `duplicate_node_mappings`
- `subgraph_nodes`

### 6.4 case study 运行流程

当前复用流程可以概括如下。

```python
# case study runner 伪代码
input_table = read_case_input(case_file)
mapping = map_gene_or_uniprot_to_graph(input_table)
subgraph = induce_subgraph(full_graph, mapping.success_nodes)

# 模式 1：直接推理
modules_pretrained = infer_with_full_network_weights(subgraph)

# 模式 2：子图端到端训练
model_case = train_from_scratch(subgraph)
modules_scratch = cluster_and_filter(model_case, subgraph)
```

为避免小图沿用固定聚类数导致模块过小，当前在正式运行前增加了 `k-search` 步骤：

```python
# search-k 伪代码
candidate_k = [ceil(N / t) for t in [50, 60, 70, 80, 90, 100]]
for k in candidate_k:
    labels = KMeans(k).fit_predict(pretrained_embeddings)
    modules = filter_by_size_and_score(labels)
    evaluate(k, kept_module_count, mean_score, mean_overlap, median_size)
select_best_k()
run_pretrained_and_scratch_with_selected_k()
```

### 6.5 `k` 选择策略的演化

#### （1）早期方案：固定 `k = 200`

最初 case study 直接沿用全网络的 `k=200`。这一做法简单，但在子图上会产生明显问题：当子图节点数远小于全网络节点数时，平均簇大小会机械性缩小。

例如：

- `446_504`：`2668 / 200 ≈ 13.3`
- `446_OCE`：`1234 / 200 ≈ 6.2`
- `MS`：`1442 / 200 ≈ 7.2`
- `OCE`：`1976 / 200 ≈ 9.9`

实际观察到的模块大小中位数也基本处于这一量级，说明模块偏小主要是固定 `k=200` 带来的机械结果，而不是模型本身失效。

#### （2）中期方案：按 `floor(N / 100)` 选 `k`

为避免模块过小，后续引入了基于节点数的动态 `k`：

\[
k = \left\lfloor \frac{N}{100} \right\rfloor
\]

这一方案能够明显放大模块，但部分 case 会使模块整体偏向接近 `100`，即容易贴近当前 `max_module_size` 上限。

#### （3）当前方案：search-based `k` selection

当前版本采用 search-based 的 `k` 选择方式。其具体逻辑不是将多个指标加权成一个总分，而是按“候选生成 -> 指标计算 -> 分层筛选 -> 并列判定”的顺序进行：

1. 设定目标模块大小范围 `[50, 60, 70, 80, 90, 100]`；
2. 对每个 target size 计算候选 `k = ceil(N / target_size)`；
3. 对每个候选 `k`，在 pretrained embedding 上执行 `KMeans(k)`，再按既有模块发现规则过滤 cluster，仅保留满足 `min_module_size <= size <= max_module_size` 且 `module_score >= score_threshold` 的 cluster；其中 `module_score` 为模块内 PascalX 分数均值；
4. 对保留下来的模块，计算该候选 `k` 的汇总指标，包括：`n_modules`、`keep_ratio = n_modules / k`、`median_size`、`mean_size`、`mean_score`、`mean_overlap` 和 `size_distance = |median_size - 76|`；其中 `mean_overlap` 取每个模块与 KEGG pathway 的最大 overlap 比例后再求均值，overlap 定义为 `|module ∩ pathway| / |module|`；
5. 若存在 `n_modules >= 5` 的候选，则仅在这些候选中继续筛选；若不存在，则回退到全部候选；
6. 在候选池中先计算 `max_mean_score` 和 `max_mean_overlap`，优先保留同时满足 `mean_score >= 0.9 * max_mean_score` 且 `mean_overlap >= 0.9 * max_mean_overlap` 的候选；若为空，再放宽到 `0.8`；若仍为空，则使用整个候选池；
7. 在剩余候选中，优先选择 `size_distance` 最小的 `k`；若仍有并列，则依次比较 `keep_ratio`、`mean_overlap` 和 `mean_score`，选择更优者。

其优点在于：

- 不改训练与打分逻辑；
- `k` 能根据 case 规模自动调整；
- 最终模块大小更接近全网络模块分布，便于横向比较。

**表 6-1 不同 `k` 策略下的模块大小中位数比较**

| Case | 模式 | 固定 `k=200` | 动态 `k=floor(N/100)` | search-k |
|---|---|---:|---:|---:|
| 446_504 | Pretrained | 13.0 | 81.0 | 72.0 |
| 446_504 | E2E | 12.0 | 66.0 | 67.0 |
| 446_OCE | Pretrained | 7.0 | 84.0 | 76.5 |
| 446_OCE | E2E | 8.0 | 83.0 | 75.0 |
| MS | Pretrained | 8.0 | 84.5 | 74.0 |
| MS | E2E | 9.0 | 68.0 | 73.0 |
| OCE | Pretrained | 9.0 | 82.0 | 77.5 |
| OCE | E2E | 10.0 | 60.0 | 82.0 |

从表 6-1 可以看出：固定 `k=200` 时，case 模块明显偏小；`N/100` 方案可以放大模块，但部分 case 过大；search-k 后，模块大小整体更接近全网络中位数 `76`，逻辑上更自洽。

### 6.6 当前 case 结果汇总

当前已完成并保留稳定结果的 case 包括 `446_504`、`446_OCE`、`MS`、`OCE` 和新增的 `446_protein`。

**表 6-2 当前 case study 结果汇总**

| Case | genes_total | mapped | missing | duplicate_node | subgraph_nodes | selected_k | Pretrained 结果 | E2E 结果 | scratch best corr |
|---|---:|---:|---:|---:|---:|---:|---|---|---:|
| 446_504 | 2781 | 2687 | 94 | 19 | 2668 | 34 | 29 个模块，中位数 72.0 | 26 个模块，中位数 67.0 | 0.9371 |
| 446_OCE | 1279 | 1236 | 43 | 2 | 1234 | 14 | 10 个模块，中位数 76.5 | 9 个模块，中位数 75.0 | 0.9757 |
| MS | 1616 | 1446 | 170 | 4 | 1442 | 17 | 13 个模块，中位数 74.0 | 12 个模块，中位数 73.0 | 0.9633 |
| OCE | 2096 | 1981 | 115 | 5 | 1976 | 20 | 8 个模块，中位数 77.5 | 15 个模块，中位数 82.0 | 0.9539 |
| 446_protein | 2959 | 2868 | 91 | 8 | 2860 | 36 | 31 个模块，中位数 78.0 | 28 个模块，中位数 72.5 | 0.9368 |

从当前结果看，search-k 方案在不同规模的 case 上都能够把模块大小控制在与全网络更相近的范围内，同时两种运行模式（pretrained 与 e2e）之间的模块大小差距也相对可控。

### 6.7 模块大小分布比较

当前模块大小分布有三个层次：

- 全网络模块：中位数 `76.0`，IQR `64.25 ~ 86.5`；
- 固定 `k=200` 的 case：多数中位数在 `7 ~ 13`；
- search-k 后的 case：多数中位数提升到 `72 ~ 78` 区间。

这说明 case 模块偏小的主要原因是“小图仍沿用全网络固定聚类数”，而不是 pathway 监督本身把模块压小。search-k 的作用不是改变算法目标，而是把聚类粒度调整到与 case 规模相匹配的水平。

![图 6-1 全网络与 case 模块大小分布](assets/case_module_sizes_cases_and_full.svg)

*图 6-1 全网络与固定 `k=200` case 结果的模块大小分布。图片来源：`pathway_guided_refactor/case_study/analysis/module_size_boxplot_cases_and_full.svg`。*

![图 6-2 固定 `k=200` 与动态 `k` 对比](assets/case_module_sizes_fixed_vs_dynamic.svg)

*图 6-2 固定 `k=200` 与动态 `k=floor(N/100)` 的模块大小分布比较。图片来源：`pathway_guided_refactor/case_study/analysis/module_size_boxplot_fixed200_vs_dynamick.svg`。*

---

## 7. 工程化整理与可复用流程

### 7.1 工程化整理的必要性

随着项目推进，原始实现逐渐暴露出两个问题：

1. 单文件脚本不断增长，不利于维护；
2. 全网络训练、模块发现和 case study 逻辑耦合较深，不利于复用。

因此，在不改变算法主体的前提下，对项目进行了工程化重构。

### 7.2 当前工程化结构

当前 `pathway_guided_refactor/` 的主干结构如下。

```text
pathway_guided_refactor/
├─ pathway_guided_refactor/
│  ├─ data.py
│  ├─ model.py
│  ├─ losses.py
│  ├─ discovery.py
│  ├─ trainer.py
│  └─ cli.py
├─ case_study/
│  ├─ run_case_study.py
│  └─ search_k_and_run.py
└─ README.md
```

各模块职责概括如下：

- `data.py`：pathway 数据与 PascalX 数据读取；
- `model.py`：PathwayGuidedGNN 主体；
- `losses.py`：pathway contrastive 相关损失；
- `discovery.py`：聚类、模块过滤、pathway 注释；
- `trainer.py`：训练流程；
- `run_case_study.py`：读取 case、构造诱导子图，复用 pretrained/scratch 两种模式；
- `search_k_and_run.py`：在不改算法的前提下，为 case 自动搜索更合适的 `k`。

### 7.3 当前可复用流程

当前 case study 复用流程已经形成比较稳定的步骤：

1. 读取 case 输入文件；
2. 用 `id_mapping.csv` 和 `aligned_index.tsv` 做节点映射；
3. 从全网络抽取诱导子图；
4. 根据设定策略确定 `k`；
5. 分别运行 `pretrained inference` 与 `scratch e2e`；
6. 输出模块列表、cluster 标签、训练历史与 case 配置。

因此，后续若继续增加新的 case，原则上无需改动算法主体，只需准备符合格式的输入文件即可。

---

## 8. 问题与思考

### 8.1 case 子图规模变化对聚类粒度的影响

case study 中最直接暴露出来的问题是：当子图节点规模远小于全网络时，若仍沿用全网络固定 `k`，模块大小会被机械性压缩。这个问题不是训练是否成功的问题，而是聚类粒度与图规模不匹配的问题。

因此，子图场景中的 `k` 不应再被当作固定常量，而应作为 case 级别的超参数，与子图规模和最终模块大小分布一起考虑。

### 8.2 pathway 监督强度与模块解释性的平衡

消融实验表明，若只看 importance 回归相关系数，去 contrastive 或去 pathway supervision 可能更容易提高 training-fit；但若目标是模块发现，辅助任务仍然对模块形成和功能解释性有意义。

因此，后续模型选择不能只按节点级相关系数排序，还应同时看：

1. 模块数量是否足够；
2. 模块大小是否合理；
3. pathway overlap 是否稳定；
4. benchmark 中的疾病相关性指标是否保持优势。

### 8.3 mapping 缺失对 case 结论的影响

case study 中的 `missing` 既包括外部 ID 映射缺失，也包括节点不在当前有效图集合中的情况。对于输入规模较大的 case，如果 missing 过多，最终子图可能无法完整代表原始基因集合。

因此，在汇报 case 结果时，必须同时附带 mapping 统计，不能只给模块列表。

### 8.4 benchmark 指标与真实生物学价值之间的偏差

benchmark 中的 coverage、conductance 等结构指标仍有参考价值，但不能直接等同于疾病相关模块发现的质量。高 coverage 不一定意味着更好的靶标模块，低 conductance 也不一定意味着更强的生物学解释性。

本项目更关心的仍是：

1. 模块是否聚焦高 PascalX 信号；
2. 模块是否能够对应已有 pathway；
3. 模块规模是否适合后续解释与使用。

### 8.5 后续工作计划

结合当前项目状态，后续可以继续推进以下工作：

1. 对 `k-search` 做更系统的评估，例如扩大 target size 范围、增加不同随机种子下的稳定性比较；
2. 进一步整理 benchmark 结果，补齐尚未形成稳定输出的方法；
3. 对 `structure` 模态的表示质量、融合方式和调参策略做单独分析；
4. 将实验记录、图表汇总和 case summary 进一步脚本化，减少人工整理成本；
5. 在 case 模块基础上继续做 pathway 富集与生物学解释分析。

---

## 附录：关键文件与结果目录

### A.1 关键代码入口

- 原始方法实现：`train_pathway_guided.py`
- benchmark 入口：`benchmark_methods.py`
- 工程化框架说明：`docs/pathway_guided_framework.md`
- case 流程：`pathway_guided_refactor/case_study/run_case_study.py`
- `k-search` 流程：`pathway_guided_refactor/case_study/search_k_and_run.py`

### A.2 关键结果目录

- 全网络结果：`outputs/pathway_guided/`
- benchmark 结果：`outputs/benchmark/`
- 消融实验结果：`outputs/abl*`、`outputs/ablation_summary_seed42.tsv`、`outputs/ablation_report_seed42/`
- case search-k 结果：`pathway_guided_refactor/case_study/results_k_search_20260328/`
- 新增 `446_protein` 结果：`pathway_guided_refactor/case_study/results_k_search_446_protein_20260328/`

### A.3 关键图表文件

- 全网络训练曲线：`outputs/pathway_guided/training_curves.png`
- benchmark 图：`outputs/benchmark/comparison_metrics.png`、`outputs/benchmark/method_ranking.png`
- 消融图：`outputs/ablation_report_seed42/figures/`
- case 模块大小分布图：`pathway_guided_refactor/case_study/analysis/`
