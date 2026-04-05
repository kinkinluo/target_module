# 基于KEGG Pathway的半监督靶标模块发现框架

## 核心思想

**KEGG pathway是天然的功能模块标注**，可以作为弱监督信号：

```
传统方法：无监督聚类 → 不知道"什么是好模块"
新方法：pathway引导 → KEGG告诉我们"功能相关的基因长什么样"
```

## 数据资源

| 资源 | 数量 | 用途 |
|------|------|------|
| KEGG Pathways | 369个 | 功能模块先验 |
| Pathway基因 | 8902个 | 弱监督标签 |
| PascalX分数 | 18000+基因 | 疾病关联 |
| PPI图 | ~500万边 | 物理交互 |

## 框架设计

### 总体架构

```
输入层
├── 多模态嵌入 (序列/结构/网络)
├── PPI图结构
└── KEGG pathway成员关系

↓

表示学习层 (GNN + 对比学习)
├── 图卷积：传播PPI邻居信息
├── Pathway对比：同pathway基因相似
└── 重要性预测：预测PascalX分数

↓

模块发现层
├── 嵌入聚类：基于学到的表示
├── 分数筛选：保留高PascalX模块
└── 连通性约束：确保PPI连通

↓

输出
├── 靶标模块列表
├── 模块-Pathway关联
└── 可解释性报告
```

### 核心创新：三重监督信号

```python
# 1. 节点级监督：预测PascalX分数
loss_pascalx = MSE(predicted_score, true_pascalx)

# 2. 对比监督：同pathway基因相似
loss_contrast = InfoNCE(same_pathway_pairs, random_pairs)

# 3. 图结构监督：链接预测
loss_link = BCE(predicted_links, true_edges)

# 总损失
loss = λ1 * loss_pascalx + λ2 * loss_contrast + λ3 * loss_link
```

---

## 详细设计

### 模块1：Pathway数据处理

```python
class PathwayDatabase:
    """加载和处理KEGG pathway数据"""

    def __init__(self, pathway_dir: str):
        self.pathways = {}      # pathway_id -> set of genes
        self.gene_pathways = {} # gene -> list of pathway_ids
        self._load(pathway_dir)

    def get_positive_pairs(self, genes: list) -> list:
        """获取同pathway的基因对（正样本）"""
        pairs = []
        for pathway_genes in self.pathways.values():
            genes_in_graph = [g for g in pathway_genes if g in genes]
            for i, g1 in enumerate(genes_in_graph):
                for g2 in genes_in_graph[i+1:]:
                    pairs.append((g1, g2))
        return pairs

    def get_pathway_membership(self, genes: list) -> torch.Tensor:
        """获取基因-pathway成员矩阵 [N, P]"""
        # 1 if gene belongs to pathway, else 0
        ...
```

### 模块2：Pathway感知的GNN

```python
class PathwayGuidedGNN(nn.Module):
    """
    结合PPI结构和Pathway信息的图神经网络
    """
    def __init__(self, input_dim, hidden_dim, num_pathways):
        self.encoder = GATEncoder(input_dim, hidden_dim)

        # 多任务头
        self.importance_head = nn.Linear(hidden_dim, 1)     # 预测PascalX
        self.pathway_head = nn.Linear(hidden_dim, num_pathways)  # 预测pathway

    def forward(self, x, edge_index):
        # 编码
        embeddings = self.encoder(x, edge_index)  # [N, hidden]

        # 多任务预测
        importance = self.importance_head(embeddings)  # [N, 1]
        pathway_logits = self.pathway_head(embeddings) # [N, P]

        return embeddings, importance, pathway_logits
```

### 模块3：对比学习损失

```python
class PathwayContrastiveLoss(nn.Module):
    """
    同pathway基因应该有相似的表示
    基于InfoNCE的对比学习
    """
    def __init__(self, temperature=0.1):
        self.temperature = temperature

    def forward(self, embeddings, positive_pairs, num_negatives=5):
        """
        embeddings: [N, D] 节点嵌入
        positive_pairs: [(i, j), ...] 同pathway基因对
        """
        losses = []

        for i, j in positive_pairs:
            # 正样本相似度
            pos_sim = F.cosine_similarity(
                embeddings[i:i+1], embeddings[j:j+1]
            ) / self.temperature

            # 随机负样本
            neg_idx = torch.randint(0, len(embeddings), (num_negatives,))
            neg_sim = F.cosine_similarity(
                embeddings[i:i+1], embeddings[neg_idx]
            ) / self.temperature

            # InfoNCE
            logits = torch.cat([pos_sim, neg_sim])
            labels = torch.zeros(1, dtype=torch.long, device=logits.device)
            loss = F.cross_entropy(logits.unsqueeze(0), labels)
            losses.append(loss)

        return torch.stack(losses).mean()
```

### 模块4：训练流程

```python
def train_pathway_guided(model, data, pathway_db, pascalx_scores, epochs=100):
    """
    三重监督训练
    """
    optimizer = Adam(model.parameters(), lr=1e-3)

    # 预计算正样本对
    positive_pairs = pathway_db.get_positive_pairs(data.gene_list)
    pathway_labels = pathway_db.get_pathway_membership(data.gene_list)

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()

        # 前向
        embeddings, importance, pathway_logits = model(
            data.features, data.edge_index
        )

        # 损失1：PascalX预测（节点级监督）
        loss_imp = F.mse_loss(importance.squeeze(), pascalx_scores)

        # 损失2：Pathway对比（功能相似性）
        loss_contrast = contrastive_loss(embeddings, positive_pairs)

        # 损失3：Pathway预测（多标签分类）
        loss_pathway = F.binary_cross_entropy_with_logits(
            pathway_logits, pathway_labels
        )

        # 总损失
        loss = loss_imp + 0.5 * loss_contrast + 0.1 * loss_pathway

        loss.backward()
        optimizer.step()

        if epoch % 10 == 0:
            print(f"Epoch {epoch}: imp={loss_imp:.4f}, "
                  f"contrast={loss_contrast:.4f}, pathway={loss_pathway:.4f}")

    return model
```

### 模块5：模块发现

```python
def discover_target_modules(model, data, pascalx_scores, pathway_db):
    """
    基于学习到的表示发现靶标模块
    """
    model.eval()

    # 1. 提取嵌入
    with torch.no_grad():
        embeddings, importance, _ = model(data.features, data.edge_index)
    embeddings = embeddings.cpu().numpy()
    importance = importance.squeeze().cpu().numpy()

    # 2. 聚类（使用学到的嵌入）
    # 方法A：K-means
    kmeans = KMeans(n_clusters=200)
    cluster_labels = kmeans.fit_predict(embeddings)

    # 方法B：Pathway引导的层次聚类
    # 初始模块 = 已知pathway的子集
    # 然后扩展高PascalX的邻居

    # 3. 筛选：保留高分模块
    modules = labels_to_modules(cluster_labels)
    high_score_modules = {}

    for mid, nodes in modules.items():
        module_score = np.mean([pascalx_scores[n] for n in nodes])
        if module_score > threshold:
            high_score_modules[mid] = nodes

    # 4. 后处理：确保PPI连通
    connected_modules = enforce_connectivity(high_score_modules, data.G)

    # 5. 注释：关联到已知pathway
    annotated = annotate_with_pathways(connected_modules, pathway_db)

    return annotated
```

---

## 为什么这个方案能成功

### 1. 解决了信用分配问题

```
之前：只有模块级reward → 梯度稀释10000倍
现在：
  - PascalX loss: 每个节点直接监督
  - Pathway loss: 每对节点监督
  - 梯度信号充足！
```

### 2. 利用了真实的生物学先验

```
之前：理化特征 → 与功能无关
现在：KEGG pathway → 真正的功能模块

Pathway告诉模型：
  - "这些基因功能相关，应该有相似的表示"
  - "参与信号通路的基因更可能是靶点"
```

### 3. 多任务互相增强

```
任务1（PascalX预测）→ 学习疾病相关性
任务2（Pathway对比）→ 学习功能相似性
任务3（Pathway预测）→ 学习功能归属

三个任务共享表示层，互相提供归纳偏置
```

### 4. 可解释性强

```
发现的模块可以直接关联到已知pathway：
"模块M与PI3K-Akt信号通路重叠70%，且平均PascalX=8.5"

这比"模块得分=9.85"更有生物学意义
```

---

## 实施计划

### Phase 1：数据准备（1天）
- [x] 加载KEGG pathway数据
- [ ] 构建基因-pathway成员矩阵
- [ ] 生成正样本对（同pathway基因）
- [ ] 与PPI图基因对齐

### Phase 2：模型实现（2天）
- [ ] 实现PathwayGuidedGNN
- [ ] 实现PathwayContrastiveLoss
- [ ] 实现多任务训练循环

### Phase 3：训练与调优（1天）
- [ ] 训练模型
- [ ] 验证：PascalX预测相关性 > 0.7
- [ ] 验证：同pathway基因嵌入相似度高

### Phase 4：模块发现与验证（1天）
- [ ] 基于嵌入聚类
- [ ] 筛选高分模块
- [ ] 与已知pathway对比
- [ ] GO富集分析

---

## 预期结果

| 指标 | 端到端方法 | Pathway引导方法 |
|------|-----------|----------------|
| 可训练性 | 依赖捷径 | 明确多任务目标 |
| 生物学意义 | 不确定 | 有pathway验证 |
| 可解释性 | 低 | 高（关联到pathway）|
| 模块连贯性 | 不保证 | 功能相似性约束 |

---

## 总结

这个框架的核心优势：

1. **有意义的监督信号**：PascalX（疾病）+ Pathway（功能）
2. **生物学先验**：KEGG pathway作为"什么是功能模块"的参考
3. **可验证**：模块可以与已知pathway对比
4. **可解释**：每个模块都有pathway注释

这是一个**make sense**的方案，因为它把机器学习和生物学知识正确地结合在了一起。
