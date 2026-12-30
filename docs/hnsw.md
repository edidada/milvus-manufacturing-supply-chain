# HNSW 向量索引说明

本文说明 HNSW（Hierarchical Navigable Small World，分层可导航小世界图）的原理、关键参数，以及它在 `milvus-manufacturing-supply-chain` 中的具体用法、边界与调优方法。

## 1. 它是什么

HNSW 是给稠密向量做**近似最近邻检索（ANN, Approximate Nearest Neighbor）**的图索引结构（Malkov & Yashunin, 2016/2018）。它把向量集合组织成一张多层图，查询时从顶层入口点逐层贪心下沉，在底层做束搜索，输出与查询向量最相近的 Top-k。

它解决的是**规模问题**：物料库到百万级后，逐条计算余弦相似度是 $O(N)$ 的暴力扫描，延迟不可接受；HNSW 把查询复杂度降到近似 $O(\log N)$，代价是放弃“100% 精确召回”，召回率通过参数在“精度 ↔ 延迟/内存”之间权衡。

## 2. 结构：分层图

- 每个向量是图中的一个节点，节点之间的边表示“彼此距离近”。
- 图按层堆叠（类似跳表 Skip List 的分层思想）：
  - **最底层（Layer 0）**：包含全部节点，连接较多较近的邻居（短边）；
  - **上层**：节点数按几何分布指数级减少，保留跨越很远的“长跳”边，负责快速缩小搜索范围。
- 每个节点被分配到多高层由随机（几何分布）决定，概率随层数指数下降。

可以把它理解成“世界地图”：先在洲际航线（顶层长跳）上快速定位到目标城市附近，再进入省级道路（中间层）、街道（底层短边）逐步逼近。

## 3. 构建过程（插入节点）

1. 随机决定新节点的最高层 $l$；
2. 从顶层入口点开始，对每一层做贪心搜索，找到该层离新节点最近的若干候选；
3. 用启发式邻居选择算法（保持“近且多样”，避免所有边都指向同一簇）为新节点连出最多 `M` 条边；
4. 反向建立连接；若某个已有邻居的边数超过上限（底层常用 $2M$），则裁剪掉最远的边；
5. 逐层下沉重复，直到第 0 层。

## 4. 查询过程（搜索）

1. 从最高层的入口点 `entry_point` 出发；
2. 在当前层贪心移动：只要某个邻居比当前节点离查询向量更近，就移过去，直到到达局部最优；
3. 下沉到下一层，以当前节点为新的起点重复步骤 2，直到第 0 层；
4. 在第 0 层以 `ef` 为束宽做优先队列搜索，维护“当前最近的 `ef` 个候选”，最终返回 Top-k（要求 `ef >= k`）。

## 5. 关键参数

| 参数 | 作用 | 调大后的影响 |
| :--- | :--- | :--- |
| `M` | 每个节点在每层保留的最大邻边数 | 图更连通、召回更高；内存占用与构建时间上升 |
| `efConstruction` | 构建阶段每层贪心搜索的候选队列长度 | 建出的图质量更好；构建更慢 |
| `ef`（查询期，Milvus 中写在 `params.ef`） | 底层束搜索宽度，需 ≥ 返回的 `limit` | 召回率更高；单次查询延迟上升 |
| `metric_type` | 距离/相似度度量，如 `L2`、`IP`、`COSINE` | 决定图构建与比较使用的度量 |

经验起点：`M=16`、`efConstruction=200`、`ef=64~128`。先用 `ef` 调召回率，召回率不达标时再提高 `M` / `efConstruction` 并重建索引。

## 6. 在本项目中的用法

### 6.1 建在哪里

`src/milvus_mssc/milvus_store.py` 的 `_build_schema` / `_build_index_params`：

- 稠密向量字段：`description_dense`，`FLOAT_VECTOR`，维度由 `MSS_EMBEDDING_DIM` 决定（默认 `256`），向量来源是 `HashingTextEmbedder` 对 `description` 的嵌入（详见 `embeddings.py`）。
- 索引定义：

```python
index_params.add_index(
    field_name=DENSE_FIELD,          # description_dense
    index_name="description_dense_hnsw",
    index_type="HNSW",
    metric_type="COSINE",
    params={"M": 16, "efConstruction": 200},
)
```

- 查询参数：`search()` 中稠密分支 `AnnSearchRequest(param={"metric_type": "COSINE", "params": {"ef": 128}}, anns_field="description_dense", ...)`，常量 `HNSW_EF_SEARCH = 128`。
- 稀疏向量字段 `description_sparse` **不用 HNSW**：它由 Milvus 内建 BM25 Function 在写入时生成，索引是 `SPARSE_INVERTED_INDEX` + `BM25`；标量字段 `category`、`lifecycle_status` 用 `INVERTED` 索引。三者用途不同。

### 6.2 在检索链路中的位置

`MilvusVectorStore.search()` 走的是**混合检索**：

1. 稠密分支：查询向量（`embed(query)` 得到的 256 维向量）走 `description_dense` 的 HNSW + `COSINE`，取 `limit` 条；
2. 稀疏分支：原始查询文本走 `description_sparse` 的 BM25 打分，取 `limit` 条；
3. 两路结果用 `RRFRanker(k=60)` 融合；
4. 取回候选的 `description_dense`，与查询向量重算余弦，写入 `VectorHit.similarity`。

`similarity` 不直接用 HNSW 或 RRF 的分数，而是重算的余弦，原因是：RRF 只是排名融合分数，量纲不可解释；重算余弦后 `classify_material` 的加权投票和 `advise_procurement` 的 `0.92` 重复阈值才有稳定含义。

四个业务用例都复用这一条检索链路：

| 用例 | 过滤条件 | 说明 |
| :--- | :--- | :--- |
| `search_materials` | 可选 `category` / `compatible_model` / `statuses` / `exclude_material_code` | 相似物料检索 |
| `classify_material` | 无 | 取 Top-5 邻居做相似度加权投票得到品类与置信度 |
| `match_machine_model` | `ARRAY_CONTAINS(compatible_models, 机型)` | 只在与机型兼容的子集中找近邻 |
| `advise_procurement` | `material_code != 新物料编码` | 排除自身后判断重复、聚合历史动作 |

## 7. 边界与注意事项

- **近似性**：HNSW 不保证 100% 召回；`ef` 太小会漏掉真实最近邻。可接受的漏检率需要按业务验证。
- **带过滤的检索**：过滤表达式（`category ==`、`ARRAY_CONTAINS`、`in`、`!=`）随 `AnnSearchRequest` 的 `expr` 传入，Milvus 只在满足条件的子集里找近邻；当过滤后子集很小或选择性很高时，性能与召回行为会与无过滤场景不同，需按真实数据分布测试。
- **内存占用**：HNSW 图常驻内存，粗估内存 ≈ 向量数据 + 图结构（每节点约 `M × 2 × 4~8` 字节量级，再乘层数系数）；百万级物料需要按此做容量规划。
- **删除与更新**：Milvus 中删除通常标记删除、后续 compaction 回收，频繁增删会使图退化；大批量重建建议新建 Collection 后用别名切换（蓝绿切换）。
- **维度变更**：更换 embedding 模型导致维度变化时，必须重建集合并重新灌入全部物料，不可直接复用旧 HNSW 索引。
- **与 embedding 模型绑定**：当前默认 `HashingTextEmbedder` 是特征哈希（词/数字 + CJK 单字/双字 + L2 归一），HNSW 上的近邻本质是词面相似；替换为中文语义模型时 HNSW 配置与检索链路无需改动，只需实现 `Embedder` 协议。

## 8. 调优清单

1. 固定 embedding 模型与维度，离线建库与在线查询使用同一版本；
2. 用代表性查询集测 Recall@k（对比暴力精确检索的结果）；
3. 先调 `ef`（如 64 → 128 → 256）观察延迟与召回曲线；
4. 召回仍不足时提高 `M`（如 16 → 32）和 `efConstruction`（200 → 400），重建索引；
5. 对高选择性过滤场景单独压测，必要时改为先按标量缩小候选集或拆分集合。

## 9. 参考

- Yu. A. Malkov, D. A. Yashunin. *Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs*. IEEE TPAMI, 2020（arXiv:1603.09320）。
- Milvus 文档：HNSW 索引参数与 `hybrid_search` / `RRFRanker` 说明。