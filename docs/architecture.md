# 架构设计说明

## 1. 业务背景

制造业售后供应链中，物料主数据包含上百万个物料编号，每个物料带有文字描述、分类、适配机型、供应商、历史采购决策等信息。新采购员面对新物料时，需要回答四个问题：

1. 库里有没有描述相似的存量物料？
2. 这个物料应该归到哪个分类？
3. 它适配哪些机型？某机型下有哪些可选物料？
4. 历史上类似物料是怎么处理的（沿用原供应商、替代切换、新增采购、呆滞复用）？

本项目的目标是把这四个问题落到一个 Milvus 混合检索服务上，并在本地/CI 不启动 Milvus 的前提下完成工程验证。

## 2. 分层架构

```text
┌───────────────────────────── 适配层 ─────────────────────────────┐
│  cli.py (argparse)          api.py (FastAPI)                     │
└───────────────────────────────┬──────────────────────────────────┘
                                │ 调用
┌───────────────────────────────▼──────────────────────────────────┐
│  service.py  MaterialIntelligenceService                         │
│  search_materials / classify_material / match_machine_model /    │
│  advise_procurement                                              │
└───────────────┬───────────────────────────────┬──────────────────┘
                │ Embedder 端口                 │ VectorStore 端口
┌───────────────▼───────────────┐ ┌─────────────▼──────────────────┐
│ embeddings.py                 │ │ ports.py                       │
│ HashingTextEmbedder (默认)    │ │ VectorStore Protocol           │
└───────────────────────────────┘ └───────┬───────────────┬────────┘
                                          │               │
                          ┌───────────────▼──┐   ┌────────▼─────────────┐
                          │ milvus_store.py  │   │ memory_store.py      │
                          │ Milvus 适配器    │   │ 进程内参考实现       │
                          └──────────────────┘   └──────────────────────┘
```

- **端口与适配器分离**：`service.py` 只依赖 `Embedder` 与 `VectorStore` 协议，不感知 Milvus SDK；`MilvusVectorStore` 的构造函数接收 `MilvusClient`，只有 `from_settings()` 会真正创建连接。
- **离线可验证**：`InMemoryVectorStore` 实现了与 Milvus 适配器一致的过滤（分类、适配机型、状态、排除自身）和 RRF 融合（k=60）语义；`FakeMilvusClient` 记录对 pymilvus 的调用，用于校验 Schema、索引参数、过滤表达式和结果解析。因此单元测试与 GitHub Actions 的 `test` job 完全不连接 Milvus。
- **真实 Milvus 端到端测试**：`tests/integration/` 使用 `pytest.mark.integration` 并在未设置 `MSS_RUN_MILVUS_INTEGRATION=1` 或 `MILVUS_URI` 时跳过；GitHub Actions 的 `e2e` job 用官方 compose 启动一次性 Milvus Standalone，针对已构建的 wheel 验证 Schema 契约、四个业务用例、Recall@k、p95 延迟、HTTP 与 CLI 契约。测试标准见 `docs/testing.md`。

## 3. Collection Schema 与检索流程

| 字段 | 类型/索引 | 写入方式 |
| --- | --- | --- |
| `material_code` | `VARCHAR(64)` 主键，`auto_id=False` | 业务传入 |
| `description` | `VARCHAR(1024)`，`enable_analyzer=True`，中文分析器 | 业务传入 |
| `category` | `VARCHAR(64)`，INVERTED | 业务传入 |
| `compatible_models` | `ARRAY<VARCHAR(64)>`，`max_capacity=32` | 业务传入（管道符分隔的机型编码） |
| `supplier_code` | `VARCHAR(64)` | 业务传入 |
| `lifecycle_status` | `VARCHAR(16)`，INVERTED | 枚举值字符串 |
| `last_action` | `VARCHAR(32)` | 枚举值字符串 |
| `buyer_note` | `VARCHAR(1024)` | 业务传入 |
| `description_dense` | `FLOAT_VECTOR`，HNSW + COSINE（`M=16`，`efConstruction=200`） | 应用侧 `Embedder` 生成 |
| `description_sparse` | `SPARSE_FLOAT_VECTOR`，SPARSE_INVERTED_INDEX + BM25（`DAAT_MAXSCORE`） | Milvus 内置 BM25 Function 根据 `description` 自动生成，`upsert` 时不传 |

检索流程：

1. 应用侧把查询文本编码为 `query_vector`。
2. `search()` 组装两个 `AnnSearchRequest`：
   - 稠密：`description_dense`，`{"metric_type": "COSINE", "params": {"ef": 128}}`；
   - 稀疏：`description_sparse`，`data=[query_text]`，`{"metric_type": "BM25", "params": {}}`；
   - 两者携带相同的过滤表达式 `expr`（无过滤时为 `None`）。
3. 调用 `hybrid_search(..., ranker=RRFRanker(k=60), limit, output_fields=...)`。
4. 用 `client.get(ids=codes, output_fields=["description_dense"])` 取回向量并计算查询向量与命中物料的余弦相似度，作为 `similarity` 返回。RRF 的 `distance` 作为 `score` 返回。
5. 业务层：分类使用 `similarity` 加权投票；采购决策辅助在 `similarity >= 0.92` 时判定疑似重复物料并优先采用该物料的历史动作。

## 4. 过滤表达式与安全

`build_filter_expression` 将 `SearchFilters` 转换为 Milvus 布尔表达式：

```text
category == "轴承"
  and ARRAY_CONTAINS(compatible_models, "LAPTOP-K14")
  and lifecycle_status in ["active", "eol"]
  and material_code != "MAT-OLD-0001"
```

- 编码类字段（物料编号、机型编码、状态值）必须匹配 `^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$` 后才拼入表达式。
- 分类字符串转义 `\` 与 `"`，并拒绝控制字符与超长字符串。
- `SearchFilters.__post_init__` 与 `MaterialRecord` 的 Pydantic validator 在入口处做同样的约束，形成双重防护。

## 5. 错误处理与编码约定

- 领域校验失败抛出 Pydantic `ValidationError`（FastAPI 返回 422）。
- 业务参数错误（如非法机型编码、`limit <= 0`）抛出 `ValueError`：FastAPI 统一映射为 400，CLI 输出 `{"error": ...}` 到 stderr 并返回退出码 1。
- CLI 所有正常输出为 UTF-8 JSON（`ensure_ascii=False`），便于流水线消费。
- 代码通过 `src` 布局、PEP 621 `[project]` 元数据与 `poetry-core` 构建后端打包；`py.typed` 随包分发。

## 6. 生产环境演进

1. **嵌入模型**：把 `HashingTextEmbedder` 替换为线上语义模型客户端（保留同一 `Embedder` 协议）；建库与查询必须使用同一模型版本与维度。
2. **多模态**：新增 `image_dense` 字段并纳入 `hybrid_search` 多路召回，满足“物料图片”相似检索需求。
3. **规模**：百万级物料采用 `bulk_writer` 离线导入 + 增量 `upsert`；按业务域拆分 Collection 并用 Alias 切换。
4. **一致性**：当前建表使用 `consistency_level="Strong"`，高并发查询场景可改为 `Bounded` 并按业务容忍度调整。
5. **可观测性**：记录检索耗时、命中相似度分布、审核通过率；分类与采购建议保留人工复核。