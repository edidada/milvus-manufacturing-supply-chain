# milvus-manufacturing-supply-chain

面向制造业售后供应链的 Milvus 工业界应用示例：把物料主数据（物料编号、文字描述、分类、适配机型、历史采购决策）写入 Milvus，提供**相似物料检索、物料自动分类、机型适配匹配、采购决策辅助**四类能力。

> 背景：工业界对 Milvus 的应用主要集中在非结构化数据的相似性检索上。在制造企业（如联想）的售后供应链中，Milvus 被用于管理上百万个物料编号——把物料的文字描述、图片、适配机型等信息转化为向量，实现物料自动分类与机型匹配，并辅助新采购员参考历史决策记录（据公开资料，该应用使库存周转率提升 10%、复盘效率提升超 20%）。本项目是该场景的可运行工程化实现。

## 功能与用例

| 用例 | 服务方法 | HTTP 接口 | CLI 命令 |
| --- | --- | --- | --- |
| 相似物料检索（多模态/多字段检索的文本基线） | `search_materials` | `POST /materials/search` | `milvus-mssc search` |
| 物料自动分类（相似历史物料加权投票） | `classify_material` | `POST /materials/classify` | `milvus-mssc classify` |
| 机型适配匹配（`ARRAY_CONTAINS` 预过滤 + 混合检索） | `match_machine_model` | `POST /materials/match` | `milvus-mssc match --model` |
| 采购决策辅助（历史决策聚合 + 疑似重复物料预警） | `advise_procurement` | `POST /materials/procurement-advice` | `milvus-mssc advise` |

## Milvus 检索设计

Collection 默认名 `manufacturing_materials`，采用稠密向量 + BM25 稀疏向量的混合检索：

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `material_code` | `VARCHAR(64)` 主键 | 物料编号 |
| `description` | `VARCHAR(1024)`，`enable_analyzer=True`，`analyzer_params={"type": "chinese"}` | 物料文字描述，BM25 输入字段 |
| `category` | `VARCHAR(64)`，INVERTED 索引 | 物料分类，用于过滤与分类投票 |
| `compatible_models` | `ARRAY<VARCHAR(64)>`，最多 32 个 | 适配机型，`ARRAY_CONTAINS(compatible_models, "机型编码")` 过滤 |
| `supplier_code` | `VARCHAR(64)` | 供应商编码 |
| `lifecycle_status` | `VARCHAR(16)`，INVERTED 索引 | `active` / `eol` / `obsolete` |
| `last_action` | `VARCHAR(32)` | 历史采购动作：`continue_supplier` / `substitute` / `new_purchase` / `reuse_stock` |
| `buyer_note` | `VARCHAR(1024)` | 历史采购决策备注 |
| `description_dense` | `FLOAT_VECTOR(dim=256)`，HNSW + COSINE（`M=16`, `efConstruction=200`, 查询 `ef=128`） | 语义召回 |
| `description_sparse` | `SPARSE_FLOAT_VECTOR`，`SPARSE_INVERTED_INDEX` + `BM25` | 由 Schema 内置 `Function(type=BM25)` 根据 `description` 服务端生成，负责料号/型号等词法召回 |

检索时两路召回（稠密 + BM25）分别带同一份标量过滤表达式，再用 `RRFRanker(k=60)` 融合。响应中 `score` 是 RRF 融合分数，`similarity` 是稠密向量余弦相似度（重复物料判定使用 `similarity >= 0.92`）。

所有进入 Milvus 过滤表达式的编码（物料编号、机型编码、状态值）都先经过 `^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$` 校验，分类字符串做双引号/反斜杠转义，避免表达式注入。

> 说明：默认的 `HashingTextEmbedder` 是基于 BLAKE2b 特征哈希的中文/英文词法向量（CJK 单字 + 双字、ASCII 词/数字），零依赖、确定性，便于离线演示与 CI。生产环境请实现 `Embedder` 协议接入真实语义模型（例如中文 embedding 模型，或多模态模型同时编码物料图片），`MilvusVectorStore` 的 `embedding_dim` 需与模型输出维度保持一致。

## 快速开始（Poetry）

```bash
poetry install
```

### 离线运行（不启动 Milvus）

`--backend memory` 使用进程内 `InMemoryVectorStore`，其过滤与 RRF 融合语义与 Milvus 适配器一致，本地无需任何 Milvus 服务：

```bash
poetry run milvus-mssc --backend memory --csv data/material_master.csv search "深沟球轴承 6205 双面橡胶密封" --limit 3
poetry run milvus-mssc --backend memory --csv data/material_master.csv classify "深沟球轴承 6207-2RS 内径35mm 外径72mm 双面橡胶密封"
poetry run milvus-mssc --backend memory --csv data/material_master.csv match "无刷直流电机 24V 120W 霍尔传感器" --model AGV-200
poetry run milvus-mssc --backend memory --csv data/material_master.csv advise --description "深沟球轴承 6205-2RS 内径25mm 外径52mm 宽度15mm 双面橡胶密封 低噪声" --model LAPTOP-K14
```

### 连接 Milvus 运行

```bash
export MILVUS_URI="http://127.0.0.1:19530"   # 或 Zilliz Cloud 的 https 地址；TLS 开启时使用 https://
export MILVUS_USER="root"
export MILVUS_PASSWORD="your-password"       # 或改用 export MILVUS_TOKEN="root:your-password"
export MILVUS_DB_NAME="default"
poetry run milvus-mssc index --csv data/material_master.csv
poetry run milvus-mssc search "深沟球轴承 6205 双面橡胶密封" --category 轴承 --model LAPTOP-K14
poetry run milvus-mssc serve --host 0.0.0.0 --port 8000
```

也可以直接用 Uvicorn 工厂启动 HTTP 服务：

```bash
MILVUS_URI=http://127.0.0.1:19530 poetry run uvicorn "milvus_mssc.api:build_app_from_settings" --factory --host 0.0.0.0 --port 8000
```

### HTTP API 示例

```bash
curl -s http://127.0.0.1:8000/health

curl -s -X POST http://127.0.0.1:8000/materials/search \
  -H 'Content-Type: application/json' \
  -d '{"query": "深沟球轴承 6205 双面橡胶密封", "limit": 3, "statuses": ["active"]}'

curl -s -X POST http://127.0.0.1:8000/materials/procurement-advice \
  -H 'Content-Type: application/json' \
  -d '{"material": {"material_code": "MAT-NEW-000001", "description": "深沟球轴承 6205-2RS 内径25mm 外径52mm 宽度15mm 双面橡胶密封 低噪声", "category": "未分类", "compatible_models": ["LAPTOP-K14"], "supplier_code": "SUP-NEW-0001"}}'
```

API 文档在服务启动后可访问 `/docs`。

### 环境变量

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `MILVUS_URI` | `http://localhost:19530` | Milvus 连接地址（TLS 关闭用 `http://`，开启用 `https://`） |
| `MILVUS_TOKEN` | 空 | 认证 token，例如 `root:Milvus`；与 `MILVUS_USER`/`MILVUS_PASSWORD` 二选一 |
| `MILVUS_USER` | 空 | 用户名（需与 `MILVUS_PASSWORD` 同时设置） |
| `MILVUS_PASSWORD` | 空 | 密码（需与 `MILVUS_USER` 同时设置） |
| `MILVUS_DB_NAME` | 空（服务端默认 `default`） | 数据库名 |
| `MSS_COLLECTION` | `manufacturing_materials` | Collection 名称 |
| `MSS_EMBEDDING_DIM` | `256` | 稠密向量维度，需与 Embedder 一致 |

## 测试与 CI

- 单元测试全部基于 `InMemoryVectorStore` 与 `FakeMilvusClient`，**不启动、不连接 Milvus**：`poetry run pytest --cov=milvus_mssc`
- 端到端（E2E）测试位于 `tests/integration/`，使用 `pytest.mark.integration`，默认跳过；仅当同时设置 `MSS_RUN_MILVUS_INTEGRATION=1` 和 `MILVUS_URI` 时执行。覆盖真实 Milvus 的 Schema/索引契约、四个业务用例、Recall@k、p95 延迟冒烟、HTTP（真实 uvicorn 子进程）与 CLI（子进程）契约；详见 `docs/testing.md`。
- GitHub Actions（`.github/workflows/ci.yml`）：
  1. `test`：Python 3.13 / 3.15 矩阵下 `poetry check --lock` → `poetry install` → `pytest`（覆盖率门槛 75%）。
  2. `package`：`poetry build` 生成官方 PyPI 格式的 sdist 与 wheel → `twine check` → 在干净 venv 中安装 wheel 并校验版本/入口点 → 用已安装的 wheel 再跑一遍测试 → 上传 `dist/*` 构建产物。
  3. `e2e`：下载构建产物安装到干净 venv → 用官方 compose 启动一次性 Milvus Standalone v3.0.8 → 就绪探测（`/healthz` + 19530 端口）→ 运行 `pytest tests/integration -m integration` → 上传 JUnit、指标与 Milvus 日志（`e2e-reports`）→ 销毁环境。

## 目录结构

```text
src/milvus_mssc/
  domain.py        # Pydantic 领域模型、枚举、过滤条件
  embeddings.py    # Embedder 协议、HashingTextEmbedder、余弦相似度
  ports.py         # VectorStore 端口与 VectorHit
  milvus_store.py  # Milvus 适配器：Schema、HNSW/BM25 索引、混合检索、过滤表达式
  memory_store.py  # 进程内参考实现（离线 CLI 与单元测试）
  service.py       # 应用服务：四个业务用例
  api.py           # FastAPI 适配器
  cli.py           # argparse CLI（console script: milvus-mssc）
  config.py        # 环境变量配置
  data_loader.py   # 物料主数据 CSV 加载与校验
data/material_master.csv  # 26 条示例物料主数据
docs/architecture.md      # 架构与生产化说明
docs/hnsw.md              # HNSW 向量索引原理、配置与调优说明
docs/testing.md           # 测试体系与 E2E 测试标准（2026-12 对齐）
tests/                    # 单元测试 + 可选集成测试
```

## 生产化建议

- 将 `HashingTextEmbedder` 替换为线上语义模型服务，并保持离线建库与在线查询使用同一模型版本。
- 物料图片可新增 `image_dense` 向量字段（如 CLIP 类多模态向量），与文本向量一起加入 `hybrid_search` 的多路召回。
- 百万级物料批量导入可使用 pymilvus `bulk_writer` 或分批 `upsert`，并配合 Collection 别名做蓝绿切换。
- 在 API 网关侧增加鉴权、限流与审计日志；对分类与采购建议保留人工复核入口。

## License

MIT