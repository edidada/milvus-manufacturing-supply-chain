# 测试体系与端到端（E2E）测试标准

本文说明本项目如何按 **2026 年 12 月工业界最新实践**组织端到端测试，以及这些实践在代码与 GitHub Actions 中的落点。核心原则：**单元测试离线可复现，E2E 测试打在真实 Milvus 与已构建产物上，环境按次创建销毁，每次运行产出可审计证据。**

## 1. 对齐的工业界标准（2026-12）

| 标准 | 2026-12 的通行做法 | 本项目落点 |
| --- | --- | --- |
| 分层测试，边界清晰 | 静态检查 / 单元 / 契约 / 集成 / E2E 各司其职，PR 快速反馈，真实依赖测试独立成 job | `test`（单测矩阵）→ `package`（构建产物）→ `e2e`（真实 Milvus） |
| Ephemeral 环境 | 每次运行创建一次性的真实依赖环境，结束即销毁，不复用共享测试库 | `e2e` job 用官方 compose 启动一次性 Milvus Standalone，`down -v` 清理；每个 session 使用随机 collection `mssc_e2e_<12hex>` 并 teardown 时 `drop_collection` |
| 测试已构建产物（build once, test the artifact） | 构建一次，后续阶段测试同一份 wheel/镜像，而不是重新构建或直接测源码 | `e2e` 通过 `actions/download-artifact@v8` 取 `package` job 的 `python-distributions`，装进干净 venv 后跑测试；CLI 用安装后的 `milvus-mssc` 控制台脚本 |
| 真实依赖优先、禁内存替身 | E2E 必须连真实 Milvus（混合检索、BM25 Function、HNSW、过滤表达式行为无法由 fake 等价） | 服务层、HTTP（真实 uvicorn 子进程）、CLI（子进程）三条链路全部指向真实 Milvus，不使用 `InMemoryVectorStore` |
| 契约断言 | 固定 Schema、索引参数、API 路径、JSON 字段集、错误码，回归即失败 | `test_schema_contract.py`、`/health` + `/openapi.json` 路径集、`SEARCH_HIT_KEYS`、422/400/1/2 退出码断言 |
| 质量与性能门禁 | 向量库 E2E 需验证 Recall@k 与 p95 延迟（而不是只看接口 200） | 用精确余弦排序做基线，断言混合检索对稠密 Top-10 的平均 Recall ≥ 0.9、标注查询 Top-5 命中；预热后 20 次串行查询 p95 < 1000 ms（CI 冒烟 SLO），指标写入 `e2e-metrics.json` |
| 确定性数据与幂等 | 固定种子数据；重复执行结果一致 | 26 条 `data/material_master.csv`；重复 `index` 幂等（仍 26 行）；隔离的临时物料在 `finally` 中删除 |
| 失败路径覆盖 | 不只测 happy path：校验失败、注入尝试、资源不存在、参数非法 | 空查询、`limit=0`、维度不匹配、非法物料编码、过滤表达式注入（`AGV-200" or 1 == 1`）分别触发 `ValueError` / 400 / 422 / 退出码 1 |
| 证据产出（Artifact） | 每次运行保存测试报告、指标、失败时依赖日志，便于审计与复盘 | 上传 `e2e-reports`：`e2e-junit.xml`、`e2e-metrics.json`、`milvus-compose-ps.txt`、`milvus-compose.log`；`if: always()` 收集并在结束时销毁环境 |
| 版本锁定与版本卫生 | Action、运行时、镜像版本一律解析/核对后写入，禁止凭记忆填写 | `AGENTS.md` 要求用 `freshpin resolve`；Action 使用 `@v7`/`@v8` 最新大版本；Milvus 使用 `gh release view v3.0.8` 核实的官方 compose（`milvusdb/milvus:v3.0.8`） |
| 超时与资源纪律 | 每个 job 有 `timeout-minutes`，就绪探测有上限并输出诊断 | `e2e` job `timeout-minutes: 30`；就绪循环 90 次 × 2s，超时打印 compose ps/logs 后失败 |
| 最小权限与凭据卫生 | workflow `permissions: contents: read`；凭据只放在环境变量/secret，不进仓库 | 仓库不存密码；Milvus 默认无认证启动，认证路径由 `Settings` 单测与本地实连验证覆盖；如接入带认证环境通过 `MILVUS_USER`/`MILVUS_PASSWORD` 注入 |

## 2. 测试分层与文件

| 层级 | 位置 | 是否连 Milvus | 断言重点 |
| --- | --- | --- | --- |
| 单元测试 | `tests/test_*.py` | 否（`InMemoryVectorStore` + `FakeMilvusClient`） | 领域校验、嵌入、内存检索语义、Fake 客户端调用契约、API/CLI 输出；Python 3.13 / 3.15 矩阵，覆盖率门槛 75% |
| Schema 契约 | `tests/integration/test_schema_contract.py` | 是 | 字段类型/长度、中文 analyzer、BM25 Function（`description` → `description_sparse`）、HNSW 参数（M=16、efConstruction=200、COSINE）、稀疏/标量索引、建表与写入幂等 |
| 业务 E2E | `tests/integration/test_milvus_e2e.py` | 是 | 四类用例（search/classify/match/advise）、相似度与客户端嵌入一致（±1e-4）、精确近邻召回率、全部过滤组合、重复判定与排除自身、增查改删闭环、异常路径、p95 延迟 |
| HTTP E2E | `tests/integration/test_http_e2e.py` | 是（真实 uvicorn 子进程） | `/health`、`/openapi.json` 路径契约、search/classify/match/procurement-advice、`PUT /materials` 闭环、422/400 错误契约 |
| CLI E2E | `tests/integration/test_cli_e2e.py` | 是（子进程） | `milvus-mssc` 控制台脚本、`version`、`index` 幂等、各子命令 JSON 契约、参数位置（子命令前后）、退出码与 stderr JSON 错误 |

集成/E2E 测试共享 `tests/integration/conftest.py` 的 session 级 fixture：`e2e_settings`（随机 collection）、`e2e_client`、`e2e_store`、`e2e_service`、`e2e_env`、`run_cli`、`http_base_url` / `http_client`、`metrics_report`。

## 3. CI 中的 E2E 流水线

`.github/workflows/ci.yml` 三个 job：

1. **`test`**：Python 3.13 / 3.15，`poetry check --lock` → `poetry install` → `pytest` 带覆盖率门槛（不连接 Milvus，集成测试自动跳过）。
2. **`package`**：`poetry build` 产出 sdist + wheel → `twine check` → 干净 venv 安装 wheel 校验版本与入口点 → 用 wheel 再跑单测 → 上传 `python-distributions`。
3. **`e2e`**（`needs: package`）：
   - 下载 `python-distributions`，在 `/tmp/e2e-venv` 安装 wheel + `pytest` + `httpx`，验证 `milvus-mssc version`；
   - 下载 Milvus `v3.0.8` 官方 `milvus-standalone-docker-compose.yaml`，`docker compose up -d`；就绪门禁：`http://127.0.0.1:9091/healthz` 返回 200 且 `127.0.0.1:19530` TCP 可连（最多 180 秒）；
   - `MSS_RUN_MILVUS_INTEGRATION=1`、`MILVUS_URI=http://127.0.0.1:19530`、`MILVUS_DB_NAME=default` 下运行 `pytest tests/integration -m integration`，产出 `reports/e2e-junit.xml` 与 `reports/e2e-metrics.json`；
   - 无论成败：收集 compose ps/logs、`docker compose down -v --remove-orphans`、上传 `e2e-reports` artifact（保留 14 天）。

## 4. 门禁阈值一览

| 指标 | 阈值 | 说明 |
| --- | --- | --- |
| 稠密 Top-10 经混合检索的平均 Recall | ≥ 0.90 | 以客户端精确余弦排序为 ground truth |
| 标注查询 Top-5 命中 | 4/4 | `LABELED_QUERIES` 中期望物料必须出现在 Top-5 |
| 相似度一致性 | 绝对误差 ≤ 1e-4 | 返回值与 `HashingTextEmbedder` 重算余弦一致（验证存储向量与查询向量同源） |
| 混合检索 p95 延迟 | < 1000 ms | 5 次预热后 20 次串行查询，26 条数据的 CI 冒烟 SLO，非生产容量基准 |
| collection 行数 | 26（增删后回到 26） | 幂等写入与清理验证 |

> 规模说明：以上是功能正确性与回归冒烟门禁。百万级物料的生产容量评估需在代表性数据集上单独做 Recall@k / QPS / p50-p99 基准（参见 `docs/hnsw.md` 调优清单），不在 PR 级 CI 中执行。

## 5. 本地运行策略

- 按项目约定，**测试验证只在 GitHub Actions 执行**，本地 Windows / WSL 不运行 pytest 或 benchmark；WSL 仅用于 Milvus 部署与运维。
- 如需手动触发 E2E：在 GitHub Actions 页面选择 `CI` 工作流执行 `workflow_dispatch`，或推送 `main` / 提交 PR 自动触发。
- 查看证据：`gh run view <run-id>`；下载 `e2e-reports` artifact 可得 JUnit、指标 JSON 与 Milvus 日志。

## 6. 参考

- Milvus 官方文档：Run Milvus with Docker Compose（v3.0.8 发布资产 `milvus-standalone-docker-compose.yaml`）。
- Couchbase《Production Readiness Checklist for Vector and Agent Workloads》（2026-12）：向量索引需测量 Recall@k 与 p95 延迟。
- The AI Database Blog《How to Benchmark a Vector Database》（2026-06）：精确基线 + warmup + 并发延迟指标。
- DEV Community《Cloud-Native Test Automation in CI/CD》（2026-12）：ephemeral 环境、build once、证据产出。