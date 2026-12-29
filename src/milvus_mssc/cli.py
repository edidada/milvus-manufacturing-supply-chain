"""Command-line interface for the Milvus manufacturing supply-chain application."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from typing import Sequence

from . import __version__
from .config import Settings
from .data_loader import load_materials_csv
from .domain import LastAction, LifecycleStatus, MaterialRecord, SearchFilters
from .embeddings import Embedder, HashingTextEmbedder
from .memory_store import InMemoryVectorStore
from .ports import VectorStore
from .service import MaterialIntelligenceService


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="milvus-mssc",
        description=(
            "制造业售后供应链物料智能检索（Milvus 混合检索）。"
            "默认连接 MILVUS_URI 指定的 Milvus 服务；使用 --backend memory 可在不启动 Milvus 的情况下运行。"
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    # Runtime options can be supplied either before or after the subcommand.
    _add_runtime_options(parser, defaults=True)

    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND")

    index_parser = subparsers.add_parser("index", help="将 --csv 指定的物料主数据写入向量库")
    _add_runtime_options(index_parser, defaults=False)
    index_parser.set_defaults(handler=_handle_index)

    search_parser = subparsers.add_parser("search", help="相似物料检索")
    _add_runtime_options(search_parser, defaults=False)
    search_parser.add_argument("query", help="查询描述，例如：深沟球轴承 6205 双面橡胶密封")
    search_parser.add_argument("--limit", type=int, default=10)
    search_parser.add_argument("--category", help="按物料分类精确过滤")
    search_parser.add_argument("--model", dest="compatible_model", help="按适配机型过滤")
    search_parser.add_argument(
        "--status",
        action="append",
        choices=[status.value for status in LifecycleStatus],
        help="按生命周期状态过滤，可重复指定",
    )
    search_parser.set_defaults(handler=_handle_search)

    classify_parser = subparsers.add_parser("classify", help="物料自动分类")
    _add_runtime_options(classify_parser, defaults=False)
    classify_parser.add_argument("description", help="待分类物料描述")
    classify_parser.add_argument("--top-k", type=int, default=5)
    classify_parser.set_defaults(handler=_handle_classify)

    match_parser = subparsers.add_parser("match", help="机型适配物料匹配")
    _add_runtime_options(match_parser, defaults=False)
    match_parser.add_argument("description", help="待匹配物料描述")
    match_parser.add_argument("--model", required=True, help="目标机型编码，例如 AGV-200")
    match_parser.add_argument("--limit", type=int, default=5)
    match_parser.set_defaults(handler=_handle_match)

    advise_parser = subparsers.add_parser("advise", help="采购决策辅助（参考历史决策并提示疑似重复物料）")
    _add_runtime_options(advise_parser, defaults=False)
    advise_parser.add_argument("--description", required=True, help="新物料描述")
    advise_parser.add_argument("--material-code", default="MAT-NEW-000001")
    advise_parser.add_argument("--category", default="未分类")
    advise_parser.add_argument(
        "--model",
        action="append",
        dest="models",
        help="适配机型编码，可重复指定；未指定时使用占位机型 UNASSIGNED",
    )
    advise_parser.add_argument("--supplier-code", default="SUP-NEW-0001")
    advise_parser.add_argument(
        "--lifecycle-status",
        choices=[status.value for status in LifecycleStatus],
        default=LifecycleStatus.ACTIVE.value,
    )
    advise_parser.add_argument(
        "--last-action",
        choices=[action.value for action in LastAction],
        default=LastAction.NEW_PURCHASE.value,
    )
    advise_parser.add_argument("--note", default="", help="备注")
    advise_parser.add_argument("--top-k", type=int, default=5)
    advise_parser.set_defaults(handler=_handle_advise)

    serve_parser = subparsers.add_parser("serve", help="启动 HTTP 服务（FastAPI + Uvicorn）")
    _add_runtime_options(serve_parser, defaults=False)
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8000)
    serve_parser.set_defaults(handler=_handle_serve)

    version_parser = subparsers.add_parser("version", help="输出程序版本（JSON）")
    version_parser.set_defaults(handler=_handle_version)

    return parser


def _add_runtime_options(parser: argparse.ArgumentParser, *, defaults: bool) -> None:
    """Register connection/runtime options; subcommands use SUPPRESS so global values survive."""

    parser.add_argument(
        "--backend",
        choices=("milvus", "memory"),
        default="milvus" if defaults else argparse.SUPPRESS,
        help="向量存储后端：milvus 连接真实 Milvus 服务；memory 为进程内实现（离线演示/测试）",
    )
    parser.add_argument(
        "--csv",
        default=None if defaults else argparse.SUPPRESS,
        help="物料主数据 CSV 路径；提供后会在执行命令前加载并写入向量库",
    )
    parser.add_argument(
        "--collection",
        default=None if defaults else argparse.SUPPRESS,
        help="覆盖 MSS_COLLECTION 指定的 Milvus collection 名称",
    )
    parser.add_argument(
        "--uri",
        default=None if defaults else argparse.SUPPRESS,
        help="覆盖 MILVUS_URI 指定的 Milvus 连接地址",
    )
    parser.add_argument(
        "--embedding-dim",
        type=int,
        default=None if defaults else argparse.SUPPRESS,
        help="覆盖 MSS_EMBEDDING_DIM 指定的向量维度",
    )


def _build_service(args: argparse.Namespace) -> tuple[MaterialIntelligenceService, int]:
    settings = Settings.from_env()
    embedding_dim = args.embedding_dim if args.embedding_dim is not None else settings.embedding_dim
    embedder: Embedder = HashingTextEmbedder(embedding_dim)

    store: VectorStore
    if args.backend == "memory":
        store = InMemoryVectorStore()
    else:
        # Imported lazily so that --backend memory never initializes the Milvus client.
        from .milvus_store import MilvusVectorStore

        overrides: dict[str, object] = {"embedding_dim": embedding_dim}
        if args.uri:
            overrides["milvus_uri"] = args.uri
        if args.collection:
            overrides["collection_name"] = args.collection
        store = MilvusVectorStore.from_settings(replace(settings, **overrides))

    service = MaterialIntelligenceService(store, embedder)
    indexed = 0
    if args.csv:
        records = load_materials_csv(args.csv)
        indexed = service.index_materials(records)
    return service, indexed


def _emit(payload: object) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def _handle_index(args: argparse.Namespace) -> int:
    if not args.csv:
        raise ValueError("--csv is required for the index command")
    _service, indexed = _build_service(args)
    _emit({"indexed": indexed})
    return 0


def _handle_search(args: argparse.Namespace) -> int:
    service, _indexed = _build_service(args)
    filters = SearchFilters(
        category=args.category,
        compatible_model=args.compatible_model,
        statuses=tuple(LifecycleStatus(value) for value in args.status) if args.status else None,
    )
    hits = service.search_materials(args.query, limit=args.limit, filters=filters)
    _emit([hit.model_dump(mode="json") for hit in hits])
    return 0


def _handle_classify(args: argparse.Namespace) -> int:
    service, _indexed = _build_service(args)
    result = service.classify_material(args.description, top_k=args.top_k)
    _emit(result.model_dump(mode="json"))
    return 0


def _handle_match(args: argparse.Namespace) -> int:
    service, _indexed = _build_service(args)
    hits = service.match_machine_model(args.description, args.model, limit=args.limit)
    _emit([hit.model_dump(mode="json") for hit in hits])
    return 0


def _handle_advise(args: argparse.Namespace) -> int:
    service, _indexed = _build_service(args)
    material = MaterialRecord(
        material_code=args.material_code,
        description=args.description,
        category=args.category,
        compatible_models=tuple(args.models or ["UNASSIGNED"]),
        supplier_code=args.supplier_code,
        lifecycle_status=LifecycleStatus(args.lifecycle_status),
        last_action=LastAction(args.last_action),
        buyer_note=args.note,
    )
    advice = service.advise_procurement(material, top_k=args.top_k)
    _emit(advice.model_dump(mode="json"))
    return 0


def _handle_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from .api import create_app

    service, _indexed = _build_service(args)
    uvicorn.run(create_app(service), host=args.host, port=args.port)
    return 0


def _handle_version(_args: argparse.Namespace) -> int:
    _emit({"version": __version__})
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        code = exc.code
        if code is None:
            return 0
        return code if isinstance(code, int) else 2

    handler = getattr(args, "handler", None)
    if handler is None:
        parser.print_help()
        return 2
    try:
        return int(handler(args))
    except (ValueError, OSError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())