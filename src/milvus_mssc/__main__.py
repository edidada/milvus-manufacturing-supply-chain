"""Allow running the CLI with ``python -m milvus_mssc``."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())