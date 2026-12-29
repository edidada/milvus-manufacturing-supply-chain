"""Industrial Milvus application for manufacturing after-sales supply chain.

``milvus_mssc`` implements four use cases on top of a Milvus collection of
material master data:

* similar-material retrieval (dense HNSW + BM25 sparse hybrid search),
* automatic material classification from historical neighbors,
* machine-model compatibility matching with scalar filters,
* procurement decision assistance based on historical buyer decisions.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("milvus-manufacturing-supply-chain")
except PackageNotFoundError:  # pragma: no cover - running from a source tree without install
    __version__ = "0.0.0.dev0"

__all__ = ["__version__"]
