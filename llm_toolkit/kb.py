"""
llm_toolkit.kb — Local knowledge-base layer for the NASP RAG pipeline.

Wraps a persistent **Qdrant** vector store with **fastembed** dense + sparse
(BM25) embeddings.  Two search modes are supported:

* ``"dense"`` — pure cosine-similarity vector search.
* ``"hybrid"`` — dense + BM25 sparse fused via Reciprocal Rank Fusion (RRF).
  Hybrid is the default and recommended mode; it handles proper nouns,
  acronyms, and legal references significantly better than dense alone.

Typical usage
-------------
::

    from llm_toolkit.kb import KnowledgeBase

    kb = KnowledgeBase(path="./data/nasp_kb")
    kb.index(docs=["Benefit A requires …", "Eligibility for B …"])

    hits = kb.search("Am I eligible for benefit A?")
    for h in hits:
        print(h["score"], h["text"])

Data sources
------------
At present, ``index()`` accepts a plain ``list[str]``.  Future releases will
add ``index_csv()``, ``index_xlsx()``, and ``index_docx()`` loaders that
normalise tabular and document content into chunks before calling the same
internal upsert path.

Production note
---------------
The default dense model (``BAAI/bge-small-en``, ~130 MB) is English-only.
For the multilingual NASP deployment (EN / RU / UZ), switch to::

    KnowledgeBase(
        path="./data/nasp_kb",
        dense_model_name="intfloat/multilingual-e5-large-instruct",
    )

The ``multilingual-e5-large-instruct`` model produces 1 024-dimensional
vectors; ``KnowledgeBase`` reads the size from ``_VECTOR_SIZES`` and creates
the Qdrant collection accordingly.  Both models are downloaded automatically
by fastembed on first use; pin a local cache dir via the ``FASTEMBED_CACHE_DIR``
environment variable for fully offline deployments.
"""

from __future__ import annotations

import logging
from typing import Any, Literal, TypedDict

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    Fusion,
    FusionQuery,
    PointStruct,
    Prefetch,
    SparseIndexParams,
    SparseVectorParams,
    VectorParams,
)
from fastembed import SparseTextEmbedding, TextEmbedding

log = logging.getLogger(__name__)


# ── Public return type ─────────────────────────────────────────────────────────


class KBHit(TypedDict):
    """A single result returned by :meth:`KnowledgeBase.search`.

    Attributes
    ----------
    id:
        Internal Qdrant point identifier (deterministic hash of the source
        text; guarantees idempotent upserts for unchanged chunks).
    score:
        Relevance score.  For ``"dense"`` mode this is a cosine similarity in
        ``[0, 1]``.  For ``"hybrid"`` / RRF mode it is a rank-fusion score
        where the top result always scores ``1.0`` and subsequent results
        decrease; ``≥ 0.5`` typically indicates a strong match.
    text:
        The original source chunk that was indexed.
    metadata:
        Any extra payload fields stored alongside the chunk (e.g. ``lang``,
        ``source``, ``scheme``).  Empty dict when no metadata was provided.
    """

    id: int | str
    score: float
    text: str
    metadata: dict[str, Any]


# ── Model registry ─────────────────────────────────────────────────────────────

_DENSE_DEFAULT = "BAAI/bge-small-en"
_SPARSE_DEFAULT = "Qdrant/bm25"

# Maps known dense model IDs to their output vector dimension.
# Add entries here when adopting new embedding models.
_VECTOR_SIZES: dict[str, int] = {
    "BAAI/bge-small-en": 384,
    "BAAI/bge-base-en-v1.5": 768,
    "BAAI/bge-large-en-v1.5": 1024,
    "intfloat/multilingual-e5-large-instruct": 1024,
    "intfloat/multilingual-e5-base": 768,
    "intfloat/multilingual-e5-small": 384,
}


# ── KnowledgeBase ──────────────────────────────────────────────────────────────


class KnowledgeBase:
    """Local Qdrant-backed knowledge base with dense and hybrid search.

    The underlying Qdrant database is persisted to *path* on disk.  The Qdrant
    client and fastembed models are lazy-loaded: the dense and sparse embedding
    models are not downloaded or initialised until the first :meth:`index` or
    :meth:`search` call, keeping import time fast.

    Parameters
    ----------
    path:
        Directory path for the persistent Qdrant database.  Created
        automatically if it does not exist.
    collection:
        Qdrant collection name.  Defaults to ``"knowledge_base"``.  A single
        *path* can host multiple independent collections under different names.
    dense_model_name:
        fastembed dense model identifier.  Defaults to ``"BAAI/bge-small-en"``
        (~130 MB, English-only).  For the multilingual NASP deployment use
        ``"intfloat/multilingual-e5-large-instruct"``.
    sparse_model_name:
        fastembed sparse model identifier used for BM25-style token matching in
        hybrid search.  Defaults to ``"Qdrant/bm25"``.
    """

    def __init__(
        self,
        path: str,
        collection: str = "knowledge_base",
        dense_model_name: str = _DENSE_DEFAULT,
        sparse_model_name: str = _SPARSE_DEFAULT,
    ) -> None:
        self.path = path
        self.collection = collection
        self._dense_model_name = dense_model_name
        self._sparse_model_name = sparse_model_name

        self._client: QdrantClient = QdrantClient(path=path)
        self._dense: TextEmbedding | None = None
        self._sparse: SparseTextEmbedding | None = None

    # ── Lazy model loading ─────────────────────────────────────────────────────

    @property
    def _dense_model(self) -> TextEmbedding:
        """Return the dense embedding model, initialising it on first access."""
        if self._dense is None:
            log.info("Loading dense embedding model '%s' …", self._dense_model_name)
            self._dense = TextEmbedding(self._dense_model_name)
        return self._dense

    @property
    def _sparse_model(self) -> SparseTextEmbedding:
        """Return the sparse embedding model, initialising it on first access."""
        if self._sparse is None:
            log.info("Loading sparse embedding model '%s' …", self._sparse_model_name)
            self._sparse = SparseTextEmbedding(self._sparse_model_name)
        return self._sparse

    # ── Embedding helpers ──────────────────────────────────────────────────────

    def _embed_dense(self, text: str) -> list[float]:
        return list(self._dense_model.embed([text]))[0].tolist()

    def _embed_sparse(self, text: str):
        return list(self._sparse_model.embed([text]))[0]

    # ── Collection lifecycle ───────────────────────────────────────────────────

    def _vector_size(self) -> int:
        """Return the dense vector dimension for the configured model."""
        size = _VECTOR_SIZES.get(self._dense_model_name)
        if size is None:
            log.warning(
                "Unknown vector size for model '%s'; defaulting to 384.  "
                "Add the correct size to _VECTOR_SIZES in kb.py.",
                self._dense_model_name,
            )
            size = 384
        return size

    def _ensure_collection(self) -> None:
        """Create the collection with dense + sparse vector configs if absent."""
        if self._client.collection_exists(self.collection):
            return
        self._client.create_collection(
            collection_name=self.collection,
            vectors_config={
                "dense": VectorParams(
                    size=self._vector_size(),
                    distance=Distance.COSINE,
                )
            },
            sparse_vectors_config={
                "sparse": SparseVectorParams(
                    index=SparseIndexParams(on_disk=False)
                )
            },
        )
        log.info("Collection '%s' created.", self.collection)

    def _drop_collection(self) -> None:
        """Delete the collection if it exists."""
        if self._client.collection_exists(self.collection):
            self._client.delete_collection(self.collection)
            log.info("Collection '%s' dropped.", self.collection)

    # ── Public: indexing ───────────────────────────────────────────────────────

    def index(
        self,
        docs: list[str],
        metadata: list[dict[str, Any]] | None = None,
        overwrite: bool = False,
    ) -> int:
        """Embed and upsert *docs* into the collection.

        Each document is stored with a deterministic integer ID derived from a
        hash of its text.  Re-indexing an unchanged chunk is therefore
        idempotent: the upsert replaces the existing point in place without
        duplicating it.

        Parameters
        ----------
        docs:
            Non-empty list of plain-text chunks to embed and store.  Future
            loaders (``index_csv``, ``index_xlsx``, ``index_docx``) will
            normalise structured content into this same format before calling
            the shared upsert path.
        metadata:
            Optional list of extra payload dicts, one per doc.  Each dict is
            merged into the stored payload alongside the ``"text"`` key.
            Useful for structured fields such as ``lang``, ``source``,
            ``scheme``, or ``eligibility_type``.  If omitted, payloads contain
            only ``"text"``.
        overwrite:
            When ``True``, the collection is dropped and rebuilt from scratch
            before indexing.  When ``False`` (default), incoming points are
            upserted alongside any existing points.

        Returns
        -------
        int
            Number of points upserted.

        Raises
        ------
        ValueError
            If *docs* is empty, or if *metadata* is provided but its length
            differs from *docs*.
        """
        if not docs:
            raise ValueError("docs must be a non-empty list of strings.")
        if metadata is not None and len(metadata) != len(docs):
            raise ValueError(
                f"metadata length ({len(metadata)}) must match docs length ({len(docs)})."
            )

        if overwrite:
            self._drop_collection()

        self._ensure_collection()

        if metadata is None:
            metadata = [{} for _ in docs]

        points: list[PointStruct] = []
        for doc, meta in zip(docs, metadata):
            sparse_emb = self._embed_sparse(doc)
            # Deterministic ID: avoids duplicates when re-indexing unchanged chunks.
            point_id = abs(hash(doc)) % (2**63)
            payload: dict[str, Any] = {"text": doc, **meta}
            points.append(
                PointStruct(
                    id=point_id,
                    vector={
                        "dense": self._embed_dense(doc),
                        "sparse": {
                            "indices": sparse_emb.indices.tolist(),
                            "values": sparse_emb.values.tolist(),
                        },
                    },
                    payload=payload,
                )
            )

        self._client.upsert(collection_name=self.collection, points=points)
        log.info("Upserted %d points into '%s'.", len(points), self.collection)
        return len(points)

    # ── Public: search ─────────────────────────────────────────────────────────

    def search(
        self,
        query: str,
        mode: Literal["dense", "hybrid"] = "hybrid",
        limit: int = 5,
        score_threshold: float | None = None,
        prefetch_limit: int = 20,
    ) -> list[KBHit]:
        """Retrieve the top-*k* most relevant chunks for *query*.

        Parameters
        ----------
        query:
            Natural-language question or statement to look up.
        mode:
            ``"dense"``
                Pure cosine-similarity vector search.  Fast and effective for
                semantic paraphrases, but misses exact-match tokens (acronyms,
                proper nouns, legal references).
            ``"hybrid"``
                Dense + BM25 sparse, fused via Reciprocal Rank Fusion.
                Recommended for production: the RRF top score is always
                ``1.0`` for in-scope queries, while genuinely out-of-scope
                queries drop to ``≤ 0.67`` (see notebook analysis).
        limit:
            Maximum number of hits to return (top-*k*).
        score_threshold:
            Filter out results below this score.  Optional in both modes.
            For ``"hybrid"`` mode a value of around ``0.5`` effectively
            separates queries with matching content from out-of-scope ones.
            For ``"dense"`` mode a value of ``0.72`` is recommended by the
            NASP pipeline spec (``research/workflow.md``).
        prefetch_limit:
            Candidates fetched per sub-index (dense, sparse) before RRF
            fusion.  Only applies to ``"hybrid"`` mode.  Increase for larger
            collections where the initial candidate pool may be shallow.

        Returns
        -------
        list[KBHit]
            Results ordered by descending relevance score.  Each element has
            ``id``, ``score``, ``text``, and ``metadata`` keys.

        Raises
        ------
        ValueError
            If *mode* is not ``"dense"`` or ``"hybrid"``.
        """
        if mode == "dense":
            raw = self._client.query_points(
                collection_name=self.collection,
                query=self._embed_dense(query),
                using="dense",
                limit=limit,
                score_threshold=score_threshold,
            ).points

        elif mode == "hybrid":
            sparse_emb = self._embed_sparse(query)
            query_kwargs: dict[str, Any] = dict(
                collection_name=self.collection,
                prefetch=[
                    Prefetch(
                        query=self._embed_dense(query),
                        using="dense",
                        limit=prefetch_limit,
                    ),
                    Prefetch(
                        query={
                            "indices": sparse_emb.indices.tolist(),
                            "values": sparse_emb.values.tolist(),
                        },
                        using="sparse",
                        limit=prefetch_limit,
                    ),
                ],
                query=FusionQuery(fusion=Fusion.RRF),
                limit=limit,
            )
            if score_threshold is not None:
                query_kwargs["score_threshold"] = score_threshold
            raw = self._client.query_points(**query_kwargs).points

        else:
            raise ValueError(f"mode must be 'dense' or 'hybrid', got {mode!r}.")

        return [
            KBHit(
                id=r.id,
                score=r.score,
                text=r.payload.get("text", ""),
                metadata={k: v for k, v in r.payload.items() if k != "text"},
            )
            for r in raw
        ]

    # ── Public: housekeeping ───────────────────────────────────────────────────

    def count(self) -> int:
        """Return the number of points currently stored in the collection.

        Returns ``0`` if the collection does not exist yet.
        """
        if not self._client.collection_exists(self.collection):
            return 0
        return self._client.count(collection_name=self.collection).count

    def clear(self) -> None:
        """Drop and recreate the collection, removing all stored points."""
        self._drop_collection()
        self._ensure_collection()

    def __repr__(self) -> str:
        return (
            f"KnowledgeBase("
            f"path={self.path!r}, "
            f"collection={self.collection!r}, "
            f"points={self.count()}"
            f")"
        )
