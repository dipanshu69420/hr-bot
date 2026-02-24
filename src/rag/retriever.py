"""
Production HR RAG Retriever
- Semantic chunking (not fixed-size)
- Hybrid search: dense (embeddings) + sparse (BM25)
- Cross-encoder reranking
- Contextual compression
- Supports: PDF job descriptions, policies, resume guidelines
"""

from __future__ import annotations
import hashlib
import time
from typing import Optional
from dataclasses import dataclass

import boto3
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
from langchain.retrievers import ContextualCompressionRetriever
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_core.documents import Document
from langchain_experimental.text_splitter import SemanticChunker
import logging
from langchain.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.embeddings import HuggingFaceEmbeddings

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# Document Schemas
# ──────────────────────────────────────────────

@dataclass
class HRDocument:
    content: str
    doc_type: str
    source: str
    metadata: dict
    checksum: str = ""

    def __post_init__(self):
        self.checksum = hashlib.md5(self.content.encode()).hexdigest()


# ──────────────────────────────────────────────
# HR Retriever
# ──────────────────────────────────────────────

class HRRetriever:
    """
    Production RAG retriever for HR documents.

    FIX 5: OpenSearchVectorSearch was instantiated on __init__ which immediately
    tried to connect to AWS — crashing startup if no AWS env is configured.

    Fix: Lazy initialization. Vector store is only created when first needed
    (on first retrieve() call). Falls back to pure BM25 if no vector store
    is configured, so the bot works locally without any cloud setup.
    """

    def __init__(self, config: Optional[dict] = None):
        self.config = config or {}
        self.embeddings = self._init_embeddings()
        self._vector_store = None          # lazy — initialized on first use
        self._vector_store_failed = False  # don't retry after first failure
        self.reranker = self._init_reranker()
        self._bm25_docs: list[Document] = []

        # ingest any local docs sitting in the workspace `docs/` folder so
        # that RAG lookups work during development and tests.  This mirrors the
        # S3HRDocumentLoader but avoids needing AWS credentials.
        try:
            self._ingest_local_docs()
        except Exception as e:
            logger.warning(f"[RAG] failed to ingest local docs: {e}")

        logger.info("✅ HRRetriever initialized (vector store: lazy)")

    def _init_embeddings(self):
        return HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

    def _ingest_local_docs(self) -> None:
        """Scan the `docs/` folder in the workspace and ingest supported files.

        This allows the bot to answer RAG queries from locally added documents
        during development or testing without requiring an S3 bucket.
        """
        import pathlib

        # __file__ is src/rag/retriever.py; we need to go up two levels to
        # reach the repository root where the `docs/` folder lives.
        base_path = pathlib.Path(__file__).parents[2] / "docs"
        if not base_path.exists():
            return

        folder_type_map = {
            "job_descriptions": "job_description",
            "policies": "policy",
            "culture": "culture",
            "benefits": "benefits",
            "resume_guides": "resume_guide",
        }

        hr_docs: list[HRDocument] = []
        for file in base_path.rglob("*"):
            if not file.is_file():
                continue
            if file.suffix.lower() not in {".txt", ".md"}:
                # ignore binaries/pdf for now
                continue
            try:
                text = file.read_text(encoding="utf-8", errors="ignore")
            except Exception as e:
                logger.warning(f"[RAG] failed to read {file}: {e}")
                continue

            doc_type = folder_type_map.get(file.parent.name, file.parent.name)
            hr_docs.append(HRDocument(
                content=text,
                doc_type=doc_type,
                source=str(file),
                metadata={"path": str(file)}
            ))

        if hr_docs:
            self.ingest_documents(hr_docs)

    def _get_vector_store(self):
        """
        Lazily initialize vector store on first use.
        Tries OpenSearch first; falls back gracefully to None (BM25-only mode).
        """
        if self._vector_store is not None:
            return self._vector_store
        if self._vector_store_failed:
            return None

        opensearch_url = self.config.get("opensearch_url", "")
        if not opensearch_url or "your-opensearch-endpoint" in opensearch_url:
            logger.info("[RAG] No OpenSearch URL configured — running in BM25-only mode")
            self._vector_store_failed = True
            return None

        try:
            from langchain_community.vectorstores import OpenSearchVectorSearch
            from opensearchpy import AWSV4SignerAuth

            credentials = boto3.Session().get_credentials()
            auth = AWSV4SignerAuth(credentials, "us-east-1", "aoss")

            self._vector_store = OpenSearchVectorSearch(
                opensearch_url=opensearch_url,
                index_name="hr-documents",
                embedding_function=self.embeddings,
                http_auth=auth,
                use_ssl=True,
                verify_certs=True,
                engine="faiss",
                space_type="l2",
                ef_search=512,
                ef_construction=512,
            )
            logger.info(f"✅ OpenSearch connected: {opensearch_url}")
            return self._vector_store

        except Exception as e:
            logger.warning(f"[RAG] OpenSearch unavailable: {e}")
            logger.warning("[RAG] Falling back to BM25-only retrieval")
            self._vector_store_failed = True
            return None

    def _init_reranker(self) -> Optional[CrossEncoderReranker]:
        try:
            model = HuggingFaceCrossEncoder(
                model_name="cross-encoder/ms-marco-MiniLM-L-6-v2"
            )
            return CrossEncoderReranker(model=model, top_n=3)
        except Exception as e:
            logger.warning(f"[RAG] Reranker init failed: {e} — reranking disabled")
            return None

    # ──────────────────────────────────────────
    # Ingestion Pipeline
    # ──────────────────────────────────────────

    def ingest_documents(self, hr_docs: list[HRDocument]) -> int:
        """Ingest HR documents with semantic chunking."""
        chunker = SemanticChunker(
            embeddings=self.embeddings,
            breakpoint_threshold_type="percentile",
            breakpoint_threshold_amount=95,
        )

        all_chunks: list[Document] = []

        for hr_doc in hr_docs:
            chunks = chunker.create_documents(
                texts=[hr_doc.content],
                metadatas=[{
                    "doc_type": hr_doc.doc_type,
                    "source": hr_doc.source,
                    "checksum": hr_doc.checksum,
                    "ingested_at": time.time(),
                    **hr_doc.metadata,
                }],
            )
            all_chunks.extend(chunks)
            logger.info(f"  → {hr_doc.source}: {len(chunks)} semantic chunks")

        # Add to vector store if available
        vs = self._get_vector_store()
        if vs is not None:
            vs.add_documents(all_chunks)

        # Always index in BM25 (works locally, no cloud needed)
        self._bm25_docs.extend(all_chunks)

        logger.info(f"✅ Ingested {len(all_chunks)} chunks from {len(hr_docs)} documents")
        return len(all_chunks)

    # ──────────────────────────────────────────
    # Retrieval Pipeline
    # ──────────────────────────────────────────

    def retrieve(
        self,
        query: str,
        filters: Optional[dict] = None,
        top_k: int = 5,
        rerank: bool = True,
    ) -> list[Document]:
        """
        Full retrieval pipeline with graceful fallbacks:
        - If OpenSearch available: dense + BM25 ensemble
        - If no OpenSearch: BM25 only
        - If no docs ingested yet: returns empty list (no crash)
        """
        start = time.time()

        if not self._bm25_docs:
            logger.warning("[RAG] No documents ingested yet — returning empty context")
            return []

        vs = self._get_vector_store()

        if vs is not None:
            # Full hybrid: dense + sparse
            dense_retriever = vs.as_retriever(
                search_type="similarity_score_threshold",
                search_kwargs={
                    "k": top_k * 2,
                    "score_threshold": 0.35,
                    "filter": self._build_filter(filters),
                },
            )
            bm25_retriever = BM25Retriever.from_documents(self._bm25_docs)
            bm25_retriever.k = top_k * 2

            ensemble = EnsembleRetriever(
                retrievers=[dense_retriever, bm25_retriever],
                weights=[0.7, 0.3],
            )
            docs = ensemble.invoke(query)
        else:
            # BM25-only fallback (works fully locally)
            bm25_retriever = BM25Retriever.from_documents(self._bm25_docs)
            bm25_retriever.k = top_k * 2
            docs = bm25_retriever.invoke(query)

        # Reranking
        if rerank and docs and self.reranker is not None:
            try:
                docs = self.reranker.compress_documents(docs, query)
            except Exception as e:
                logger.warning(f"[Rerank] Failed: {e}, using retrieval results as-is")

        docs = docs[:top_k]
        elapsed = (time.time() - start) * 1000
        logger.info(f"[RAG] Retrieved {len(docs)} docs in {elapsed:.0f}ms")
        return docs

    def _build_filter(self, filters: Optional[dict]) -> Optional[dict]:
        if not filters:
            return None
        role_access = {
            "candidate": ["job_description", "culture", "benefits", "resume_guide"],
            "recruiter": ["job_description", "policy", "resume_guide", "culture", "benefits"],
            "hiring_manager": ["job_description", "policy", "culture", "benefits"],
        }
        user_role = filters.get("user_role")
        if user_role and user_role in role_access:
            return {
                "bool": {
                    "must": [{"terms": {"doc_type": role_access[user_role]}}]
                }
            }
        return None

    def format_context(self, docs: list[Document]) -> str:
        if not docs:
            return ""
        parts = []
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get("source", "HR Document")
            doc_type = doc.metadata.get("doc_type", "document")
            parts.append(
                f"[Source {i}: {doc_type.upper()} — {source}]\n{doc.page_content}"
            )
        return "\n\n---\n\n".join(parts)


# ──────────────────────────────────────────────
# S3 Document Loader
# ──────────────────────────────────────────────

class S3HRDocumentLoader:
    def __init__(self, bucket: str, region: str = "us-east-1"):
        self.s3 = boto3.client("s3", region_name=region)
        self.bucket = bucket

    def load_all(self) -> list[HRDocument]:
        docs = []
        prefixes = {
            "job-descriptions/": "job_description",
            "policies/": "policy",
            "culture/": "culture",
            "benefits/": "benefits",
            "resume-guides/": "resume_guide",
        }
        for prefix, doc_type in prefixes.items():
            response = self.s3.list_objects_v2(Bucket=self.bucket, Prefix=prefix)
            for obj in response.get("Contents", []):
                key = obj["Key"]
                if key.endswith((".pdf", ".txt", ".docx")):
                    content = self._extract_text(key)
                    if content:
                        docs.append(HRDocument(
                            content=content,
                            doc_type=doc_type,
                            source=f"s3://{self.bucket}/{key}",
                            metadata={"s3_key": key, "size": obj["Size"]},
                        ))
        logger.info(f"✅ Loaded {len(docs)} documents from s3://{self.bucket}")
        return docs

    def _extract_text(self, key: str) -> str:
        try:
            obj = self.s3.get_object(Bucket=self.bucket, Key=key)
            content_type = obj.get("ContentType", "")
            if "pdf" in content_type or key.endswith(".pdf"):
                return self._textract_extract(key)
            else:
                return obj["Body"].read().decode("utf-8", errors="ignore")
        except Exception as e:
            logger.error(f"Failed to extract {key}: {e}")
            return ""

    def _textract_extract(self, key: str) -> str:
        textract = boto3.client("textract", region_name="us-east-1")
        response = textract.detect_document_text(
            Document={"S3Object": {"Bucket": self.bucket, "Name": key}}
        )
        lines = [
            block["Text"]
            for block in response["Blocks"]
            if block["BlockType"] == "LINE"
        ]
        return "\n".join(lines)
