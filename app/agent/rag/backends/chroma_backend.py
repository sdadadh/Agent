""""Chroma向量数据库"""
from pathlib import Path

from app.agent.rag.backends.base import VectorBackend, RetrievedChunk
from app.agent.rag.chunker import Chunk

_EMBEDDING_MODEL_KEY = "embedding_model"

class ChromaBackend(VectorBackend):
    """Chroma嵌入式向量数据库后端"""

    def __init__(self,persist_dir:Path,collection_name:str="ecom_kb") -> None:
        self._persist_dir = Path(persist_dir)
        self._collection_name = collection_name
        self._embedding_model = None
        self._client = None
        self._collection = None
        self._size_cache = None

    def _ensure_client(self):
        """懒加载Chroma客户端"""
        if self._client is not None:
            return
        try:
            import chromadb
        except ImportError as e:
            raise ImportError(
                "chromadb未安装"
            )from e

        self._persist_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(self._persist_dir))

    def upsert(
            self,
            chunks:list[Chunk],
            vectors:list[list[float]],
            embedding_model:str,
    ) -> None:
        if len(chunks) != len(vectors):
            raise ValueError(
                f"chunks与vector长度不一致:{len(chunks)} vs {len(vectors)}"
            )

        self._ensure_client()
        # 全局重建,先删后建
        try:
            self._client.delete_collection(self._collection_name)
        except Exception:
            pass

        self._collection = self._client.create_collection(
            name=self._collection_name,
            metadata={
                _EMBEDDING_MODEL_KEY: embedding_model,
                "hnsw:space":"cosine"
            },
        )

        self._client.add(
            ids = [c.chunk_id for c in chunks],
            embeddings = vectors,
            documents = [c.text for c in chunks],
            metadata=[
                {"doc":c.doc,"section":c.section}
                for c in chunks
            ],
        )

        self._embedding_model = embedding_model
        self._size_cache = len(chunks)

    def search(self,query_vector:list[float],top_k:int) -> list[RetrievedChunk]:
        if self._collection is None:
            self.load()

        result = self._collection.query(
            query_embeddings=[query_vector],
            n_results=top_k,
        )

        ids = result.get("ids",[[]])[0]
        documents = result.get("docs",[[]])[0]
        metadata = result.get("metadata",[[]])[0]
        distances = result.get("distances",[[]])[0]

        out:list[RetrievedChunk] = []
        for cid,doc_text,meta,dist in zip(ids,documents,metadata,distances):
            chunk=Chunk(
                chunk_id=meta.get("chunk_id",cid),
                doc=meta.get("doc",""),
                section=meta.get("section",""),
                text=doc_text,
            )
            score = 1.0 - float(dist)
            out.append(RetrievedChunk(chunk=chunk,score=score))

    def size(self) -> int:
        if self._collection is None:
            try:
                self.load()
            except FileNotFoundError:
                return 0
        if self._size_cache is None:
            self._size_cache = self._collection.count()
        return self._size_cache

    def load(self) -> None:
        self._ensure_client()
        try:
            self._collection = self._client.get_collection(self._collection_name)
        except Exception as e:
            raise FileNotFoundError(
                f"Chroma collection '{self._collection_name}' 不存在于 "
                f"{self._persist_dir}。请先运行 "
                f"`python scripts/build_kb_index.py --backend chroma` 构建索引。"
            ) from e

        meta = self._collection.metadata() or {}
        self._embedding_model = meta.get(_EMBEDDING_MODEL_KEY,"")
        self._size_cache = None

    def expected_embedding_model(self) -> str:
        if not self._embedding_model and self._collection is None:
            try:
                self.load()
            except FileNotFoundError:
                return ""
        return self._embedding_model