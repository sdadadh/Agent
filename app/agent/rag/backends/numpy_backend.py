"""手写余弦相似度后端：JSON 持久化 + 全量打分"""
import json
import math
from pathlib import Path

from app.agent.rag.backends.base import VectorBackend, RetrievedChunk
from app.agent.rag.chunker import Chunk


class NumpyBackend(VectorBackend):
    """JSON持久化 + 全量余弦相似度"""

    def __init__(self,index_path:Path):
        self._index_path = index_path
        self._chunks:list[Chunk] = []
        self._vector:list[list[float]] = []
        self._embedding_model:str = ""

    def upsert(
            self,
            chunks:list[Chunk],
            vectors:list[list[float]],
            embedding_model:str
    ) -> None:
        if len(chunks) != len(vectors):
            raise ValueError(
                f"chunks与vectors长度不一样:{len(chunks)} vs {len(vectors)}"
            )
        self._chunks = chunks
        self._vectors = vectors
        self._embedding_model = embedding_model

        # 写入JSON文件
        self._index_path.parent.mkdir(parents=True,exist_ok=True)
        payload={
            "embedding_model":self._embedding_model,
            "chunks":[c.to_dict() for c in chunks],
            "vector":vectors
        }
        self._index_path.write_text(json.dumps(payload,ensure_ascii=False),encoding="utf-8")

    def search(self,query_vector:list[float],top_k:int) -> list[RetrievedChunk]:
        if not self._chunks:
            self.load()

        # 全量打分,计算query与每个向量的余弦相似度
        scored = [
            (idx,self._cosine(query_vector,vec))
            for idx,vec in enumerate(self._vectors)
        ]
        # 降序排列,取Top-K
        scored.sort(key=lambda x: x[1],reverse=True)
        return [
            RetrievedChunk(chunk=self._chunks[idx],score=score)
            for idx,score in scored[:top_k]
        ]

    def size(self) -> int:
        if not self._chunks and not self._index_path.exists():
            self.load()
        return len(self._chunks)

    def load(self) -> None:
        if not self._index_path.exists():
            raise FileNotFoundError(
                f"知识库索引不存在:{self._index_path}\n"
            )
        data = json.loads(self._index_path.read_text(encoding="utf-8"))
        self._embedding_model = data.get("embedding_model","")
        self._chunks = [Chunk(**c) for c in data["chunks"]]
        self._vectors = data["vector"]

    def expected_embedding_model(self) -> str:
        if not self._embedding_model and self._index_path.exists():
            self.load()
        return self._embedding_model

    def _cosine(self,a:list[float],b:list[float]) -> float:
        """手写余弦相似度"""
        dot = 0.0
        na = 0.0
        nb = 0.0
        for x,y in zip(a,b):
            dot += x*y
            na += x*x
            nb = y*y
        if na == 0 or nb == 0:
            return 0.0
        return dot/(math.sqrt(na)*math.sqrt(nb))