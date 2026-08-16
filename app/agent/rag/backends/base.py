"""向量后端抽象接口"""
from abc import ABC, abstractmethod

from pydantic.dataclasses import dataclass

from app.agent.rag.chunker import Chunk


@dataclass
class RetrievedChunk:
    chunk:Chunk
    score: float

class VectorBackend(ABC):
    """向量索引后端的唯一接口"""

    @abstractmethod
    def upsert(
            self,
            chunks:list[Chunk],
            vectors:list[list[float]],
            embedding_model:str
    ) -> None:
        """全局重建索引"""

    @abstractmethod
    def search(self,query_vector:list[float],tok_p:int) -> list[RetrievedChunk]:
        """按余弦相似度返回TOK-K命中"""

    @abstractmethod
    def size(self) -> int:
        """"当前已索引的chunk数量"""

    @abstractmethod
    def load(self) -> None:
        """从持久化存储加载索引；不存在时抛 FileNotFoundError。"""

    @abstractmethod
    def expected_embedding_model(self) -> str:
        """已持久化索引使用的 embedding 模型名（用于校验）。"""
