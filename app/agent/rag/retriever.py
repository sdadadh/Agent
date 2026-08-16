"""知识库检索器"""


from app.agent.rag.backends import RetrievedChunk, VectorBackend

__all__ = ["KnowledgeRetriever","RetrievedChunk"]

from app.agent.rag.embedder import Embedder


class KnowledgeRetriever:
    """对上层暴露统一接口,对下委托给具体backend"""

    def __init__(self,embedder:Embedder,backer:VectorBackend):
        self._embedder = embedder
        self._backer = backer
        self._loaded = False

    @property
    def backend(self) -> VectorBackend:
        return self._backer

    @property
    def size(self) -> int:
        return self._backer.size()

    def load(self) -> None:
        if self._loaded:
            return
        self._backer.load()

        # 校验embedding模型一致性
        expected = self._backer.expected_embedding_model()
        if expected and expected != self._embedder.model:
            raise ValueError(
                f"索引模型({expected}与当前Embedder模型)"
                f"({self._embedder.model}) 不一致，请重建索引。"
            )
        self._loaded = True

    def search(self,query:str,top_k:int=3) -> list[RetrievedChunk]:
        if not self._loaded:
            self.load()
        q_vec = self._embedder.encode_one(query)
        return self._backer.search(q_vec,top_k=top_k)