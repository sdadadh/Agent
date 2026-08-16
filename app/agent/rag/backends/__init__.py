"""向量后端:抽象接口"""


from app.agent.rag.backends.base import RetrievedChunk, VectorBackend
from app.agent.rag.backends.numpy_backend import NumpyBackend

__all__=["RetrievedChunk", "VectorBackend", "NumpyBackend", "create_backend"]

def create_backend(name: str,**kwargs) -> VectorBackend:
    """工厂方法:根据名称创建对应后端"""

    name=(name or "numpy").lower()
    if name == "numpy":
        return NumpyBackend(index_path=kwargs["index_path"])
    if name == "chroma":
        from app.agent.rag.backends.chroma_backend import ChromaBackend

        return ChromaBackend(
            persist_dir=kwargs["persist_dir"],
            collection_name=kwargs.get("collection_name","ecom_kb"),
        )
    raise ValueError(f"未知的RAG后端:{name}(可选:numpy/chroma)")