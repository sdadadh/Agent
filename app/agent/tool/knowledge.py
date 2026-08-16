"""知识库检索根据,通过向量检索FAQ,政策类问题"""
from pathlib import Path
from typing import Optional

from app.agent.rag.backends import create_backend
from app.agent.rag.embedder import Embedder
from app.agent.rag.retriever import KnowledgeRetriever
from app.config.settings import settings

_retriever:Optional[KnowledgeRetriever]=None

def _create_backend_from_settings():
    """根据setting.rag_backend创建对应后端实例"""
    name = settings.rag_backend.lower()
    if name == "numpy":
        return create_backend("numpy",index_path=Path(settings.kb_index_path))
    elif name == "chroma":
        return create_backend(
            "chroma",
            persist_dir=Path(settings.chroma_persist_dir),
            collection_name=settings.chroma_collection,
        )
    raise ValueError(
        f"未知的RAG后端:{settings.rag_backend}"
    )

def _get_retriever() -> KnowledgeRetriever:
    """获取单例Retriever"""
    global _retriever
    if _retriever is None:
        embedder = Embedder(
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
            model=settings.embedding_model,
        )
        backer = _create_backend_from_settings()
        _retriever = KnowledgeRetriever(embedder=embedder, backer=backer)
        _retriever.load()
    return _retriever

def reset_retriever():
    """清空单例缓存"""
    global _retriever
    _retriever = None

def search_knowledge(query:str,top_k:int=3) -> dict:
    """检索退换货政策,配送说明,会员权益,FAQ等知识内容"""
    if not query or not query.strip():
        return {"success":False,"error":"query不能为空","query":query,"results":[]}

    try:
        retriever = _get_retriever()
    except FileNotFoundError as e:
        return{
            "success":False,
            "error":str(e),
            "backend":settings.rag_backend,
            "query":query,
            "results":[],
        }
    except Exception as e:
        return{
            "success":False,
            "error":f"知识库初始化失败:{e}",
            "backend":settings.rag_backend,
            "query":query,
            "results":[],
        }

    top_k = max(1,min(top_k,5))
    hits = retriever.search(query,top_k)

    return{
        "success":True,
        "query":query,
        "backend":settings.rag_backend,
        "results":[
            {
                "doc":h.chunk.doc,
                "section":h.chunk.section,
                "score":h.score,
                "text":h.chunk.text,
            }
            for h in hits
        ],
    }