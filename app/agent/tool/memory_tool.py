from typing import Optional

from app.agent.memory.manager import MemoryManage

_memory_manager:Optional[MemoryManage] = None

def set_memory_manager(manager:MemoryManage) -> None:
    """由Agent初始化时调用"""
    global _memory_manager
    _memory_manager = manager

def recall_user_memory(query:str="") -> dict:
    """查询当前用户的记忆信息"""
    if _memory_manager is None or not _memory_manager.memory_enable:
        return {"success":False,"error":"记忆系统未启用"}

    result:dict = {
        "success":True,
        "short_term_facts":_memory_manager.stm.facts,
        "long_term_facts":[
            {"content":f.content,"category":f.category}
            for f in _memory_manager.ltm.facts
        ],
    }

    if _memory_manager.ltm.interaction_summaries:
        result["recent_interactions"] = [
            s["summary"] for s in _memory_manager.ltm.interaction_summaries[-3:]
        ]
    return result