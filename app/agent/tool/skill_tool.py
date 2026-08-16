""""技能加载工具:让Agent在ReAct循环中按需加载Skill指令"""
from typing import Optional

from app.agent.skills.loader import SkillManager

_skill_manager:Optional[SkillManager]=None

def set_skill_manager(manager:SkillManager) -> None:
    """由Agent初始化时调用,注入SillManager调用"""
    global _skill_manager
    _skill_manager = manager

def load_skill(skill_name:str) -> dict:
    """加载指令技能的完整指令。Agent调用后按指令处理用户问题"""
    if _skill_manager is None:
        return {"success":False,"error":"技能系统未启用"}
    return _skill_manager.load_skill(skill_name)