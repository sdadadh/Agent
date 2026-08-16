from typing import Optional

from openai import OpenAI

from app.agent.memory.extraction import extract_short_term_facts

"""短期记忆试下"""
class ShortTermMemory:
    """会话短期记忆:从对话中提取结构化事实,增强上下文感知"""

    def __init__(self):
        self.facts:list[str] = []

    def update(self,client:OpenAI,model:str,recent_messages:list[str])->None:
        """从最近的对话消息中提取/更新事实"""
        self.facts = extract_short_term_facts(client,model,recent_messages,self.facts)

    def build_prompt_section(self) -> Optional[str]:
        """生成注入system prompt的短期记忆片段"""
        if not self.facts:
            return None
        fact_text = "\n".join(f"- {f}" for f in self.facts)
        return f"以下是本次对话中提取的用户关键消息(短期记忆): \n{fact_text}"

    def reset(self) -> None:
        self.facts = []

    def to_dict(self) -> dict:
        return {"facts":self.facts}

    @classmethod
    def from_dict(cls,data:dict) -> ShortTermMemory:
        stm = cls()
        stm.facts = data.get("facts",[])
        return stm