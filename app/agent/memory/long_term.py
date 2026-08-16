import datetime
import json
import os
from pathlib import Path
from typing import Optional

from openai import OpenAI
from app.agent.memory.extraction import  extract_long_term_facts
from app.agent.memory.models import MemoryFact


class LongTermMemory:
    """跨会话长期记忆,持久化用户知识"""

    def __init__(self,user_id:str = "default",memory_dir:str="app/session/memory",max_facts:int=50):
        self.user_id = user_id
        self.memory_dir = memory_dir
        self.max_facts = max_facts
        self.facts:list[MemoryFact] =[]
        self.interaction_summaries:list[dict] = []

    @property
    def memory_path(self) -> Path:
        return Path(self.memory_dir) / f"{self.user_id}.json"

    def load(self) -> None:
        """从JSON文件中加载用户的长期记忆"""
        if not self.memory_path.exists():
            return
        try:
            with self.memory_path.open("r",encoding="utf-8") as f:
                data = json.load(f)
        except(json.JSONDecodeError,OSError):
            return

        for item in data.get("facts",[]):
            self.facts.append(MemoryFact(
                content=item["content"],
                category=item.get("category","other"),
                created_at=item.get("created_at", ""),
                source_session=item.get("source_session", ""),
            ))
        self.interaction_summaries = data.get("interaction_summaries",[])

    def save(self) -> None:
        """持久化到JSON文件(原子写入)"""
        Path(self.memory_dir).mkdir(parents=True,exist_ok=True)

        payload={
            "version":1,
            "user_id":self.user_id,
            "updated_at":datetime.now().isoformat(timespec="seconds"),
            "facts":[{
                "content":f.content,
                "category":f.category,
                "created_at":f.created_at,
                "source_session":f.source_session,
            } for f in self.facts],
            "interaction_summaries":self.interaction_summaries
        }

        # 原子写入
        with self.memory_path.open("w",encoding="utf-8") as f:
            json.dump(payload,f,ensure_ascii=False,indent=2)
       

    def add_facts(self,new_facts:list[MemoryFact]) -> None:
        """添加新事实,自动去重并裁剪到max_facts"""
        existing_content = {f.content.lower() for f in self.facts}
        for fact in new_facts:
            if fact.content not in existing_content:
                self.facts.append(fact)
                existing_content.add(fact.content.lower())

        if len(self.facts) > self.max_facts:
            self.facts = self.facts[-self.max_facts:]

    def build_prompt_section(self) -> Optional[str]:
        """生成注入是system prompt的长期记忆片段"""
        if not self.facts and not self.interaction_summaries:
            return None

        parts = []
        if self.facts:
            facts_text="\n".join(f"- [{f.category}] {f.content}"for f in self.facts)
            parts.append(f"该用户的历史记忆(来自过往会话):\n{facts_text}")

        if self.interaction_summaries:
            recent=self.interaction_summaries[-3:]
            summaries_text = "\n".join(f"-{s.get('summary','')}" for s in recent)
            parts.append(f"最近的交互记录:\n{summaries_text}")

        return "\n\n".join(parts)

    def extract_and_save(self,client:OpenAI,model:str,messages:list[dict],summary:Optional[str]) -> None:
        """从会话消息中提取长期记忆事实并保存"""

        new_facts,interaction_summary = extract_long_term_facts(client,model,messages,summary,self.facts)

        if new_facts:
            self.add_facts(new_facts)
        if interaction_summary:
            self.add_interaction_summary(interaction_summary)

        self.save()

    def reset(self) -> None:
        self.facts = []