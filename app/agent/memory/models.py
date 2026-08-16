"""长期记忆"""
from dataclasses import dataclass


@dataclass
class MemoryFact:
    """一条长期记忆事实"""
    content:str
    category:str
    created_at:str
    source_session:str = ""