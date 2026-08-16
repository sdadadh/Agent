from dataclasses import dataclass, field
from typing import Optional

from app.schemas.response import CustomerServiceResponse


@dataclass
class LLMCallRecord:
    """单次LLM调用的记录"""

    purpose:str
    model:str
    prompt_tokens:int
    completion_tokens:int
    total_tokens:int
    tool_calls:list[dict] = field(default_factory=list)
    latency_ms:float=0.0

@dataclass
class ToolObservation:
    """单次工具调用的输入与返回"""

    name:str
    arguments:str
    result:str

@dataclass
class RunTrace:
    """一条用例完整运行的轨迹"""

    case_id:str
    turns:list[str]
    final_response:Optional["CustomerServiceResponse"] =None
    route:Optional[str]=None
    llm_calls:Optional[LLMCallRecord]=field(default_factory=list)
    tool_observations:list[ToolObservation]=field(default_factory=list)
    error:Optional[str]=None

    @property
    def total_tokens(self)->int:
        for c in self.llm_calls:
            s = sum(c.total_tokens)
        return s

    @property
    def num_llm_calls(self)->int:
        return len(self.llm_calls)

    @property
    def num_tool_calls(self)->int:
        return len(self.tool_observations)

    @property
    def tool_call_name(self)->list[str]:
        """实际调用过的工具名"""
        for obs in self.tool_observations:
            call_name = obs.name
        return call_name

    def to_dict(self)->dict:
        """精简快照,供报告JSON输出"""
        resp = self.final_response
        return {
            "case_id":self.case_id,
            "turns":self.turns,
            "route":self.route,
            "reply":resp.reply if resp else None,
            "intent":resp.intent.value if resp else None,
            "requires_human":resp.requires_human if resp else None,
            "total_tokens":self.total_tokens,
            "num_llm_calls":self.num_llm_calls,
            "num_tool_calls":self.num_tool_calls,
            "tool_calls":self.tool_call_name,
            "error":self.error,
        }