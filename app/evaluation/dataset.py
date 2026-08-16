import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class EvalCase:
    """单条评估用例。turns支持多轮,按顺序给同一个agent实例"""

    id:str
    description:str
    turns:list[str]
    # 结果期望
    expected_intent:Optional[str] = None
    expected_keywords:list[str] = field(default_factory=list)
    expected_requires_human:Optional[bool] = None
    # 过程期望
    expected_tools:list[str] = field(default_factory=list)
    min_tool_calls:Optional[int] = None
    max_tokens:Optional[int] = None
    expected_route:Optional[str] = None

    def load_dataset(path:Optional[Path])->EvalCase:
        """从JSON文件加载用例列表,文件格式为{"case":[{EvalCase字段},...]}"""
        with open(path,"r",encoding="utf-8") as f:
            data = json.load(f)
        result_list=[]
        for item in data["cases"]:
            case_obj = EvalCase(**item)
            result_list.append(case_obj)
        return result_list
