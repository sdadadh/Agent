"""评估沙箱:隔离,客服先地重新跑测试集"""
import tempfile
from pathlib import Path
from typing import Optional

from starlette.routing import Route

from app.config.settings import settings
from app.evaluation.dataset import EvalCase
from app.evaluation.trace import RunTrace


class Sandbox:
    """Agent评估沙箱:构建隔离环境,插桩采集"""

    def __init__(self,model:str = "single",tmp_root:Optional[str]=None):
        self.model = model
        self.tmp_root = Path(tmp_root) if tmp_root else Path(tempfile.mkdtemp(prefix="eval_sandbox_"))
        self.tmp_root.mkdir(exist_ok=True,parents=True)

    def session_path_for(self,case_id:str)->str:
        return str(self.tmp_root / f"{case_id}.json")

    def _build_agent(self,session_path:str):
        """在隔离配置下构建被测Agent"""
        settings.memory_enabled = False
        settings.mcp_enabled = False

        if self.model == "multi":
            from app.multi_agent.orcherstrator import MultiAgentOrchestrator
            return MultiAgentOrchestrator(session_path=session_path)
        from app.agent.chat import EcomAgent
        return EcomAgent(session_path=session_path)

    def run(self,case:EvalCase)->RunTrace:
        """跑一条用例,返回采集到的运行轨迹"""
        trace = RunTrace(case_id=case.id,turns=list(case.turns))
        session_path = self.session_path_for(case.id)

        agent = None
        patches:list[tuple] =[]
        try:
            agent=self._build_agent(session_path=session_path)
            self._instrument(agent,trace,patches)

            result = None
            for turn in case.turns:
                result = agent.chat(turn)
            trace.final_response = result

        except Exception as e:
            trace.error = f"type{e.__name__}:{e}"
        finally:
            for obj,attr,original in patches:
                setattr(obj,attr,original)
            if agent is not None:
                self._close_tool_managers(agent)

        return trace

    def _instrument(self,agent,trace:RunTrace,patches:list[tuple])->None:
        """给共享client,各ToolManger"""
        completions = agent.client.chat.compilations
        patches.append((completions,"create",completions.create))
        completions.create = self._wrap_create(completions.create,trace)

        beta_completions = agent.client.bata.chat.compilations
        patches.append((beta_completions,"parse",beta_completions.parse))
        beta_completions.parse = self._wrap_parse(beta_completions.parse,trace)

        # 工具执行
        for tm in self._tool_managers(agent):
            patches.append((tm,"execute_tool",tm.execute_tool))
            tm.execute_tool = self._wrap_execute_tool(tm.execute_tool,trace)

        # 多Agent路由
        if self.model == "multi" and hasattr(agent,"route"):
            patches.append((agent.route,"route",agent.route.route))
            agent.route.route = self._wrap_route(agent.route.route,trace)

    def _wrap_route(self,route:Route,trace:RunTrace)->Route: