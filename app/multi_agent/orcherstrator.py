from typing import Optional

from openai import OpenAI

from app.agent.storage import save_session
from app.agent.summarizer import summarize
from app.agent.tool.manager import ToolManager
from app.config.settings import settings
from app.multi_agent.agents import SubAgent, AGENT_CONFIGS
from app.multi_agent.router import Router
from app.schemas.response import CustomerServiceResponse


class MultiAgentOrchestrator:
    """多Agent编排器,对外接口与EcomAgent一致"""

    def __init__(self,session_path:Optional[str]):
        self.client = OpenAI(
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
        )
        self.model = settings.model_name
        self.temperature = settings.temperature
        self.session_path = session_path or settings.session_path
        self.history_threshold = settings.history_threshold
        self.history_keep_recent = settings.history_keep_recent
        self.max_react_steps = settings.max_react_steps

        #创建Router
        self.router = Router(self.client,self.model)

        # 创建子Agent
        self.agents:dict[str,SubAgent] = {}
        for key,cfg in AGENT_CONFIGS.items():
            tm = ToolManager(
                user_mcp=settings.mcp_enable,
                mcp_server_url=settings.mcp_server_url,
                allowed_tools=cfg["tools"],
            )
            self.agents[key] = SubAgent(
                name=cfg["name"],
                system_prompt=cfg["system_prompt"],
                tool_manager=tm,
                client=self.client,
                model=self.model,
                temperature=self.temperature,
            )

            # 对话历史
            self.raw_messages:list[dict] = []
            self.summary:Optional[str] = None


    @property
    def history_size(self)->int:
        return len(self.raw_messages)

    def chat(self,user_input:str) -> CustomerServiceResponse:
        """路由->子Agent流程->结构化提取->返回结果"""
        # 添加用户信息
        self.raw_messages.append({"role":"user","content":user_input})

        # Router判断意图,选择子Agent
        agent_key = self.router.route(user_input,self.raw_messages)
        agent = self.agents[agent_key]
        print(f"\n🔀 [路由] → {agent.name}")

        #构建消息列表
        messages = self._build_messages(agent)

        # 子Agent执行ReAct循环
        final_text,new_messages = agent.handle(messages,max_steps=self.max_react_steps)

        self.raw_messages.extend(new_messages)

        # 提取结构化结果
        result = self._extract_structured_response(final_text)

        # 添加助手消息到历史
        self.raw_messages.append(
            {"role":"assistant","content":result.model_dump_json(ensure_ascii=False)}
        )

        # 历史压缩
        if len(self.raw_messages)>self.history_threshold:
            self._compress_history()

        # 持久化对话
        save_session(
            self.session_path,self.raw_messages,self.summary,
        )
        return result

    def _build_messages(self,agent:SubAgent) -> list[dict]:
        """用子Agent的system prompt构建消息列表"""
        system_content = agent.system_prompt

        messages:list[dict] = [
            {"role":"system","content":system_content},
        ]

        # 摘要prompt
        if self.summary:
            messages.append({"role":"system","content":f"以下是此前对话的摘要,用于延续上下文记忆:\n{self.summary}"})

        # 原始对话历史
        messages.extend(self.raw_messages)
        return messages

    def _compress_history(self) -> None:
        keep = self.history_keep_recent
        split = len(self.raw_messages) - keep
        while split > 0 and self.raw_messages[split].get("role") in ("tool",):
            split -=  1
        if split<=0:
            return
        old_messages = self.raw_messages[:split]
        recent = self.raw_messages[split:]

        new_summary = summarize(
            client=self.client,
            model=self.model,
            old_messages=old_messages,
            perv_summary=self.summary,
        )
        self.summary = new_summary
        self.raw_messages = recent
        print(
            f"\n💾 [已压缩 {len(old_messages)} 条老消息 → summary "
            f"({len(new_summary)} 字)]\n"
        )