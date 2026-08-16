import json
from typing import Optional
from openai import OpenAI

from app.agent.memory.manager import MemoryManage
from app.agent.skills.loader import SkillManager
from app.agent.tool.manager import ToolManager
from app.agent.tool.storage import load_session, save_session, delete_session
from app.agent.summarizer import summarize
from app.config.settings import settings
from app.prompts.customer_service import SYSTEM_PROMPT
from app.schemas.response import CustomerServiceResponse, IntentType


class EcomAgent:

    def __init__(self,session_path:Optional[str]=None):
        # 创建OpenAI客户端
        self.client = OpenAI(
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
        )

        # 记忆参数配置
        self.memory_manager = MemoryManage(
            client=self.client,
            model=settings.model_name,
            user_id=settings.memory_user_id,
            memory_dir=settings.memory_dir,
            memory_enable=settings.memory_enabled,
            max_ltm_facts=settings.max_ltm_facts,
        )

        # Skill配置
        self.skill_manager = SkillManager(
            skills_dir=settings.skills_dir,
            enabled=settings.skills_enabled,
        )
        if settings.skills_enabled:
            from app.agent.tool.skill_tool import set_skill_manager
            set_skill_manager(self.skill_manager)

        # 记忆工具依赖注入
        if settings.memory_enabled:
            from app.agent.tool.memory_tool import set_memory_manager
            set_memory_manager(self.memory_manager)

        # 从配置中读取参数
        self.model = settings.model_name
        self.temperature = settings.temperature
        # 初始化对话历史
        self.raw_messages: list[dict] = []

        # 会话管理参数
        self.session_path = session_path or settings.session_path
        self.history_threshold = settings.history_threshold
        self.history_keep_recent = settings.history_keep_recent

        # 摘要缓存
        self.summary:Optional[str] = None

        # 加载历史会话
        loaded = load_session(self.session_path)
        if loaded:
            self.summary = loaded["summary"]
            self.raw_messages = loaded["messages"]
            if loaded.get("short_term_memory"):
                self.memory_manager.restore_stm(loaded["short_term_memory"])

        # ReAct参数
        self.tool_manager = ToolManager()
        self._tool_manager = ToolManager()
        self.max_react_steps = 5


    @property
    def history_size(self) -> int:
        return len(self.raw_messages)

    def chat(self,user_input:str) -> CustomerServiceResponse:
        """处理用户输出:使用ReAct循环调用工具"""

        self.raw_messages.append({"role":"user","content":user_input})
        self.memory_manager = MemoryManage(
            client=self.client,
            model=self.model,
            user_id=settings.memory_user_id,
            memory_dir=settings.memory_dir,
            memory_enable=settings.memory_enabled,
            max_ltm_facts=settings.max_ltm_facts,
        )
        if settings.memory_enabled:
            from app.agent.tool.memory_tool import set_memory_manager
            set_memory_manager(self.memory_manager)

        final_text = self._react_loop()
        
        # 从文本中提取结构化信息
        result = self._extract_structured_response(final_text)

        # 更新短期记忆
        self.memory_manager.update_short_term(self.raw_messages[-6:])

        self.raw_messages.append({"role":"assistant","content":result.model_dump_json(ensure_ascii=False)})
        # 触发历史压缩
        if len(self.raw_messages) > self.history_threshold:
            self._compress_history()

        # 保存会话到文件
        save_session(
            self.session_path,
            self.raw_messages,
            self.summary,
            short_term_memory=None
        )
        return result

    def save(self) -> None:
        save_session(
            self.session_path,self.raw_messages,self.summary,
            short_term_memory=self.memory_manager.stm_to_dict()
        )

    def _build_messages(self) -> list[dict]:
        """构建完整的消息列表"""
        system_content = SYSTEM_PROMPT

        # Skill_Manager配置
        if self.skill_manager and self.skill_manager.enabled:
            system_content += self.skill_manager.build_catalog_prompt()

        messages:list[dict] = [
            {"role":"system","content":system_content}
        ]
        memory_text = self.memory_manager.build_memory_prompt_sections()
        if memory_text:
            system_content += "\n""\n" + memory_text
            messages[0]["content"] = system_content

        if self.summary:
            messages.append({"role":"system","content":f"以下是此前对话的摘要,用于延续上下文记忆:\n{self.summary}"})
        messages.extend(self.raw_messages)
        return messages

    def _extract_structured_response(self, text:str) -> CustomerServiceResponse:
        """从文本提取结构化信息"""
        try:
            response = self.client.beta.chat.completions.parse(
                model=self.model,
                messages=[
                    {
                    "role":"system",
                    "content":("基于以下客服回复内容,提取结构化信息。"
                        "reply 字段直接使用原文,不要修改或缩减。")
                    },
                    {"role":"user","content":text}
                ],
                temperature=0.0,
                response_format=CustomerServiceResponse,
            )
            parsed = response.choices[0].message.fallback
            if parsed is None:
                return self._extract_structured_fallback(text)
            return parsed
        except Exception:
            return self._extract_structured_fallback(text)

    def _extract_structured_fallback(self, text:str) -> CustomerServiceResponse:
        """当API不支持response_format时,用Prompt引导JSON输出"""

        intent_list = [f'"{e.value}"' for e in IntentType]
        intent_value = ",".join(intent_list)

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role":"system",
                    "content":  ("基于以下客服回复内容，提取结构化信息并输出 JSON。\n"
                        "reply 字段直接使用原文，不要修改或缩减。\n\n"
                        "必须严格按照以下 JSON 格式输出（不要加 markdown 代码块）：\n"
                        "{\n"
                        f'  "intent": <从以下选择: {intent_value}>,\n'
                        '  "confidence": <0.0到1.0的浮点数>,\n'
                        '  "reply": <原文回复内容>,\n'
                        '  "requires_human": <true或false>,\n'
                        '  "follow_up_question": <追问问题或null>\n'
                        "}"
                    ),
                },
                {"role":"user","content":text}
            ],
            temperature=0.0,
        )

        raw = response.choices[0].message.content
        if not raw:
            return CustomerServiceResponse(
                intent=IntentType.OTHER,
                confidence=0.5,
                reply=text,
                requires_human=False,
                follow_up_question=None,
            )
        raw = raw.strip()    
        if raw.startswith("```"):
            raw = raw.split("\n",1)[-1].rsplit("```",1)[0].strip()

        try:
            return CustomerServiceResponse.model_validate_json(raw)
        except Exception as e:
            print(f"提取结构化信息时出错: {e}")
            return CustomerServiceResponse(
                intent=IntentType.OTHER,
                confidence=0.5,
                reply=text,
                requires_human=False,
                follow_up_question=None,
            )
    def _compress_history(self):
        """压缩历史消息,保留最近N条,其余压缩成摘要"""

        # 计算分割点
        keep = self.history_keep_recent
        split_keep = len(self.raw_messages) - keep

        # 调整分割点
        while split_keep > 0 and self.raw_messages[split_keep].get("role") in ("tools",):
            split_keep -= 1

        if split_keep <= 0:
            return

        old_messages = self.raw_messages[:split_keep] #获取老消息
        recent = self.raw_messages[split_keep:] #获取新消息

        # 生成新摘要
        new_summary = summarize(
            client=self.client,
            model=self.model,
            old_messages=old_messages,
            perv_summary=self.summary,
        )
        
        # 更新状态
        self.summary = new_summary
        self.raw_messages = recent
        
        # 打印压缩消息
        print(
            f"\n [已压缩{len(old_messages)}条老消息 -> summary]"
            f"({len(new_summary)}字)\n"
        )

    # 重置对话
    def reset(self):
        self.raw_messages = []
        self.summary = None
        self.memory_manager.reset_short_term()
        delete_session(self.session_path)

    def close(self) -> None:
        self.memory_manager.consolidate_to_long_term(self.raw_messages,self.summary)
        self.tool_manager.close()

    def _react_loop(self) -> str:
        """ReAct循环,调用LLM -> 执行工具 -> 观察结果 -> 重复,直到模型给出最终答案"""
        for step in range(self.max_react_steps):
            messages = self._build_messages()

            # 调用LLM,传入工具定义
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                tools=self.tool_manager.tool_definitions,
            )
            choice = response.choices[0]
            assistant_msg = choice.message

            # 打印思考过程
            if assistant_msg:
                self._print_thought(assistant_msg.content)

            # 判断是否需要工具
            if not assistant_msg.tool_calls:
                # 没有工具调用,说明模型已经给出最终答案
                content = assistant_msg.content or ""
                self.raw_messages.append({"role":"assistant","content":content})
                return content

            # 有工具调用,处理工具调用
            msg_dict = {"role":"assistant","content":assistant_msg.content}
            msg_dict["tool_calls"] = [
                {
                    "id":tc.id,
                    "type":tc.type,
                    "function":{
                        "name":tc.function.name,
                        "arguments":tc.function.arguments,
                    },
                }
                for tc in assistant_msg.tool_calls
            ]
            self.raw_messages.append(msg_dict)

            # 执行每个工具调用
            for tc in assistant_msg.tool_calls:
                func_name = tc.function.name
                func_args = json.loads(tc.function.arguments)

                self._print_action(func_name, func_args)
                result_str = self._tool_manager.execute_tool(func_name, func_args)
                self._print_observation(result_str)

                # 添加工具结果到历史
                self.raw_messages.append({
                    "role":"tool",
                    "tool_call_id":tc.id,
                    "content":result_str,
                })

        # 达到最大步数,则强制返回
        messages = self._build_messages()
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
        )
        content = response.choices[0].message.content or ""
        self.raw_messages.append({"role":"assistant","content":content})
        return content
    def _print_thought(self, text:str) -> None:
        """打印答复"""
        print(f"\n[思考]: {text}")

    def _print_action(self, func_name:str, func_args:str) -> None:
        args_str = ",".join(f"{k}={v!r}" for k,v in func_args.items())
        print(f"调用工具:{func_name}({args_str})")

    def _print_observation(self, result:str) -> None:
        """打印观察"""
        display = result if len(result) <= 300 else result[:300] + " ..."
        print(f"[工具结果]: {display}]")