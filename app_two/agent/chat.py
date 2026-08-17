

from typing import Optional

from openai import OpenAI

from app_two.config.settings import settings
from app_two.prompts.customer_service import SYSTEM_PROMPT
from app_two.schemas.response import CustomerServiceResponse, IntentType


class EcomAgent:

    def __init__(self, session_path: Optional[str] = None):
        self.openai_api_key = settings.openai_api_key
        self.openai_base_url = settings.openai_base_url
        self.client = OpenAI(api_key=self.openai_api_key, base_url=self.openai_base_url)
        self.model = settings.model_name
        self.temperature = settings.temperature
        self.session_path = session_path or settings.session_path

        # 初始化对话历史
        self.raw_history = []

    @property
    def history_size(self)->int:
        """返回当前对话历史的条数"""
        return len(self.raw_history)

    def chat(self,user_input:str)->CustomerServiceResponse:
        """与用户进行对话，返回模型的回复"""
        # 将用户输入添加到历史中
        self.raw_history.append({"role":"user","content":user_input})

        # 构建消息列表
        messages = self._build_messages()

        # 调用OpenAI API获取模型回复
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature
        )

        # 获取模型的回复内容
        final_text = response.choices[0].message.content

        # 从文本中提取结构化信息
        result = self._extract_structured_response(final_text)

        # 将模型回复添加到历史中（历史记录必须是字符串，不能是结构化对象）
        self.raw_history.append({"role":"assistant","content":result.reply})

        return result

    def _build_messages(self)->list:
        """构建消息列表，包含系统提示、历史对话和用户输入"""
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT}
        ]
        messages.extend(self.raw_history)
        return messages

    def _extract_structured_response(self, text:str)->CustomerServiceResponse:
        """从模型的文本回复中提取结构化信息"""
        try:
            response = self.client.chat.completions.parse(
                model=self.model,
                messages=[
                    {"role":"system","content":("基于以下客服回复内容,提取结构化信息。""reply字段直接使用原文,不要修改")},
                    {"role":"user","content":text}
                ],
                temperature=0.0,
                response_format=CustomerServiceResponse,
            )
            return response.choices[0].message.parsed  # 返回结构化对象
        except Exception:
            # 备用方案
            return self._extract_structured_fallback(text)

    def _extract_structured_fallback(self, text:str)->str:   
        """备用方案：如果结构化提取失败，用Prompt引导json输出"""
        intent_values = ",".join(f"{e.value}" for e in IntentType)
        response = self.client.chat.completions.create(
            model=self.model,
             messages=[
            {
                "role": "system",
                "content": (
                    "基于以下客服回复内容，提取结构化信息并输出 JSON。\n"
                    "reply 字段直接使用原文，不要修改或缩减。\n\n"
                    "必须严格按照以下 JSON 格式输出（不要加 markdown 代码块）：\n"
                    "{\n"
                    f'  "intent": <从以下选择: {intent_values}>,\n'
                    '  "confidence": <0.0到1.0的浮点数>,\n'
                    '  "reply": <原文回复内容>,\n'
                    '  "requires_human": <true或false>,\n'
                    '  "follow_up_question": <追问问题或null>\n'
                    "}"
                ),
            },
            {"role": "user", "content": text},
        ],
        temperature=0.0,
        )
        # 清除可能存在的markdown标记
        raw = response.choices[0].message.content.strip()
        if raw.startswith("```"):
            raw = raw.split("\n",1)[-1].rstrip("```",1)[0].strip()  # 去掉代码块标记
        return CustomerServiceResponse.model_validate_json(raw)  # 解析为结构化对象