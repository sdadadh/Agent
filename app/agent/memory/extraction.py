import datetime
import json
from typing import Optional

from openai import OpenAI
from pydantic.v1.json import isoformat

from app.agent.memory.models import MemoryFact
from app.prompts.memory import STM_EXTRACTION_PROMPT, LTM_EXTRACTION_PROMPT


def _build_transcript(messages:list[dict]) -> str:
    """江消息列表格式化为文本摘要"""
    lines=[]
    for msg in messages:
        role=msg.get("role")
        content = msg.get("content")

        if role == "user":
            lines.append(f"用户: {content}")
        elif role == "assistant":
            tool_calls = msg.get("tool_calls") or []
            for tc in tool_calls:
                # func = tc.get("function",{})
                name = tc.get("name","?")
                lines.append(f"客服:[调用工具,{name}]")
            if content:
                lines.append(f"客服: {content}")
        elif role == "tool":
            display = content if len(content) <=200 else content[:200] + "..."
            lines.append(f"[工具结果]: {display}")

    return "\n".join(lines)

def extract_short_term_facts(
        client:OpenAI,
        model:str,
        recent_messages:list[dict],
        existing_facts:list[str],
) -> list[dict]:
    """"从最近对话中提取/更新短期记忆事实"""
    transcript = _build_transcript(recent_messages)
    if not transcript.strip():
        return existing_facts

    existing_texts = "\n".join(f"- {f}" for f in existing_facts) if existing_facts else "(暂无)"
    prompt = STM_EXTRACTION_PROMPT.format(existing_facts=existing_texts)

    response = client.chat.completions.create(
        model=model,
        temperature=0.0,
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": transcript},
        ],
    )
    raw = response.choices[0].message.content.strip()

    if "无新消息" in raw:
        return existing_facts

    new_facts = [line.strip().lstrip("-") for line in raw.splitlines() if line.strip()]

    if not new_facts:
        return existing_facts

    # 合并去重
    merged = list(existing_facts)
    existing_lower = {f.lower() for f in merged}
    for fact in new_facts:
        if fact.lower() not in existing_lower:
            merged.append(fact)
            existing_lower.add(fact.lower())
    return merged

def extract_long_term_facts(
        client:OpenAI,
        model:str,
        messages:list[dict],
        summary:Optional[str],
        existing_facts:list,
)-> tuple[list[MemoryFact],str]:
    """从完整对话中提取长期记忆"""

    parts = []
    if summary:
        parts.append(f"[对话摘要]\n{summary}")
    transcript = _build_transcript(messages)
    if transcript:
        parts.append(f"[对话内容]\n{transcript}")

    if not parts:
        return [],""

    existing_texts=(
        "\n".join(f"- [{f.category}] {f.content}" for f in existing_facts)
        if existing_facts
        else "(暂无)"
    )
    prompt = LTM_EXTRACTION_PROMPT.format(existing_ltm=existing_texts)

    response = client.chat.completions.create(
        model=model,
        temperature=0.0,
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": "\n\n".join(parts)},
        ],
    )
    raw = response.choices[0].message.content.strip()

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return [],"(提取失败)"

    now = datetime.now().isoformat(timespec="seconds")
    new_facts = []
    for item in data.get("facts", []):
        content = item.get("content","").strip()
        category = item.get("category","other")
        if content:
            new_facts.append(MemoryFact(
                content=content,
                category=category,
                created_at=now,
            ))
    interaction_summary = data.get("interaction_summary","")
    return new_facts,interaction_summary