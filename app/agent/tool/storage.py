import os
from datetime import datetime
from pathlib import Path
from typing import Optional
import json

SESSION_VERSION = 1

def save_session(
        path:str,
        messages:list[dict],
        summary:Optional[str],
        short_term_memory:Optional[dict] = None,
) -> None:
    """把对话状态写入JSON文件中"""

    try:
        file_path = Path(path)
        file_path.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "version": SESSION_VERSION,
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "summary": summary,
            "messages": messages,
            "short_term_memory": short_term_memory,
        }

        # 直接写入文件
        with file_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
    except PermissionError as e:
        print("警告:无法保存会话文件(权限不足)")
        print(f"打印错误:{e}")
    except Exception as e:
        print(f"警告:保存会话失败:{e}")


def load_session(path:str) -> Optional[dict]:
    """读取会话文件,不存在或损坏都返回None(降级为新会话)"""
    file_path=Path(path)
    if not file_path.exists():
        return None

    try:
        with file_path.open("r",encoding="utf-8") as f:
            data=json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        print(f"会话文件损坏,已忽略{e}")
        return None

    if not isinstance(data,dict) or not "messages" in data:
        print("会话文件格式不识别,已忽略")
        return None

    return{
        "summary":data.get("summary"),
        "messages":data.get("messages"),
        "short_term_memory":data.get("short_term_memory"),
    }

def delete_session(path:str) -> None:
    """删除会话文件,不存在时静默"""
    file_path=Path(path)
    if file_path.exists():
        file_path.unlink()
