from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """项目配置,从.env文件中读取"""

    openai_api_key: str = ""
    openai_base_url: str = ""
    model_name:str = ""
    temperature: float = 0.7

    #MCP配置
    mcp_enable: bool = False
    mcp_server_url: str = "http://127.0.0.1:9123/mcp"
    # 会话管理参数
    history_threshold: int = 10
    history_keep_recent:int = 3

    session_path:str = "app/sessions/session.json"

    # Skill技能配置
    skills_enabled: bool = True
    skills_dir: str = "app/agent/skills/definitions"

    # 记忆系统配置
    memory_enabled: bool = True
    memory_user_id:str = "default"
    memory_dir: str = "app/sessions/memory"
    max_ltm_facts:int = 50
    # RAG 配置（第5期）
    embedding_model: str = "text-embedding-v3"
    kb_dir: str = "app/agent/rag/knowledges"
    # 向量后端：numpy（手写余弦，教学透明，零依赖，默认）/ chroma（向量数据库，生产代表，需 pip install chromadb）
    rag_backend: str = "numpy"
    # NumpyBackend 的 JSON 索引路径
    kb_index_path: str = "app/sessions/kb_index.json"
    # ChromaBackend 的持久化目录与 collection 名
    chroma_persist_dir: str = "app/sessions/chroma"
    chroma_collection: str = "ecom_kb"

    model_config= SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

settings = Settings()