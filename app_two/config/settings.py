from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    """项目配置，从 .env 文件读取"""
    
    # 【第1期核心配置】LLM调用参数
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    model_name: str = "gpt-4o-mini"
    temperature: float = 0.7
    
    # 【第1期会话管理】
    session_path: str = "app/sessions/session.json"
    
    # .env 中包含旧 app 项目的配置项，这里声明忽略，避免 extra_forbidden 报错
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

settings = Settings()  # 单例模式，全局唯一实例
