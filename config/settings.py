"""
settings.py 配置管理模块 - 是用Pydantic Settings实现类型安全的配置
.env文件只是存储配置的原材料，本身不会被程序自动识别，需要代码显示的读取
不设置的话，需要在所有需要加载环境变量的文件中写代码显示加载，一处修改，需要多处同步修改
"""
from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path
from typing import Literal


class Settings(BaseSettings):
    """
    配置管理类
    """
    # 项目基本配置
    PROJECT_NAME: str = "企业级RAG智能问答系统"
    PROJECT_VERSION: str = "1.0.0"
    BASE_DIR: Path = Path(__file__).resolve().parent.parent
    # 数据目录
    DATA_DIR: Path = BASE_DIR / "data"
    # 模型目录
    MODELS_DIR: Path = BASE_DIR / "models"
    # 上传目录
    UPLOAD_DIR: Path = BASE_DIR / "upload"

    # 向量库配置
    VECTOR_DIR: Path = BASE_DIR / "vector_db"
    VECTOR_STORE_TYPE: Literal["faiss", "chroma"] = "chroma"
    EMBEDDING_MODEL: str = "bge_small_zh"
    EMBEDDING_DEVICE: str = "cpu"
    CHUNK_SIZE: int = 500
    CHUNK_OVERLAP: int = 50

    # 检索配置
    SEARCH_TOP_K: int = 5
    USE_RERANK: bool = True
    RERANK_MODEL_NAME: str = "bge_rerank_base"

    # LLM配置
    LLM_PROVIDER: Literal["openai", "siliconflow", "ollama"] = "siliconflow"

    # ollama配置
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL_NAME: str = "qwen2.5:7b"

    # openai配置
    OPENAI_API_KEY: str = ""
    OPENAI_BASE_URL: str = "https://api.openai.com/v1/"
    OPENAI_MODEL_NAME: str = "gpt-3.5-turbo"

    # siliconflow配置
    SILICONFLOW_API_KEY: str = "sk-pvggceqpbdklddboaekloztozuvqeqgzdvasxlsfhwvomvfb"
    SILICONFLOW_BASE_URL: str = "https://api.siliconflow.cn/v1/"
    SILICONFLOW_MODEL_NAME: str = "Qwen/Qwen2.5-7B-Instruct"

    # 服务配置
    API_HOST: str = "localhost"
    API_PORT: int = 8000
    STREAMLIT_PORT: int = 8501
    ALLOWED_ORIGINS: list[str] = ["http://localhost:8501"]

    # 日志配置
    LOG_LEVEL: str = "INFO"
    LOG_FILE: Path = BASE_DIR / "app.log"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"


# 实例化全局配置
settings = Settings()

# 确保必要目录存在
for dir_path in [settings.DATA_DIR, settings.MODELS_DIR, settings.UPLOAD_DIR, settings.VECTOR_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)
