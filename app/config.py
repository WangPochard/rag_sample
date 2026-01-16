from pydantic_settings import BaseSettings
from functools import lru_cache
from typing import Optional

class Settings(BaseSettings):
    """應用程式設定"""
    
    # Database
    postgres_host: str
    postgres_port: int
    postgres_db: str
    postgres_user: str
    postgres_password: str
    
    # Ollama
    ollama_ip: str
    ollama_port: int
    ollama_model: str
    embedding_model: str
    
    # RAG
    chunk_size: int = 800
    chunk_overlap: int = 80
    top_k: int = 4
    embedding_dimension: int = 384
    
    # Computed properties
    @property
    def database_url(self) -> str:
        """PostgreSQL 連線字串"""
        return f"postgresql://{self.postgres_user}:{self.postgres_password}@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
    
    @property
    def ollama_base_url(self) -> str:
        """Ollama API 位址"""
        return f"http://{self.ollama_ip}:{self.ollama_port}"
    
    class Config:
        env_file = ".env"
        case_sensitive = False

@lru_cache()
def get_settings() -> Settings:
    """取得設定單例"""
    return Settings()