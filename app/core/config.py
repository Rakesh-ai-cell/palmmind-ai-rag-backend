from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    gemini_api_key: str = ""
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_collection: str = "palmmind_docs"
    redis_host: str = "localhost"
    redis_port: int = 6379
    database_url: str = "sqlite:///./palmmind_rag.db"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
