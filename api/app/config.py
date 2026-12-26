"""Central settings, read from environment / .env. Import `settings` everywhere."""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # LLM (OpenAI-compatible)
    llm_base_url: str = "https://api.groq.com/openai/v1"
    llm_api_key: str = ""
    llm_model: str = "openai/gpt-oss-120b"
    guard_model: str = "openai/gpt-oss-20b"

    # MCP
    mcp_url: str = "http://mcp-server:8001/mcp"

    # RAG
    embed_model: str = "BAAI/bge-small-en-v1.5"
    chroma_dir: str = "/data/chroma"
    policies_dir: str = "/app/policies"

    # Guardrails
    injection_model: str = "meta-llama/Llama-Prompt-Guard-2-86M"
    injection_fallback_model: str = "protectai/deberta-v3-base-prompt-injection-v2"
    injection_threshold: float = 0.9
    hf_token: str = ""

    # Voice
    whisper_model: str = "base"
    tts_voice: str = "af_heart"
    models_dir: str = "/models"  # baked-in non-HF model files (e.g. Kokoro onnx)


settings = Settings()
