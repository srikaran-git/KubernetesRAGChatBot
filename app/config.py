import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    # --- LOGFIRE ---
    LOGFIRE_TOKEN = os.getenv("LOGFIRE_TOKEN")

    # --- GEMINI EMBEDDINGS ---
    GEMINI_API_KEY  = os.getenv("GEMINI_API_KEY")
    GEMINI_API_KEY_1= os.getenv("GEMINI_API_KEY_1")
    GEMINI_API_KEY_2= os.getenv("GEMINI_API_KEY_2")
    GEMINI_API_KEY_3= os.getenv("GEMINI_API_KEY_3")
    GEMINI_API_KEY_4= os.getenv("GEMINI_API_KEY_4")
    GEMINI_API_KEY_5= os.getenv("GEMINI_API_KEY_5")
    GEMINI_API_KEY_6= os.getenv("GEMINI_API_KEY_6")
    # --- VECTOR DB (QDRANT) ---
    QDRANT_URL = os.getenv("QDRANT_CLUSTER_ENDPOINT")
    QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
    # Keep the legacy dense-only collection configurable, but make every
    # ingestion, retrieval, and evaluation component read the hybrid
    # collection from the same documented environment variable.
    QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "enterprise_rag")
    QDRANT_HYBRID_COLLECTION = os.getenv(
        "QDRANT_HYBRID_COLLECTION", "ENTERPRISE_RAG_CHATBOT"
    )
    # Qdrant Cloud writes can take longer than the client's short default when
    # a batch contains both dense and sparse vectors.
    QDRANT_TIMEOUT_SECONDS = float(os.getenv("QDRANT_TIMEOUT_SECONDS", "120"))
    
    # --- DIRECT GROQ ---
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    GUARDRAIL_API_KEY = os.getenv("GROQ_GUARDRAIL_API_KEY") or os.getenv("GUARDRAIL_API_KEY")
    
    JUDGE_GROQ_API_KEY_1= os.getenv("JUDGE_GROQ_API_KEY_1")
    JUDGE_GROQ_API_KEY_2= os.getenv("JUDGE_GROQ_API_KEY_2")
    JUDGE_GROQ_API_KEY_3= os.getenv("JUDGE_GROQ_API_KEY_3")
    JUDGE_GROQ_API_KEY_4= os.getenv("JUDGE_GROQ_API_KEY_4")
    GROQ_FALLBACK_API_KEY= os.getenv("GROQ_FALLBACK_API_KEY")

    GROQ_MODEL = "openai/gpt-oss-120b"

    # --- PORTKEY ---
    PORTKEY_API_KEY = os.getenv("PORTKEY_API_KEY")
    PORTKEY_CONFIG_ID = os.getenv("PORTKEY_CONFIG_ID", "pc-kubern-dee7d1")
    # When PORTKEY_CONFIG_ID is used, Portkey selects the provider virtual key
    # from that saved config. This value must therefore be a provider model
    # name, not an @virtual-key/model slug.
    PORTKEY_MODEL = os.getenv("PORTKEY_MODEL", "gemini-3.5-flash-lite")


settings = Settings()
