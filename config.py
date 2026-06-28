import os
from dataclasses import dataclass
from dotenv import load_dotenv

# Load key-value pairs from the local '.env' file into os.environ
load_dotenv()

@dataclass
class Settings:
    # API credentials and backend server routing configurations
    api_key: str = os.getenv("API_KEY", "ollama")
    chat_model: str = os.getenv("CHAT_MODEL", "gemma4:e2b")
    api_base_url: str = os.getenv("API_BASE_URL", "http://localhost:11434/v1")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
    
    # Model parameters
    temperature: float = float(os.getenv("TEMPERATURE", "0.3"))  # Creativity score (lower is more deterministic)
    max_tokens: int = int(os.getenv("MAX_TOKENS", "256"))        # Maximum tokens to generate in response
    
    # Text splitting parameters for document preprocessing
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "1000"))       # Size of each split segment of text (in characters)
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "50"))   # Overlapping characters between adjacent segments
    
    # Local development server configuration
    server_name: str = os.getenv("SERVER_NAME", "0.0.0.0")
    server_port: int = int(os.getenv("SERVER_PORT", "7860"))

# Instantiate a single global settings object to be imported and used elsewhere
settings = Settings()


def validate_settings():
    # Simple validation checks to make sure critical variables are loaded
    if not settings.api_base_url:
        raise ValueError("Missing API_BASE_URL in environment or .env file")