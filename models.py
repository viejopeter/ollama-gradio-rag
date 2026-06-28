# models.py
# We use the langchain_openai classes (ChatOpenAI and OpenAIEmbeddings) to connect to Ollama.
# Ollama provides a standard OpenAI-compatible API on port 11434 out-of-the-box, allowing us
# to use these fast client wrappers directly.
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from config import settings, validate_settings


# Verify that configurations are valid before instantiating models
validate_settings()


def get_llm():
    # Construct and return the LLM (Large Language Model) chat helper client.
    return ChatOpenAI(
        model=settings.chat_model,
        api_key=settings.api_key,
        base_url=settings.api_base_url,
        temperature=settings.temperature,
        max_completion_tokens=settings.max_tokens,
    )


def get_embeddings():
    # Construct and return the text embeddings client.
    return OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.api_key,
        base_url=settings.api_base_url,
        # IMPORTANT: 'check_embedding_ctx_length' is set to False because local Ollama
        # models expect raw string/array inputs instead of lists of pre-computed token IDs.
        check_embedding_ctx_length=False,
    )