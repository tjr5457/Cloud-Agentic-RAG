from functools import lru_cache
import logging

from langchain_huggingface import HuggingFaceEmbeddings

from app.core.config import Settings, get_settings

logger = logging.getLogger(__name__)


@lru_cache
def get_embeddings() -> HuggingFaceEmbeddings:
    """Return a cached HuggingFaceEmbeddings instance (384-dim all-MiniLM-L6-v2)."""
    settings: Settings = get_settings()
    logger.info("Initializing HuggingFace embeddings model: %s", settings.embedding_model)
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        encode_kwargs={"normalize_embeddings": True},
    )


def warm_up_embeddings() -> None:
    """Load the cached model and run one inference before serving traffic."""
    embeddings = get_embeddings()
    embeddings.embed_query("embedding model warm-up")
    logger.info("HuggingFace embeddings model warm-up complete.")
