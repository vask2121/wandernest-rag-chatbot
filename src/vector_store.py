"""
Vector Store Configuration
RUBRIC: Vector Store & RAG Setup (12 marks total)
- Azure AI Search vector store initialized correctly (4 marks)
- Azure OpenAI embeddings configured properly (4 marks)
- LangChain AzureSearch integration is correct (4 marks)

TASK: Initialize the configured vector store with embeddings.
"""
import os

from src.config import Config
from langchain_community.vectorstores import AzureSearch


def _build_chroma_store(embedding_function):
    try:
        from langchain_chroma import Chroma
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Chroma support requires the 'langchain-chroma' package. Install it or switch VECTOR_STORE_TYPE to 'azure_search'."
        ) from exc

    persist_directory = Config.CHROMA_PERSIST_DIRECTORY or "./chroma_db"
    collection_name = Config.CHROMA_COLLECTION_NAME or "travel-kb"

    vector_store = Chroma(
        collection_name=collection_name,
        embedding_function=embedding_function,
        persist_directory=persist_directory,
        create_collection_if_not_exists=True,
    )
    print(f"Initialized Chroma vector store in '{persist_directory}' (collection '{collection_name}')")
    return vector_store


def get_vector_store(embedding_function):
    """Return the configured vector store backend for the current environment."""
    vector_store_type = (Config.VECTOR_STORE_TYPE or "azure_search").strip().lower()

    if vector_store_type == "azure_search":
        endpoint = Config.AZURE_SEARCH_ENDPOINT
        key = Config.AZURE_SEARCH_KEY
        index_name = Config.AZURE_SEARCH_INDEX_NAME

        if not endpoint or not key:
            raise ValueError("Azure Search endpoint and key must be set when VECTOR_STORE_TYPE=azure_search.")

        try:
            vector_store = AzureSearch(
                azure_search_endpoint=endpoint,
                azure_search_key=key,
                index_name=index_name,
                embedding_function=embedding_function.embed_query,
            )
            print(f"Initialized Azure AI Search (LangChain) for index '{index_name}'")
            return vector_store
        except Exception as exc:
            allow_fallback = os.getenv("ALLOW_CHROMA_FALLBACK", "true").strip().lower() == "true"
            if not allow_fallback:
                raise

            print(
                "Warning: Azure Search initialization failed; falling back to Chroma. "
                f"Original error: {exc}"
            )
            return _build_chroma_store(embedding_function)

    if vector_store_type == "chroma":
        return _build_chroma_store(embedding_function)

    raise ValueError(
        f"Unsupported VECTOR_STORE_TYPE '{vector_store_type}'. Use 'chroma' or 'azure_search'."
    )