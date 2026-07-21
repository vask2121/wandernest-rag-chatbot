"""
Vector Store Configuration
RUBRIC: Vector Store & RAG Setup (12 marks total)
- Azure AI Search vector store initialized correctly (4 marks)
- Azure OpenAI embeddings configured properly (4 marks)
- LangChain AzureSearch integration is correct (4 marks)

TASK: Initialize the configured vector store with embeddings.
"""
from src.config import Config
from langchain_community.vectorstores import AzureSearch
from langchain_chroma import Chroma


def get_vector_store(embedding_function):
    """Return the configured vector store backend for the current environment."""
    vector_store_type = (Config.VECTOR_STORE_TYPE or "chroma").strip().lower()

    if vector_store_type == "azure_search":
        endpoint = Config.AZURE_SEARCH_ENDPOINT
        key = Config.AZURE_SEARCH_KEY
        index_name = Config.AZURE_SEARCH_INDEX_NAME

        if not endpoint or not key:
            raise ValueError("Azure Search endpoint and key must be set when VECTOR_STORE_TYPE=azure_search.")

        vector_store = AzureSearch(
            azure_search_endpoint=endpoint,
            azure_search_key=key,
            index_name=index_name,
            embedding_function=embedding_function.embed_query,
        )
        print(f"Initialized Azure AI Search (LangChain) for index '{index_name}'")
        return vector_store

    if vector_store_type == "chroma":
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

    raise ValueError(
        f"Unsupported VECTOR_STORE_TYPE '{vector_store_type}'. Use 'chroma' or 'azure_search'."
    )