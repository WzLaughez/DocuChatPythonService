from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_postgres.vectorstores import PGVector
from langchain_core.vectorstores import VectorStoreRetriever
import os


def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    return GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=os.environ["GOOGLE_API_KEY"],
        output_dimensionality=1536,
    )


def _get_db_url() -> str:
    return os.environ["SUPABASE_DB_URL"]


def get_store(document_id: str) -> PGVector:
    """Return a PGVector store scoped to one document (collection_name = document_id)."""
    return PGVector(
        embeddings=get_embeddings(),
        collection_name=document_id,
        connection=_get_db_url(),
        use_jsonb=True,
        async_mode=True,
        create_extension=False,  # pgvector already enabled in Supabase
    )


def get_retriever(document_id: str, k: int = 5) -> VectorStoreRetriever:
    """LangChain retriever backed by PGVector — same store used by process.py."""
    return get_store(document_id).as_retriever(search_kwargs={"k": k})


async def search_chunks(query: str, document_id: str, k: int = 5) -> list[dict]:
    """Search via PGVector. Returns list of {content, metadata, similarity}."""
    store = get_store(document_id)
    results = await store.asimilarity_search_with_relevance_scores(query, k=k)
    return [
        {
            "content": doc.page_content,
            "metadata": doc.metadata,
            "similarity": float(score),
        }
        for doc, score in results
    ]
