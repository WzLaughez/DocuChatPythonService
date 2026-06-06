from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from langchain_postgres.vectorstores import PGVector
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import os

router = APIRouter(prefix="/search", tags=["search"])


def _get_embeddings() -> GoogleGenerativeAIEmbeddings:
    return GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=os.environ["GOOGLE_API_KEY"],
        output_dimensionality=1536,
    )


def _get_db_url() -> str:
    return os.environ["SUPABASE_DB_URL"]


class SearchRequest(BaseModel):
    query: str
    document_id: str
    k: int = 5


class ChunkResult(BaseModel):
    content: str
    metadata: dict
    document_id: str
    chunk_index: int
    similarity: float


class SearchResponse(BaseModel):
    chunks: list[ChunkResult]


@router.post("", response_model=SearchResponse)
async def search_chunks(req: SearchRequest) -> SearchResponse:
    """
    Semantic search over a document's chunks via LangChain PGVector.

    collection_name = document_id → scopes search to this document only.
    No custom SQL function needed — PGVector handles similarity search.
    """
    vectorstore = PGVector(
        embeddings=_get_embeddings(),
        collection_name=req.document_id,
        connection=_get_db_url(),
        use_jsonb=True,
    )

    try:
        results = await vectorstore.asimilarity_search_with_relevance_scores(
            req.query,
            k=req.k,
        )
    except Exception as e:
        raise HTTPException(502, f"Vector search failed: {type(e).__name__}: {e}")

    chunks = [
        ChunkResult(
            content=doc.page_content,
            metadata=doc.metadata,
            document_id=doc.metadata.get("document_id", req.document_id),
            chunk_index=doc.metadata.get("chunk_index", 0),
            similarity=float(score),
        )
        for doc, score in results
    ]

    return SearchResponse(chunks=chunks)
