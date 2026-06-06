from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from app.vectorstore import search_chunks as _search_chunks

router = APIRouter(prefix="/search", tags=["search"])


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
    Semantic search via LangChain SupabaseVectorStore.
    Calls match_document_chunks RPC with document_id filter.
    """
    try:
        results = await _search_chunks(req.query, req.document_id, req.k)
    except Exception as e:
        raise HTTPException(502, f"Vector search failed: {type(e).__name__}: {e}")

    chunks = [
        ChunkResult(
            content=r["content"],
            metadata=r.get("metadata") or {},
            document_id=(r.get("metadata") or {}).get("document_id", req.document_id),
            chunk_index=(r.get("metadata") or {}).get("chunk_index", 0),
            similarity=float(r.get("similarity", 0)),
        )
        for r in results
    ]

    return SearchResponse(chunks=chunks)
