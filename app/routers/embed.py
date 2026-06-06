from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import os

router = APIRouter(prefix="/embed", tags=["embed"])

# Initialise once at module load — reused across requests
# gemini-embedding-001 outputs 3072 dimensions by default;
# truncate to 1536 to match vector(1536) schema + IVFFlat index limit (max 2000)
_embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=os.environ["GOOGLE_API_KEY"],
    output_dimensionality=1536,
)


# ── Request / Response schemas ────────────────────────────────────────────────

class EmbedRequest(BaseModel):
    """Batch of text chunks to embed. Keep len(texts) ≤ 20 to avoid rate limits."""
    texts: list[str]


class EmbedResponse(BaseModel):
    embeddings: list[list[float]]   # one vector per input text
    model: str = "gemini-embedding-001"


# ── Endpoint ──────────────────────────────────────────────────────────────────

@router.post("", response_model=EmbedResponse)
async def embed_texts(req: EmbedRequest) -> EmbedResponse:
    """
    Generate Gemini embeddings for a batch of text chunks.

    Called by: Next.js paginated embedding loop (20 chunks per call).

    Steps:
      1. Validate batch is non-empty
      2. Call GoogleGenerativeAIEmbeddings.aembed_documents() — async, batched internally
      3. Return vectors + model name
    """

    if not req.texts:
        raise HTTPException(status_code=400, detail="texts must be a non-empty list")

    if len(req.texts) > 100:
        raise HTTPException(
            status_code=400,
            detail="Maximum 100 texts per request. Paginate on the caller side.",
        )

    try:
        vectors = await _embeddings.aembed_documents(req.texts)
    except Exception as e:
        raise HTTPException(
            status_code=502,
            detail=f"Embedding generation failed: {e}",
        )

    return EmbedResponse(embeddings=vectors)
