from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, HttpUrl
import httpx
from io import BytesIO
from langchain_community.document_loaders import PyPDFLoader
import tempfile
import os 

router = APIRouter(prefix="/pdf", tags=["pdf"])


# ── Request / Response schemas ────────────────────────────────────────────────

class ExtractRequest(BaseModel):
    """Body sent by the Next.js route handler."""
    pdf_url: HttpUrl  # Supabase Storage signed URL (60-second expiry is fine)


class ExtractResponse(BaseModel):
    text: str        # Full extracted text, pages joined by double newline
    page_count: int  # Total pages in the PDF (including blank/image-only pages)
    char_count: int  # len(text) — useful for chunking budget estimates


# ── Endpoint ──────────────────────────────────────────────────────────────────

@router.post("/extract", response_model=ExtractResponse)
async def extract_pdf(req: ExtractRequest) -> ExtractResponse:
    """
    Download a PDF from a signed URL and return its extracted text.

    Called by: Next.js `POST /api/process-document` (background worker)

    Steps:
      1. Download PDF bytes via the signed URL
      2. Write to a temp file (PyPDFLoader requires a file path)
      3. Parse with LangChain PyPDFLoader (wraps pypdf) — each page → Document
      4. Skip blank/image-only pages, join text, return metadata
    """

    # 1. Download
    async with httpx.AsyncClient(timeout=60) as client:
        try:
            response = await client.get(str(req.pdf_url))
            response.raise_for_status()
        except httpx.HTTPStatusError as e:
            raise HTTPException(
                status_code=502,
                detail=f"Failed to download PDF (HTTP {e.response.status_code}): {e}",
            )
        except httpx.RequestError as e:
            raise HTTPException(
                status_code=502,
                detail=f"Network error downloading PDF: {e}",
            )

    # 2. Write bytes to a named temp file so PyPDFLoader can open it
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(response.content)
            tmp_path = tmp.name
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to write temp PDF: {e}",
        )

    # 3. Parse with LangChain PyPDFLoader
    try:
        loader = PyPDFLoader(tmp_path)
        # load() returns a list[Document] — one Document per page
        documents = loader.load()
    except Exception as e:
        raise HTTPException(
            status_code=422,
            detail=f"Failed to parse PDF: {e}",
        )
    finally:
        os.unlink(tmp_path)  # clean up temp file regardless of outcome

    page_count = len(documents)

    # 4. Extract text per page — skip blank / image-only pages silently
    # Each Document has .page_content (str) and .metadata (dict with 'page', 'source')
    page_texts: list[str] = [
        doc.page_content.strip()
        for doc in documents
        if doc.page_content.strip()
    ]

    full_text = "\n\n".join(page_texts)

    if not full_text:
        raise HTTPException(
            status_code=400,
            detail="No text extracted — PDF may be scanned or image-only.",
        )

    # 5. Return
    return ExtractResponse(
        text=full_text,
        page_count=page_count,
        char_count=len(full_text),
    )
