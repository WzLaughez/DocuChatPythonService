from fastapi import APIRouter, BackgroundTasks
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from langchain_community.document_loaders import PyPDFLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_postgres.vectorstores import PGVector
from supabase import create_client, Client
import httpx
import tempfile
import os
import traceback
import asyncio
import re

router = APIRouter(prefix="/process", tags=["process"])

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
EMBED_BATCH_SIZE = 20

_text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=["\n\n", "\n", " ", ""],
)


def _get_embeddings() -> GoogleGenerativeAIEmbeddings:
    return GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=os.environ["GOOGLE_API_KEY"],
        output_dimensionality=1536,
    )


def _get_supabase() -> Client:
    return create_client(
        os.environ["SUPABASE_URL"],
        os.environ["SUPABASE_SERVICE_ROLE_KEY"],
    )


def _get_db_url() -> str:
    # postgresql+psycopg://postgres:[password]@db.[ref].supabase.co:5432/postgres?sslmode=require
    return os.environ["SUPABASE_DB_URL"]


class ProcessRequest(BaseModel):
    pdf_url: str
    document_id: str


class ProcessResponse(BaseModel):
    document_id: str
    page_count: int
    chunk_count: int
    embedded: int


async def _embed_with_retry(
    embeddings_model: GoogleGenerativeAIEmbeddings,
    texts: list[str],
    max_retries: int = 5,
) -> list[list[float]]:
    for attempt in range(max_retries):
        try:
            return await embeddings_model.aembed_documents(texts)
        except Exception as e:
            err = str(e)
            is_rate_limit = "429" in err or "RESOURCE_EXHAUSTED" in err
            if not is_rate_limit or attempt == max_retries - 1:
                raise
            match = re.search(r'retry in (\d+(?:\.\d+)?)s', err, re.IGNORECASE)
            wait = float(match.group(1)) + 2 if match else (30 * (attempt + 1))
            print(f"[process] Rate limited (attempt {attempt + 1}/{max_retries}), waiting {wait:.1f}s...")
            await asyncio.sleep(wait)
    raise RuntimeError("embed_with_retry: unreachable")


@router.post("")
async def process_document(req: ProcessRequest, background_tasks: BackgroundTasks):
    """Accepts request immediately (202), runs pipeline in background."""
    background_tasks.add_task(_run_pipeline, req)
    return JSONResponse({"status": "processing", "document_id": req.document_id}, status_code=202)


async def _run_pipeline(req: ProcessRequest) -> None:
    """
    Full RAG pipeline via LangChain + PGVector.

    Steps:
      1. Download PDF → temp file
      2. Extract pages via LangChain PyPDFLoader
      3. Split via LangChain RecursiveCharacterTextSplitter
      4. Inject metadata (document_id, chunk_index, page)
      5. Store + embed via LangChain PGVector.afrom_documents()
         — PGVector handles embedding + insert + collection management
         — pre_delete_collection=True removes old chunks for this document
      6. Mark document status → ready in Supabase documents table
    """
    print(f"[process] START document_id={req.document_id} pdf_url={req.pdf_url[:60]}")
    supabase = _get_supabase()
    embeddings_model = _get_embeddings()

    # ── 1. Download PDF ────────────────────────────────────────
    async with httpx.AsyncClient(timeout=60) as client:
        try:
            r = await client.get(req.pdf_url)
            r.raise_for_status()
        except httpx.HTTPStatusError as e:
            _mark_failed(supabase, req.document_id)
            print(f"[process] ERROR download failed: {e}"); return
        except httpx.RequestError as e:
            _mark_failed(supabase, req.document_id)
            print(f"[process] ERROR network: {e}"); return

    # ── 2. Extract via LangChain PyPDFLoader ───────────────────
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(r.content)
            tmp_path = tmp.name
        del r

        loader = PyPDFLoader(tmp_path)
        docs = loader.load()
    except Exception as e:
        _mark_failed(supabase, req.document_id)
        print(f"[process] ERROR pdf parse: {e}"); return
    finally:
        try:
            os.unlink(tmp_path)
        except Exception:
            pass

    page_count = len(docs)

    # ── 3. Split via LangChain RecursiveCharacterTextSplitter ──
    split_docs = _text_splitter.split_documents(docs)
    docs = None

    if not split_docs:
        _mark_failed(supabase, req.document_id)
        print("[process] ERROR no chunks produced"); return

    # ── 4. Inject metadata into each chunk ─────────────────────
    valid_docs = []
    for i, doc in enumerate(split_docs):
        if doc.page_content.strip():
            doc.metadata["document_id"] = req.document_id
            doc.metadata["chunk_index"] = i
            doc.metadata["page"] = doc.metadata.get("page", 0) + 1
            doc.metadata["page_count"] = page_count
            valid_docs.append(doc)
    split_docs = None

    if not valid_docs:
        _mark_failed(supabase, req.document_id)
        print("[process] ERROR all chunks empty"); return

    # ── 5. Store + embed via LangChain PGVector ────────────────
    # collection_name = document_id → one collection per document
    # pre_delete_collection = True → removes old chunks for this document
    # PGVector manages langchain_pg_collection + langchain_pg_embedding tables
    try:
        await PGVector.afrom_documents(
            documents=valid_docs,
            embedding=embeddings_model,
            collection_name=req.document_id,
            connection=_get_db_url(),
            pre_delete_collection=True,
            use_jsonb=True,
            create_extension=False,  # vector extension already enabled in Supabase
        )
    except Exception as e:
        print("[process] PGVector storage error:")
        traceback.print_exc()
        _mark_failed(supabase, req.document_id)
        print(f"[process] ERROR pgvector: {type(e).__name__}: {e}"); return

    # ── 6. Mark ready in Supabase documents table ──────────────
    supabase.table("documents").update({
        "status": "ready",
        "page_count": page_count,
    }).eq("id", req.document_id).execute()

    print(f"[process] DONE document_id={req.document_id} pages={page_count} chunks={len(valid_docs)}")


def _mark_failed(supabase: Client, document_id: str) -> None:
    try:
        supabase.table("documents").update({"status": "failed"}).eq("id", document_id).execute()
    except Exception:
        pass
