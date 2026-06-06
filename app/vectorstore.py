from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.retrievers import BaseRetriever
from langchain_core.documents import Document
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from supabase import create_client, Client
from pydantic import Field
import os


def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    return GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=os.environ["GOOGLE_API_KEY"],
        output_dimensionality=1536,
    )


def get_supabase() -> Client:
    return create_client(
        os.environ["SUPABASE_URL"],
        os.environ["SUPABASE_SERVICE_ROLE_KEY"],
    )


async def search_chunks(query: str, document_id: str, k: int = 5) -> list[dict]:
    """Embed query, call match_document_chunks RPC, return list of {content, metadata, similarity}."""
    embeddings = get_embeddings()
    embedding = await embeddings.aembed_query(query)

    supabase = get_supabase()
    result = supabase.rpc("match_document_chunks", {
        "query_embedding": embedding,
        "document_id": document_id,
        "match_count": k,
    }).execute()

    return result.data or []


class DocumentRetriever(BaseRetriever):
    """LangChain-compatible retriever backed by Supabase RPC (match_document_chunks)."""

    document_id: str
    k: int = Field(default=5)

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        raise NotImplementedError("Use async flow — call aget_relevant_documents")

    async def _aget_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        chunks = await search_chunks(query, self.document_id, self.k)
        return [
            Document(
                page_content=c["content"],
                metadata=c.get("metadata") or {},
            )
            for c in chunks
        ]


def get_retriever(document_id: str, k: int = 5) -> DocumentRetriever:
    return DocumentRetriever(document_id=document_id, k=k)
