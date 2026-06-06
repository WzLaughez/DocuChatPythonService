from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from langchain_postgres.vectorstores import PGVector
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.messages import HumanMessage, AIMessage
from operator import itemgetter
import os
import traceback

router = APIRouter(prefix="/chat", tags=["chat"])

SYSTEM_PROMPT = """You are a helpful and accurate assistant analyzing a document.
Use ONLY the retrieved context below to answer the question.
If the answer is not in the context, say "I cannot find the answer in the provided document."
Do not hallucinate or make up information.

Context:
{context}"""


class UIMessage(BaseModel):
    role: str
    content: str | list  # string or AI SDK parts array


class ChatRequest(BaseModel):
    messages: list[UIMessage]
    document_id: str


def _extract_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            p.get("text", "")
            for p in content
            if isinstance(p, dict) and p.get("type") == "text"
        )
    return ""


def _to_lc_history(messages: list[UIMessage]) -> list:
    """Convert all messages except last to LangChain history objects."""
    result = []
    for msg in messages[:-1]:
        text = _extract_text(msg.content)
        if not text:
            continue
        if msg.role == "user":
            result.append(HumanMessage(content=text))
        elif msg.role == "assistant":
            result.append(AIMessage(content=text))
    return result


def _format_docs(docs) -> str:
    return "\n\n".join(doc.page_content for doc in docs)


@router.post("")
async def chat(req: ChatRequest):
    """
    Full RAG chat via LangChain LCEL pipeline. Returns plain text stream.

    Pipeline (LCEL):
      retriever → format_docs → prompt → ChatGoogleGenerativeAI → StrOutputParser
    """
    if not req.messages:
        raise HTTPException(400, "messages must not be empty")

    user_query = _extract_text(req.messages[-1].content)
    if not user_query:
        raise HTTPException(400, "last message content is empty")

    chat_history = _to_lc_history(req.messages)

    # ── LangChain: PGVector retriever ─────────────────────────
    vectorstore = PGVector(
        embeddings=GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001",
            google_api_key=os.environ["GOOGLE_API_KEY"],
            output_dimensionality=1536,
        ),
        collection_name=req.document_id,
        connection=os.environ["SUPABASE_DB_URL"],
        use_jsonb=True,
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

    # ── LangChain: LLM ────────────────────────────────────────
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=os.environ["GOOGLE_API_KEY"],
        streaming=True,
    )

    # ── LangChain: LCEL RAG chain ─────────────────────────────
    # itemgetter extracts keys from input dict, pipes into retriever + format
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])

    rag_chain = (
        {
            "context": itemgetter("input") | retriever | _format_docs,
            "input": itemgetter("input"),
            "chat_history": itemgetter("chat_history"),
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    # ── Stream plain text tokens ───────────────────────────────
    async def generate():
        try:
            async for token in rag_chain.astream({
                "input": user_query,
                "chat_history": chat_history,
            }):
                yield token
        except Exception as e:
            traceback.print_exc()
            yield f"\n\n[Error: {type(e).__name__}: {e}]"

    return StreamingResponse(generate(), media_type="text/plain; charset=utf-8")
