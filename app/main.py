from dotenv import load_dotenv
load_dotenv()  # load .env before any module reads os.environ

from fastapi import FastAPI
from app.routers import pdf, embed, process, search, chat

app = FastAPI(
    title="DocuChat PDF Service",
    description="Handles PDF extraction and embedding for the DocuChat Next.js frontend.",
    version="2.0.0",
)

app.include_router(pdf.router)
app.include_router(embed.router)
app.include_router(process.router)
app.include_router(search.router)
app.include_router(chat.router)


@app.get("/health", tags=["health"])
def health():
    """Liveness probe — returns 200 when the service is up."""
    return {"ok": True}
