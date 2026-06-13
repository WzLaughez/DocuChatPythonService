from dotenv import load_dotenv
load_dotenv()  # load .env before any module reads os.environ

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from app.routers import pdf, embed, process, search, chat
import os

SERVICE_SECRET = os.environ.get("SERVICE_SECRET", "")

app = FastAPI(
    title="DocuChat PDF Service",
    description="Handles PDF extraction and embedding for the DocuChat Next.js frontend.",
    version="2.0.0",
)


@app.middleware("http")
async def require_service_secret(request: Request, call_next):
    if request.url.path == "/health":
        return await call_next(request)
    if SERVICE_SECRET:
        secret = request.headers.get("X-Service-Secret", "")
        if secret != SERVICE_SECRET:
            return JSONResponse({"detail": "Unauthorized"}, status_code=401)
    return await call_next(request)


app.include_router(pdf.router)
app.include_router(embed.router)
app.include_router(process.router)
app.include_router(search.router)
app.include_router(chat.router)


@app.get("/health", tags=["health"])
def health():
    """Liveness probe — returns 200 when the service is up."""
    return {"ok": True}
