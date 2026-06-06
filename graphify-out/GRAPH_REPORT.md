# Graph Report - .  (2026-06-06)

## Corpus Check
- Corpus is ~2,056 words - fits in a single context window. You may not need a graph.

## Summary
- 66 nodes · 84 edges · 12 communities (9 shown, 3 thin omitted)
- Extraction: 96% EXTRACTED · 4% INFERRED · 0% AMBIGUOUS · INFERRED: 3 edges (avg confidence: 0.75)
- Token cost: 900 input · 1,400 output

## Community Hubs (Navigation)
- [[_COMMUNITY_FastAPI Service Overview|FastAPI Service Overview]]
- [[_COMMUNITY_Document Processing Core|Document Processing Core]]
- [[_COMMUNITY_Embedding Service|Embedding Service]]
- [[_COMMUNITY_OCR and RAG Planned Features|OCR and RAG Planned Features]]
- [[_COMMUNITY_Text Embedding Router|Text Embedding Router]]
- [[_COMMUNITY_PDF Extract Router|PDF Extract Router]]
- [[_COMMUNITY_pypdf vs PDF.js Decision|pypdf vs PDF.js Decision]]
- [[_COMMUNITY_FastAPI App Entry|FastAPI App Entry]]
- [[_COMMUNITY_Python Dotenv|Python Dotenv]]
- [[_COMMUNITY_Python Multipart|Python Multipart]]

## God Nodes (most connected - your core abstractions)
1. `_embed_with_retry()` - 8 edges
2. `process_document()` - 8 edges
3. `DocuChat Python PDF Service` - 8 edges
4. `embed_remaining()` - 7 edges
5. `RAG / LangChain Ecosystem (Ready)` - 5 edges
6. `EmbedRequest` - 4 edges
7. `embed_texts()` - 4 edges
8. `ExtractRequest` - 4 edges
9. `extract_pdf()` - 4 edges
10. `_get_embeddings()` - 4 edges

## Surprising Connections (you probably didn't know these)
- `PDF Text Extraction` --semantically_similar_to--> `RAG / LangChain Ecosystem (Ready)`  [INFERRED] [semantically similar]
  README.md → requirements.txt
- `httpx>=0.27.0` --conceptually_related_to--> `Supabase Signed URL`  [INFERRED]
  requirements.txt → README.md
- `supabase>=2.0.0` --conceptually_related_to--> `Supabase Signed URL`  [INFERRED]
  requirements.txt → README.md
- `FastAPI Microservice` --references--> `fastapi>=0.111.0`  [EXTRACTED]
  README.md → requirements.txt
- `pypdf Library` --references--> `pypdf>=4.2.0`  [EXTRACTED]
  README.md → requirements.txt

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **PDF Extraction Pipeline** — readme_process_document_worker, readme_pdf_extract_endpoint, readme_supabase_signed_url [EXTRACTED 1.00]
- **LangChain RAG Stack** — requirements_langchain, requirements_langchain_core, requirements_langchain_community, requirements_langchain_google_genai [EXTRACTED 1.00]
- **FastAPI Service Core** — readme_fastapi_microservice, readme_app_main, readme_app_routers_pdf [EXTRACTED 1.00]

## Communities (12 total, 3 thin omitted)

### Community 0 - "FastAPI Service Overview"
Cohesion: 0.16
Nodes (14): app/main.py — FastAPI App + Health Check, app/routers/pdf.py — PDF Extract Endpoint, DocuChat Python PDF Service, FastAPI Microservice, DocuChat Next.js Frontend, POST /pdf/extract Endpoint, Next.js process-document Background Worker, Railway Production Deployment (+6 more)

### Community 1 - "Document Processing Core"
Cohesion: 0.29
Nodes (12): BaseModel, embed_remaining(), _get_embeddings(), _get_supabase(), process_document(), ProcessRequest, ProcessResponse, # IMPORTANT: always range(0, BATCH-1) — never advance offset. (+4 more)

### Community 2 - "Embedding Service"
Cohesion: 0.25
Nodes (8): Client, float, GoogleGenerativeAIEmbeddings, int, _embed_with_retry(), _mark_failed(), Call aembed_documents() with exponential backoff on 429 RESOURCE_EXHAUSTED., str

### Community 3 - "OCR and RAG Planned Features"
Cohesion: 0.25
Nodes (8): Planned: POST /pdf/ocr (Tesseract OCR), PDF Text Extraction, Planned: POST /pdf/metadata, langchain>=0.2.0, langchain-community>=0.2.0, langchain-core>=0.2.0, langchain-google-genai>=1.0.0, RAG / LangChain Ecosystem (Ready)

### Community 4 - "Text Embedding Router"
Cohesion: 0.47
Nodes (5): embed_texts(), EmbedRequest, EmbedResponse, Batch of text chunks to embed. Keep len(texts) ≤ 20 to avoid rate limits., Generate Gemini embeddings for a batch of text chunks.      Called by: Next.js p

### Community 5 - "PDF Extract Router"
Cohesion: 0.47
Nodes (5): extract_pdf(), ExtractRequest, ExtractResponse, Body sent by the Next.js route handler., Download a PDF from a signed URL and return its extracted text.      Called by:

### Community 6 - "pypdf vs PDF.js Decision"
Cohesion: 0.50
Nodes (4): PDF.js WASM Engine, pypdf Library, Rationale: pypdf over PDF.js, pypdf>=4.2.0

## Knowledge Gaps
- **18 isolated node(s):** `int`, `float`, `PDF.js WASM Engine`, `app/main.py — FastAPI App + Health Check`, `Railway Production Deployment` (+13 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **3 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `DocuChat Python PDF Service` connect `FastAPI Service Overview` to `OCR and RAG Planned Features`, `pypdf vs PDF.js Decision`?**
  _High betweenness centrality (0.117) - this node is a cross-community bridge._
- **Why does `PDF Text Extraction` connect `OCR and RAG Planned Features` to `FastAPI Service Overview`?**
  _High betweenness centrality (0.066) - this node is a cross-community bridge._
- **Why does `_embed_with_retry()` connect `Embedding Service` to `Document Processing Core`?**
  _High betweenness centrality (0.058) - this node is a cross-community bridge._
- **What connects `Liveness probe — returns 200 when the service is up.`, `Batch of text chunks to embed. Keep len(texts) ≤ 20 to avoid rate limits.`, `Generate Gemini embeddings for a batch of text chunks.      Called by: Next.js p` to the rest of the system?**
  _27 weakly-connected nodes found - possible documentation gaps or missing edges._