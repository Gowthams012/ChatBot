import asyncio
import logging
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from llama_index.core import Document, Settings, VectorStoreIndex
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.groq import Groq
from pydantic import BaseModel, Field
from pypdf import PdfReader

load_dotenv()

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "uploads"))
UI_FILE = Path(__file__).parent / "index.html"
ALLOWED_EXTENSIONS = {".txt", ".pdf"}
MAX_FILE_SIZE_BYTES = int(os.getenv("MAX_FILE_SIZE_MB", "20")) * 1024 * 1024
LLM_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
EMBED_MODEL_NAME = os.getenv(
    "EMBED_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2"
)
DEFAULT_TOP_K = int(os.getenv("TOP_K", "3"))
MEMORY_TOKEN_LIMIT = int(os.getenv("MEMORY_TOKEN_LIMIT", "3000"))

SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions using the uploaded documents. "
    "Ground your answers in the retrieved context. If the answer is not in the documents, "
    "say clearly that you could not find it in the uploaded files."
)

logger = logging.getLogger("rag_api")
logging.basicConfig(level=logging.INFO)


# ---------------------------------------------------------------------------
# Document Loader (uses pypdf directly for reliable PDF text extraction)
# ---------------------------------------------------------------------------
def load_documents(file_paths: List[Path]) -> List[Document]:
    documents: List[Document] = []
    for path in file_paths:
        ext = path.suffix.lower()
        if ext == ".pdf":
            reader = PdfReader(str(path))
            for page_num, page in enumerate(reader.pages, start=1):
                text = (page.extract_text() or "").strip()
                if text:
                    documents.append(
                        Document(
                            text=text,
                            metadata={
                                "file_name": path.name,
                                "file_path": str(path),
                                "page_label": str(page_num),
                            },
                        )
                    )
        elif ext == ".txt":
            text = path.read_text(encoding="utf-8", errors="replace").strip()
            if text:
                documents.append(
                    Document(
                        text=text,
                        metadata={
                            "file_name": path.name,
                            "file_path": str(path),
                        },
                    )
                )
    return documents


# ---------------------------------------------------------------------------
# RAG Application State (in-memory index + per-session chat memory)
# ---------------------------------------------------------------------------
class RAGState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.embed_model: Optional[HuggingFaceEmbedding] = None
        self.llm: Optional[Groq] = None
        self.index: Optional[VectorStoreIndex] = None
        self.memories: Dict[str, ChatMemoryBuffer] = {}

    def get_embed_model(self) -> HuggingFaceEmbedding:
        if self.embed_model is None:
            logger.info("Loading embedding model: %s", EMBED_MODEL_NAME)
            self.embed_model = HuggingFaceEmbedding(model_name=EMBED_MODEL_NAME)
            Settings.embed_model = self.embed_model
        return self.embed_model

    def get_llm(self) -> Groq:
        if self.llm is None:
            api_key = os.getenv("GROQ_API_KEY")
            if not api_key:
                raise HTTPException(
                    status_code=500,
                    detail="GROQ_API_KEY environment variable is not set.",
                )
            logger.info("Initializing Groq LLM: %s", LLM_MODEL)
            self.llm = Groq(model=LLM_MODEL, api_key=api_key)
            Settings.llm = self.llm
        return self.llm

    def list_files(self) -> List[Path]:
        if not UPLOAD_DIR.exists():
            return []
        return sorted(
            p
            for p in UPLOAD_DIR.iterdir()
            if p.is_file() and p.suffix.lower() in ALLOWED_EXTENSIONS
        )

    def rebuild_index_locked(self) -> int:
        files = self.list_files()
        if not files:
            self.index = None
            return 0

        documents = load_documents(files)
        if not documents:
            self.index = None
            return 0
        embed_model = self.get_embed_model()
        self.index = VectorStoreIndex.from_documents(
            documents, embed_model=embed_model
        )
        return len(documents)

    def add_files_to_index(self, file_paths: List[Path], force_rebuild: bool) -> int:
        with self.lock:
            if force_rebuild or self.index is None:
                return self.rebuild_index_locked()

            documents = load_documents(file_paths)
            for doc in documents:
                self.index.insert(doc)
            return len(documents)

    def get_memory(self, session_id: str) -> ChatMemoryBuffer:
        memory = self.memories.get(session_id)
        if memory is None:
            memory = ChatMemoryBuffer.from_defaults(token_limit=MEMORY_TOKEN_LIMIT)
            self.memories[session_id] = memory
        return memory

    def reset_memory(self, session_id: str) -> None:
        with self.lock:
            self.memories.pop(session_id, None)


rag_state = RAGState()


# ---------------------------------------------------------------------------
# FastAPI App & Lifespan
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(_: FastAPI):
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    # Rebuild index from any existing files in uploads/ on startup
    existing_files = rag_state.list_files()
    if existing_files:
        logger.info("Indexing %d existing file(s) from %s", len(existing_files), UPLOAD_DIR)
        with rag_state.lock:
            rag_state.rebuild_index_locked()
    yield


app = FastAPI(
    title="Simple RAG Chatbot API",
    description="Upload .txt or .pdf files and chat with them using LlamaIndex + Groq.",
    version="1.0.0",
    lifespan=lifespan,
)

# Restrict origins in production; "*" is convenient for local development.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Request / Response Models
# ---------------------------------------------------------------------------
class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, description="User's question")
    session_id: str = Field(
        default="default", min_length=1, description="Conversation session ID"
    )
    top_k: int = Field(
        default=DEFAULT_TOP_K, ge=1, le=20, description="Number of chunks to retrieve"
    )


class SourceChunk(BaseModel):
    file_name: str
    page_label: Optional[str] = None
    score: Optional[float] = None
    snippet: str


class ChatResponse(BaseModel):
    answer: str
    session_id: str
    sources: List[SourceChunk]


class ResetChatRequest(BaseModel):
    session_id: str = Field(default="default", min_length=1)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def format_sources(source_nodes) -> List[SourceChunk]:
    sources: List[SourceChunk] = []
    for item in source_nodes or []:
        node = getattr(item, "node", item)
        metadata = getattr(node, "metadata", {}) or {}
        text = node.get_content() if hasattr(node, "get_content") else str(node)
        snippet = text.strip().replace("\n", " ")
        if len(snippet) > 250:
            snippet = snippet[:250] + "..."
        score = getattr(item, "score", None)
        sources.append(
            SourceChunk(
                file_name=metadata.get("file_name", "unknown"),
                page_label=metadata.get("page_label"),
                score=round(float(score), 4) if score is not None else None,
                snippet=snippet,
            )
        )
    return sources


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/health")
def health_check():
    files = rag_state.list_files()
    return {
        "status": "ok",
        "llm_model": LLM_MODEL,
        "embed_model": EMBED_MODEL_NAME,
        "groq_api_key_configured": bool(os.getenv("GROQ_API_KEY")),
        "uploaded_files": len(files),
        "index_ready": rag_state.index is not None,
    }


@app.get("/")
def serve_ui():
    if UI_FILE.exists():
        return FileResponse(UI_FILE)
    return health_check()


@app.post("/upload")
async def upload_files(files: List[UploadFile] = File(...)):
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    saved_paths: List[Path] = []
    overwrote_existing = False

    # Validate everything before writing so a bad file fails cleanly.
    validated_uploads: List[tuple[Path, bytes]] = []
    for upload in files:
        safe_name = Path(upload.filename or "").name
        if not safe_name:
            raise HTTPException(status_code=400, detail="File must have a filename.")

        ext = Path(safe_name).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type '{ext}' for '{safe_name}'. Only .txt and .pdf are allowed.",
            )

        content = await upload.read()
        if not content:
            raise HTTPException(
                status_code=400, detail=f"File '{safe_name}' is empty."
            )
        if len(content) > MAX_FILE_SIZE_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"File '{safe_name}' exceeds maximum size of {MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB.",
            )

        validated_uploads.append((UPLOAD_DIR / safe_name, content))

    for target_path, content in validated_uploads:
        if target_path.exists():
            overwrote_existing = True
        target_path.write_bytes(content)
        saved_paths.append(target_path)

    try:
        indexed_docs = await asyncio.to_thread(
            rag_state.add_files_to_index, saved_paths, overwrote_existing
        )
    except HTTPException:
        raise
    except Exception:
        logger.exception("Failed to index uploaded files")
        raise HTTPException(
            status_code=500, detail="Files saved, but indexing failed."
        )

    return {
        "message": "Files uploaded and indexed successfully.",
        "files": [p.name for p in saved_paths],
        "indexed_documents": indexed_docs,
        "total_files": len(rag_state.list_files()),
    }


@app.get("/documents")
def list_documents():
    files = rag_state.list_files()
    return {
        "documents": [
            {"file_name": p.name, "size_bytes": p.stat().st_size} for p in files
        ],
        "total": len(files),
        "index_ready": rag_state.index is not None,
    }


@app.delete("/documents/{filename}")
def delete_document(filename: str):
    safe_name = Path(filename).name
    target = UPLOAD_DIR / safe_name
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail=f"Document '{safe_name}' not found.")

    with rag_state.lock:
        target.unlink()
        indexed_docs = rag_state.rebuild_index_locked()

    return {
        "message": f"Deleted '{safe_name}' and rebuilt index.",
        "remaining_files": len(rag_state.list_files()),
        "indexed_documents": indexed_docs,
    }


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    with rag_state.lock:
        if rag_state.index is None:
            raise HTTPException(
                status_code=400,
                detail="No documents uploaded yet. Upload a .txt or .pdf file first using POST /upload.",
            )
        llm = rag_state.get_llm()
        memory = rag_state.get_memory(request.session_id)
        chat_engine = rag_state.index.as_chat_engine(
            chat_mode="condense_plus_context",
            llm=llm,
            memory=memory,
            similarity_top_k=request.top_k,
            system_prompt=SYSTEM_PROMPT,
        )

    try:
        response = chat_engine.chat(question)
    except Exception:
        logger.exception("Chat query failed")
        raise HTTPException(
            status_code=500, detail="Failed to generate response from the LLM."
        )

    return ChatResponse(
        answer=str(response),
        session_id=request.session_id,
        sources=format_sources(getattr(response, "source_nodes", [])),
    )


@app.post("/chat/reset")
def reset_chat(request: ResetChatRequest):
    rag_state.reset_memory(request.session_id)
    return {"message": f"Chat history cleared for session '{request.session_id}'."}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)


