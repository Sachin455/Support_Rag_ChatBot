import secrets
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .bot import SupportBot
from .config import Settings, load_env
from .documents import extract_chunks
from .embeddings import make_embedder
from .store import Store

MAX_UPLOAD = 10 * 1024 * 1024
NAME = r"^[a-zA-Z0-9_-]{1,64}$"


class Question(BaseModel):
    company: str = Field(pattern=NAME)
    conversation: str = Field(pattern=NAME)
    message: str = Field(min_length=1, max_length=2000)


def create_app(settings: Settings | None = None) -> FastAPI:
    load_env()
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app):
        app.state.store = Store(settings.data_dir, make_embedder(settings))
        app.state.bot = SupportBot(settings, app.state.store)
        yield
        app.state.store.close()

    app = FastAPI(title="Support RAG bot", lifespan=lifespan)

    def admin(x_admin_key: str = Header(default="")):
        if settings.admin_key and not secrets.compare_digest(x_admin_key.encode(), settings.admin_key.encode()):
            raise HTTPException(401, "Wrong or missing admin key")

    @app.get("/")
    def home():
        return FileResponse(Path(__file__).parent / "static" / "index.html")

    @app.get("/api/status")
    def status():
        return {"llm": settings.llm_provider, "embedder": settings.embedder}

    @app.post("/api/chat")
    def chat(body: Question, request: Request):
        return request.app.state.bot.ask(body.company, body.conversation, body.message)

    @app.post("/api/documents", dependencies=[Depends(admin)])
    def upload(request: Request, company: str = Form(pattern=NAME), file: UploadFile = File()):
        data = file.file.read(MAX_UPLOAD + 1)
        if len(data) > MAX_UPLOAD:
            raise HTTPException(413, "File is larger than 10 MB")
        name = Path(file.filename or "file").name
        try:
            chunks = extract_chunks(name, data)
        except ValueError as e:
            raise HTTPException(400, str(e))
        except Exception:
            raise HTTPException(400, "Could not read this file. It may be damaged or password-protected.")
        return {"file": name, "chunks": request.app.state.store.add_document(company, name, chunks)}

    @app.get("/api/documents", dependencies=[Depends(admin)])
    def documents(request: Request, company: str):
        return request.app.state.store.documents(company)

    @app.get("/api/tickets", dependencies=[Depends(admin)])
    def tickets(request: Request, company: str):
        return request.app.state.store.tickets(company)

    return app


app = create_app()
