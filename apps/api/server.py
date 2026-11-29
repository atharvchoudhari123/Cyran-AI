from __future__ import annotations

import json
import hmac
import os
import secrets
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
from fastapi import Cookie, FastAPI, File, HTTPException, UploadFile, Header, Request, Response
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from engine.context import detect_mode
from engine.config_env import get_env
from engine.model_registry import get_model, get_models, normalize_model_id
from plugins.registry import PluginError, get_plugin, list_plugins, run_plugin

load_dotenv(ROOT / ".env")

UPLOADS = ROOT / "storage" / "uploads"
MEDIA = ROOT / "storage" / "media"
UPLOADS.mkdir(parents=True, exist_ok=True)
MEDIA.mkdir(parents=True, exist_ok=True)

ACCOUNTS = ROOT / "storage" / "accounts"
ACCOUNTS.mkdir(parents=True, exist_ok=True)
DAILY_TOKENS = int(get_env("CYRAN_DAILY_TOKENS", "100"))
MESSAGE_COST = int(get_env("CYRAN_MESSAGE_COST", "5"))
DEV_MODE_PASSWORD = get_env("CYRAN_DEV_MODE_PASSWORD", "")
DEV_SESSION_TTL_SECONDS = 12 * 60 * 60
DEV_LOGIN_WINDOW_SECONDS = 5 * 60
DEV_LOGIN_MAX_FAILURES = 8
DEV_MODE_SESSIONS: dict[str, float] = {}
DEV_LOGIN_FAILURES: dict[str, list[float]] = {}

def _safe_account_id(account_id: str) -> str:
    value = "".join(ch for ch in str(account_id) if ch.isalnum() or ch in "._-")
    return value[:120] or "default"

def _account_state(account_id: str) -> dict:
    from datetime import datetime, timezone
    path = ACCOUNTS / f"{_safe_account_id(account_id)}.json"
    today = datetime.now(timezone.utc).date().isoformat()
    try:
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    except Exception:
        data = {}
    if data.get("reset_day") != today:
        data = {
            "reset_day": today,
            "daily_tokens": DAILY_TOKENS,
            "credits": int(data.get("credits", 0)),
            "membership": data.get("membership", "free"),
        }
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data

def _save_account(account_id: str, data: dict):
    path = ACCOUNTS / f"{_safe_account_id(account_id)}.json"
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")

def _model_allowed(model_id: str, membership: str) -> bool:
    return (
        model_id == "cyran-4.0"
        or (model_id == "cyran-5.0" and membership in {"core", "premium"})
        or (model_id == "cyran-6.0" and membership == "premium")
    )

def _is_dev_session(token: str | None) -> bool:
    if not token:
        return False
    expires_at = DEV_MODE_SESSIONS.get(token)
    if expires_at is None:
        return False
    if expires_at <= time.monotonic():
        DEV_MODE_SESSIONS.pop(token, None)
        return False
    return True


def _reserve_message(account_id: str, model_id: str, dev_mode: bool = False):
    data = _account_state(account_id)
    membership = data.get("membership", "free")
    if not dev_mode and not _model_allowed(model_id, membership):
        raise HTTPException(status_code=403, detail="This model requires a paid membership.")
    if dev_mode:
        return data, "developer"
    daily = int(data.get("daily_tokens", DAILY_TOKENS))
    credits = int(data.get("credits", 0))
    if daily + credits < MESSAGE_COST:
        raise HTTPException(status_code=402, detail="No tokens remaining. Add credits or upgrade your membership.")
    if daily >= MESSAGE_COST:
        data["daily_tokens"] = daily - MESSAGE_COST
        source = "daily"
    else:
        remainder = MESSAGE_COST - daily
        data["daily_tokens"] = 0
        data["credits"] = credits - remainder
        source = "mixed"
    _save_account(account_id, data)
    return data, source


app = FastAPI(title="Cyran AI API", version="0.5.0")

FAST_MODE = get_env("CYRAN_FAST_MODE", "false").strip().lower() == "true"


class Message(BaseModel):
    role: str
    content: str


class ChatFile(BaseModel):
    name: str
    type: str | None = None
    size: int | None = None
    text: str | None = None


class ChatRequest(BaseModel):
    model: str = "cyran-5.0"
    messages: list[Message] = Field(default_factory=list)
    files: list[ChatFile] = Field(default_factory=list)
    mode: str = "chat"
    stream: bool = False
    max_new_tokens: int = 1536
    plugins: list[str] = Field(default_factory=list)


class MediaRequest(BaseModel):
    prompt: str
    width: int = 512
    height: int = 512
    steps: int = 20
    seed: int | None = None
    fps: int = 8


class DevModeUnlockRequest(BaseModel):
    password: str


def media_url(path: Path) -> str:
    return f"/v1/media/files/{path.name}"


@app.get("/health")
async def health():
    return {
        "ok": True,
        "service": "cyran-ai-api",
        "version": "0.5.0",
        "fast_mode": FAST_MODE,
        "text_model_provenance": "Cyran scratch checkpoints only",
        "media": {"image": True, "video": True},
    }


@app.get("/v1/models")
async def models():
    return {
        "object": "list",
        "data": [
            {
                "id": model["id"],
                "object": "model",
                "owned_by": "cyran",
                "display_name": model["display_name"],
                "tier": model.get("tier"),
                "capabilities": model.get("capabilities", []),
            }
            for model in get_models()
        ],
    }


@app.get("/v1/plugins")
async def plugins():
    return {"object": "list", "data": list_plugins()}


@app.post("/v1/plugins/{plugin_id}/run")
async def plugin_run(plugin_id: str, arguments: dict | None = None):
    if get_plugin(plugin_id) is None:
        raise HTTPException(status_code=404, detail="Plugin not found.")
    try:
        return run_plugin(plugin_id, arguments or {})
    except PluginError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.post("/v1/files")
async def upload_files(files: list[UploadFile] = File(...)):
    max_size = int(get_env("CYRAN_MAX_FILE_MB", "50")) * 1024 * 1024
    text_extensions = {
        ".txt", ".md", ".json", ".js", ".ts", ".tsx", ".jsx", ".py",
        ".html", ".css", ".csv", ".xml", ".yaml", ".yml", ".sql",
        ".java", ".c", ".cpp", ".h", ".sh", ".swift",
    }
    results = []
    for upload in files:
        data = await upload.read()
        if len(data) > max_size:
            raise HTTPException(status_code=413, detail="File is too large.")
        file_id = uuid.uuid4().hex
        destination = UPLOADS / file_id
        destination.write_bytes(data)
        text = None
        suffix = Path(upload.filename or "").suffix.lower()
        if suffix in text_extensions:
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError:
                pass
        results.append({
            "id": file_id,
            "name": upload.filename,
            "size": len(data),
            "content_type": upload.content_type,
            "text": text,
        })
    return {"data": results}


@app.get("/v1/files/{file_id}")
async def get_file(file_id: str):
    target = UPLOADS / file_id
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="File not found.")
    return FileResponse(target)


@app.get("/media.js")
async def media_js():
    page = ROOT / "apps" / "web" / "media.js"
    if not page.exists():
        raise HTTPException(status_code=404, detail="Media UI not found.")
    return FileResponse(page, media_type="application/javascript")


@app.get("/v1/media")
async def media_capabilities():
    return {
        "image_generation": {
            "enabled": True,
            "model": get_env("CYRAN_IMAGE_MODEL", "stable-diffusion-v1-5/stable-diffusion-v1-5"),
        },
        "video_generation": {
            "enabled": True,
            "model": get_env("CYRAN_VIDEO_MODEL", "zai-org/CogVideoX-2b"),
        },
    }


@app.post("/v1/media/images")
async def generate_image(request: MediaRequest):
    try:
        from engine.media import media_runtime
        path = media_runtime.generate_image(
            request.prompt,
            width=request.width,
            height=request.height,
            steps=request.steps,
            seed=request.seed,
        )
        return {
            "type": "image",
            "filename": path.name,
            "url": media_url(path),
            "prompt": request.prompt,
        }
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error)) from error


@app.post("/v1/media/videos")
async def generate_video(request: MediaRequest):
    try:
        from engine.media import media_runtime
        path = media_runtime.generate_video(
            request.prompt,
            steps=request.steps,
            seed=request.seed,
            fps=request.fps,
        )
        return {
            "type": "video",
            "filename": path.name,
            "url": media_url(path),
            "prompt": request.prompt,
        }
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error)) from error


@app.get("/v1/media/files/{filename}")
async def get_media_file(filename: str):
    # Resolve inside MEDIA and prevent path traversal.
    target = (MEDIA / Path(filename).name).resolve()
    if target.parent != MEDIA.resolve() or not target.is_file():
        raise HTTPException(status_code=404, detail="Media file not found.")
    return FileResponse(target)


@app.post("/v1/security/review")
async def security_review(payload: dict):
    files = payload.get("files", [])
    if not isinstance(files, list):
        raise HTTPException(status_code=400, detail="files must be a list.")
    try:
        from engine.engine import engine
        return engine.security_review(files)
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error)) from error


def make_fast_response(request: ChatRequest) -> str:
    if not request.messages:
        return "Hello! How can I help you?"
    user_text = request.messages[-1].content.strip()
    if not user_text:
        return "Hello! How can I help you?"
    lower = user_text.lower()
    if lower in {"hi", "hello", "hey", "yo", "hiya"}:
        return "Hello! How can I help you today?"
    if lower in {"who are you", "what are you", "what is cyran"}:
        return "I'm Cyran, an AI assistant."
    if request.mode == "code":
        return "Coding mode is ready. Describe the project or code you want to build."
    if request.mode == "security":
        return "Security review mode is ready. Provide the application code or files you want reviewed."
    if lower.startswith("calculate ") or lower.startswith("compute "):
        expression = user_text.split(" ", 1)[1].strip()
        try:
            result = run_plugin("calculator", {"expression": expression})
            return str(result["result"])
        except Exception:
            pass
    return "I'm ready to help."


def media_intent(text: str) -> str | None:
    value = text.lower().strip()
    video_terms = ("generate a video", "generate video", "make a video", "create a video", "generate me a video")
    image_terms = ("generate an image", "generate image", "make an image", "create an image", "generate me an image", "draw me")
    if any(term in value for term in video_terms):
        return "video"
    if any(term in value for term in image_terms):
        return "image"
    return None



@app.post("/v1/dev-mode/unlock")
async def unlock_dev_mode(
    payload: DevModeUnlockRequest,
    request: Request,
    response: Response,
):
    if not DEV_MODE_PASSWORD:
        raise HTTPException(status_code=503, detail="Developer mode is not configured on this server.")

    client_ip = request.client.host if request.client else "unknown"
    now = time.monotonic()
    recent_failures = [
        stamp for stamp in DEV_LOGIN_FAILURES.get(client_ip, [])
        if now - stamp < DEV_LOGIN_WINDOW_SECONDS
    ]
    DEV_LOGIN_FAILURES[client_ip] = recent_failures
    if len(recent_failures) >= DEV_LOGIN_MAX_FAILURES:
        raise HTTPException(status_code=429, detail="Too many failed attempts. Try again later.")

    if not hmac.compare_digest(payload.password, DEV_MODE_PASSWORD):
        recent_failures.append(now)
        DEV_LOGIN_FAILURES[client_ip] = recent_failures
        raise HTTPException(status_code=403, detail="Incorrect developer password.")

    DEV_LOGIN_FAILURES.pop(client_ip, None)
    token = secrets.token_urlsafe(32)
    DEV_MODE_SESSIONS[token] = now + DEV_SESSION_TTL_SECONDS
    response.set_cookie(
        key="cyran_dev_session",
        value=token,
        max_age=DEV_SESSION_TTL_SECONDS,
        httponly=True,
        secure=request.url.scheme == "https",
        samesite="strict",
        path="/v1",
    )
    return {"enabled": True, "expires_in": DEV_SESSION_TTL_SECONDS}


@app.post("/v1/dev-mode/lock")
async def lock_dev_mode(
    response: Response,
    dev_session: str | None = Cookie(default=None, alias="cyran_dev_session"),
    legacy_dev_session: str | None = Cookie(default=None, alias="novyrix_dev_session"),
):
    token = dev_session or legacy_dev_session
    if token:
        DEV_MODE_SESSIONS.pop(token, None)
    response.delete_cookie(
        key="cyran_dev_session", path="/v1", httponly=True, samesite="strict"
    )
    return {"enabled": False}


@app.get("/v1/account")
async def account(
    x_cyran_account: str = Header(default="default"),
    dev_session: str | None = Cookie(default=None, alias="cyran_dev_session"),
    x_novyrix_account: str | None = Header(default=None),
    legacy_dev_session: str | None = Cookie(default=None, alias="novyrix_dev_session"),
):
    account_id = x_novyrix_account or x_cyran_account
    data = _account_state(account_id)
    return {
        "account": account_id,
        "membership": data["membership"],
        "daily_tokens": data["daily_tokens"],
        "credits": data["credits"],
        "daily_token_limit": DAILY_TOKENS,
        "message_cost": MESSAGE_COST,
        "dev_mode": _is_dev_session(dev_session or legacy_dev_session),
    }

@app.post("/v1/account/credits")
async def add_credits(payload: dict, x_cyran_account: str = Header(default="default"), x_novyrix_account: str | None = Header(default=None)):
    amount = int(payload.get("credits", 0))
    if amount <= 0 or amount > 100000:
        raise HTTPException(status_code=400, detail="credits must be between 1 and 100000.")
    account_id = x_novyrix_account or x_cyran_account
    data = _account_state(account_id)
    data["credits"] += amount
    _save_account(account_id, data)
    return {"credits": data["credits"], "membership": data["membership"]}

@app.post("/v1/account/membership")
async def set_membership(payload: dict, x_cyran_account: str = Header(default="default"), x_novyrix_account: str | None = Header(default=None)):
    membership = str(payload.get("membership", "free")).lower()
    if membership not in {"free", "core", "premium"}:
        raise HTTPException(status_code=400, detail="membership must be free, core, or premium.")
    account_id = x_novyrix_account or x_cyran_account
    data = _account_state(account_id)
    data["membership"] = membership
    _save_account(account_id, data)
    return {"membership": membership, "daily_tokens": data["daily_tokens"], "credits": data["credits"]}

@app.post("/v1/chat/completions")
async def chat(
    request: ChatRequest,
    x_cyran_account: str = Header(default="default"),
    dev_session: str | None = Cookie(default=None, alias="cyran_dev_session"),
    x_novyrix_account: str | None = Header(default=None),
    legacy_dev_session: str | None = Cookie(default=None, alias="novyrix_dev_session"),
):
    request.model = normalize_model_id(request.model)
    if not request.messages:
        raise HTTPException(status_code=400, detail="messages is required.")
    if get_model(request.model) is None:
        raise HTTPException(status_code=400, detail=f"Unknown model: {request.model}")

    account, token_source = _reserve_message(
        x_novyrix_account or x_cyran_account, request.model,
        dev_mode=_is_dev_session(dev_session or legacy_dev_session)
    )

    messages = [message.model_dump() for message in request.messages]
    files = [file.model_dump() for file in request.files]
    media_kind = media_intent(request.messages[-1].content)
    response_id = f"cyran-{uuid.uuid4().hex}"

    def sse(payload):
        return "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n"

    if media_kind:
        prompt = request.messages[-1].content
        try:
            from engine.media import media_runtime
            path = media_runtime.generate_image(prompt) if media_kind == "image" else media_runtime.generate_video(prompt)
            text = f"Generated your {media_kind}."
            media = {"type": media_kind, "filename": path.name, "url": media_url(path), "prompt": prompt}
        except Exception as error:
            raise HTTPException(status_code=500, detail=str(error)) from error
        stream_source = None
    else:
        media = None
        if FAST_MODE:
            text = make_fast_response(request)
            stream_source = iter([text]) if request.stream else None
        else:
            try:
                from engine.engine import engine
                if request.mode in {"", "chat", "auto"}:
                    request.mode = detect_mode(request.messages[-1].content, "auto")
                if request.stream:
                    stream_source = engine.stream(
                        model_id=request.model,
                        messages=messages,
                        files=files,
                        mode=request.mode,
                        max_new_tokens=request.max_new_tokens,
                        plugins=request.plugins,
                    )
                    text = None
                else:
                    text = engine.complete(
                        model_id=request.model,
                        messages=messages,
                        files=files,
                        mode=request.mode,
                        max_new_tokens=request.max_new_tokens,
                        plugins=request.plugins,
                    )
                    stream_source = None
            except Exception as error:
                raise HTTPException(status_code=500, detail=str(error)) from error

    if not request.stream:
        response = {"id": response_id, "object": "chat.completion", "model": request.model,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": text or ""}, "finish_reason": "stop"}],
                    "usage": {"message_tokens": MESSAGE_COST, "token_source": token_source, "daily_tokens_remaining": account["daily_tokens"], "credits_remaining": account["credits"]}}
        if media:
            response["media"] = media
        return response

    def event_stream():
        try:
            if media:
                yield sse({"id": response_id, "object": "chat.completion.chunk", "model": request.model,
                           "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}], "media": media})
            else:
                for chunk in stream_source:
                    if chunk:
                        yield sse({"id": response_id, "object": "chat.completion.chunk", "model": request.model,
                                   "choices": [{"index": 0, "delta": {"content": chunk}, "finish_reason": None}]})
        except Exception as error:
            yield sse({"error": {"message": str(error)}})
        yield sse({"id": response_id, "object": "chat.completion.chunk", "model": request.model,
                   "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"})


@app.get("/")
async def index():
    page = ROOT / "apps" / "web" / "index.html"
    if not page.exists():
        raise HTTPException(status_code=404, detail="Cyran web app not found.")
    html = page.read_text(encoding="utf-8")
    if "/media.js" not in html:
        html = html.replace("</body>", '<script src="/media.js"></script>\n</body>')
    return HTMLResponse(html)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "apps.api.server:app",
        host=get_env("CYRAN_HOST", "0.0.0.0"),
        port=int(get_env("CYRAN_PORT", "3000")),
        reload=False,
    )
