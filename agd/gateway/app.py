"""FastAPI gateway: calibrated, deterministic evidence reports."""

from __future__ import annotations

from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator
from starlette.concurrency import run_in_threadpool
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from agd.core.calibration import CalibrationStore
from agd.core.domain import DOMAIN_PATTERN, validate_domain
from agd.core.evidence import Modality, Report
from agd.experts.heuristic_text import HeuristicTextExpert
from agd.experts.registry import ExpertRegistry
from agd.gateway.pipeline import analyze_payload
from agd.gateway.settings import Settings
from agd.ingest.limits import PayloadTooLarge, read_limited
from agd.ingest.sniff import sniff_modality

DEFAULT_TEXT_DOMAIN = "text:en:general"


def defaulted_domain_limitation(domain: str) -> str:
    return f"domain defaulted to {domain}"


# Slack for multipart framing (boundaries, part headers, form fields) on top of the file bytes.
MULTIPART_OVERHEAD = 65536
FILE_PATH = "/v1/analyze/file"


def exceeds_declared_length(content_length_header: str | None, max_bytes: int) -> bool:
    """True when a Content-Length header declares a body too large to even start reading.

    Missing, malformed, or negative values return False: the header is advisory, and
    `read_limited` remains the authoritative size check.
    """
    if content_length_header is None:
        return False
    value = content_length_header.strip()
    if not (value.isascii() and value.isdigit()):
        return False
    return int(value) > max_bytes + MULTIPART_OVERHEAD


class BodyLimitMiddleware:
    """Pure-ASGI cap on POST body size for /v1/analyze/*, enforced before anything is buffered.

    Starlette/FastAPI read the whole JSON body (or spool the whole multipart body to disk)
    before a handler runs, so the cap has to sit below them. A valid Content-Length above the
    limit is refused outright; otherwise (header absent, e.g. chunked) bytes are counted as
    they arrive and the request is answered 413 once the limit is exceeded, after which the
    downstream app sees a disconnect and its own response is discarded.
    """

    def __init__(self, app: ASGIApp, max_upload_bytes: int) -> None:
        self.app = app
        self.max_upload_bytes = max_upload_bytes
        self.limit = max_upload_bytes + MULTIPART_OVERHEAD

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] != "http"
            or scope["method"] != "POST"
            or not scope["path"].startswith("/v1/analyze/")
        ):
            await self.app(scope, receive, send)
            return

        started = False
        rejected = False

        async def reject() -> None:
            nonlocal rejected
            if started or rejected:
                rejected = True
                return
            rejected = True
            await JSONResponse({"detail": "payload too large"}, status_code=413)(
                scope, receive, send
            )

        declared = dict(scope["headers"]).get(b"content-length")
        if exceeds_declared_length(
            declared.decode("latin-1") if declared is not None else None, self.max_upload_bytes
        ):
            await reject()
            return

        received = 0

        async def limited_receive() -> Message:
            nonlocal received
            if rejected:
                return {"type": "http.disconnect"}
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.limit:
                    await reject()
                    return {"type": "http.disconnect"}
            return message

        async def guarded_send(message: Message) -> None:
            nonlocal started
            if rejected:
                return
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        await self.app(scope, limited_receive, guarded_send)


class TextRequest(BaseModel):
    text: str

    @field_validator("text")
    @classmethod
    def _encodable(cls, v: str) -> str:
        try:
            v.encode("utf-8")
        except UnicodeEncodeError:
            raise ValueError("text must be valid Unicode (no lone surrogates)") from None
        return v

    # None (omitted or null) means DEFAULT_TEXT_DOMAIN, flagged in the report's limitations.
    domain: str | None = Field(default=None, pattern=DOMAIN_PATTERN)


def create_app(
    settings: Settings | None = None,
    registry: ExpertRegistry | None = None,
    store: CalibrationStore | None = None,
) -> FastAPI:
    settings = settings if settings is not None else Settings.from_env()
    if registry is None:
        registry = ExpertRegistry()
        registry.register(HeuristicTextExpert())
    rejected: list[str] = []
    if store is None:
        store = CalibrationStore(settings.calibration_dir)
        rejected = store.load_all()

    app = FastAPI(
        title="AGD Gateway",
        description="Calibrated evidence reports for AI-generated content. Not proof of origin.",
        version="3.0.0a0",
    )
    @app.exception_handler(RequestValidationError)
    async def validation_error(_request: Request, exc: RequestValidationError) -> JSONResponse:
        # FastAPI's default handler echoes the offending input, which can contain characters
        # (lone surrogates) that cannot be serialized to UTF-8; report location and message only.
        errors = [
            {"type": e["type"], "loc": list(e["loc"]), "msg": e["msg"]} for e in exc.errors()
        ]
        return JSONResponse({"detail": errors}, status_code=422)

    app.state.settings = settings
    app.state.registry = registry
    app.state.store = store
    app.state.rejected_calibrations = rejected

    app.add_middleware(BodyLimitMiddleware, max_upload_bytes=settings.max_upload_bytes)

    if settings.cors_origins:  # added last so it is outermost and decorates 413 responses too
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_credentials=False,
            allow_methods=["GET", "POST"],
            allow_headers=["*"],
        )

    @app.get("/v1/health")
    def health() -> dict:
        calibrations = len(store)
        degraded = calibrations == 0 or bool(app.state.rejected_calibrations)
        return {
            "status": "degraded" if degraded else "ok",
            "experts": len(registry.info()),
            "calibrations": calibrations,
            "rejected_calibrations": list(app.state.rejected_calibrations),
        }

    @app.get("/v1/experts")
    def experts() -> list[dict]:
        return registry.info()

    @app.post("/v1/analyze/text", response_model=Report)
    def analyze_text(body: TextRequest) -> Report:
        # UTF-8 length is never smaller than the character count, so skip encoding when the
        # character count alone already exceeds the limit.
        if (
            len(body.text) > settings.max_upload_bytes
            or len(body.text.encode("utf-8")) > settings.max_upload_bytes
        ):
            raise HTTPException(status_code=413, detail="payload too large")
        domain = body.domain if body.domain is not None else DEFAULT_TEXT_DOMAIN
        return analyze_payload(
            body.text,
            modality=Modality.TEXT,
            domain=domain,
            registry=registry,
            store=store,
            settings=settings,
            limitations=(
                [defaulted_domain_limitation(domain)] if body.domain is None else None
            ),
        )

    @app.post(FILE_PATH, response_model=Report)
    async def analyze_file(
        request: Request,
        file: Annotated[UploadFile, File()],
        domain: Annotated[str | None, Form()] = None,
    ) -> Report:
        # FastAPI maps an empty form value to "missing"; read the raw field (the form is already
        # parsed and cached) so an empty domain is rejected instead of silently defaulted.
        raw_domain = (await request.form()).get("domain")
        if isinstance(raw_domain, str):
            domain = raw_domain
        if domain is not None:
            try:
                validate_domain(domain)
            except ValueError:
                raise HTTPException(status_code=422, detail="invalid domain") from None
        try:
            payload = await read_limited(file, settings.max_upload_bytes)
        except PayloadTooLarge:
            raise HTTPException(status_code=413, detail="payload too large") from None
        # The client-supplied content type and filename are never trusted: sniff the bytes.
        modality = sniff_modality(payload[:64])
        if not payload or modality == Modality.UNKNOWN:
            raise HTTPException(status_code=415, detail="unsupported or unrecognised file type")
        limitations: list[str] | None = None
        if domain is None:
            domain = f"{modality.value}:en:general"
            limitations = [defaulted_domain_limitation(domain)]
        return await run_in_threadpool(
            analyze_payload,
            payload,
            modality=modality,
            domain=domain,
            registry=registry,
            store=store,
            settings=settings,
            limitations=limitations,
        )

    return app
