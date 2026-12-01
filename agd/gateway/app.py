"""FastAPI gateway: calibrated, deterministic evidence reports."""

from __future__ import annotations

import re
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from agd.core.calibration import CalibrationStore
from agd.core.evidence import Modality, Report
from agd.experts.heuristic_text import HeuristicTextExpert
from agd.experts.registry import ExpertRegistry
from agd.gateway.pipeline import analyze_payload
from agd.gateway.settings import Settings
from agd.ingest.limits import PayloadTooLarge, read_limited
from agd.ingest.sniff import sniff_modality

DOMAIN_PATTERN = r"^[A-Za-z0-9:_.-]{1,64}$"
_DOMAIN_RE = re.compile(DOMAIN_PATTERN)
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


class TextRequest(BaseModel):
    text: str
    domain: str = Field(default="text:en:general", pattern=DOMAIN_PATTERN)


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
    app.state.settings = settings
    app.state.registry = registry
    app.state.store = store
    app.state.rejected_calibrations = rejected

    @app.middleware("http")
    async def reject_oversized_upload(request: Request, call_next):
        # Starlette spools multipart bodies to disk before the handler runs, so refuse a
        # declared-oversized body up front. The header may be absent or false; read_limited
        # in the handler stays authoritative.
        if (
            request.method == "POST"
            and request.url.path == FILE_PATH
            and exceeds_declared_length(
                request.headers.get("content-length"), settings.max_upload_bytes
            )
        ):
            return JSONResponse({"detail": "payload too large"}, status_code=413)
        return await call_next(request)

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
        return analyze_payload(
            body.text,
            modality=Modality.TEXT,
            domain=body.domain,
            registry=registry,
            store=store,
            settings=settings,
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
        if domain is not None and not _DOMAIN_RE.fullmatch(domain):
            raise HTTPException(status_code=422, detail="invalid domain")
        try:
            payload = await read_limited(file, settings.max_upload_bytes)
        except PayloadTooLarge:
            raise HTTPException(status_code=413, detail="payload too large") from None
        # The client-supplied content type and filename are never trusted: sniff the bytes.
        modality = sniff_modality(payload[:64])
        if not payload or modality == Modality.UNKNOWN:
            raise HTTPException(status_code=415, detail="unsupported or unrecognised file type")
        return await run_in_threadpool(
            analyze_payload,
            payload,
            modality=modality,
            domain=domain if domain is not None else f"{modality.value}:en:general",
            registry=registry,
            store=store,
            settings=settings,
        )

    return app
