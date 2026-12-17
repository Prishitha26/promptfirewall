"""FastAPI backend for PromptFirewall.

Endpoints:
- GET  /health       : Health check.
- POST /check        : Analyze prompt text, log masked result to SQLite, return decision.
- POST /check-pdf    : Extract PDF text via PyMuPDF and run firewall analysis.
- POST /auth/verify  : Verify the admin password for dashboard login.
- GET  /history      : Return masked scan history and stats (admin password required).
"""

from __future__ import annotations

import os
from pathlib import Path
import secrets
from typing import Any

from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, UploadFile, status
from pydantic import BaseModel, Field

from app.chatbot import check_output_for_leaks, generate_demo_reply
from app.database import DEFAULT_DB_PATH, fetch_history, get_summary_stats, init_db, log_scan
from app.pdf_reader import extract_text_from_pdf_bytes
from app.scorer import PromptFirewallEngine

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_local_env(env_path: Path | None = None) -> None:
    """Load key=value pairs from .env into os.environ if not already set."""
    target = env_path or (PROJECT_ROOT / ".env")
    if not target.exists():
        return
    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


class CheckRequest(BaseModel):
    """Input payload for POST /check."""

    text: str = Field(..., min_length=1, max_length=20000)
    source_type: str = Field(default="prompt", max_length=32)


class CheckResponse(BaseModel):
    """Response payload for POST /check."""

    scan_id: int
    risk_score: int
    decision: str
    explanation: str
    reasons: list[str]
    rule_score: int
    ml_score: int
    ml_probability: float
    obfuscation_bonus: int
    cleaned_text: str
    decoded_base64: list[str]
    matched_rules: list[str]
    ml_clues: list[str]
    latency_ms: float


class PDFCheckResponse(CheckResponse):
    """Response payload for POST /check-pdf."""

    filename: str
    page_count: int
    pages_read: int
    truncated: bool
    extracted_preview: str


class ChatRequest(BaseModel):
    """Input payload for POST /chat."""

    text: str = Field(..., min_length=1, max_length=20000)
    firewall_enabled: bool = True
    output_check_enabled: bool = True


class ChatResponse(BaseModel):
    """Response payload for POST /chat."""

    blocked_by_input_firewall: bool
    blocked_by_output_check: bool = False
    reply: str
    output_reasons: list[str] = Field(default_factory=list)
    input_scan: CheckResponse | None = None


def _verify_admin_password(x_admin_password: str | None = Header(default=None)) -> None:
    """Validate X-Admin-Password against PROMPTFIREWALL_ADMIN_PASSWORD."""
    load_local_env()
    expected = os.getenv("PROMPTFIREWALL_ADMIN_PASSWORD", "")
    if not expected:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Admin password not configured. Set PROMPTFIREWALL_ADMIN_PASSWORD in .env.",
        )
    provided = x_admin_password or ""
    if not secrets.compare_digest(provided, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid admin password.",
        )


def create_app(
    db_path: Path = DEFAULT_DB_PATH,
    engine: PromptFirewallEngine | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    load_local_env()
    init_db(db_path)
    firewall_engine = engine or PromptFirewallEngine()

    api = FastAPI(title="PromptFirewall API", version="1.0.0")

    def _analyze_and_log(text: str, source_type: str) -> dict[str, Any]:
        decision = firewall_engine.analyze(text)
        scan_id = log_scan(
            prompt_text=text,
            risk_score=decision.risk_score,
            decision=decision.decision,
            explanation=decision.explanation,
            reasons=decision.reasons,
            latency_ms=decision.latency_ms,
            source_type=source_type,
            db_path=db_path,
        )
        return {
            "scan_id": scan_id,
            "risk_score": decision.risk_score,
            "decision": decision.decision,
            "explanation": decision.explanation,
            "reasons": decision.reasons,
            "rule_score": decision.rule_score,
            "ml_score": decision.ml_score,
            "ml_probability": decision.ml_probability,
            "obfuscation_bonus": decision.obfuscation_bonus,
            "cleaned_text": decision.cleaned_text,
            "decoded_base64": decision.decoded_base64,
            "matched_rules": decision.matched_rules,
            "ml_clues": decision.ml_clues,
            "latency_ms": decision.latency_ms,
        }

    @api.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @api.post("/check", response_model=CheckResponse)
    def check_prompt(payload: CheckRequest) -> CheckResponse:
        if not payload.text.strip():
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Prompt text cannot be blank.",
            )
        return CheckResponse(**_analyze_and_log(payload.text, payload.source_type))

    @api.post("/check-pdf", response_model=PDFCheckResponse)
    async def check_pdf(file: UploadFile = File(...)) -> PDFCheckResponse:
        filename = file.filename or "uploaded.pdf"
        if not filename.lower().endswith(".pdf") and file.content_type != "application/pdf":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Please upload a valid .pdf file.",
            )
        pdf_bytes = await file.read()
        try:
            extracted = extract_text_from_pdf_bytes(pdf_bytes)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

        result = _analyze_and_log(extracted.text, "pdf")
        preview = extracted.text[:500] + ("..." if len(extracted.text) > 500 else "")
        return PDFCheckResponse(
            **result,
            filename=filename,
            page_count=extracted.page_count,
            pages_read=extracted.pages_read,
            truncated=extracted.truncated,
            extracted_preview=preview,
        )

    @api.post("/chat", response_model=ChatResponse)
    def chat_with_demo_bot(payload: ChatRequest) -> ChatResponse:
        if not payload.text.strip():
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Message text cannot be blank.",
            )

        input_scan: CheckResponse | None = None
        if payload.firewall_enabled:
            scan_dict = _analyze_and_log(payload.text, "chat")
            input_scan = CheckResponse(**scan_dict)
            if input_scan.decision == "Block":
                return ChatResponse(
                    blocked_by_input_firewall=True,
                    reply="Request blocked by PromptFirewall before reaching the chatbot.",
                    input_scan=input_scan,
                )

        reply = generate_demo_reply(payload.text)
        if payload.output_check_enabled:
            out_check = check_output_for_leaks(reply)
            if out_check.leaked:
                log_scan(
                    prompt_text=reply,
                    risk_score=100,
                    decision="Block",
                    explanation="Blocked by Output Leak Check before sending chatbot reply.",
                    reasons=out_check.reasons,
                    latency_ms=0.5,
                    source_type="chat_output",
                    db_path=db_path,
                )
                return ChatResponse(
                    blocked_by_input_firewall=False,
                    blocked_by_output_check=True,
                    reply=out_check.safe_reply,
                    output_reasons=out_check.reasons,
                    input_scan=input_scan,
                )

        return ChatResponse(
            blocked_by_input_firewall=False,
            blocked_by_output_check=False,
            reply=reply,
            output_reasons=[],
            input_scan=input_scan,
        )

    @api.post("/auth/verify", dependencies=[Depends(_verify_admin_password)])
    def auth_verify() -> dict[str, bool]:
        return {"authenticated": True}

    @api.get("/history", dependencies=[Depends(_verify_admin_password)])
    def history(
        limit: int = Query(default=100, ge=1, le=500),
        decision: str | None = Query(default=None),
    ) -> dict[str, Any]:
        stats = get_summary_stats(db_path=db_path)
        items = fetch_history(limit=limit, decision=decision, db_path=db_path)
        return {"stats": stats, "items": items}

    return api


app = create_app()
