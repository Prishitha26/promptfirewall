"""SQLite logging and history queries for PromptFirewall.

All stored prompt text and explanations pass through `mask_sensitive_data`
before hitting the database.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any

from app.masker import mask_sensitive_data

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "promptfirewall.db"


def _connect(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path = DEFAULT_DB_PATH) -> None:
    """Create the scan_logs table if it does not already exist."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with _connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS scan_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                source_type TEXT NOT NULL,
                masked_prompt TEXT NOT NULL,
                risk_score INTEGER NOT NULL,
                decision TEXT NOT NULL,
                explanation TEXT NOT NULL,
                reasons_json TEXT NOT NULL,
                latency_ms REAL NOT NULL
            )
            """
        )
        conn.commit()


def log_scan(
    prompt_text: str,
    risk_score: int,
    decision: str,
    explanation: str,
    reasons: list[str],
    latency_ms: float,
    source_type: str = "prompt",
    db_path: Path = DEFAULT_DB_PATH,
) -> int:
    """Mask sensitive data and store one firewall scan record in SQLite."""
    init_db(db_path)
    masked_prompt = mask_sensitive_data(prompt_text)
    masked_explanation = mask_sensitive_data(explanation)
    masked_reasons = [mask_sensitive_data(r) for r in reasons]
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    with _connect(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO scan_logs (
                created_at, source_type, masked_prompt, risk_score,
                decision, explanation, reasons_json, latency_ms
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                created_at,
                source_type,
                masked_prompt,
                int(risk_score),
                decision,
                masked_explanation,
                json.dumps(masked_reasons),
                float(latency_ms),
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


def fetch_history(
    limit: int = 100,
    decision: str | None = None,
    db_path: Path = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """Fetch recent scan records, optionally filtered by decision."""
    init_db(db_path)
    query = (
        "SELECT id, created_at, source_type, masked_prompt, risk_score, "
        "decision, explanation, reasons_json, latency_ms FROM scan_logs"
    )
    params: list[Any] = []
    if decision and decision != "All":
        query += " WHERE decision = ?"
        params.append(decision)
    query += " ORDER BY id DESC LIMIT ?"
    params.append(int(limit))

    with _connect(db_path) as conn:
        rows = conn.execute(query, params).fetchall()

    results: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        item["reasons"] = json.loads(item.pop("reasons_json"))
        results.append(item)
    return results


def get_summary_stats(db_path: Path = DEFAULT_DB_PATH) -> dict[str, Any]:
    """Return aggregate scan counts and averages for the admin dashboard."""
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_scans,
                COALESCE(SUM(CASE WHEN decision = 'Allow' THEN 1 ELSE 0 END), 0) AS allow_count,
                COALESCE(SUM(CASE WHEN decision = 'Review' THEN 1 ELSE 0 END), 0) AS review_count,
                COALESCE(SUM(CASE WHEN decision = 'Block' THEN 1 ELSE 0 END), 0) AS block_count,
                COALESCE(ROUND(AVG(risk_score), 1), 0.0) AS avg_risk_score,
                COALESCE(ROUND(AVG(latency_ms), 2), 0.0) AS avg_latency_ms
            FROM scan_logs
            """
        ).fetchone()
    return dict(row)
