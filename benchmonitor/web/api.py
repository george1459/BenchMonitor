"""FastAPI application exposing BenchMonitor services."""
from __future__ import annotations

import json
import asyncio
import secrets
from datetime import datetime
from typing import Any, AsyncGenerator
from uuid import UUID, uuid4

from fastapi import Depends, FastAPI, Form, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from sse_starlette.sse import EventSourceResponse
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from pathlib import Path
from dotenv import load_dotenv

from ..config import TrackerConfig
from ..db import engine_write, get_session
from ..semantic_scholar import SemanticScholarClient, DEFAULT_PAPER_FIELDS
from .models import Base
from . import models
from .tasks import run_manager

env_path = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(env_path, override=False)

SEARCH_FIELDS = DEFAULT_PAPER_FIELDS + ("paperId", "externalIds")

app = FastAPI(title="BenchMonitor Service", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

security = HTTPBasic()


def get_read_session() -> Session:
    with get_session(write=False) as session:
        yield session


def get_write_session() -> Session:
    with get_session(write=True) as session:
        yield session


def _bool_with_default(value: Any, default: bool = True) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, str):
        return value.lower() not in {"0", "false", "no", "off"}
    return bool(value)


def require_admin(credentials: HTTPBasicCredentials = Depends(security)) -> TrackerConfig:
    config = TrackerConfig.from_env()
    if not config.admin_password:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Administrator portal is disabled.")
    username_match = secrets.compare_digest(credentials.username, config.admin_username)
    password_match = secrets.compare_digest(credentials.password or "", config.admin_password)
    if not (username_match and password_match):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid administrator credentials.",
            headers={"WWW-Authenticate": "Basic"},
        )
    return config


@app.get("/api/candidates")
def list_candidates(
    benchmark: str = Query(..., min_length=2),
    limit: int = Query(5, ge=1, le=25),
) -> dict:
    config = TrackerConfig.from_env()
    client = SemanticScholarClient(
        api_key=config.semantic_scholar_api_key,
        timeout=config.request_timeout,
    )
    results = client.search_papers(benchmark, limit=limit, fields=SEARCH_FIELDS)
    return {"candidates": results}


@app.get("/api/search")
def search_runs(q: str = Query(..., min_length=2), session: Session = Depends(get_read_session)) -> dict:
    stmt = (
        select(models.Run)
        .where(models.Run.benchmark.ilike(f"%{q}%"))
        .where(models.Run.status == "completed")
        .order_by(models.Run.started_at.desc())
        .limit(5)
    )
    runs = session.execute(stmt).scalars().all()
    return {
        "runs": [
            {
                "id": str(run.id),
                "benchmark": run.benchmark,
                "status": run.status,
                "started_at": run.started_at,
                "finished_at": run.finished_at,
                "original_paper_id": run.original_paper_id,
                "skip_abstract": _bool_with_default(getattr(run, "skip_abstract", None), True),
            }
            for run in runs
        ]
    }

@app.get("/admin", response_class=HTMLResponse)
def admin_portal(
    _: TrackerConfig = Depends(require_admin),
    session: Session = Depends(get_read_session),
) -> HTMLResponse:
    stmt = (
        select(models.Run)
        .where(models.Run.status == "completed")
        .order_by(models.Run.started_at.desc())
    )
    runs = session.execute(stmt).scalars().all()
    rows = []
    for run in runs:
        started = run.started_at.isoformat() if run.started_at else "-"
        finished = run.finished_at.isoformat() if run.finished_at else "-"
        skip_label = (
            "SKIP based on abstract scan: ON"
            if getattr(run, "skip_abstract", True)
            else "SKIP based on abstract scan: OFF"
        )
        rows.append(
            f"""
            <tr>
              <td>{run.benchmark}</td>
              <td>{started}</td>
              <td>{finished}</td>
              <td>{run.original_paper_id or ''}</td>
              <td>{skip_label}</td>
              <td>
                <form method="post" action="/admin/delete" onsubmit="return confirm('Delete run {run.benchmark}?');">
                  <input type="hidden" name="run_id" value="{run.id}">
                  <button type="submit">Delete</button>
                </form>
              </td>
            </tr>
            """
        )
    rows_html = "\n".join(rows) if rows else '<tr><td colspan="6">No completed runs found.</td></tr>'
    html = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
      <meta charset="utf-8" />
      <title>BenchMonitor Admin</title>
      <style>
        body {{
          font-family: 'Inter', 'Segoe UI', sans-serif;
          background: #16181c;
          color: #e5e7eb;
          margin: 0;
          padding: 2rem;
        }}
        h1 {{
          font-size: 1.6rem;
          margin-bottom: 1.5rem;
        }}
        table {{
          width: 100%;
          border-collapse: collapse;
          background: #1f2329;
          border: 1px solid rgba(255, 255, 255, 0.08);
          border-radius: 12px;
          overflow: hidden;
        }}
        th, td {{
          padding: 0.85rem 1rem;
          border-bottom: 1px solid rgba(255, 255, 255, 0.06);
          text-align: left;
          font-size: 0.9rem;
        }}
        th {{
          text-transform: uppercase;
          letter-spacing: 0.12em;
          font-size: 0.78rem;
          color: #9ca3af;
          background: #21252b;
        }}
        tr:last-child td {{
          border-bottom: none;
        }}
        button {{
          padding: 0.45rem 0.9rem;
          border-radius: 999px;
          border: 1px solid #ef4444;
          background: transparent;
          color: #fca5a5;
          cursor: pointer;
          text-transform: uppercase;
          letter-spacing: 0.08em;
          font-size: 0.72rem;
        }}
        button:hover {{
          background: rgba(239, 68, 68, 0.12);
        }}
      </style>
    </head>
    <body>
      <h1>BenchMonitor Administration</h1>
      <table>
        <thead>
          <tr>
            <th>Benchmark</th>
            <th>Started</th>
            <th>Finished</th>
            <th>Original Paper</th>
            <th>Action</th>
          </tr>
        </thead>
        <tbody>
          {rows_html}
        </tbody>
      </table>
    </body>
    </html>
    """
    return HTMLResponse(content=html)


@app.post("/admin/delete")
def admin_delete_run(
    run_id: UUID = Form(...),
    _: TrackerConfig = Depends(require_admin),
    session: Session = Depends(get_write_session),
) -> RedirectResponse:
    run = session.get(models.Run, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    if run.status != "completed":
        raise HTTPException(status_code=400, detail="Only completed runs can be deleted")
    session.delete(run)
    return RedirectResponse(url="/admin", status_code=status.HTTP_303_SEE_OTHER)


@app.get("/api/admin/runs")
def admin_runs_json(
    _: TrackerConfig = Depends(require_admin),
    session: Session = Depends(get_read_session),
) -> dict:
    stmt = (
        select(models.Run)
        .where(models.Run.status == "completed")
        .order_by(models.Run.started_at.desc())
    )
    runs = session.execute(stmt).scalars().all()
    return {
        "runs": [
            {
                "id": str(run.id),
                "benchmark": run.benchmark,
                "status": run.status,
                "started_at": run.started_at,
                "finished_at": run.finished_at,
                "original_paper_id": run.original_paper_id,
                "skip_abstract": _bool_with_default(getattr(run, "skip_abstract", None), True),
            }
            for run in runs
        ]
    }


@app.delete("/api/admin/runs/{run_id}")
def admin_delete_run_api(
    run_id: UUID,
    _: TrackerConfig = Depends(require_admin),
    session: Session = Depends(get_write_session),
) -> dict:
    run = session.get(models.Run, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    if run.status != "completed":
        raise HTTPException(status_code=400, detail="Only completed runs can be deleted")
    session.delete(run)
    return {"status": "deleted", "run_id": str(run_id)}


@app.get("/api/runs/recent")
def recent_runs(
    limit: int = Query(15, ge=1, le=50),
    session: Session = Depends(get_read_session),
) -> dict:
    stmt = (
        select(models.Run)
        .where(models.Run.status == "completed")
        .order_by(models.Run.started_at.desc())
        .limit(limit)
    )
    runs = session.execute(stmt).scalars().all()
    return {
        "runs": [
            {
                "id": str(run.id),
                "benchmark": run.benchmark,
                "status": run.status,
                "started_at": run.started_at,
                "finished_at": run.finished_at,
                "skip_abstract": _bool_with_default(getattr(run, "skip_abstract", None), True),
            }
            for run in runs
        ]
    }


@app.post("/api/run")
async def create_run(
    payload: dict,
    write_session: Session = Depends(get_write_session),
) -> dict:
    benchmark = payload.get("benchmark")
    if not benchmark:
        raise HTTPException(status_code=400, detail="Missing benchmark")
    paper_id = payload.get("paper_id")
    if not paper_id:
        raise HTTPException(status_code=400, detail="paper_id is required; select a candidate paper first")
    use_responses = bool(payload.get("use_responses", True))
    model = payload.get("model")
    skip_abstract = _bool_with_default(payload.get("skip_abstract"), True)
    print(
        f"[API] Received run request benchmark={benchmark} use_responses={use_responses} model={model} paper_id={paper_id} skip_abstract={skip_abstract}"
    )

    config = TrackerConfig.from_env()
    semantic_client = SemanticScholarClient(
        api_key=config.semantic_scholar_api_key,
        timeout=config.request_timeout,
    )
    fields = tuple(DEFAULT_PAPER_FIELDS) + ("paperId", "externalIds")
    fallback_payload = payload.get("paper_payload") or {}
    fallback_reason = None
    try:
        original_paper = semantic_client.get_paper(paper_id, fields=fields)
    except Exception as exc:  # noqa: BLE001
        if not fallback_payload:
            raise HTTPException(status_code=400, detail=f"Unable to fetch paper '{paper_id}': {exc}") from exc
        fallback_reason = f"Semantic Scholar lookup failed: {exc}"
        original_paper = dict(fallback_payload)
    else:
        if fallback_payload:
            merged = dict(fallback_payload)
            merged.update(original_paper or {})
            original_paper = merged

    if not original_paper:
        raise HTTPException(status_code=400, detail="Unable to retrieve original paper metadata.")
    original_paper.setdefault("paperId", paper_id)
    missing_fields = [
        key
        for key in ("title", "year", "venue", "url", "abstract", "authors")
        if not original_paper.get(key)
    ]
    if missing_fields and fallback_payload:
        for key in missing_fields:
            value = fallback_payload.get(key)
            if value:
                original_paper[key] = value
        if missing_fields:
            message = (
                "Original paper metadata was missing fields ("
                + ", ".join(missing_fields)
                + "); filled from cached candidate."
            )
            fallback_reason = f"{fallback_reason}. {message}" if fallback_reason else message

    run_id = uuid4()
    run = models.Run(
        id=run_id,
        benchmark=benchmark,
        status="running",
        started_at=datetime.utcnow(),
        original_paper_id=paper_id,
        skip_abstract=skip_abstract,
    )
    write_session.add(run)
    write_session.flush()
    write_session.commit()
    loop = asyncio.get_running_loop()
    run_manager.set_loop(loop)
    if fallback_reason:
        run_manager.publish(
            run_id,
            {
                "type": "status",
                "message": f"Using cached candidate metadata for original paper. {fallback_reason}",
            },
        )
    run_manager.launch(run_id, benchmark, use_responses, model, original_paper, skip_abstract)
    return {"run_id": str(run_id)}


@app.get("/api/run/{run_id}")
def get_run(run_id: UUID, session: Session = Depends(get_read_session)) -> dict:
    run = session.get(models.Run, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    paper_row = session.get(models.Paper, run.original_paper_id) if run.original_paper_id else None
    metrics = (
        session.query(models.Metric)
        .filter(models.Metric.run_id == run_id)
        .all()
    )
    metrics_rows = []
    for metric in metrics:
        raw_data = metric.raw_data if isinstance(metric.raw_data, dict) else {}
        values = raw_data.get("values")
        paper_meta = raw_data.get("paper") if isinstance(raw_data.get("paper"), dict) else {}
        paper_detail = session.get(models.Paper, metric.paper_id)
        metrics_rows.append(
            {
                "paper_id": metric.paper_id,
                "approach": metric.approach,
                "metric_name": metric.metric_name,
                "metric_value": metric.metric_value,
                "values": values,
                "raw_data": raw_data,
                "paper_title": paper_meta.get("title") or (paper_detail.title if paper_detail else None),
                "paper_authors": paper_meta.get("authors") or [],
                "paper_url": paper_meta.get("url") or (paper_detail.url if paper_detail else None),
                "paper_venue": paper_meta.get("venue") or (paper_detail.venue if paper_detail else None),
                "paper_year": paper_meta.get("year") or (paper_detail.year if paper_detail else None),
            }
        )

    progress_rows = (
        session.query(models.RunProgress)
        .filter(models.RunProgress.run_id == run_id)
        .order_by(models.RunProgress.citation_index)
        .all()
    )
    progress_payload = [
        {
            "citation_index": row.citation_index,
            "paper_id": row.paper_id,
            "status": row.status,
            "reason": row.reason,
            "title": row.title,
            "venue": row.venue,
            "url": row.url,
            "year": row.year,
            "authors": row.authors or [],
        }
        for row in progress_rows
    ]

    if run.status != "completed":
        return {
            "id": str(run.id),
            "benchmark": run.benchmark,
            "status": run.status,
            "started_at": run.started_at,
            "finished_at": run.finished_at,
            "original_paper_id": run.original_paper_id,
            "skip_abstract": _bool_with_default(getattr(run, "skip_abstract", None), True),
            "original_paper": {
                "id": paper_row.id,
                "title": paper_row.title,
                "year": paper_row.year,
                "venue": paper_row.venue,
                "url": paper_row.url,
            } if paper_row else None,
            "table_markdown": None,
            "metrics": [],
            "progress_events": progress_payload,
        }

    return {
        "id": str(run.id),
        "benchmark": run.benchmark,
        "status": run.status,
        "started_at": run.started_at,
        "finished_at": run.finished_at,
        "original_paper_id": run.original_paper_id,
        "skip_abstract": _bool_with_default(getattr(run, "skip_abstract", None), True),
        "original_paper": {
            "id": paper_row.id,
            "title": paper_row.title,
            "year": paper_row.year,
            "venue": paper_row.venue,
            "url": paper_row.url,
        } if paper_row else None,
        "table_markdown": run.table_markdown,
        "metrics": metrics_rows,
        "progress_events": progress_payload,
    }


@app.get("/api/run/{run_id}/stream")
async def stream_run(run_id: UUID) -> EventSourceResponse:
    async def event_generator() -> AsyncGenerator[dict, None]:
        async for event in run_manager.stream(run_id):
            yield {"event": "message", "data": json.dumps(event, default=str)}

    return EventSourceResponse(event_generator())


@app.get("/healthz")
def health_check() -> dict:
    return {"status": "ok"}


INDEX_HTML = """
<!DOCTYPE html>
<html lang=\"en\">
<head>
  <meta charset=\"UTF-8\" />
  <title>BenchMonitor</title>
  <style>
    :root {
      color-scheme: dark light;
      --surface: #121417;
      --surface-elevated: #1c1f23;
      --surface-muted: #181b1f;
      --surface-soft: #202328;
      --border: rgba(255, 255, 255, 0.08);
      --border-strong: rgba(255, 255, 255, 0.14);
      --accent: #c07c47;
      --accent-muted: rgba(192, 124, 71, 0.22);
      --accent-secondary: #7c8c7f;
      --accent-secondary-muted: rgba(124, 140, 127, 0.2);
      --success: #3da477;
      --error: #c46363;
      --text: #f2f3f4;
      --text-muted: #b8bcc2;
      --text-soft: #8d9197;
      --shadow: 0 18px 40px rgba(0, 0, 0, 0.24);
      --mono: 'IBM Plex Mono', 'SFMono-Regular', Consolas, monospace;
      --sans: 'Inter', 'Segoe UI', 'Helvetica Neue', Arial, sans-serif;
      --serif: 'Spectral', 'Georgia', serif;
    }

    :root.light {
      --surface: #f7f8fb;
      --surface-elevated: #ffffff;
      --surface-muted: #f1f2f6;
      --surface-soft: #ffffff;
      --border: rgba(15, 17, 21, 0.1);
      --border-strong: rgba(15, 17, 21, 0.16);
      --accent: #0f70d7;
      --accent-muted: rgba(15, 112, 215, 0.15);
      --accent-secondary: #c05621;
      --accent-secondary-muted: rgba(192, 86, 33, 0.2);
      --success: #1b7c53;
      --error: #a33434;
      --text: #0f1115;
      --text-muted: rgba(15, 17, 21, 0.55);
      --text-soft: rgba(15, 17, 21, 0.46);
      --shadow: 0 18px 40px rgba(15, 17, 21, 0.14);
    }

    * {
      box-sizing: border-box;
    }

    body {
      margin: 0;
      padding: 0;
      background: radial-gradient(circle at 20% 10%, rgba(192, 124, 71, 0.08), transparent 55%), var(--surface);
      color: var(--text);
      font-family: var(--sans);
      min-height: 100vh;
      line-height: 1.5;
      transition: background 0.25s ease, color 0.25s ease;
    }

    :root.light body {
      background: radial-gradient(circle at 20% 10%, rgba(15, 112, 215, 0.08), transparent 55%), var(--surface);
    }

    a { color: var(--accent); text-decoration: none; }
    a:hover { text-decoration: underline; }

    .top-bar {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 1rem;
      padding: 1.5rem 3rem;
      background: rgba(18, 20, 23, 0.92);
      border-bottom: 1px solid var(--border);
      position: sticky;
      top: 0;
      z-index: 10;
      backdrop-filter: blur(10px);
    }

    :root.light .top-bar {
      background: rgba(255, 255, 255, 0.92);
    }

    .brand {
      font-family: var(--serif);
      font-weight: 500;
      letter-spacing: 0.04em;
      font-size: 1.45rem;
      display: flex;
      align-items: baseline;
      gap: 0.5rem;
    }

    .brand .accent {
      color: var(--accent-secondary);
      font-size: 0.82rem;
      letter-spacing: 0.22em;
      text-transform: uppercase;
    }

    .top-bar-actions {
      margin-left: auto;
      display: inline-flex;
      gap: 0.75rem;
      align-items: center;
    }

    .tagline {
      font-size: 0.9rem;
      color: var(--text-muted);
      font-family: var(--sans);
      letter-spacing: 0.03em;
    }

    .shell {
      padding: 2rem 3rem 3rem;
      display: grid;
      gap: 1.5rem;
      background: var(--surface);
    }

    .app-layout {
      display: flex;
      align-items: flex-start;
      gap: 1.75rem;
    }

    .content-shell {
      flex: 1;
    }

    .sidebar {
      width: 265px;
      background: var(--surface-muted);
      border: 1px solid var(--border);
      border-radius: 18px;
      padding: 1.4rem 1.3rem;
      box-shadow: var(--shadow);
      position: sticky;
      top: 5.5rem;
      max-height: calc(100vh - 6rem);
      overflow-y: auto;
      display: grid;
      gap: 1.2rem;
    }

    :root.light .sidebar {
      background: var(--surface-elevated);
    }

    .sidebar-title {
      font-family: var(--serif);
      font-size: 1.05rem;
      letter-spacing: 0.05em;
      color: var(--accent);
    }

    .sidebar-list {
      display: grid;
      gap: 0.6rem;
    }

    .sidebar-run {
      display: grid;
      gap: 0.2rem;
      text-align: left;
      padding: 0.65rem 0.75rem;
      border-radius: 10px;
      border: 1px solid transparent;
      background: transparent;
      color: var(--text);
      cursor: pointer;
      font-family: var(--sans);
      transition: border-color 0.2s ease, background-color 0.2s ease;
    }

    .sidebar-run strong {
      font-family: var(--serif);
      font-size: 0.95rem;
      letter-spacing: 0.02em;
    }

    .sidebar-run span {
      font-size: 0.78rem;
      color: var(--text-soft);
      letter-spacing: 0.05em;
      text-transform: uppercase;
    }

    .sidebar-run:hover {
      border-color: var(--border);
      background: rgba(255, 255, 255, 0.02);
    }

    .sidebar-run.active {
      border-color: var(--accent);
      background: rgba(192, 124, 71, 0.08);
    }

    .panel {
      background: var(--surface-elevated);
      border: 1px solid var(--border);
      border-radius: 18px;
      padding: 1.75rem 2rem 2rem;
      box-shadow: var(--shadow);
      position: relative;
      overflow: hidden;
    }

    .panel::before {
      content: "";
      position: absolute;
      inset: 0;
      background: linear-gradient(135deg, rgba(192, 124, 71, 0.12), transparent 60%);
      opacity: 0.6;
      pointer-events: none;
    }

    :root.light .panel::before {
      background: linear-gradient(135deg, rgba(15, 112, 215, 0.12), transparent 60%);
    }

    .panel > * {
      position: relative;
      z-index: 1;
    }

    .panel h2 {
      margin: 0 0 1.2rem;
      font-size: 1.15rem;
      letter-spacing: 0.05em;
      color: var(--accent);
      font-family: var(--serif);
      font-weight: 500;
    }

    .panel .subtext {
      color: var(--text-soft);
      margin-bottom: 1.5rem;
      font-size: 0.92rem;
    }

    .search-stack {
      display: flex;
      flex-wrap: wrap;
      gap: 1rem;
      align-items: center;
    }

    .search-stack input {
      flex: 1;
      min-width: 260px;
      padding: 0.85rem 1.1rem;
      border-radius: 10px;
      border: 1px solid var(--border);
      background: var(--surface-muted);
      color: var(--text);
      font-size: 0.98rem;
      transition: border-color 0.2s ease, box-shadow 0.2s ease;
    }

    .search-stack input:focus {
      border-color: var(--accent);
      outline: none;
      box-shadow: 0 0 0 3px var(--accent-muted);
    }

    .search-stack button {
      padding: 0.85rem 1.75rem;
      border-radius: 10px;
      border: 1px solid var(--accent);
      background: linear-gradient(160deg, rgba(192, 124, 71, 0.18), rgba(192, 124, 71, 0.08));
      color: var(--accent);
      font-weight: 600;
      font-size: 0.92rem;
      letter-spacing: 0.14em;
      cursor: pointer;
      text-transform: uppercase;
      transition: transform 0.18s ease, box-shadow 0.2s ease, color 0.2s ease, border-color 0.2s ease;
    }

    .search-stack button:disabled {
      opacity: 0.45;
      cursor: not-allowed;
    }

    .search-stack button:hover:not(:disabled) {
      transform: translateY(-2px);
      box-shadow: 0 16px 28px rgba(192, 124, 71, 0.22);
      color: #e9ddd1;
    }

    .pill-status {
      margin-top: 1rem;
      display: inline-flex;
      align-items: center;
      gap: 0.6rem;
      padding: 0.45rem 0.9rem;
      border-radius: 999px;
      border: 1px solid var(--border);
      background: rgba(255, 255, 255, 0.02);
      color: var(--text-soft);
      font-family: var(--sans);
      font-size: 0.78rem;
      letter-spacing: 0.08em;
    }

    .runs-list {
      margin-top: 1.5rem;
      display: grid;
      gap: 1rem;
    }

    .run-item {
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 1rem 1.2rem;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 1rem;
      background: var(--surface-muted);
    }

    .run-item-info {
      font-family: var(--sans);
      font-size: 0.9rem;
      color: var(--text-soft);
      line-height: 1.5;
    }

    .run-item strong {
      display: block;
      font-size: 1rem;
      color: var(--text);
      font-family: var(--serif);
    }

    .run-item button {
      padding: 0.45rem 1.1rem;
      border-radius: 8px;
      border: 1px solid var(--accent-secondary);
      background: transparent;
      color: var(--accent-secondary);
      font-family: var(--sans);
      cursor: pointer;
      letter-spacing: 0.09em;
      text-transform: uppercase;
      font-size: 0.78rem;
    }

    .split-grid {
      display: grid;
      gap: 1.25rem;
      grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
      margin-bottom: 0.25rem;
    }

    .candidate-list {
      display: grid;
      gap: 1rem;
    }

    .candidate-footer {
      margin-top: 1rem;
      display: flex;
      flex-direction: column;
      gap: 0.75rem;
    }

    .candidate-footer-actions {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 0.75rem;
      flex-wrap: wrap;
    }

    .skip-toggle {
      display: flex;
      align-items: center;
      gap: 0.6rem;
      font-family: var(--sans);
      font-size: 0.82rem;
      color: var(--text-soft);
    }

    .skip-toggle input[type="checkbox"] {
      width: 1.1rem;
      height: 1.1rem;
      accent-color: var(--accent);
      cursor: pointer;
    }

    #selected-candidate-action {
      display: none;
      gap: 0.6rem;
      align-items: center;
    }

    #selected-candidate-action button {
      padding: 0.55rem 1.2rem;
      border-radius: 999px;
      border: 1px solid var(--accent);
      background: linear-gradient(120deg, rgba(192, 124, 71, 0.32), rgba(192, 124, 71, 0.18));
      color: var(--text);
      text-transform: uppercase;
      letter-spacing: 0.14em;
      font-size: 0.78rem;
      cursor: pointer;
    }

    #selected-candidate-action button:disabled {
      opacity: 0.4;
      cursor: not-allowed;
    }

    #more-candidates {
      padding: 0.6rem 1.2rem;
      border-radius: 10px;
      border: 1px solid var(--accent-secondary);
      background: transparent;
      color: var(--accent-secondary);
      font-family: var(--sans);
      letter-spacing: 0.12em;
      text-transform: uppercase;
      font-size: 0.78rem;
      cursor: pointer;
      transition: color 0.2s ease, border-color 0.2s ease, transform 0.2s ease;
    }

    #more-candidates:hover:not(:disabled) {
      border-color: var(--accent);
      color: var(--accent);
      transform: translateY(-1px);
    }

    #more-candidates:disabled {
      opacity: 0.45;
      cursor: not-allowed;
    }

    .candidate-item {
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 1.1rem 1.25rem;
      background: var(--surface-muted);
      transition: border-color 0.2s ease, transform 0.2s ease;
    }

    .candidate-item:hover {
      border-color: var(--accent-secondary);
      transform: translateY(-2px);
    }

    .candidate-item.selected {
      border-color: var(--accent);
      box-shadow: 0 0 0 2px var(--accent-muted);
    }

    .candidate-header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 0.6rem;
      gap: 0.75rem;
    }

    .candidate-title {
      font-family: var(--serif);
      font-size: 1rem;
      color: var(--text);
      letter-spacing: 0.03em;
    }

    .candidate-meta {
      color: var(--text-soft);
      font-size: 0.85rem;
      font-family: var(--sans);
    }

    .candidate-actions button {
      padding: 0.5rem 1.1rem;
      border-radius: 10px;
      border: 1px solid var(--accent);
      background: transparent;
      color: var(--accent);
      cursor: pointer;
      font-family: var(--sans);
      letter-spacing: 0.12em;
      text-transform: uppercase;
      font-size: 0.78rem;
    }

    .summary-card {
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 1.1rem 1.25rem;
      background: var(--surface-muted);
      font-family: var(--sans);
      font-size: 0.88rem;
      color: var(--text-soft);
      display: grid;
      gap: 0.6rem;
    }

    :root.light .summary-card {
      background: var(--surface-elevated);
    }

    .summary-card strong {
      color: var(--text);
    }

    .summary-card.muted {
      border-color: rgba(255, 255, 255, 0.05);
    }

    .summary-entry {
      display: flex;
      justify-content: space-between;
      gap: 0.75rem;
    }

    .summary-entry span:first-child {
      color: var(--text-soft);
      text-transform: uppercase;
      letter-spacing: 0.15em;
      font-size: 0.72rem;
    }

    .summary-entry span:last-child {
      text-align: right;
    }

    .progress-legend {
      display: flex;
      align-items: center;
      gap: 0.75rem;
      flex-wrap: wrap;
      font-family: var(--sans);
      font-size: 0.78rem;
      color: var(--text-soft);
      margin-bottom: 1rem;
    }

    #progress-panel.progress-active {
      border-color: rgba(192, 124, 71, 0.6);
      box-shadow: 0 0 0 2px var(--accent-muted);
    }

    .progress-summary {
      display: none;
      gap: 0.45rem;
      margin-bottom: 1.25rem;
    }

    .progress-summary.visible {
      display: grid;
    }

    .progress-bar {
      position: relative;
      width: 100%;
      height: 12px;
      border-radius: 999px;
      background: rgba(255, 255, 255, 0.08);
      overflow: hidden;
    }

    .progress-segment {
      position: absolute;
      top: 0;
      height: 100%;
      display: none;
    }

    .progress-segment.captured {
      background: var(--success);
      display: none;
    }

    .progress-segment.skipped {
      background: var(--error);
      display: none;
    }

    .progress-segment.pending {
      background: rgba(255, 255, 255, 0.12);
      display: none;
    }

    .progress-stats {
      font-family: var(--mono);
      font-size: 0.75rem;
      letter-spacing: 0.05em;
      color: var(--text-soft);
    }

    .legend-chip {
      display: inline-flex;
      align-items: center;
      gap: 0.45rem;
      padding: 0.35rem 0.75rem;
      border-radius: 999px;
      border: 1px solid var(--border);
      background: rgba(255, 255, 255, 0.02);
    }

    :root.light .legend-chip {
      background: rgba(0, 0, 0, 0.02);
    }

    .legend-chip::before {
      content: "";
      width: 10px;
      height: 10px;
      border-radius: 50%;
    }

    .legend-chip.analyzing::before { background: var(--accent); }
    .legend-chip.captured::before { background: var(--success); }
    .legend-chip.skipped::before { background: var(--error); }

    .progress-feed {
      display: grid;
      gap: 0.75rem;
      max-height: 320px;
      overflow-y: auto;
      padding-right: 0.5rem;
      margin-bottom: 1.5rem;
    }

    .progress-item {
      border: 1px solid transparent;
      border-radius: 12px;
      padding: 1rem 1.2rem 1rem 2.2rem;
      background: var(--surface-muted);
      position: relative;
      transition: border-color 0.25s ease, background-color 0.25s ease, transform 0.2s ease;
      display: grid;
      grid-template-columns: 70px 1fr;
      column-gap: 1.1rem;
      align-items: start;
    }

    :root.light .progress-item {
      background: var(--surface-elevated);
    }

    .progress-item::before {
      content: "";
      position: absolute;
      left: 1.15rem;
      top: 0.9rem;
      bottom: 0.9rem;
      width: 1px;
      background: var(--border);
    }

    .progress-item::after {
      content: "";
      position: absolute;
      left: 0.96rem;
      top: 1.35rem;
      width: 0.38rem;
      height: 0.38rem;
      background: var(--surface);
      border: 2px solid var(--border);
      border-radius: 50%;
    }

    .progress-index {
      font-family: var(--mono);
      color: var(--text-soft);
      font-size: 0.75rem;
      letter-spacing: 0.14em;
      text-transform: uppercase;
      line-height: 1.4;
      padding-top: 0.1rem;
    }

    .progress-body {
      display: grid;
      gap: 0.35rem;
    }

    .progress-title {
      font-family: var(--serif);
      color: var(--text);
      font-size: 0.95rem;
      letter-spacing: 0.02em;
    }

    .progress-meta {
      font-family: var(--sans);
      color: var(--text-soft);
      font-size: 0.78rem;
      letter-spacing: 0.04em;
    }

    .progress-link {
      display: inline-flex;
      align-items: center;
      gap: 0.35rem;
      font-family: var(--sans);
      font-size: 0.78rem;
      letter-spacing: 0.05em;
      color: var(--accent);
    }

    .progress-link::after {
      content: '↗';
      font-size: 0.65rem;
      opacity: 0.75;
    }

    .progress-id {
      font-family: var(--mono);
      font-size: 0.7rem;
      letter-spacing: 0.12em;
      color: var(--text-muted);
      text-transform: uppercase;
    }

    .progress-status {
      font-size: 0.8rem;
      font-family: var(--sans);
      color: var(--text-soft);
    }

    .badge {
      display: inline-flex;
      align-items: center;
      gap: 0.45rem;
      padding: 0.35rem 0.75rem;
      border-radius: 999px;
      font-size: 0.68rem;
      letter-spacing: 0.16em;
      text-transform: uppercase;
      border: 1px solid;
      background: transparent;
    }

    .badge::before {
      content: "";
      width: 8px;
      height: 8px;
      border-radius: 50%;
    }

    .badge-analyzing {
      color: var(--accent);
      border-color: var(--accent);
    }

    .badge-analyzing::before { background: var(--accent); }

    .badge-complete {
      color: var(--success);
      border-color: rgba(61, 164, 119, 0.6);
    }

    .badge-complete::before { background: var(--success); }

    .badge-skip {
      color: var(--error);
      border-color: rgba(196, 99, 99, 0.6);
    }

    .badge-skip::before { background: var(--error); }

    .progress-item.state-complete {
      border-color: rgba(61, 164, 119, 0.45);
      background: rgba(61, 164, 119, 0.08);
    }

    .progress-item.state-complete::after {
      border-color: rgba(61, 164, 119, 0.7);
    }

    .progress-item.state-skipped,
    .progress-item.state-no-report {
      border-color: rgba(196, 99, 99, 0.45);
      background: rgba(196, 99, 99, 0.08);
    }

    .progress-item.state-skipped .progress-title,
    .progress-item.state-no-report .progress-title {
      text-decoration: line-through;
      color: rgba(255, 255, 255, 0.65);
    }

    :root.light .progress-item.state-skipped .progress-title,
    :root.light .progress-item.state-no-report .progress-title {
      color: rgba(15, 17, 21, 0.55);
    }

    .activity-heading {
      font-family: var(--sans);
      letter-spacing: 0.12em;
      text-transform: uppercase;
      font-size: 0.74rem;
      color: var(--text-soft);
      margin-bottom: 0.75rem;
    }

    .activity-feed {
      border: 1px solid var(--border);
      border-radius: 14px;
      background: var(--surface-muted);
      font-family: var(--mono);
      padding: 0.9rem 1rem;
      max-height: 200px;
      overflow-y: auto;
      display: grid;
      gap: 0.6rem;
    }

    .activity-item {
      display: grid;
      gap: 0.35rem;
      color: var(--text);
      font-size: 0.82rem;
    }

    .activity-time {
      color: var(--text-soft);
      letter-spacing: 0.16em;
      font-size: 0.7rem;
      text-transform: uppercase;
    }

    .activity-message {
      letter-spacing: 0.04em;
    }

    .activity-detail {
      color: var(--text-soft);
      font-size: 0.75rem;
      letter-spacing: 0.02em;
      word-break: break-word;
    }

    .metrics-table {
      margin-top: 1.5rem;
      overflow-x: auto;
    }

    .metrics-table table {
      min-width: 100%;
    }

    .results-table {
      width: 100%;
      border-collapse: collapse;
      border: 1px solid var(--border);
      border-radius: 16px;
      overflow: hidden;
      background: var(--surface-muted);
      table-layout: auto;
      max-width: 100%;
      --paper-ratio: 30%;
      --approach-ratio: 18%;
      --metrics-ratio: 40%;
      --notes-ratio: 12%;
    }

    .results-table col.results-col-paper {
      width: var(--paper-ratio);
    }

    .results-table col.results-col-approach {
      width: var(--approach-ratio);
    }

    .results-table col.results-col-metrics {
      width: var(--metrics-ratio);
    }

    .results-table col.results-col-notes {
      width: var(--notes-ratio);
    }

    .metrics-footnote {
      margin-top: 0.75rem;
      font-size: 0.82rem;
      color: var(--text-muted);
      font-style: italic;
    }

    .note-only-section {
      margin-top: 1.5rem;
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 1rem 1.25rem;
      background: var(--surface-muted);
      box-shadow: 0 10px 24px rgba(0, 0, 0, 0.12);
    }

    :root.light .note-only-section {
      box-shadow: 0 12px 28px rgba(15, 17, 21, 0.08);
    }

    .note-only-section h3 {
      margin: 0 0 0.75rem;
      font-size: 1.05rem;
      letter-spacing: 0.05em;
    }

    .note-only-entry {
      margin-top: 0.9rem;
      padding-top: 0.9rem;
      border-top: 1px solid rgba(255, 255, 255, 0.08);
    }

    :root.light .note-only-entry {
      border-top: 1px solid rgba(15, 17, 21, 0.08);
    }

    .note-only-entry:first-of-type {
      margin-top: 0.4rem;
      padding-top: 0.4rem;
      border-top: none;
    }

    .note-only-entry h4 {
      margin: 0 0 0.35rem;
      font-size: 0.98rem;
      font-weight: 600;
      word-break: break-word;
      hyphens: auto;
    }

    .note-only-notes {
      display: grid;
      gap: 0.35rem;
      font-size: 0.86rem;
      color: var(--text);
    }

    .note-only-meta {
      font-size: 0.78rem;
      color: var(--text-muted);
      margin-bottom: 0.35rem;
    }

    .note-only-alt {
      font-size: 0.78rem;
      color: var(--text-soft);
      margin-top: 0.35rem;
    }

    .note-only-section {
      margin-top: 1.5rem;
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 1rem 1.25rem;
      background: var(--surface-muted);
      box-shadow: 0 10px 24px rgba(0, 0, 0, 0.12);
    }

    :root.light .note-only-section {
      box-shadow: 0 12px 28px rgba(15, 17, 21, 0.08);
    }

    .note-only-section h3 {
      margin: 0 0 0.75rem;
      font-size: 1.05rem;
      letter-spacing: 0.05em;
    }

    .note-only-entry {
      margin-top: 0.9rem;
      padding-top: 0.9rem;
      border-top: 1px solid rgba(255, 255, 255, 0.08);
    }

    :root.light .note-only-entry {
      border-top: 1px solid rgba(15, 17, 21, 0.08);
    }

    .note-only-entry:first-of-type {
      margin-top: 0.4rem;
      padding-top: 0.4rem;
      border-top: none;
    }

    .note-only-entry h4 {
      margin: 0 0 0.35rem;
      font-size: 0.98rem;
      font-weight: 600;
    }

    .note-only-notes {
      display: grid;
      gap: 0.35rem;
      font-size: 0.86rem;
      color: var(--text);
    }

    .note-only-meta {
      font-size: 0.78rem;
      color: var(--text-muted);
      margin-bottom: 0.35rem;
    }

    .note-only-alt {
      font-size: 0.78rem;
      color: var(--text-soft);
      margin-top: 0.35rem;
    }

    .results-table thead th {
      background: rgba(255, 255, 255, 0.05);
      text-transform: uppercase;
      letter-spacing: 0.14em;
      font-size: 0.74rem;
      color: var(--text-muted);
      text-align: left;
      padding: 0.75rem 0.9rem;
    }

    :root.light .results-table thead th {
      background: rgba(0, 0, 0, 0.04);
    }

    .results-table tbody td {
      border-top: 1px solid rgba(255, 255, 255, 0.04);
      padding: 0.85rem 0.9rem;
      vertical-align: top;
      color: var(--text);
      font-family: var(--sans);
      font-size: 0.88rem;
      background: transparent;
    }

    :root.light .results-table tbody td {
      border-top: 1px solid rgba(15, 17, 21, 0.08);
    }

    .results-table tbody tr:nth-child(even) td {
      background: rgba(255, 255, 255, 0.015);
    }

    :root.light .results-table tbody tr:nth-child(even) td {
      background: rgba(0, 0, 0, 0.02);
    }

    @media (max-width: 900px) {
      .results-table {
        border: none;
        background: transparent;
      }
      .results-table thead {
        display: none;
      }
      .results-table tbody {
        display: grid;
        gap: 1rem;
      }
      .results-table tbody tr {
        display: block;
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 0.85rem 1rem;
        background: var(--surface-muted);
        box-shadow: 0 8px 20px rgba(0, 0, 0, 0.18);
      }
      :root.light .results-table tbody tr {
        box-shadow: 0 8px 20px rgba(15, 17, 21, 0.1);
      }
      .results-table tbody tr.extra-approach-row {
        margin-top: -0.6rem;
      }
      .results-table tbody tr.extra-approach-row.hidden {
        display: none;
      }
      .results-table tbody td {
        display: flex;
        align-items: flex-start;
        padding: 0.45rem 0;
        border: none;
      }
      .results-table tbody td::before {
        content: attr(data-label);
        flex: 0 0 120px;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        font-size: 0.7rem;
        font-family: var(--mono);
        color: var(--text-muted);
        margin-right: 0.75rem;
      }
      .results-table tbody td.paper-placeholder-cell {
        display: none;
      }
      .results-table tbody td.results-metrics-cell {
        flex-direction: column;
      }
      .results-table tbody td .metrics-subtable-wrap {
        width: 100%;
      }
      .results-table tbody td .metrics-subtable {
        width: 100%;
      }
      .results-table tbody td .metrics-subtable th,
      .results-table tbody td .metrics-subtable td {
        font-size: 0.8rem;
        text-align: left;
      }
      .results-table tbody td .result-alt-metrics {
        font-size: 0.78rem;
      }
      .results-table tbody td .notes-content div {
        font-size: 0.82rem;
      }
      .results-table tbody td .approach-toggle {
        width: 100%;
        margin-top: 0.6rem;
      }
    }

    .results-paper-cell,
    .results-approach-cell,
    .results-metrics-cell,
    .results-notes-cell {
      vertical-align: top;
      word-break: break-word;
      font-family: var(--sans);
    }

    .results-approach-cell {
      min-width: 160px;
    }

    .paper-placeholder-cell {
      background: rgba(255, 255, 255, 0.015);
    }

    .results-metrics-cell {
      display: grid;
      gap: 0.6rem;
      overflow-x: auto;
    }

    .results-paper-title {
      font-family: var(--serif);
      font-size: 1.05rem;
      letter-spacing: 0.03em;
      color: var(--text);
    }

    .results-paper-title a {
      color: inherit;
    }

    .paper-title-link {
      display: inline-block;
      max-width: 100%;
      text-decoration: none;
      color: inherit;
      border-bottom: 1px solid transparent;
      transition: color 0.15s ease, border-color 0.15s ease;
      word-break: break-word;
      hyphens: auto;
    }

    .paper-title-link:hover,
    .paper-title-link:focus {
      color: var(--accent);
      border-color: var(--accent-muted);
    }

    .paper-title-link[data-disabled='true'] {
      cursor: default;
      border-bottom-color: transparent;
      color: inherit;
    }

    .results-paper-meta {
      font-family: var(--sans);
      font-size: 0.78rem;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: var(--text-soft);
      margin-top: 0.35rem;
    }

    .results-paper-venue {
      font-family: var(--sans);
      font-size: 0.78rem;
      color: var(--text-soft);
      margin-top: 0.2rem;
    }

    .results-approach-name {
      font-family: var(--sans);
      font-weight: 600;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      font-size: 0.78rem;
      color: var(--accent);
    }

    .metric-placeholder {
      font-family: var(--sans);
      font-size: 0.82rem;
      color: var(--text-soft);
      letter-spacing: 0.03em;
    }

    .result-alt-metrics {
      font-family: var(--sans);
      font-size: 0.8rem;
      color: var(--text-soft);
      opacity: 0.85;
      margin-top: 0.6rem;
    }

    .approach-toggle {
      margin-top: 0.6rem;
      padding: 0.4rem 0.85rem;
      border-radius: 999px;
      border: 1px solid var(--accent-secondary);
      background: transparent;
      color: var(--accent-secondary);
      font-family: var(--sans);
      text-transform: uppercase;
      letter-spacing: 0.12em;
      font-size: 0.7rem;
      cursor: pointer;
    }

    .approach-toggle:hover {
      border-color: var(--accent);
      color: var(--accent);
    }

    .notes-content {
      display: grid;
      gap: 0.5rem;
      font-family: var(--sans);
      font-size: 0.85rem;
      color: var(--text-soft);
      line-height: 1.5;
    }

    .notes-content .notes-empty {
      color: var(--text-soft);
      opacity: 0.7;
    }

    .extra-approach-row.hidden {
      display: none;
    }

    .extra-approach-row td {
      background: rgba(255, 255, 255, 0.015);
    }

    :root.light .extra-approach-row td {
      background: rgba(0, 0, 0, 0.02);
    }

    .metrics-subtable-wrap {
      max-width: 100%;
      overflow-x: auto;
    }

    .metrics-subtable {
      width: 100%;
      border-collapse: collapse;
      border: 1px solid rgba(255, 255, 255, 0.05);
      border-radius: 10px;
      overflow: hidden;
      table-layout: fixed;
      text-align: center;
      min-width: 220px;
    }

    .metrics-subtable thead th {
      padding: 0.45rem 0.6rem;
      font-family: var(--sans);
      font-size: 0.74rem;
      text-transform: uppercase;
      letter-spacing: 0.1em;
      color: var(--text-soft);
      background: rgba(255, 255, 255, 0.03);
      border-bottom: 1px solid rgba(255, 255, 255, 0.05);
      word-break: break-word;
    }

    .metrics-subtable thead th:not(:last-child),
    .metrics-subtable tbody td:not(:last-child) {
      border-right: 1px solid rgba(255, 255, 255, 0.05);
    }

    .metrics-subtable tbody td {
      padding: 0.65rem 0.6rem;
      font-family: var(--mono);
      font-size: 0.86rem;
      color: var(--text);
      border-bottom: none;
      word-break: break-word;
    }

    .empty-state {
      color: var(--text-soft);
      font-family: var(--sans);
      font-size: 0.86rem;
      letter-spacing: 0.05em;
      text-transform: uppercase;
    }

    .hidden {
      display: none;
    }

    .theme-toggle,
    .info-button,
    .admin-button {
      padding: 0.55rem 1.1rem;
      border-radius: 999px;
      border: 1px solid var(--accent-secondary);
      background: transparent;
      color: var(--accent-secondary);
      letter-spacing: 0.12em;
      text-transform: uppercase;
      font-size: 0.74rem;
      cursor: pointer;
      transition: border-color 0.2s ease, color 0.2s ease, background-color 0.2s ease;
    }

    .theme-toggle:hover,
    .info-button:hover,
    .admin-button:hover {
      border-color: var(--accent);
      color: var(--accent);
    }

    .theme-toggle {
      margin-right: 0.5rem;
    }

    .admin-modal-backdrop {
      position: fixed;
      inset: 0;
      background: rgba(0, 0, 0, 0.45);
      backdrop-filter: blur(4px);
      display: none;
      align-items: center;
      justify-content: center;
      z-index: 50;
    }

    .admin-modal {
      background: var(--surface-elevated);
      border: 1px solid var(--border);
      border-radius: 18px;
      box-shadow: var(--shadow);
      width: min(680px, 90vw);
      max-height: 85vh;
      overflow: hidden;
      display: grid;
      grid-template-rows: auto 1fr;
    }

    .admin-modal header {
      padding: 1.2rem 1.5rem;
      border-bottom: 1px solid rgba(255, 255, 255, 0.06);
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 1rem;
    }

    .admin-modal header h2 {
      margin: 0;
      font-family: var(--serif);
      font-size: 1.25rem;
      color: var(--accent);
    }

    .admin-close {
      background: transparent;
      border: none;
      color: var(--text-soft);
      font-size: 1.2rem;
      cursor: pointer;
    }

    .admin-body {
      padding: 1.5rem;
      overflow-y: auto;
      display: grid;
      gap: 1.2rem;
    }

    .admin-auth,
    .admin-runs {
      display: grid;
      gap: 0.9rem;
    }

    .admin-auth label {
      display: grid;
      gap: 0.35rem;
      font-family: var(--sans);
      color: var(--text-soft);
      font-size: 0.85rem;
      letter-spacing: 0.04em;
      text-transform: uppercase;
    }

    .admin-auth input {
      padding: 0.7rem 0.85rem;
      border-radius: 10px;
      border: 1px solid var(--border);
      background: var(--surface-soft);
      color: var(--text);
      font-family: var(--sans);
    }

    .admin-auth button {
      padding: 0.6rem 1.1rem;
      border-radius: 999px;
      border: 1px solid var(--accent);
      background: transparent;
      color: var(--accent);
      text-transform: uppercase;
      letter-spacing: 0.12em;
      font-size: 0.78rem;
      cursor: pointer;
      justify-self: flex-start;
    }

    .admin-message {
      font-family: var(--sans);
      font-size: 0.85rem;
      color: var(--text-soft);
    }

    .admin-table {
      width: 100%;
      border-collapse: collapse;
      border: 1px solid rgba(255, 255, 255, 0.08);
      border-radius: 12px;
      overflow: hidden;
    }

    .admin-table th,
    .admin-table td {
      padding: 0.75rem 0.9rem;
      border-bottom: 1px solid rgba(255, 255, 255, 0.06);
      font-size: 0.85rem;
      text-align: left;
    }

    .admin-table th {
      background: rgba(255, 255, 255, 0.04);
      color: var(--text-muted);
      text-transform: uppercase;
      letter-spacing: 0.12em;
      font-size: 0.74rem;
    }

    .admin-delete {
      padding: 0.45rem 0.85rem;
      border-radius: 999px;
      border: 1px solid #ef4444;
      background: transparent;
      color: #f87171;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      font-size: 0.7rem;
      cursor: pointer;
    }

    .admin-delete:hover {
      background: rgba(239, 68, 68, 0.12);
    }

    @media (max-width: 960px) {
      .app-layout {
        flex-direction: column;
      }
      .sidebar {
        position: static;
        width: 100%;
        max-height: none;
      }
      .top-bar { padding: 1.5rem 1.75rem; }
      .shell { padding: 1.5rem; }
      .panel { padding: 1.5rem; }
      .search-stack button { width: 100%; }
      .progress-item {
        grid-template-columns: 1fr;
        padding-left: 1.8rem;
      }
      .progress-item::before {
        left: 0.9rem;
      }
      .progress-item::after {
        left: 0.72rem;
      }
      .progress-index {
        padding-top: 0;
      }
    }

</style>
</head>
<body>
  <header class=\"top-bar\">
    <div class=\"brand\">
      BenchMonitor
      <span class=\"accent\">// live</span>
    </div>
    <div class=\"tagline\">Academic benchmark evaluation dashboard</div>
    <div class=\"top-bar-actions\">
      <button id=\"theme-toggle\" class=\"theme-toggle\" aria-label=\"Toggle theme\">Light mode</button>
      <button id=\"info-button\" class=\"info-button\">What is this?</button>
      <button id=\"admin-button\" class=\"admin-button\">Admin</button>
    </div>
  </header>
  <div class=\"app-layout\">
    <aside class=\"sidebar\">
      <div class=\"sidebar-title\">Existing Benchmarks</div>
      <div id=\"sidebar-runs\" class=\"sidebar-list\"></div>
    </aside>
    <main class=\"shell content-shell\">
      <section class=\"panel\">
      <h2>Benchmark Search</h2>
      <p class=\"subtext\">Search completed evaluations or launch a new benchmark run.</p>
      <div class=\"search-stack\">
        <input id=\"search-input\" type=\"text\" placeholder=\"Enter benchmark name (e.g., HybridQA)\" autocomplete=\"off\" />
        <button id=\"run-button\">Run Benchmark</button>
      </div>
      <div id=\"search-status\" class=\"pill-status\" style=\"display:none;\"></div>
      <div id=\"history\" class=\"runs-list\"></div>
    </section>

    <section class=\"panel\">
      <h2>Candidate Papers</h2>
      <p class=\"subtext\">Select the benchmark paper to evaluate.</p>
      <div class=\"split-grid\">
        <div id=\"candidate-list-column\">
          <div id=\"candidates\" class=\"candidate-list\"></div>
          <div class=\"candidate-footer\">
            <label class=\"skip-toggle\">
              <input type=\"checkbox\" id=\"skip-abstract-checkbox\" checked />
              Skip citations by screening abstracts
            </label>
            <div class=\"candidate-footer-actions\">
              <div id=\"selected-candidate-action\">
                <span class=\"candidate-meta\">Candidate selected.</span>
                <button id=\"candidate-run-button\">Start Run</button>
              </div>
              <button id=\"more-candidates\">Show more candidates</button>
            </div>
          </div>
        </div>
        <div>
          <div id=\"run-summary\" class=\"summary-card empty-state\">
            No benchmark selected yet.
          </div>
          <div id=\"original-paper\" class=\"summary-card muted\" style=\"margin-top: 1rem;\">
            Original paper details will appear here.
          </div>
        </div>
      </div>
    </section>

    <section class=\"panel\" id=\"progress-panel\">
      <h2>Analysis Progress</h2>
      <p class=\"subtext\">Live progress of the citation analysis.</p>
      <div id=\"progress-summary\" class=\"progress-summary\">
        <div class=\"progress-bar\">
          <div id=\"progress-captured\" class=\"progress-segment captured\"></div>
          <div id=\"progress-skipped\" class=\"progress-segment skipped\"></div>
          <div id=\"progress-pending\" class=\"progress-segment pending\"></div>
        </div>
        <div id=\"progress-stats\" class=\"progress-stats\">Awaiting citation count...</div>
      </div>
      <div class=\"progress-legend\">
        <span class=\"legend-chip analyzing\">Analyzing</span>
        <span class=\"legend-chip captured\">Captured</span>
        <span class=\"legend-chip skipped\"><span id=\"skip-legend-label\">Skipped</span></span>
      </div>
      <div id=\"progress-feed\" class=\"progress-feed\"></div>
      <div class=\"activity-heading\">Activity Log</div>
      <div id=\"activity-feed\" class=\"activity-feed\"></div>
    </section>

    <section class=\"panel\">
      <h2>Results</h2>
      <div id=\"metrics-output\" class=\"metrics-table\"></div>
    </section>
    </main>
  </div>

  <div id=\"info-modal-backdrop\" class=\"admin-modal-backdrop\">
    <div class=\"admin-modal\">
      <header>
        <h2>About BenchMonitor</h2>
        <button id=\"info-modal-close\" class=\"admin-close\" aria-label=\"Close\">×</button>
      </header>
      <div class=\"admin-body\">
        <div class=\"admin-message\" style=\"margin-bottom: 1rem;\">BenchMonitor helps researchers track benchmark replications and compare reported metrics across recent papers.</div>
        <div class=\"admin-message\" style=\"text-transform:none; letter-spacing:0; color:var(--text-muted);\">
          Use the search bar to locate completed benchmark runs or begin a new evaluation. Select a candidate paper to inspect its metrics, monitor the citation analysis in real time, and review consolidated results once the run is complete.
        </div>
      </div>
    </div>
  </div>

  <div id=\"admin-modal-backdrop\" class=\"admin-modal-backdrop\">
    <div class=\"admin-modal\">
      <header>
        <h2>Administration</h2>
        <button id=\"admin-modal-close\" class=\"admin-close\" aria-label=\"Close\">×</button>
      </header>
      <div class=\"admin-body\">
        <div id=\"admin-auth\" class=\"admin-auth\">
          <div class=\"admin-message\">Sign in with administrator credentials to manage completed runs.</div>
          <label>
            Username
            <input type=\"text\" id=\"admin-username\" autocomplete=\"username\" />
          </label>
          <label>
            Password
            <input type=\"password\" id=\"admin-password\" autocomplete=\"current-password\" />
          </label>
          <button id=\"admin-login\">Log In</button>
          <div id=\"admin-auth-message\" class=\"admin-message\"></div>
        </div>
        <div id=\"admin-panel\" class=\"admin-runs hidden\">
          <div class=\"admin-message\">Completed runs can be removed permanently from the catalog.</div>
          <table class=\"admin-table\">
            <thead>
              <tr>
                <th>Benchmark</th>
                <th>Started</th>
                <th>Finished</th>
                <th>Original Paper</th>
                <th>Abstract Screening</th>
                <th>Action</th>
              </tr>
            </thead>
            <tbody id=\"admin-runs-body\"></tbody>
          </table>
          <div id=\"admin-panel-message\" class=\"admin-message\"></div>
        </div>
      </div>
    </div>
  </div>

  <script>
    const searchInput = document.getElementById('search-input');
    const runButton = document.getElementById('run-button');
    const searchStatus = document.getElementById('search-status');
    const historyContainer = document.getElementById('history');
    const summaryContainer = document.getElementById('run-summary');
    const originalPaperContainer = document.getElementById('original-paper');
    const metricsOutput = document.getElementById('metrics-output');
    const candidatesContainer = document.getElementById('candidates');
    const candidateListColumn = document.getElementById('candidate-list-column');
    const activityFeed = document.getElementById('activity-feed');
    const progressFeed = document.getElementById('progress-feed');
    const sidebarRunsContainer = document.getElementById('sidebar-runs');
    const moreCandidatesButton = document.getElementById('more-candidates');
    const candidateRunButton = document.getElementById('candidate-run-button');
    const skipAbstractCheckbox = document.getElementById('skip-abstract-checkbox');
    const selectedCandidateAction = document.getElementById('selected-candidate-action');
    const infoButton = document.getElementById('info-button');
    const themeToggle = document.getElementById('theme-toggle');
    const infoModalBackdrop = document.getElementById('info-modal-backdrop');
    const infoModalClose = document.getElementById('info-modal-close');
    const adminButton = document.getElementById('admin-button');
    const adminModalBackdrop = document.getElementById('admin-modal-backdrop');
    const adminModalClose = document.getElementById('admin-modal-close');
    const adminUsernameInput = document.getElementById('admin-username');
    const adminPasswordInput = document.getElementById('admin-password');
    const adminLoginButton = document.getElementById('admin-login');
    const adminAuthBlock = document.getElementById('admin-auth');
    const adminPanel = document.getElementById('admin-panel');
    const adminAuthMessage = document.getElementById('admin-auth-message');
    const adminPanelMessage = document.getElementById('admin-panel-message');
    const adminRunsBody = document.getElementById('admin-runs-body');
    const progressPanel = document.getElementById('progress-panel');
    const progressSummary = document.getElementById('progress-summary');
    const progressCapturedSegment = document.getElementById('progress-captured');
    const progressSkippedSegment = document.getElementById('progress-skipped');
    const progressPendingSegment = document.getElementById('progress-pending');
    const progressStats = document.getElementById('progress-stats');
    const skipLegendLabel = document.getElementById('skip-legend-label');

    const summaryInitialState = summaryContainer
      ? { html: summaryContainer.innerHTML, classList: Array.from(summaryContainer.classList) }
      : null;
    const originalInitialState = originalPaperContainer
      ? { html: originalPaperContainer.innerHTML, classList: Array.from(originalPaperContainer.classList) }
      : null;

    let currentRunId = null;
    let eventSource = null;
    let debounceTimer = null;
    let pollTimer = null;
    let selectedCandidateId = null;
    const candidateLookup = new Map();
    let currentCandidateList = [];
    const progressEntries = new Map();
    const paperRegistry = new Map();
    const paperResults = new Map();
    let candidateLimit = 5;
    let currentSearchTerm = '';
    let recentRuns = [];
    moreCandidatesButton.disabled = true;
    let adminAuthHeader = null;
    let runActive = false;
    let citationTotal = 0;
    const capturedPapers = new Set();
    const skippedPapers = new Set();
    let runMetricOrder = [];
    let runMetricLookup = new Map();
    const NO_METRICS_PLACEHOLDER = '__no_metrics__';
    const themeStorageKey = 'benchmonitor.theme';
    let currentRunSkipMode = true;
    selectedCandidateAction.style.display = 'none';
    candidateRunButton.disabled = true;
    progressSummary.classList.remove('visible');

    function refreshSkipLabel() {
      if (skipLegendLabel) {
        skipLegendLabel.textContent = currentRunSkipMode ? 'Skipped' : 'No report';
      }
    }
    refreshSkipLabel();

    function toggleSearchStatus(message) {
      if (message) {
        searchStatus.style.display = 'inline-flex';
        searchStatus.textContent = message;
      } else {
        searchStatus.style.display = 'none';
        searchStatus.textContent = '';
      }
    }

    function applyThemePreference(theme) {
      const root = document.documentElement;
      if (theme === 'light') {
        root.classList.add('light');
        if (themeToggle) themeToggle.textContent = 'Dark mode';
      } else {
        root.classList.remove('light');
        if (themeToggle) themeToggle.textContent = 'Light mode';
      }
    }

    function postActivity(message, detail) {
      const entry = document.createElement('div');
      entry.className = 'activity-item';
      const time = document.createElement('span');
      time.className = 'activity-time';
      time.textContent = new Date().toLocaleTimeString();
      const text = document.createElement('span');
      text.className = 'activity-message';
      text.textContent = message;
      entry.appendChild(time);
      entry.appendChild(text);
      if (detail) {
        const detailNode = document.createElement('div');
        detailNode.className = 'activity-detail';
        detailNode.textContent = typeof detail === 'string' ? detail : JSON.stringify(detail);
        entry.appendChild(detailNode);
      }
      activityFeed.appendChild(entry);
      activityFeed.scrollTop = activityFeed.scrollHeight;
    }

    function resetFeeds() {
      activityFeed.innerHTML = '';
      progressFeed.innerHTML = '';
      progressEntries.clear();
      paperRegistry.clear();
    }

    function renderSidebarRuns(runs) {
      sidebarRunsContainer.innerHTML = '';
      if (!runs.length) {
        sidebarRunsContainer.innerHTML = '<div class="empty-state">No completed runs yet.</div>';
        return;
      }
      runs.forEach((run) => {
        const button = document.createElement('button');
        button.className = 'sidebar-run' + (currentRunId === run.id ? ' active' : '');
        const started = run.started_at ? new Date(run.started_at).toLocaleDateString() : '—';
        const statusLabel = run.status ? run.status.toUpperCase() : 'UNKNOWN';
        const skipFlag = run.skip_abstract !== undefined ? Boolean(run.skip_abstract) : true;
        const skipLabel = skipFlag
          ? 'SKIP based on abstract scan: ON'
          : 'SKIP based on abstract scan: OFF';
        button.innerHTML = `
          <strong>${escapeHtml(run.benchmark || 'Untitled')}</strong>
          <span>${escapeHtml(statusLabel)} • ${escapeHtml(started)} • ${escapeHtml(skipLabel)}</span>
        `;
        button.addEventListener('click', () => loadRun(run.id));
        sidebarRunsContainer.appendChild(button);
      });
    }

    async function loadRecentRuns(limit = 20) {
      try {
        sidebarRunsContainer.innerHTML = '<div class="empty-state">Loading...</div>';
        const response = await fetch(`/api/runs/recent?limit=${limit}`);
        if (!response.ok) throw new Error('Failed to load runs');
        const data = await response.json();
        recentRuns = data.runs || [];
        renderSidebarRuns(recentRuns);
      } catch (error) {
        console.error(error);
        sidebarRunsContainer.innerHTML = '<div class="empty-state">Unable to load completed runs.</div>';
      }
    }

    function escapeHtml(value) {
      if (value === undefined || value === null) return '';
      return String(value)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;');
    }

    function resolvePaperId(payload) {
      if (!payload) return null;
      if (typeof payload === 'string') return payload;
      return payload.paperId || payload.paper_id || payload.id || null;
    }

    function resolvePaperTitle(payload) {
      if (!payload) return 'Unknown paper';
      return payload.title || payload.name || 'Untitled paper';
    }

    function resolvePaperYear(payload) {
      if (!payload || !payload.year) return null;
      return payload.year;
    }

    function resolvePaperVenue(payload) {
      if (!payload) return null;
      return payload.venue || null;
    }

    function resolvePaperUrl(payload) {
      if (!payload) return null;
      if (payload.url) return payload.url;
      if (payload.openAccessPdf && payload.openAccessPdf.url) {
        return payload.openAccessPdf.url;
      }
      return null;
    }

    function formatUrlLabel(url) {
      if (!url) return '';
      try {
        const parsed = new URL(url);
        return parsed.hostname.replace(/^www\./, '');
      } catch (error) {
        return url;
      }
    }

    function normalizeAuthors(authors) {
      if (!authors) return [];
      if (Array.isArray(authors)) {
        const names = authors
          .map((author) => {
            if (!author) return null;
            if (typeof author === 'string') return author.trim();
            if (typeof author === 'object' && author.name) return String(author.name).trim();
            return null;
          })
          .filter(Boolean);
        return Array.from(new Set(names));
      }
      if (typeof authors === 'string') {
        return [authors.trim()];
      }
      return [];
    }

    function registerPaperMetadata(paperId, payload = {}) {
      if (!paperId) return;
      const existing = paperRegistry.get(paperId) || {};
      const incomingAuthors = normalizeAuthors(payload.authors || payload.paper_authors);
      const merged = {
        title: payload.title || payload.paper_title || existing.title || null,
        url: payload.url || payload.paper_url || existing.url || null,
        venue: payload.venue || payload.paper_venue || existing.venue || null,
        year: payload.year || payload.paper_year || existing.year || null,
        authors: incomingAuthors.length ? incomingAuthors : existing.authors || [],
      };
      paperRegistry.set(paperId, merged);
    }

    function getPaperMetadata(paperId, fallback = {}) {
      const stored = paperRegistry.get(paperId) || {};
      const authors = stored.authors && stored.authors.length
        ? stored.authors
        : normalizeAuthors(fallback.authors || fallback.paper_authors);
      return {
        title: stored.title || fallback.title || fallback.paper_title || fallback.name || fallback.paperLabel || null,
        url: stored.url || fallback.url || fallback.paper_url || null,
        venue: stored.venue || fallback.venue || fallback.paper_venue || null,
        year: stored.year || fallback.year || fallback.paper_year || null,
        authors,
      };
    }

    function normalizeMetricName(name) {
      return String(name || '')
        .toLowerCase()
        .replace(/\([^)]*\)/g, '')
        .replace(/[^a-z0-9]+/g, '')
        .trim();
    }

    function metricAbbreviation(name) {
      const stripped = String(name || '').replace(/\([^)]*\)/g, '').trim();
      const words = stripped.split(/\s+/).filter(Boolean);
      if (words.length < 2) return null;
      const abbreviation = words.map((word) => word[0].toUpperCase()).join('');
      return abbreviation.length >= 2 ? abbreviation : null;
    }

    const preferredMetricOrder = [
      'EM',
      'Exact Match',
      'Exact Match (EM)',
      'F1',
      'F-1',
      'Macro F1',
      'Micro F1',
      'Accuracy',
      'Precision',
      'Recall',
      'BLEU',
      'ROUGE',
      'ROUGE-L',
      'CIDEr',
      'METEOR',
    ];

    function reorderMetricNames(names) {
      return [...new Set(names)].sort((a, b) => {
        const score = (value) => {
          const index = preferredMetricOrder.findIndex(
            (candidate) => normalizeMetricName(candidate) === normalizeMetricName(value),
          );
          return index === -1 ? preferredMetricOrder.length : index;
        };
        const scoreA = score(a);
        const scoreB = score(b);
        if (scoreA !== scoreB) return scoreA - scoreB;
        return a.localeCompare(b);
      });
    }

    function setMetricOrder(names) {
      const unique = new Set();
      (names || []).forEach((name) => {
        const trimmed = String(name || '').trim();
        if (trimmed) unique.add(trimmed);
      });
      runMetricOrder = reorderMetricNames(Array.from(unique));
      runMetricLookup = new Map();
      runMetricOrder.forEach((name) => {
        const normalized = normalizeMetricName(name);
        if (!normalized) return;
        if (!runMetricLookup.has(normalized)) {
          runMetricLookup.set(normalized, name);
        }
        const noParen = name.replace(/\([^)]*\)/g, '').trim();
        const normalizedNoParen = normalizeMetricName(noParen);
        if (noParen && !runMetricLookup.has(normalizedNoParen)) {
          runMetricLookup.set(normalizedNoParen, name);
        }
        const abbreviation = metricAbbreviation(name);
        if (abbreviation) {
          const normalizedAbbrev = normalizeMetricName(abbreviation);
          if (!runMetricLookup.has(normalizedAbbrev)) {
            runMetricLookup.set(normalizedAbbrev, name);
          }
        }
      });
    }

    function registerMetricSchema(metrics) {
      if (!Array.isArray(metrics)) {
        return;
      }
      const collected = metrics
        .map((metric) => (metric && metric.name ? String(metric.name).trim() : ''))
        .filter(Boolean);
      setMetricOrder(collected);
    }

    function canonicalizeMetricName(name) {
      const trimmed = String(name || '').trim();
      const normalized = normalizeMetricName(trimmed);
      if (runMetricLookup.has(normalized)) {
        return runMetricLookup.get(normalized);
      }
      return trimmed;
    }

    function ensureMetricOrderFromRows(rows) {
      if (!Array.isArray(rows)) return;
      const names = new Set(runMetricOrder);
      rows.forEach((row) => {
        const rawName = row && row.metric_name ? String(row.metric_name).trim() : '';
        if (!rawName) return;
        const canonical = canonicalizeMetricName(rawName);
        if (canonical === NO_METRICS_PLACEHOLDER) return;
        if (!names.has(canonical)) {
          names.add(canonical);
        }
      });
      setMetricOrder(Array.from(names));
    }

    function hideCandidateList() {
      if (candidateListColumn) {
        candidateListColumn.classList.add('hidden');
      }
      if (selectedCandidateAction) {
        selectedCandidateAction.style.display = 'none';
      }
    }

    function showCandidateList() {
      if (candidateListColumn) {
        candidateListColumn.classList.remove('hidden');
      }
    }

    function hideProgressPanel() {
      if (progressPanel && !runActive) {
        progressPanel.classList.add('hidden');
      }
    }

    function showProgressPanel() {
      if (progressPanel) {
        progressPanel.classList.remove('hidden');
      }
    }

    function resetCandidateSummary() {
      if (summaryContainer && summaryInitialState) {
        summaryContainer.className = summaryInitialState.classList.join(' ');
        summaryContainer.innerHTML = summaryInitialState.html;
      }
      if (originalPaperContainer && originalInitialState) {
        originalPaperContainer.className = originalInitialState.classList.join(' ');
        originalPaperContainer.innerHTML = originalInitialState.html;
      }
    }

    function hideCandidateSummary() {
      if (summaryContainer) {
        summaryContainer.classList.add('hidden');
      }
      if (originalPaperContainer) {
        originalPaperContainer.classList.add('hidden');
      }
    }

    function showCandidateSummary() {
      if (summaryContainer) {
        summaryContainer.classList.remove('hidden');
      }
      if (originalPaperContainer) {
        originalPaperContainer.classList.remove('hidden');
      }
    }

    function updateRunControls() {
      if (skipAbstractCheckbox) {
        skipAbstractCheckbox.disabled = runActive;
      }
      if (runActive) {
        runButton.style.display = 'none';
        candidateRunButton.disabled = true;
        selectedCandidateAction.style.display = 'none';
        return;
      }
      if (selectedCandidateId && candidateLookup.has(selectedCandidateId)) {
        runButton.style.display = 'none';
        candidateRunButton.disabled = false;
        selectedCandidateAction.style.display = 'flex';
      } else {
        runButton.style.display = '';
        candidateRunButton.disabled = true;
        selectedCandidateAction.style.display = 'none';
      }
    }

    function resetProgressTracking() {
      citationTotal = 0;
      capturedPapers.clear();
      skippedPapers.clear();
      runMetricOrder = [];
      runMetricLookup = new Map();
      updateProgressBar();
    }

    function updateProgressBar() {
      if (!progressSummary) return;
      refreshSkipLabel();
      const captured = capturedPapers.size;
      const skipped = skippedPapers.size;
      const pending = citationTotal > 0 ? Math.max(citationTotal - captured - skipped, 0) : 0;
      if (citationTotal <= 0) {
        progressSummary.classList.remove('visible');
        progressCapturedSegment.style.display = 'none';
        progressSkippedSegment.style.display = 'none';
        progressPendingSegment.style.display = 'none';
        progressStats.textContent = 'Awaiting citation count...';
        return;
      }
      const capturedPct = Math.min(Math.max((captured / citationTotal) * 100, 0), 100);
      const skippedPct = Math.min(Math.max((skipped / citationTotal) * 100, 0), 100);
      const pendingPct = Math.max(100 - capturedPct - skippedPct, 0);

      progressSummary.classList.add('visible');

      if (capturedPct > 0) {
        progressCapturedSegment.style.display = 'block';
        progressCapturedSegment.style.left = '0%';
        progressCapturedSegment.style.width = `${capturedPct}%`;
      } else {
        progressCapturedSegment.style.display = 'none';
      }

      if (skippedPct > 0) {
        progressSkippedSegment.style.display = 'block';
        progressSkippedSegment.style.left = `${capturedPct}%`;
        progressSkippedSegment.style.width = `${skippedPct}%`;
      } else {
        progressSkippedSegment.style.display = 'none';
      }

      if (pendingPct > 0) {
        progressPendingSegment.style.display = 'block';
        progressPendingSegment.style.left = `${capturedPct + skippedPct}%`;
        progressPendingSegment.style.width = `${pendingPct}%`;
      } else {
        progressPendingSegment.style.display = 'none';
      }

      const skippedLabel = currentRunSkipMode ? 'Skipped' : 'No report';
      progressStats.textContent = `Captured ${captured} • ${skippedLabel} ${skipped} • Remaining ${pending} of ${citationTotal}`;
    }

    function ensureProgressItem(paperId, paper, index) {
      if (!paperId) return null;
      let entry = progressEntries.get(paperId);
      if (!entry) {
        const element = document.createElement('div');
        element.className = 'progress-item state-analyzing';
        element.dataset.paperId = paperId;

        const indexNode = document.createElement('div');
        indexNode.className = 'progress-index';
        indexNode.textContent = index ? `#${index}` : '';

        const body = document.createElement('div');
        body.className = 'progress-body';

        const titleNode = document.createElement('div');
        titleNode.className = 'progress-title';

        const metaNode = document.createElement('div');
        metaNode.className = 'progress-meta';

        const linkNode = document.createElement('a');
        linkNode.className = 'progress-link';
        linkNode.target = '_blank';
        linkNode.rel = 'noopener noreferrer';
        linkNode.style.display = 'none';

        const idNode = document.createElement('div');
        idNode.className = 'progress-id';
        idNode.textContent = paperId;

        const statusNode = document.createElement('div');
        statusNode.className = 'progress-status';
        statusNode.innerHTML = '<span class="badge badge-analyzing">Analyzing</span> scanning artifacts';

        body.appendChild(titleNode);
        body.appendChild(metaNode);
        body.appendChild(linkNode);
        body.appendChild(idNode);
        body.appendChild(statusNode);

        element.appendChild(indexNode);
        element.appendChild(body);
        progressFeed.appendChild(element);

        entry = { element, indexNode, titleNode, metaNode, linkNode, idNode, statusNode, paper: {} };
        progressEntries.set(paperId, entry);
      }
      entry.paper = { ...(entry.paper || {}), ...(paper || {}) };
      if (index && entry.indexNode) {
        entry.indexNode.textContent = `#${index}`;
      }
      if (entry.titleNode) {
        entry.titleNode.textContent = resolvePaperTitle(entry.paper) || paperId;
      }
      if (entry.metaNode) {
        const parts = [];
        const year = resolvePaperYear(entry.paper);
        const venue = resolvePaperVenue(entry.paper);
        if (year) parts.push(year);
        if (venue) parts.push(venue);
        entry.metaNode.textContent = parts.join(' • ') || '—';
      }
      if (entry.idNode) {
        entry.idNode.textContent = paperId;
      }
      if (entry.linkNode) {
        const url = resolvePaperUrl(entry.paper);
        if (url) {
          entry.linkNode.href = url;
          entry.linkNode.textContent = formatUrlLabel(url) || url;
          entry.linkNode.title = url;
          entry.linkNode.style.display = 'inline-flex';
        } else {
          entry.linkNode.removeAttribute('href');
          entry.linkNode.textContent = '';
          entry.linkNode.style.display = 'none';
        }
      }
      registerPaperMetadata(paperId, {
        title: resolvePaperTitle(entry.paper),
        venue: resolvePaperVenue(entry.paper),
        url: resolvePaperUrl(entry.paper),
        year: resolvePaperYear(entry.paper),
        authors: entry.paper ? entry.paper.authors : null,
      });
      return entry;
    }

    function markAnalyzing(event) {
      if (!event || !event.paper) return;
      const paperId = resolvePaperId(event.paper) || `citation-${event.index ?? 0}`;
      registerPaperMetadata(event.paper.paperId || paperId, event.paper);
      const entry = ensureProgressItem(paperId, event.paper, event.index);
      if (!entry) return;
      entry.element.classList.add('state-analyzing');
      entry.element.classList.remove('state-complete', 'state-skipped', 'state-no-report');
      if (entry.statusNode) {
        entry.statusNode.innerHTML = '<span class="badge badge-analyzing">Analyzing</span> scanning artifacts';
      }
      progressFeed.scrollTop = progressFeed.scrollHeight;
    }

    function markSkipped(event) {
      if (!event) return;
      const paperId = resolvePaperId({ paperId: event.paper_id }) || resolvePaperId(event.paper) || `citation-${event.index ?? 0}`;
      registerPaperMetadata(event.paper_id || paperId, {
        paper_id: event.paper_id || paperId,
        title: event.title,
        year: event.year,
        venue: event.venue,
        url: event.url,
        authors: event.authors,
      });
      const entry = ensureProgressItem(
        paperId,
        {
          paperId,
          title: event.title,
          year: event.year,
          venue: event.venue,
          url: event.url,
          authors: event.authors,
        },
        event.index,
      );
      if (!entry) return;
      entry.element.classList.remove('state-analyzing', 'state-complete', 'state-skipped', 'state-no-report');
      const eventStatus = event.status === 'no_report' ? 'no_report' : 'skipped';
      const stateClass = eventStatus === 'no_report' ? 'state-no-report' : 'state-skipped';
      entry.element.classList.add(stateClass);
      const defaultMessage =
        eventStatus === 'no_report'
          ? 'Does not report benchmark'
          : 'Filtered out';
      const labelText =
        eventStatus === 'no_report' && !currentRunSkipMode ? 'No report' : 'Skipped';
      const message = event.reason || defaultMessage;
      if (entry.statusNode) {
        entry.statusNode.innerHTML = `<span class="badge badge-skip">${escapeHtml(labelText)}</span> ${escapeHtml(message)}`;
      }
      skippedPapers.add(String(paperId));
      updateProgressBar();
      progressFeed.scrollTop = progressFeed.scrollHeight;
    }

    function markCaptured(event) {
      if (!event) return;
      const paperId = resolvePaperId({ paperId: event.paper_id }) || `citation-${event.index ?? 0}`;
      registerPaperMetadata(event.paper_id || paperId, {
        paper_id: event.paper_id,
        title: event.title,
        year: event.year,
        venue: event.venue,
        url: event.url,
        authors: event.authors,
      });
      const entry = ensureProgressItem(
        paperId,
        {
          paperId,
          title: event.title,
          year: event.year,
          venue: event.venue,
          url: event.url,
          authors: event.authors,
        },
        event.index ?? null,
      );
      if (!entry) return;
      entry.element.classList.remove('state-analyzing', 'state-skipped', 'state-no-report');
      entry.element.classList.add('state-complete');
      if (entry.statusNode) {
        const approachCount = event.approaches ? event.approaches.length : 0;
        const message = event.reason || `${approachCount} approach${approachCount === 1 ? '' : 'es'} logged`;
        entry.statusNode.innerHTML = `<span class="badge badge-complete">Captured</span> ${escapeHtml(message)}`;
      }
      capturedPapers.add(String(paperId));
      progressFeed.scrollTop = progressFeed.scrollHeight;
    }

    function renderProgressFromEvents(events) {
      showProgressPanel();
      progressFeed.innerHTML = '';
      progressEntries.clear();
      capturedPapers.clear();
      skippedPapers.clear();
      citationTotal = 0;

      if (!Array.isArray(events) || !events.length) {
        citationTotal = 0;
        progressSummary.classList.remove('visible');
        progressCapturedSegment.style.display = 'none';
        progressSkippedSegment.style.display = 'none';
        progressPendingSegment.style.display = 'none';
        progressStats.textContent = 'Awaiting citation count...';
        progressFeed.innerHTML = '<div class="empty-state">No citations processed yet.</div>';
        return;
      }

      let maxIndex = 0;
      events.forEach((event) => {
        const index = Number(event.citation_index ?? 0);
        const paperId = event.paper_id || `citation-${index}`;
        const entry = ensureProgressItem(
          paperId,
          {
            paperId,
            title: event.title,
            year: event.year,
            venue: event.venue,
            url: event.url,
            authors: event.authors,
          },
          index,
        );
        if (!entry) return;

        entry.element.classList.remove('state-analyzing', 'state-complete', 'state-skipped', 'state-no-report');
        let statusHtml = '<span class="badge badge-analyzing">Queued</span> awaiting analysis';
        if (event.status === 'captured') {
          entry.element.classList.add('state-complete');
          const message = event.reason || 'Captured results';
          statusHtml = `<span class="badge badge-complete">Captured</span> ${escapeHtml(message)}`;
          capturedPapers.add(String(paperId));
        } else if (event.status === 'skipped' || event.status === 'no_report') {
          const eventStatus = event.status === 'no_report' ? 'no_report' : 'skipped';
          const stateClass = eventStatus === 'no_report' ? 'state-no-report' : 'state-skipped';
          entry.element.classList.add(stateClass);
          const defaultMessage =
            eventStatus === 'no_report'
              ? 'Does not report benchmark'
              : 'Filtered out';
          const labelText =
            eventStatus === 'no_report' && !currentRunSkipMode ? 'No report' : 'Skipped';
          const message = event.reason || defaultMessage;
          statusHtml = `<span class="badge badge-skip">${escapeHtml(labelText)}</span> ${escapeHtml(message)}`;
          skippedPapers.add(String(paperId));
        } else {
          entry.element.classList.add('state-analyzing');
          statusHtml = '<span class="badge badge-analyzing">Analyzing</span> scanning artifacts';
        }
        if (entry.statusNode) {
          entry.statusNode.innerHTML = statusHtml;
        }
        maxIndex = Math.max(maxIndex, index);
      });

      citationTotal = Math.max(
        events.length,
        maxIndex,
        capturedPapers.size + skippedPapers.size,
      );
      updateProgressBar();
      progressFeed.scrollTop = progressFeed.scrollHeight;
    }

    function renderRuns(runs) {
      historyContainer.innerHTML = '';
      if (!runs.length) {
        historyContainer.innerHTML = '<div class="empty-state">No previous runs found.</div>';
        return;
      }
      runs.forEach((run) => {
        const item = document.createElement('div');
        item.className = 'run-item';
        const info = document.createElement('div');
        info.className = 'run-item-info';
        const startedAt = run.started_at ? new Date(run.started_at).toLocaleString() : '-';
        const skipFlag = run.skip_abstract !== undefined ? Boolean(run.skip_abstract) : true;
        info.innerHTML = `
          <strong>${escapeHtml(run.benchmark)}</strong>
          Status: ${escapeHtml(run.status)}<br/>
          Started: ${escapeHtml(startedAt)}<br/>
          ${escapeHtml(skipFlag
            ? 'SKIP based on abstract scan: ON'
            : 'SKIP based on abstract scan: OFF')}
        `;
        const button = document.createElement('button');
        button.textContent = 'View Results';
        button.onclick = () => loadRun(run.id);
        item.appendChild(info);
        item.appendChild(button);
        historyContainer.appendChild(item);
      });
    }

    function renderCandidates(candidates) {
      if (runActive) {
        candidatesContainer.innerHTML = '<div class="empty-state">Run in progress. Candidate list hidden.</div>';
        moreCandidatesButton.disabled = true;
        selectedCandidateAction.style.display = 'none';
        candidateRunButton.disabled = true;
        updateRunControls();
        return;
      }
      showCandidateList();
      candidatesContainer.innerHTML = '';
      candidateLookup.clear();
      currentCandidateList = candidates.slice();
      if (!currentSearchTerm || currentSearchTerm.length < 2) {
        moreCandidatesButton.disabled = true;
        moreCandidatesButton.textContent = 'Show more candidates';
      }
      if (!candidates.length) {
        candidatesContainer.innerHTML = '<div class="empty-state">No candidates found. Refine the benchmark name.</div>';
        moreCandidatesButton.disabled = true;
        moreCandidatesButton.textContent = 'Show more candidates';
        updateRunControls();
        return;
      }
      const hasMore = candidates.length >= candidateLimit;
      moreCandidatesButton.disabled = !hasMore;
      moreCandidatesButton.textContent = hasMore ? 'Show more candidates' : 'No more candidates';
      candidates.forEach((paper) => {
        const paperId = paper.paperId || paper.paper_id;
        if (!paperId) return;
        candidateLookup.set(paperId, paper);
        const item = document.createElement('div');
        item.className = 'candidate-item' + (paperId === selectedCandidateId ? ' selected' : '');

        const header = document.createElement('div');
        header.className = 'candidate-header';

        const info = document.createElement('div');
        const title = paper.title || 'Unknown title';
        const venue = paper.venue || '-';
        const year = paper.year || '?';
        info.innerHTML = `<div class="candidate-title">${escapeHtml(title)}</div><div class="candidate-meta">${escapeHtml(year)} • ${escapeHtml(venue)}</div>`;

        const actions = document.createElement('div');
        actions.className = 'candidate-actions';
        const selectBtn = document.createElement('button');
        if (paperId === selectedCandidateId) {
          selectBtn.textContent = 'Selected';
          selectBtn.disabled = true;
        } else {
          selectBtn.textContent = 'Select';
          selectBtn.addEventListener('click', () => selectCandidate(paperId));
        }
        actions.appendChild(selectBtn);

        header.appendChild(info);
        header.appendChild(actions);
        item.appendChild(header);

        if (paper.url) {
          const link = document.createElement('div');
          link.className = 'candidate-meta';
          const anchor = document.createElement('a');
          anchor.href = paper.url;
          anchor.target = '_blank';
          anchor.rel = 'noopener noreferrer';
          anchor.textContent = paper.url;
          link.appendChild(anchor);
          item.appendChild(link);
        }
        if (paper.abstract) {
          const abstract = document.createElement('div');
          abstract.className = 'candidate-meta';
          abstract.textContent = paper.abstract.slice(0, 240) + (paper.abstract.length > 240 ? '...' : '');
          item.appendChild(abstract);
        }

        candidatesContainer.appendChild(item);
      });
      if (selectedCandidateId && !candidateLookup.has(selectedCandidateId)) {
        selectedCandidateId = null;
        renderCandidates(candidates.slice());
        return;
      }
      updateRunControls();
    }

    function selectCandidate(paperId) {
      if (runActive) return;
      selectedCandidateId = paperId;
      renderCandidates(currentCandidateList);
      postActivity('Candidate selected', { paper_id: paperId });
      updateRunControls();
    }

    async function searchRuns(query) {
      if (!query || query.length < 2) {
        showCandidateList();
        hideProgressPanel();
        resetCandidateSummary();
        hideCandidateSummary();
        resetResults('Awaiting first metrics...');
        historyContainer.innerHTML = '<div class="empty-state">Type at least two characters to search.</div>';
        candidatesContainer.innerHTML = '<div class="empty-state">Type a benchmark name to load candidates.</div>';
        candidateLookup.clear();
        currentCandidateList = [];
        selectedCandidateId = null;
        toggleSearchStatus('');
        currentSearchTerm = '';
        candidateLimit = 5;
        moreCandidatesButton.disabled = true;
        moreCandidatesButton.textContent = 'Show more candidates';
        selectedCandidateAction.style.display = 'none';
        updateRunControls();
        return;
      }
      toggleSearchStatus('Searching...');
      currentSearchTerm = query;
      candidateLimit = 5;
      moreCandidatesButton.disabled = false;
      moreCandidatesButton.textContent = 'Show more candidates';
      try {
        const response = await fetch(`/api/search?q=${encodeURIComponent(query)}`);
        if (!response.ok) throw new Error('Search failed');
        const data = await response.json();
        renderRuns(data.runs || []);
        toggleSearchStatus(data.runs?.length ? '' : 'No matching runs found.');
      } catch (error) {
        toggleSearchStatus('Search failed.');
        console.error(error);
      }
      await fetchCandidates(query);
      if (!runActive) {
        showCandidateSummary();
      }
    }

    async function fetchCandidates(query) {
      try {
        const response = await fetch(`/api/candidates?benchmark=${encodeURIComponent(query)}&limit=${candidateLimit}`);
        if (!response.ok) throw new Error('Candidate lookup failed');
        const data = await response.json();
        const candidates = data.candidates || [];
        renderCandidates(candidates);
        updateRunControls();
      } catch (error) {
        console.error(error);
        showCandidateList();
        candidatesContainer.innerHTML = '<div class="empty-state">Unable to fetch candidate papers.</div>';
        candidateLookup.clear();
        currentCandidateList = [];
        selectedCandidateId = null;
        moreCandidatesButton.disabled = true;
        moreCandidatesButton.textContent = 'Show more candidates';
        updateRunControls();
      }
    }

    async function loadRun(runId) {
      if (!runId) return;
      try {
        const response = await fetch(`/api/run/${runId}`);
        if (!response.ok) throw new Error('Failed to load run');
        const data = await response.json();
        currentRunId = runId;
        const previouslyActive = runActive;
        runActive = Boolean(data.status && data.status !== 'completed');
        const skipEnabled = data.skip_abstract !== undefined ? Boolean(data.skip_abstract) : true;
        currentRunSkipMode = skipEnabled;
        refreshSkipLabel();
        if (runActive) {
          progressPanel.classList.add('progress-active');
          showProgressPanel();
        } else {
          progressPanel.classList.remove('progress-active');
        }
        if (runActive) {
          candidatesContainer.innerHTML = '<div class="empty-state">Run active. Candidate list hidden.</div>';
          selectedCandidateAction.style.display = 'none';
          candidateRunButton.disabled = true;
          moreCandidatesButton.disabled = true;
        } else if (previouslyActive && currentCandidateList.length) {
          renderCandidates(currentCandidateList);
        }
        if (recentRuns.length) {
          renderSidebarRuns(recentRuns);
        }
        if (!runActive) {
          renderProgressFromEvents(data.progress_events || []);
        } else if (!progressEntries.size) {
          progressFeed.innerHTML = '<div class="empty-state">Waiting for tracker to initialize…</div>';
          progressSummary.classList.remove('visible');
        }
        updateProgressBar();
        const paperInfo = data.original_paper
          ? `${data.original_paper.title || 'Unknown'} (${data.original_paper.year || '?'})`
          : (data.original_paper_id || 'N/A');
        summaryContainer.classList.remove('empty-state');
        summaryContainer.innerHTML = `
          <div class="summary-entry"><span>Benchmark</span><span><strong>${escapeHtml(data.benchmark)}</strong></span></div>
          <div class="summary-entry"><span>Status</span><span>${escapeHtml(data.status)}</span></div>
          <div class="summary-entry"><span>Launched</span><span>${data.started_at ? escapeHtml(new Date(data.started_at).toLocaleString()) : '-'}</span></div>
          <div class="summary-entry"><span>Original</span><span>${escapeHtml(paperInfo)}</span></div>
          <div class="summary-entry"><span>Abstract screening</span><span>${escapeHtml(skipEnabled
            ? 'SKIP based on abstract scan: ON'
            : 'SKIP based on abstract scan: OFF')}</span></div>
        `;
        showCandidateSummary();
        if (data.original_paper) {
          renderOriginalPaperCard(data.original_paper);
        }
        if (Array.isArray(data.metric_schema) && data.metric_schema.length) {
          registerMetricSchema(data.metric_schema);
        } else if (Array.isArray(data.metrics)) {
          ensureMetricOrderFromRows(data.metrics);
        }
        if (data.status === 'completed') {
          hydrateResultsFromMetrics(data.metrics || [], 'No metrics recorded yet.');
        } else if (data.metrics && data.metrics.length) {
          hydrateResultsFromMetrics(data.metrics, 'Awaiting first metrics...');
        } else if (!paperResults.size) {
          renderResultsPanel('Awaiting first metrics...');
        }
        updateRunControls();
      } catch (error) {
        console.error(error);
        summaryContainer.classList.add('empty-state');
        summaryContainer.innerHTML = '<div class="empty-state">Failed to load run details.</div>';
        showCandidateSummary();
        if (!paperResults.size) {
          renderResultsPanel('Awaiting first metrics...');
        }
        updateRunControls();
      }
    }

    function renderOriginalPaperCard(paper) {
      if (!paper) {
        originalPaperContainer.innerHTML = 'Original paper details will appear here.';
        originalPaperContainer.classList.add('muted');
        showCandidateSummary();
        return;
      }
      registerPaperMetadata(paper.id || paper.paperId, {
        paper_id: paper.id || paper.paperId,
        title: paper.title,
        year: paper.year,
        venue: paper.venue,
        url: paper.url,
        authors: paper.authors,
      });
      originalPaperContainer.classList.remove('muted');
      originalPaperContainer.innerHTML = '';
      const entries = [
        ['Title', paper.title || 'Unknown', true],
        ['Year', paper.year || '—', false],
        ['Venue', paper.venue || '—', false],
        ['Paper ID', paper.id || '—', false],
      ];
      entries.forEach(([label, value, emphasize]) => {
        const row = document.createElement('div');
        row.className = 'summary-entry';
        const labelNode = document.createElement('span');
        labelNode.textContent = label;
        const valueNode = document.createElement('span');
        if (emphasize) {
          const strong = document.createElement('strong');
          strong.textContent = value;
          valueNode.appendChild(strong);
        } else {
          valueNode.textContent = value;
        }
        row.appendChild(labelNode);
        row.appendChild(valueNode);
        originalPaperContainer.appendChild(row);
      });

      const linkRow = document.createElement('div');
      linkRow.className = 'summary-entry';
      const linkLabel = document.createElement('span');
      linkLabel.textContent = 'Link';
      const linkValue = document.createElement('span');
      if (paper.url) {
        const anchor = document.createElement('a');
        anchor.href = paper.url;
        anchor.target = '_blank';
        anchor.rel = 'noopener noreferrer';
        anchor.textContent = paper.url;
        linkValue.appendChild(anchor);
      } else {
        linkValue.textContent = '—';
      }
      linkRow.appendChild(linkLabel);
      linkRow.appendChild(linkValue);
      originalPaperContainer.appendChild(linkRow);
      showCandidateSummary();
    }

    function formatAuthorLabel(authors) {
      const names = normalizeAuthors(authors);
      if (!names.length) return '';
      const primary = names[0].trim();
      if (!primary) return '';
      const parts = primary.split(/\s+/).filter(Boolean);
      const surname = parts.length ? parts[parts.length - 1].replace(/[,\s.]+$/g, '') : primary;
      if (names.length === 1) {
        return surname;
      }
      return `${surname} et al.`;
    }

    function formatPaperAttribution(meta) {
      const pieces = [];
      if (meta.year) {
        pieces.push(meta.year);
      }
      const authorLabel = formatAuthorLabel(meta.authors);
      if (authorLabel) {
        pieces.push(authorLabel);
      }
      return pieces.join(', ');
    }

    function resetResults(emptyMessage = 'Awaiting first metrics...') {
      paperResults.clear();
      renderResultsPanel(emptyMessage);
    }

    function ensureArray(value) {
      if (Array.isArray(value)) return value;
      if (value === undefined || value === null) return [];
      return [value];
    }

    function upsertPaperResult(paperId, payload) {
      if (!paperId) return;
      const meta = getPaperMetadata(paperId, payload);
      const entry = {
        paper_id: paperId,
        title: meta.title || payload.title || 'Unknown',
        url: meta.url || payload.url || null,
        year: meta.year || payload.year || null,
        venue: meta.venue || payload.venue || null,
        authors: meta.authors && meta.authors.length ? meta.authors : ensureArray(payload.authors),
        approaches: [],
        alternative_metrics: ensureArray(payload.alternative_metrics),
        entry_notes: payload.entry_notes || payload.notes || '',
      };
      const approaches = (payload.approaches || []).map((approach) => {
        const metrics = {};
        Object.entries(approach.metrics || {}).forEach(([metricName, values]) => {
          const arr = ensureArray(values).map((value) => String(value).trim()).filter(Boolean);
          if (arr.length) {
            const canonical = canonicalizeMetricName(metricName);
            metrics[canonical] = Array.from(new Set(arr)).join(' | ');
          }
        });
        return {
          name: approach.name || 'Unnamed approach',
          rank: approach.rank || 0,
          metrics,
          notes: approach.notes || '',
        };
      });
      approaches.sort((a, b) => {
        const aRank = a.rank || Number.MAX_SAFE_INTEGER;
        const bRank = b.rank || Number.MAX_SAFE_INTEGER;
        if (aRank !== bRank) return aRank - bRank;
        return a.name.localeCompare(b.name);
      });
      entry.approaches = approaches;
      const metricNamesForOrder = new Set(runMetricOrder);
      approaches.forEach((approachEntry) => {
        Object.keys(approachEntry.metrics || {}).forEach((metricName) => {
          if (!metricNamesForOrder.has(metricName)) {
            metricNamesForOrder.add(metricName);
          }
        });
      });
      setMetricOrder(Array.from(metricNamesForOrder));
      registerPaperMetadata(paperId, {
        paper_id: paperId,
        title: entry.title,
        year: entry.year,
        url: entry.url,
        venue: entry.venue,
        authors: entry.authors,
      });
      paperResults.set(paperId, entry);
    }

    function hydrateResultsFromMetrics(metrics, emptyMessage = 'No metrics recorded yet.') {
      paperResults.clear();
      if (!metrics || !metrics.length) {
        renderResultsPanel(emptyMessage);
        return;
      }
      const grouped = new Map();
      metrics.forEach((row) => {
        if (!row || !row.paper_id) return;
        const meta = getPaperMetadata(row.paper_id, row);
        const resolvedAuthors = meta.authors && meta.authors.length ? meta.authors : ensureArray(row.paper_authors);
        registerPaperMetadata(row.paper_id, {
          paper_id: row.paper_id,
          title: meta.title || row.paper_title,
          year: meta.year || row.paper_year,
          url: meta.url || row.paper_url,
          venue: meta.venue || row.paper_venue || row.raw_data?.paper?.venue,
          authors: resolvedAuthors,
        });
        const key = row.paper_id;
        if (!grouped.has(key)) {
          grouped.set(key, {
            meta: {
              title: meta.title || row.paper_title || 'Unknown',
              url: meta.url || row.paper_url || null,
              year: meta.year || row.paper_year || null,
              venue: meta.venue || row.paper_venue || row.raw_data?.paper?.venue || null,
              authors: resolvedAuthors,
            },
            approaches: new Map(),
            alternative_metrics: ensureArray(row.raw_data?.alternative_metrics),
            entry_notes: row.raw_data?.notes || '',
          });
        }
        const bucket = grouped.get(key);
        const approachName = row.approach || 'Unnamed approach';
        if (!bucket.approaches.has(approachName)) {
          bucket.approaches.set(approachName, {
            name: approachName,
            rank: row.raw_data?.rank || 0,
            notes: row.raw_data?.approach_notes || '',
            metrics: {},
          });
        }
        const approach = bucket.approaches.get(approachName);
        const canonicalName = canonicalizeMetricName(row.metric_name);
        if (canonicalName !== NO_METRICS_PLACEHOLDER) {
          approach.metrics[canonicalName] = row.metric_value;
        }
        if (!bucket.entry_notes && row.raw_data?.notes) {
          bucket.entry_notes = row.raw_data.notes;
        }
      });
      grouped.forEach((bucket, paperId) => {
        const approaches = Array.from(bucket.approaches.values()).sort((a, b) => {
          const aRank = a.rank || Number.MAX_SAFE_INTEGER;
          const bRank = b.rank || Number.MAX_SAFE_INTEGER;
          if (aRank !== bRank) return aRank - bRank;
          return a.name.localeCompare(b.name);
        });
        const namesForOrder = new Set(runMetricOrder);
        approaches.forEach((approachEntry) => {
          Object.keys(approachEntry.metrics || {}).forEach((metricName) => {
            if (metricName === NO_METRICS_PLACEHOLDER) return;
            if (!namesForOrder.has(metricName)) {
              namesForOrder.add(metricName);
            }
          });
        });
        setMetricOrder(Array.from(namesForOrder));
        paperResults.set(paperId, {
          paper_id: paperId,
          title: bucket.meta.title,
          url: bucket.meta.url,
          year: bucket.meta.year,
          venue: bucket.meta.venue,
          authors: bucket.meta.authors,
          approaches,
          alternative_metrics: bucket.alternative_metrics,
          entry_notes: bucket.entry_notes,
        });
      });
      renderResultsPanel(emptyMessage);
    }

    function renderResultsPanel(emptyMessage = 'No metrics recorded yet.') {
      if (!paperResults.size) {
        metricsOutput.innerHTML = `<div class="empty-state">${emptyMessage}</div>`;
        return;
      }

      const table = document.createElement('table');
      table.className = 'results-table';

      const colgroup = document.createElement('colgroup');
      ['paper', 'approach', 'metrics', 'notes'].forEach((key) => {
        const col = document.createElement('col');
        col.className = `results-col-${key}`;
        colgroup.appendChild(col);
      });
      table.appendChild(colgroup);

      const thead = document.createElement('thead');
      const headerRow = document.createElement('tr');
      ['Paper', 'Approach', 'Metrics', 'Notes'].forEach((label) => {
        const th = document.createElement('th');
        th.textContent = label;
        headerRow.appendChild(th);
      });
      thead.appendChild(headerRow);
      table.appendChild(thead);

      const tbody = document.createElement('tbody');
      const ordered = Array.from(paperResults.values()).sort((a, b) => {
        const parsedYearA = Number.parseInt(`${a.year ?? ''}`, 10);
        const parsedYearB = Number.parseInt(`${b.year ?? ''}`, 10);
        const yearA = Number.isFinite(parsedYearA) ? parsedYearA : Number.NEGATIVE_INFINITY;
        const yearB = Number.isFinite(parsedYearB) ? parsedYearB : Number.NEGATIVE_INFINITY;
        if (yearA !== yearB) {
          return yearB - yearA;
        }
        const titleA = (a.title || '').toLowerCase();
        const titleB = (b.title || '').toLowerCase();
        return titleA.localeCompare(titleB);
      });
      const approachesCache = new Map();
      const metricUsage = new Map();

      const hasMetricValue = (value) => {
        if (value === undefined || value === null) return false;
        const trimmed = String(value).trim();
        if (!trimmed) return false;
        const normalized = trimmed.toLowerCase();
        if (normalized === 'n/a' || normalized === 'na' || normalized === 'not available') return false;
        if (normalized === '-' || normalized === '—') return false;
        return true;
      };

      const trackMetric = (metricName, rawValue) => {
        const canonical = canonicalizeMetricName(metricName);
        if (!canonical) return null;
        if (!metricUsage.has(canonical)) {
          metricUsage.set(canonical, false);
        }
        if (hasMetricValue(rawValue)) {
          metricUsage.set(canonical, true);
        }
        return canonical;
      };

      ordered.forEach((paper) => {
        const approachesRaw = paper.approaches && paper.approaches.length
          ? paper.approaches
          : [
              {
                name: 'No approach reported',
                rank: 0,
                metrics: {},
                notes: '',
              },
            ];
        approachesCache.set(paper.paper_id, approachesRaw);
        approachesRaw.forEach((approach) => {
          Object.entries(approach.metrics || {}).forEach(([metricName, value]) => {
            trackMetric(metricName, value);
          });
        });
      });

      runMetricOrder.forEach((name) => {
        if (!metricUsage.has(name)) {
          metricUsage.set(name, false);
        }
      });
      const activeMetricColumns = reorderMetricNames(
        runMetricOrder.filter((name) => metricUsage.get(name))
      );
      const inactiveMetricColumns = reorderMetricNames(
        runMetricOrder.filter((name) => !metricUsage.get(name))
      );

      const metricCount = activeMetricColumns.length;
      const viewportWidth = window.innerWidth || document.documentElement.clientWidth || 0;
      const approachFloor = 16;
      const notesFloor = 12;
      const paperFloor = 26;
      let metricsRatio = metricCount === 0 ? 30 : 28 + metricCount * 5;
      metricsRatio = Math.max(28, Math.min(metricsRatio, 48));
      const maxMetrics = 100 - (approachFloor + notesFloor + paperFloor);
      metricsRatio = Math.min(metricsRatio, maxMetrics);
      if (viewportWidth < 1200) {
        metricsRatio = Math.min(metricsRatio, 40);
      } else if (viewportWidth > 1600) {
        metricsRatio = Math.min(48, metricsRatio + 2);
      }
      let remaining = 100 - metricsRatio;
      let approachRatio = Math.max(approachFloor, Math.round(remaining * 0.25));
      let notesRatio = Math.max(notesFloor, Math.round(remaining * 0.2));
      let paperRatio = Math.max(paperFloor, remaining - approachRatio - notesRatio);
      let total = metricsRatio + approachRatio + notesRatio + paperRatio;
      if (total > 100) {
        let diff = total - 100;
        const adjust = [
          { key: 'paper', value: () => paperRatio, set: (val) => { paperRatio = val; }, floor: paperFloor },
          { key: 'approach', value: () => approachRatio, set: (val) => { approachRatio = val; }, floor: approachFloor },
          { key: 'notes', value: () => notesRatio, set: (val) => { notesRatio = val; }, floor: notesFloor },
        ];
        for (const target of adjust) {
          if (diff <= 0) break;
          const available = target.value() - target.floor;
          if (available <= 0) continue;
          const delta = Math.min(available, diff);
          target.set(target.value() - delta);
          diff -= delta;
        }
      }
      total = metricsRatio + approachRatio + notesRatio + paperRatio;
      if (total < 100) {
        paperRatio += 100 - total;
      }
      table.style.setProperty('--metrics-ratio', `${metricsRatio}%`);
      table.style.setProperty('--approach-ratio', `${approachRatio}%`);
      table.style.setProperty('--notes-ratio', `${notesRatio}%`);
      table.style.setProperty('--paper-ratio', `${paperRatio}%`);
      table.dataset.metricColumns = String(metricCount);

      const noteOnlyPapers = [];

      ordered.forEach((paper) => {
        const approachesRaw = approachesCache.get(paper.paper_id) || [];
        const altMetrics = Array.from(
          new Set(
            (paper.alternative_metrics || [])
              .map((metric) => String(metric ?? '').trim())
              .filter(Boolean),
          ),
        );

        const approachRenderData = approachesRaw.map((approach) => {
          const metricsMap = {};
          Object.entries(approach.metrics || {}).forEach(([metricName, value]) => {
            const canonical = trackMetric(metricName, value) || canonicalizeMetricName(metricName);
            metricsMap[canonical] = String(value ?? '').trim();
          });
          const hasValues = activeMetricColumns.some((metricName) => {
            const metricValue = metricsMap[metricName];
            return hasMetricValue(metricValue);
          });
          return {
            approach,
            metricsMap,
            hasValues,
          };
        });

        const aggregatedNotes = new Set();
        if (paper.entry_notes) {
          const clean = String(paper.entry_notes).trim();
          if (clean) aggregatedNotes.add(clean);
        }
        approachRenderData.forEach(({ approach }) => {
          if (approach.notes) {
            const clean = String(approach.notes).trim();
            if (clean) aggregatedNotes.add(clean);
          }
        });

        const hasAnyMetricValue = approachRenderData.some((item) => item.hasValues);
        const hasAnyNotes = aggregatedNotes.size > 0 || altMetrics.length > 0;

        if (!hasAnyMetricValue && hasAnyNotes) {
          noteOnlyPapers.push({
            paper,
            notes: Array.from(aggregatedNotes),
            altMetrics,
          });
          return;
        }

        const extraRows = [];
        let toggleButton = null;

        approachRenderData.forEach(({ approach, metricsMap }, index) => {
          const row = document.createElement('tr');
          row.className = 'results-row';
          if (index !== 0) {
            row.classList.add('extra-approach-row', 'hidden');
            extraRows.push(row);
          }

          const paperCell = document.createElement('td');
          paperCell.className = 'results-paper-cell';
          paperCell.dataset.label = 'Paper';
          if (index === 0) {
            const titleWrap = document.createElement('div');
            titleWrap.className = 'results-paper-title';
            const titleLink = document.createElement('a');
            titleLink.href = paper.url || '#';
            titleLink.target = paper.url ? '_blank' : '_self';
            titleLink.rel = paper.url ? 'noopener noreferrer' : '';
            titleLink.textContent = paper.title || paper.paper_id || 'Unknown';
            titleLink.className = 'paper-title-link';
            if (!paper.url) {
              titleLink.dataset.disabled = 'true';
            }
            titleWrap.appendChild(titleLink);
            paperCell.appendChild(titleWrap);
            const attribution = formatPaperAttribution(paper);
            if (attribution) {
              const meta = document.createElement('div');
              meta.className = 'results-paper-meta';
              meta.textContent = attribution;
              paperCell.appendChild(meta);
            }
            if (paper.venue) {
              const venue = document.createElement('div');
              venue.className = 'results-paper-venue';
              venue.textContent = paper.venue;
              paperCell.appendChild(venue);
            }
          } else {
            paperCell.classList.add('paper-placeholder-cell');
            paperCell.innerHTML = '&nbsp;';
          }
          row.appendChild(paperCell);

          const approachCell = document.createElement('td');
          approachCell.className = 'results-approach-cell';
          approachCell.dataset.label = 'Approach';
          const approachName = document.createElement('div');
          approachName.className = 'results-approach-name';
          approachName.textContent = approach.name || `Approach ${index + 1}`;
          approachCell.appendChild(approachName);

          const additionalCount = approachesRaw.length - 1;
          if (index === 0 && additionalCount > 0) {
            toggleButton = document.createElement('button');
            toggleButton.className = 'approach-toggle';
            toggleButton.textContent = `Show all approaches (${additionalCount} more)`;
            approachCell.appendChild(toggleButton);
          }
          row.appendChild(approachCell);

          const metricsCell = document.createElement('td');
          metricsCell.className = 'results-metrics-cell';
          metricsCell.dataset.label = 'Metrics';

          if (activeMetricColumns.length) {
            const subWrapper = document.createElement('div');
            subWrapper.className = 'metrics-subtable-wrap';
            const subtable = document.createElement('table');
            subtable.className = 'metrics-subtable';

            const subHead = document.createElement('thead');
            const headRow = document.createElement('tr');
            activeMetricColumns.forEach((metricName) => {
              const th = document.createElement('th');
              th.textContent = metricName;
              headRow.appendChild(th);
            });
            subHead.appendChild(headRow);
            subtable.appendChild(subHead);

            const subBody = document.createElement('tbody');
            const valueRow = document.createElement('tr');
            if (activeMetricColumns.length) {
              activeMetricColumns.forEach((metricName) => {
                const metricValue = metricsMap[metricName] || '';
                const td = document.createElement('td');
                td.textContent = metricValue || '—';
                valueRow.appendChild(td);
              });
              subBody.appendChild(valueRow);
              subtable.appendChild(subBody);
            }

            subWrapper.appendChild(subtable);
            metricsCell.appendChild(subWrapper);
          } else {
            const placeholder = document.createElement('div');
            placeholder.className = 'metric-placeholder';
            placeholder.textContent = 'No metrics reported';
            metricsCell.appendChild(placeholder);
          }

          if (index === 0 && altMetrics.length) {
            const alt = document.createElement('div');
            alt.className = 'result-alt-metrics';
            alt.textContent = `Additional metrics noted: ${altMetrics.join('; ')}`;
            metricsCell.appendChild(alt);
          }

          row.appendChild(metricsCell);

          const notesCell = document.createElement('td');
          notesCell.className = 'results-notes-cell';
          notesCell.dataset.label = 'Notes';
          const notesContent = document.createElement('div');
          notesContent.className = 'notes-content';

          const noteSegments = [];
          if (approach.notes) {
            noteSegments.push(approach.notes);
          }
          if (index === 0 && paper.entry_notes) {
            noteSegments.push(paper.entry_notes);
          }
          const uniqueNotes = Array.from(
            new Set(
              noteSegments
                .map((note) => String(note || '').trim())
                .filter(Boolean),
            ),
          );
          if (!uniqueNotes.length) {
            const placeholder = document.createElement('div');
            placeholder.className = 'notes-empty';
            placeholder.textContent = '—';
            notesContent.appendChild(placeholder);
          } else {
            uniqueNotes.forEach((note) => {
              const noteItem = document.createElement('div');
              noteItem.textContent = note;
              notesContent.appendChild(noteItem);
            });
          }
          notesCell.appendChild(notesContent);
          row.appendChild(notesCell);

          tbody.appendChild(row);
        });

        if (toggleButton && extraRows.length) {
          toggleButton.addEventListener('click', () => {
            const shouldExpand = extraRows.some((row) => row.classList.contains('hidden'));
            if (shouldExpand) {
              extraRows.forEach((row) => row.classList.remove('hidden'));
              toggleButton.textContent = 'Hide approaches';
            } else {
              extraRows.forEach((row) => row.classList.add('hidden'));
              toggleButton.textContent = `Show all approaches (${approachesRaw.length - 1} more)`;
            }
          });
        }
      });

      const hasMetricRows = tbody.children.length > 0;
      metricsOutput.innerHTML = '';
      if (hasMetricRows) {
        table.appendChild(tbody);
        metricsOutput.appendChild(table);
        if (inactiveMetricColumns.length) {
          const footnote = document.createElement('div');
          footnote.className = 'metrics-footnote';
          footnote.textContent = 'No recorded values for: ';
          const strong = document.createElement('strong');
          strong.textContent = inactiveMetricColumns.join(', ');
          footnote.appendChild(strong);
          metricsOutput.appendChild(footnote);
        }
      } else if (!noteOnlyPapers.length) {
        metricsOutput.innerHTML = `<div class="empty-state">${emptyMessage}</div>`;
      }

      if (noteOnlyPapers.length) {
        const noteSection = document.createElement('div');
        noteSection.className = 'note-only-section';
        const heading = document.createElement('h3');
        heading.textContent = 'Papers with qualitative notes only';
        noteSection.appendChild(heading);

        noteOnlyPapers.forEach(({ paper, notes, altMetrics }) => {
          const entry = document.createElement('div');
          entry.className = 'note-only-entry';

          const title = document.createElement('h4');
          if (paper.url) {
            const anchor = document.createElement('a');
            anchor.href = paper.url;
            anchor.target = '_blank';
            anchor.rel = 'noopener noreferrer';
            anchor.textContent = paper.title || paper.paper_id || 'Unknown';
            title.appendChild(anchor);
          } else {
            title.textContent = paper.title || paper.paper_id || 'Unknown';
          }
          entry.appendChild(title);

          const attribution = formatPaperAttribution(paper);
          if (attribution) {
            const meta = document.createElement('div');
            meta.className = 'note-only-meta';
            meta.textContent = attribution;
            entry.appendChild(meta);
          }

          const notesBlock = document.createElement('div');
          notesBlock.className = 'note-only-notes';
          if (notes.length) {
            notes.forEach((note) => {
              const item = document.createElement('div');
              item.textContent = note;
              notesBlock.appendChild(item);
            });
          } else {
            const placeholder = document.createElement('div');
            placeholder.className = 'notes-empty';
            placeholder.textContent = 'No notes provided.';
            notesBlock.appendChild(placeholder);
          }
          entry.appendChild(notesBlock);

          if (altMetrics.length) {
            const alt = document.createElement('div');
            alt.className = 'note-only-alt';
            alt.textContent = `Mentioned metrics: ${altMetrics.join('; ')}`;
            entry.appendChild(alt);
          }

          noteSection.appendChild(entry);
        });

        metricsOutput.appendChild(noteSection);
      }
    }

    function openInfoModal() {
      if (infoModalBackdrop) {
        infoModalBackdrop.style.display = 'flex';
      }
    }

    function closeInfoModal() {
      if (infoModalBackdrop) {
        infoModalBackdrop.style.display = 'none';
      }
    }

    function openAdminModal() {
      adminAuthMessage.textContent = '';
      adminPanelMessage.textContent = '';
      adminModalBackdrop.style.display = 'flex';
      if (adminAuthHeader) {
        adminAuthBlock.classList.add('hidden');
        adminPanel.classList.remove('hidden');
        fetchAdminRuns();
      } else {
        adminAuthBlock.classList.remove('hidden');
        adminPanel.classList.add('hidden');
        adminUsernameInput.focus();
      }
    }

    function closeAdminModal() {
      adminModalBackdrop.style.display = 'none';
    }

    async function fetchAdminRuns() {
      if (!adminAuthHeader) return;
      adminPanelMessage.textContent = 'Loading...';
      adminRunsBody.innerHTML = '';
      try {
        const response = await fetch('/api/admin/runs', {
          headers: { Authorization: adminAuthHeader },
        });
        if (response.status === 401 || response.status === 403) {
          adminAuthHeader = null;
          adminAuthBlock.classList.remove('hidden');
          adminPanel.classList.add('hidden');
          adminAuthMessage.textContent = 'Session expired. Please sign in again.';
          return;
        }
        if (!response.ok) throw new Error(`Status ${response.status}`);
        const data = await response.json();
        const runs = data.runs || [];
        if (!runs.length) {
          adminPanelMessage.textContent = 'No completed runs yet.';
          adminRunsBody.innerHTML = '<tr><td colspan="6">No completed runs found.</td></tr>';
          return;
        }
        adminPanelMessage.textContent = '';
        adminRunsBody.innerHTML = '';
        runs.forEach((run) => {
          const tr = document.createElement('tr');

          const benchmarkCell = document.createElement('td');
          benchmarkCell.textContent = run.benchmark || '';
          tr.appendChild(benchmarkCell);

          const startedCell = document.createElement('td');
          startedCell.textContent = run.started_at ? new Date(run.started_at).toLocaleString() : '—';
          tr.appendChild(startedCell);

          const finishedCell = document.createElement('td');
          finishedCell.textContent = run.finished_at ? new Date(run.finished_at).toLocaleString() : '—';
          tr.appendChild(finishedCell);

          const paperCell = document.createElement('td');
          paperCell.textContent = run.original_paper_id || '';
          tr.appendChild(paperCell);

          const skipCell = document.createElement('td');
          const skipFlag = run.skip_abstract !== undefined ? Boolean(run.skip_abstract) : true;
          skipCell.textContent = skipFlag
            ? 'SKIP based on abstract scan: ON'
            : 'SKIP based on abstract scan: OFF';
          tr.appendChild(skipCell);

          const actionCell = document.createElement('td');
          const deleteButton = document.createElement('button');
          deleteButton.className = 'admin-delete';
          deleteButton.textContent = 'Delete';
          deleteButton.dataset.runId = run.id;
          deleteButton.dataset.runName = run.benchmark || run.id;
          actionCell.appendChild(deleteButton);
          tr.appendChild(actionCell);

          adminRunsBody.appendChild(tr);
        });
      } catch (error) {
        console.error(error);
        adminPanelMessage.textContent = 'Unable to load completed runs.';
        adminRunsBody.innerHTML = '<tr><td colspan="6">Unable to load completed runs.</td></tr>';
      }
    }

    function performAdminLogin() {
      const username = adminUsernameInput.value.trim();
      const password = adminPasswordInput.value;
      if (!username || !password) {
        adminAuthMessage.textContent = 'Enter username and password.';
        return;
      }
      try {
        adminAuthHeader = `Basic ${btoa(`${username}:${password}`)}`;
      } catch (error) {
        adminAuthMessage.textContent = 'Unable to encode credentials.';
        return;
      }
      adminAuthMessage.textContent = '';
      adminAuthBlock.classList.add('hidden');
      adminPanel.classList.remove('hidden');
      fetchAdminRuns();
    }

    async function deleteAdminRun(runId, benchmark) {
      if (!adminAuthHeader) return;
      const confirmed = window.confirm(`Delete run "${benchmark}"? This cannot be undone.`);
      if (!confirmed) return;
      try {
        const response = await fetch(`/api/admin/runs/${runId}`, {
          method: 'DELETE',
          headers: { Authorization: adminAuthHeader },
        });
        if (response.status === 401 || response.status === 403) {
          adminAuthHeader = null;
          adminAuthBlock.classList.remove('hidden');
          adminPanel.classList.add('hidden');
          adminAuthMessage.textContent = 'Session expired. Please sign in again.';
          return;
        }
        if (!response.ok) throw new Error(`Status ${response.status}`);
        adminPanelMessage.textContent = 'Run deleted.';
        if (currentRunId && currentRunId === runId) {
          currentRunId = null;
          summaryContainer.classList.add('empty-state');
          summaryContainer.innerHTML = '<div class="empty-state">Run deleted.</div>';
          resetResults('Awaiting first metrics...');
          resetProgressTracking();
        }
        paperResults.delete(runId);
        loadRecentRuns();
        fetchAdminRuns();
      } catch (error) {
        console.error(error);
        adminPanelMessage.textContent = 'Failed to delete run.';
      }
    }

    async function startRun(benchmark) {
      if (!benchmark) return;
      if (!selectedCandidateId) {
        alert('Select a candidate paper before running the benchmark.');
        return;
      }
      resetFeeds();
      resetResults('Awaiting first metrics...');
      resetProgressTracking();
      progressFeed.innerHTML = '<div class="empty-state">Waiting for tracker to initialize…</div>';
      hideCandidateList();
      showProgressPanel();
      runActive = true;
      progressPanel.classList.add('progress-active');
      runButton.disabled = true;
      updateRunControls();
      summaryContainer.innerHTML = '';
      summaryContainer.classList.add('empty-state');
      originalPaperContainer.innerHTML = 'Original paper details will appear here.';
      originalPaperContainer.classList.add('muted');
      const skipEnabled = skipAbstractCheckbox ? Boolean(skipAbstractCheckbox.checked) : true;
      currentRunSkipMode = skipEnabled;
      refreshSkipLabel();
      updateProgressBar();
      postActivity('Submitting run request...', { benchmark, skip_abstract: skipEnabled });
      console.log('Submitting run request', benchmark);

      try {
        const selectedPaper = candidateLookup.get(selectedCandidateId) || null;
        const response = await fetch('/api/run', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            benchmark,
            paper_id: selectedCandidateId,
            use_responses: true,
            paper_payload: selectedPaper,
            skip_abstract: skipEnabled,
          }),
        });
        if (!response.ok) {
          const text = await response.text();
          throw new Error(`Run request failed: ${response.status} ${text}`);
        }
        const data = await response.json();
        currentRunId = data.run_id;
        postActivity(`Run started (${currentRunId})`);
        postActivity(
          skipEnabled
            ? 'SKIP based on abstract scan: ON'
            : 'SKIP based on abstract scan: OFF',
        );
        openStream(currentRunId);
        loadRecentRuns();
        candidatesContainer.innerHTML = '<div class="empty-state">Run in progress. Candidate list hidden.</div>';
        selectedCandidateAction.style.display = 'none';
        candidateRunButton.disabled = true;
        moreCandidatesButton.disabled = true;
        updateRunControls();
        if (pollTimer) clearInterval(pollTimer);
        pollTimer = setInterval(() => loadRun(currentRunId), 5000);
      } catch (error) {
        runButton.disabled = false;
        postActivity('Error starting run', { message: error.message });
        console.error('Run request failed', error);
        runActive = false;
        progressPanel.classList.remove('progress-active');
        if (currentCandidateList.length) {
          renderCandidates(currentCandidateList);
        }
        updateRunControls();
      }
    }

    function openStream(runId) {
      if (eventSource) {
        eventSource.close();
      }
      if (pollTimer) {
        clearInterval(pollTimer);
        pollTimer = null;
      }
      eventSource = new EventSource(`/api/run/${runId}/stream`);
      eventSource.onmessage = (event) => {
        const data = JSON.parse(event.data);
        handleEvent(data);
      };
      eventSource.onerror = (error) => {
        console.error('Stream error', error);
        postActivity('Stream connection interrupted', { error: error?.message || 'unknown' });
        eventSource.close();
        runButton.disabled = false;
      };
    }

    function handleEvent(event) {
      switch (event.type) {
        case 'status':
          postActivity(event.message);
          break;
        case 'citation_total':
          citationTotal = Number(event.count) || 0;
          updateProgressBar();
          break;
        case 'original_paper':
          postActivity('Original paper loaded', event.paper);
          renderOriginalPaperCard(event.paper);
          break;
        case 'metrics_schema':
          postActivity('Metrics schema received', event.metrics);
          registerMetricSchema(event.metrics || []);
          renderResultsPanel('No metrics recorded yet.');
          break;
        case 'benchmark_name': {
          const detected = typeof event.name === 'string' ? event.name : '';
          postActivity('Benchmark name updated', detected ? { benchmark: detected } : undefined);
          if (detected) {
            recentRuns = recentRuns.map((run) =>
              run.id === String(event.run_id) ? { ...run, benchmark: detected } : run,
            );
            renderSidebarRuns(recentRuns);
            if (currentRunId && String(event.run_id) === currentRunId) {
              loadRun(currentRunId);
            }
            loadRecentRuns();
          }
          break;
        }
        case 'citation':
          postActivity(`Analyzing citation #${event.index}`, event.paper);
          markAnalyzing(event);
          break;
        case 'citation_skip': {
          const isNoReport =
            event.status === 'no_report' ||
            (!currentRunSkipMode &&
              typeof event.reason === 'string' &&
              event.reason.toLowerCase().trim() === 'does not report benchmark');
          const activityLabel = isNoReport
            ? `Citation #${event.index} • No benchmark report`
            : `Citation skipped #${event.index}`;
          postActivity(activityLabel, { paper_id: event.paper_id, reason: event.reason });
          markSkipped(event);
          if (event.paper_id) {
            capturedPapers.delete(String(event.paper_id));
          }
          break;
        }
        case 'entry_added':
          postActivity('Citation captured', { paper_id: event.paper_id, approaches: (event.approaches ? event.approaches.length : 0) });
          markCaptured(event);
          upsertPaperResult(event.paper_id, {
            paper_id: event.paper_id,
            title: event.title,
            year: event.year,
            url: event.url,
            authors: event.authors,
            approaches: event.approaches || [],
            alternative_metrics: event.alternative_metrics || [],
            entry_notes: event.notes || '',
          });
          renderResultsPanel('Awaiting first metrics...');
          if (event.paper_id) {
            skippedPapers.delete(String(event.paper_id));
            capturedPapers.add(String(event.paper_id));
            updateProgressBar();
          }
          break;
        case 'complete':
          postActivity('Run completed');
          runButton.disabled = false;
          progressPanel.classList.remove('progress-active');
          updateRunControls();
          loadRun(currentRunId);
          loadRecentRuns();
          if (currentCandidateList.length) {
            renderCandidates(currentCandidateList);
          }
          if (eventSource) {
            eventSource.close();
          }
          if (pollTimer) {
            clearInterval(pollTimer);
            pollTimer = null;
          }
          break;
        case 'error':
          postActivity('Run failed', event);
          runButton.disabled = false;
          loadRecentRuns();
          runActive = false;
          progressPanel.classList.remove('progress-active');
          if (currentCandidateList.length) {
            renderCandidates(currentCandidateList);
          }
          updateRunControls();
          if (eventSource) {
            eventSource.close();
          }
          if (pollTimer) {
            clearInterval(pollTimer);
            pollTimer = null;
          }
          break;
        default:
          postActivity('Event', event);
      }
    }

    searchInput.addEventListener('input', (event) => {
      const value = event.target.value.trim();
      if (!runActive) {
        hideCandidateList();
        hideProgressPanel();
        resetCandidateSummary();
        hideCandidateSummary();
        resetResults('Awaiting first metrics...');
      }
      if (debounceTimer) clearTimeout(debounceTimer);
      debounceTimer = setTimeout(() => searchRuns(value), 500);
    });

    moreCandidatesButton.addEventListener('click', () => {
      if (!currentSearchTerm || currentSearchTerm.length < 2) {
        moreCandidatesButton.disabled = true;
        return;
      }
      candidateLimit += 5;
      fetchCandidates(currentSearchTerm);
    });

    runButton.addEventListener('click', () => {
      const benchmark = searchInput.value.trim();
      if (!benchmark) {
        alert('Enter a benchmark name first.');
        return;
      }
      startRun(benchmark);
    });

    candidateRunButton.addEventListener('click', () => {
      if (!selectedCandidateId) return;
      let benchmark = searchInput.value.trim();
      if (!benchmark) {
        const selectedPaper = candidateLookup.get(selectedCandidateId);
        if (selectedPaper) {
          benchmark = selectedPaper.title || selectedPaper.paperId || '';
        }
      }
      if (!benchmark) {
        alert('Provide a benchmark name before starting the run.');
        return;
      }
      startRun(benchmark);
    });

    const storedTheme = localStorage.getItem(themeStorageKey);
    if (storedTheme) {
      applyThemePreference(storedTheme);
    } else if (window.matchMedia && window.matchMedia('(prefers-color-scheme: light)').matches) {
      applyThemePreference('light');
    } else {
      applyThemePreference('dark');
    }
    if (window.matchMedia) {
      window.matchMedia('(prefers-color-scheme: light)').addEventListener('change', (event) => {
        if (!localStorage.getItem(themeStorageKey)) {
          applyThemePreference(event.matches ? 'light' : 'dark');
        }
      });
    }
    if (themeToggle) {
      themeToggle.addEventListener('click', () => {
        const current = localStorage.getItem(themeStorageKey) || (document.documentElement.classList.contains('light') ? 'light' : 'dark');
        const next = current === 'light' ? 'dark' : 'light';
        localStorage.setItem(themeStorageKey, next);
        applyThemePreference(next);
      });
    }
    if (infoButton) {
      infoButton.addEventListener('click', openInfoModal);
    }
    if (infoModalClose) {
      infoModalClose.addEventListener('click', closeInfoModal);
    }
    if (infoModalBackdrop) {
      infoModalBackdrop.addEventListener('click', (event) => {
        if (event.target === infoModalBackdrop) {
          closeInfoModal();
        }
      });
    }

    adminButton.addEventListener('click', openAdminModal);
    adminModalClose.addEventListener('click', closeAdminModal);
    adminModalBackdrop.addEventListener('click', (event) => {
      if (event.target === adminModalBackdrop) {
        closeAdminModal();
      }
    });
    adminLoginButton.addEventListener('click', performAdminLogin);
    adminPasswordInput.addEventListener('keydown', (event) => {
      if (event.key === 'Enter') {
        event.preventDefault();
        performAdminLogin();
      }
    });
    adminRunsBody.addEventListener('click', (event) => {
      const target = event.target;
      if (target instanceof HTMLElement && target.classList.contains('admin-delete')) {
        const runId = target.dataset.runId;
        const runName = target.dataset.runName || '';
        if (runId) {
          deleteAdminRun(runId, runName);
        }
      }
    });
    document.addEventListener('keydown', (event) => {
      if (event.key === 'Escape') {
        if (infoModalBackdrop && infoModalBackdrop.style.display === 'flex') {
          closeInfoModal();
        }
        if (adminModalBackdrop.style.display === 'flex') {
          closeAdminModal();
        }
      }
    });

    if (infoModalBackdrop) {
      infoModalBackdrop.style.display = 'none';
    }
    adminModalBackdrop.style.display = 'none';

    resetProgressTracking();
    resetResults('Awaiting first metrics...');
    loadRecentRuns();
    searchRuns('');
    updateRunControls();
    console.log('BenchMonitor UI ready');
  </script>
  <script>
    document.getElementById('admin-modal-backdrop').style.display = 'none';
  </script>
</body>
</html>
"""



@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(INDEX_HTML)


@app.get("/favicon.ico")
def favicon() -> HTMLResponse:
    # Return an empty 204 response to silence favicon requests.
    return HTMLResponse(status_code=204)


@app.on_event("startup")
def _create_tables() -> None:
    Base.metadata.create_all(bind=engine_write)
    with engine_write.begin() as conn:
        conn.execute(
            text(
                "ALTER TABLE runs "
                "ADD COLUMN IF NOT EXISTS skip_abstract BOOLEAN NOT NULL DEFAULT TRUE"
            )
        )
        conn.execute(
            text("ALTER TABLE runs ALTER COLUMN skip_abstract SET DEFAULT TRUE")
        )
