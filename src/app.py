"""FastAPI backend for the campus repair system.

Endpoints: /api/extract, /api/submit, /api/tickets, /api/stats, /api/health,
/api/examples. The single-page frontend is served from web/frontend.
"""
from __future__ import annotations

import json
import os
import threading
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .config import (
    CATEGORIES,
    CATEGORY_NAMES,
    FRONTEND_DIR,
    MAX_LEN,
    MODEL_DIR,
    SEVERITIES,
    SEVERITY_NAMES,
    TICKETS_FILE,
    category_label,
    severity_label,
)
from .inference import RepairExtractor

EXAMPLE_DESCRIPTIONS = [
    "第一食堂一楼洗手池下水道堵了，污水都溢出来了",
    "6号宿舍134室的空调坏了",
    "综合教学楼B区105的窗户关不严，风很大",
    "图书馆二楼阅览室的灯管一闪一闪的",
    "网络实验室的校园网连不上，整个楼层都上不了网",
    "3号宿舍楼210的马桶一直在漏水",
    "第十教学楼201教室的投影仪坏了，下午有课",
    "体育馆二楼的垃圾桶堆满了，有异味",
]


def build_extractor() -> RepairExtractor:
    """Load the trained checkpoint (kept as a function so tests can stub it)."""
    return RepairExtractor.from_pretrained_dir(MODEL_DIR)


class ExtractRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    text: str = Field(min_length=1, max_length=MAX_LEN)


class SubmitRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    text: str = Field(min_length=1, max_length=MAX_LEN)
    location: str = Field(min_length=1, max_length=64)
    facility: str = Field(min_length=1, max_length=64)
    category: str
    severity: str
    reporter: str = Field(default="", max_length=32)
    phone: str = Field(default="", max_length=32)

    @field_validator("category")
    @classmethod
    def _check_category(cls, value: str) -> str:
        normalized = category_label(value)
        if normalized is None:
            raise ValueError("无效的报修分类")
        return normalized

    @field_validator("severity")
    @classmethod
    def _check_severity(cls, value: str) -> str:
        normalized = severity_label(value)
        if normalized is None:
            raise ValueError("无效的紧急程度")
        return normalized


class TicketStore:
    """Thread-safe JSON-backed store; newest tickets first."""

    def __init__(self, path: str | Path = TICKETS_FILE) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self._tickets: list[dict[str, Any]] = self._read()

    def _read(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        if not isinstance(data, list):
            return []
        return [item for item in data if isinstance(item, dict)]

    def _write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(
            json.dumps(self._tickets, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(tmp, self.path)

    def recent(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(item) for item in self._tickets[:limit]]

    def add(self, ticket: dict[str, Any]) -> None:
        with self._lock:
            self._tickets.insert(0, ticket)
            try:
                self._write()
            except Exception:
                self._tickets.pop(0)
                raise

    def stats(self) -> dict[str, Any]:
        with self._lock:
            tickets = list(self._tickets)
        by_category = {name: 0 for name in CATEGORY_NAMES}
        by_severity = {name: 0 for name in SEVERITY_NAMES}
        for ticket in tickets:
            category = category_label(str(ticket.get("category", "")))
            severity = severity_label(str(ticket.get("severity", "")))
            if category is not None:
                by_category[category] += 1
            if severity is not None:
                by_severity[severity] += 1
        return {
            "total": len(tickets),
            "by_category": by_category,
            "by_severity": by_severity,
        }

    def has_id(self, ticket_id: str) -> bool:
        with self._lock:
            return any(item.get("id") == ticket_id for item in self._tickets)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if app.state.extractor is None and app.state.model_error is None:
        try:
            extractor = build_extractor()
            # Warm up the encoder once so the first user request is fast.
            extractor.extract("测试报修")
            app.state.extractor = extractor
        except Exception as exc:  # keep the service alive and report the cause
            app.state.model_error = str(exc)
    yield


def create_app(
    extractor: Any | None = None,
    tickets_file: str | Path | None = None,
) -> FastAPI:
    app = FastAPI(
        title="校园智能报修系统",
        description="基于 BERT 多任务学习的校园后勤智能报修系统",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.extractor = extractor
    app.state.model_error = None
    store = TicketStore(tickets_file or TICKETS_FILE)
    app.state.store = store

    def require_extractor() -> Any:
        current = app.state.extractor
        if current is None:
            raise HTTPException(
                status_code=503,
                detail="模型尚未加载，请先运行 python -m src.train 训练模型后重启服务",
            )
        return current

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model_loaded": app.state.extractor is not None,
            "model_error": app.state.model_error,
        }

    @app.post("/api/extract")
    def extract_info(req: ExtractRequest) -> dict[str, Any]:
        model = require_extractor()
        try:
            return model.extract(req.text)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"识别失败：{exc}") from exc

    @app.post("/api/submit")
    def submit_ticket(req: SubmitRequest) -> dict[str, Any]:
        ticket_id = uuid.uuid4().hex[:8]
        while store.has_id(ticket_id):
            ticket_id = uuid.uuid4().hex[:8]
        ticket = {
            "id": ticket_id,
            "text": req.text,
            "location": req.location,
            "facility": req.facility,
            "category": req.category,
            "severity": req.severity,
            "reporter": req.reporter,
            "phone": req.phone,
            "status": "pending",
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        try:
            store.add(ticket)
        except OSError as exc:
            raise HTTPException(status_code=500, detail=f"工单保存失败：{exc}") from exc
        return {**ticket, "message": "报修提交成功！"}

    @app.get("/api/tickets")
    def get_tickets(
        limit: int = Query(default=20, ge=1, le=100)
    ) -> list[dict[str, Any]]:
        return store.recent(limit)

    @app.get("/api/stats")
    def get_stats() -> dict[str, Any]:
        return store.stats()

    @app.get("/api/examples")
    def get_examples() -> list[str]:
        return list(EXAMPLE_DESCRIPTIONS)

    if FRONTEND_DIR.exists():
        app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")

    return app


app = create_app()
