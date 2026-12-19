from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class FakeExtractor:
    """Deterministic stand-in for the BERT model in API tests."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def extract(self, text: str) -> dict:
        self.calls.append(text)
        return {
            "text": text,
            "location": "第一食堂一楼",
            "facility": "下水道",
            "location_confidence": 0.97,
            "facility_confidence": 0.96,
            "category": "水管维修",
            "category_key": "plumbing",
            "category_confidence": 0.99,
            "category_top3": [
                {"key": "plumbing", "label": "水管维修", "confidence": 0.99},
                {"key": "cleaning", "label": "保洁卫生", "confidence": 0.005},
                {"key": "hvac", "label": "暖通维修", "confidence": 0.005},
            ],
            "all_categories": [
                {"key": "plumbing", "label": "水管维修", "confidence": 0.99},
                {"key": "cleaning", "label": "保洁卫生", "confidence": 0.005},
                {"key": "hvac", "label": "暖通维修", "confidence": 0.005},
                {"key": "electrical", "label": "电力维修", "confidence": 0.0},
                {"key": "carpentry", "label": "木工维修", "confidence": 0.0},
                {"key": "elevator", "label": "电梯维修", "confidence": 0.0},
                {"key": "network", "label": "网络维修", "confidence": 0.0},
                {"key": "other", "label": "其他报修", "confidence": 0.0},
            ],
            "severity": "普通",
            "severity_key": "normal",
            "severity_confidence": 0.9,
            "severity_top3": [
                {"key": "normal", "label": "普通", "confidence": 0.9},
                {"key": "urgent", "label": "紧急", "confidence": 0.07},
                {"key": "low", "label": "不急", "confidence": 0.03},
            ],
            "all_severities": [
                {"key": "normal", "label": "普通", "confidence": 0.9},
                {"key": "urgent", "label": "紧急", "confidence": 0.07},
                {"key": "low", "label": "不急", "confidence": 0.03},
            ],
            "entities": [
                {"type": "LOC", "text": "第一食堂一楼", "start": 0, "end": 6, "confidence": 0.97},
                {"type": "FAC", "text": "下水道", "start": 9, "end": 12, "confidence": 0.96},
            ],
        }


@pytest.fixture
def fake_extractor() -> FakeExtractor:
    return FakeExtractor()


@pytest.fixture
def client(tmp_path, fake_extractor):
    from fastapi.testclient import TestClient

    from src.app import create_app

    app = create_app(extractor=fake_extractor, tickets_file=tmp_path / "tickets.json")
    with TestClient(app) as test_client:
        yield test_client
