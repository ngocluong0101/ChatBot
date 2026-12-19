"""
@author: Ngoc Luong <ngocluongg0101@gmail.com>
"""

from pathlib import Path

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from qdrant_client import QdrantClient

from ragbot import prepare as prepare_module
from ragbot.config import Settings
from ragbot.errors import LLMUnavailableError, NoDocumentsError
from tests.pdf_factory import build_pdf


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    docs = tmp_path / "docs"
    docs.mkdir()
    lines = [f"Quy dinh so {i} ve nghi phep nam cua nguoi lao dong trong doanh nghiep." for i in range(1, 9)]
    (docs / "a.pdf").write_bytes(build_pdf([[("text", 50, 800 - 14 * i, t) for i, t in enumerate(lines)]]))
    return Settings(
        docs_dir=docs,
        index_dir=tmp_path / "index",
        sources_file=tmp_path / "SOURCES.md",
        chunking="fixed",
        chunk_size=200,
        chunk_overlap=20,
        vector_store="qdrant",
        qdrant_url=":memory:",
        rerank_model="fake-reranker",
    )


@pytest.fixture(autouse=True)
def ollama_ok(monkeypatch):
    monkeypatch.setattr(prepare_module, "check_ollama", lambda settings: None)


def run(settings: Settings, loaded: list[str]) -> int:
    return prepare_module.prepare(
        settings,
        embeddings=DeterministicFakeEmbedding(size=16),
        client=QdrantClient(":memory:"),
        reranker_factory=lambda name, device: loaded.append(name),
    )


def test_prepare_builds_index_and_loads_reranker(settings):
    loaded: list[str] = []
    assert run(settings, loaded) > 0
    assert loaded == ["fake-reranker"]


def test_prepare_skips_reranker_when_disabled(settings):
    loaded: list[str] = []
    run(settings.model_copy(update={"rerank_model": ""}), loaded)
    assert loaded == []


def test_prepare_fails_clearly_without_documents(settings):
    (settings.docs_dir / "a.pdf").unlink()
    with pytest.raises(NoDocumentsError):
        run(settings, [])


def test_prepare_fails_before_indexing_when_ollama_is_missing(settings, monkeypatch):
    def missing(_settings):
        raise LLMUnavailableError("Ollama chưa có model")

    monkeypatch.setattr(prepare_module, "check_ollama", missing)
    with pytest.raises(LLMUnavailableError):
        run(settings, [])


def test_main_returns_exit_codes(settings, monkeypatch, capsys):
    monkeypatch.setattr(prepare_module, "get_settings", lambda: settings)
    monkeypatch.setattr(prepare_module, "prepare", lambda s: 7)
    assert prepare_module.main([]) == 0
    assert "7 chunk" in capsys.readouterr().out

    def fail(_settings):
        raise NoDocumentsError("Không có file PDF nào")

    monkeypatch.setattr(prepare_module, "prepare", fail)
    assert prepare_module.main([]) == 1
    assert "Không có file PDF nào" in capsys.readouterr().err
