"""
@author: Ngoc Luong <ngocluongg0101@gmail.com>

Chuẩn bị một lần trước khi phục vụ: kiểm tra Ollama, tải model embedding/reranker, dựng hoặc cập nhật chỉ mục.

    python -m ragbot.prepare

Docker Compose chạy bước này như một dịch vụ riêng (`prepare`) trước khi mở API, để lần đầu trên máy mới (tải
vài GB model, dựng chỉ mục hàng chục phút trên CPU) có log rõ ràng thay vì để cổng API đóng một cách im lặng.
Chạy lại thì gần như tức thì: model đã nằm trong cache, file không đổi không bị embed lại.
"""

import argparse
import logging
import sys
from collections.abc import Callable, Sequence
from typing import Any

from pydantic import ValidationError

from ragbot.cli import configure_logging
from ragbot.config import Settings, get_settings, parse_overrides
from ragbot.errors import RagError
from ragbot.indexing import load_or_build_index
from ragbot.pipeline import check_ollama
from ragbot.rerank import CrossEncoderReranker
from ragbot.vectorstore import all_chunks

logger = logging.getLogger(__name__)


def prepare(
    settings: Settings,
    *,
    embeddings: Any = None,
    client: Any = None,
    reranker_factory: Callable[[str, str], Any] = CrossEncoderReranker,
) -> int:
    """Chạy các bước chuẩn bị, trả về số chunk trong chỉ mục. Ném `RagError` nếu thiếu Ollama/model/PDF."""
    check_ollama(settings)
    store = load_or_build_index(settings, embeddings=embeddings, client=client)
    if settings.rerank_model:
        # Chỉ để model được tải về cache; không dùng đối tượng này.
        reranker_factory(settings.rerank_model, settings.rerank_device)
    return len(all_chunks(store))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tải model và dựng chỉ mục trước khi chạy API")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)
    try:
        settings = Settings(**parse_overrides(args.overrides)) if args.overrides else get_settings()
    except ValidationError as exc:
        print(f"Cấu hình không hợp lệ:\n{exc}", file=sys.stderr)
        return 2
    configure_logging(settings.log_level)
    try:
        chunks = prepare(settings)
    except RagError as exc:
        print(f"Lỗi: {exc}", file=sys.stderr)
        return 1
    print(f"Sẵn sàng: chỉ mục có {chunks} chunk, model LLM '{settings.llm_model}' đã có trong Ollama.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
