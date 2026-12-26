"""Isolated worker: native ONNX crashes here cannot terminate the host app."""

from __future__ import annotations

import json
import sys

from .ner_backend import DEFAULT_MODEL_REPO, OnnxNerEngine


def _encode_output_line(payload: dict) -> bytes:
    """Encode one protocol response as UTF-8 bytes, independent of locale."""
    return (json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")


def _decode_input_line(raw_line: bytes | str) -> str:
    """Decode worker requests as UTF-8 even on Windows code-page defaults."""
    if isinstance(raw_line, bytes):
        return raw_line.decode("utf-8", errors="strict")
    # Useful for tests/embedding; production reads from sys.stdin.buffer.
    return raw_line


def _iter_input_lines(stream=None):
    """Yield decoded UTF-8 request lines from a binary stream."""
    if stream is None:
        stream = getattr(sys.stdin, "buffer", sys.stdin)
    for raw_line in stream:
        yield _decode_input_line(raw_line)


def _write(payload: dict) -> None:
    data = _encode_output_line(payload)
    stream = getattr(sys.stdout, "buffer", None)
    if stream is not None:
        stream.write(data)
        stream.flush()
    else:
        # Fallback for StringIO-based embedding/tests.
        sys.stdout.write(data.decode("utf-8"))
        sys.stdout.flush()


def main() -> int:
    model_repo = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_MODEL_REPO
    try:
        engine = OnnxNerEngine(model_repo)
    except BaseException as exc:
        _write({"ready": False, "error": f"{type(exc).__name__}: {str(exc)[:1200]}"})
        return 2

    _write({"ready": True})
    for line in _iter_input_lines():
        try:
            request = json.loads(line)
            text = request.get("text")
            if not isinstance(text, str):
                raise TypeError("text alanı metin olmalıdır.")
            entities = engine.detect_entities(text)
            _write({"ok": True, "entities": entities})
        except BaseException as exc:
            _write({"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:1200]}"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
