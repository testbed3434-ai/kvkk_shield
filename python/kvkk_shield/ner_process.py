"""Thread-safe client for the isolated NER worker process."""

from __future__ import annotations

import atexit
import json
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any


def _worker_package_root() -> str:
    """Return the directory that contains the ``kvkk_shield`` package.

    This is derived from this module's actual loaded location, so it works for
    both source-tree (``python/kvkk_shield``) and installed-wheel layouts.
    """
    return str(Path(__file__).resolve().parent.parent)


def _worker_environment() -> dict[str, str]:
    """Build a child environment that can always import this package.

    Do not rely on the caller's current directory or on PYTHONPATH being
    propagated by a launcher (PowerShell, service manager, Docker, etc.).
    Put the exact package root first so the worker uses the same version as
    the parent process, not an older site-packages copy.
    """
    env = os.environ.copy()
    package_root = _worker_package_root()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = package_root + (os.pathsep + existing if existing else "")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


class NerWorker:
    def __init__(self, model_repo: str, startup_timeout: float = 240.0, request_timeout: float = 90.0):
        self.model_repo = model_repo
        self.startup_timeout = startup_timeout
        self.request_timeout = request_timeout
        self._lock = threading.Lock()
        self._responses: queue.Queue[str | None] = queue.Queue()
        env = _worker_environment()
        self._process = subprocess.Popen(
            [sys.executable, "-X", "utf8", "-u", "-m", "kvkk_shield.ner_worker", model_repo],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            encoding="utf-8",
            bufsize=1,
            env=env,
        )
        self._reader = threading.Thread(target=self._read_stdout, name="kvkk-ner-reader", daemon=True)
        self._reader.start()
        try:
            ready_line = self._responses.get(timeout=self.startup_timeout)
        except queue.Empty as exc:
            self.close()
            raise RuntimeError("NER worker başlatma zaman aşımına uğradı.") from exc

        if ready_line is None:
            return_code = self._process.poll()
            self.close()
            raise RuntimeError(
                f"NER worker model yüklerken kapandı (return code: {return_code}). "
                "Ana uygulama süreci korunmuştur."
            )
        try:
            ready = json.loads(ready_line)
        except json.JSONDecodeError as exc:
            self.close()
            raise RuntimeError("NER worker geçersiz başlangıç yanıtı verdi.") from exc
        if not ready.get("ready"):
            error = ready.get("error", "bilinmeyen NER başlatma hatası")
            self.close()
            raise RuntimeError(f"NER worker başlatılamadı: {error}")
        atexit.register(self.close)

    def _read_stdout(self) -> None:
        stream = self._process.stdout
        if stream is None:
            self._responses.put(None)
            return
        try:
            for line in stream:
                self._responses.put(line.rstrip("\r\n"))
        finally:
            self._responses.put(None)

    def detect_entities(self, text: str) -> list[tuple[int, int, str]]:
        if not isinstance(text, str):
            raise TypeError("NER girdisi metin olmalıdır.")
        with self._lock:
            if self._process.poll() is not None:
                raise RuntimeError(
                    f"NER worker çalışmıyor (return code: {self._process.returncode}); güvenli aktarım için NER isteği durduruldu."
                )
            if self._process.stdin is None:
                raise RuntimeError("NER worker giriş kanalı kapalı.")
            try:
                self._process.stdin.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
                self._process.stdin.flush()
            except (BrokenPipeError, OSError) as exc:
                raise RuntimeError("NER worker bağlantısı koptu; istek güvenli biçimde durduruldu.") from exc

            try:
                line = self._responses.get(timeout=self.request_timeout)
            except queue.Empty as exc:
                self.close()
                raise RuntimeError("NER worker yanıt zaman aşımına uğradı; istek güvenli biçimde durduruldu.") from exc
            if line is None:
                raise RuntimeError(
                    f"NER worker inference sırasında kapandı (return code: {self._process.poll()}); istek güvenli biçimde durduruldu."
                )
            try:
                response: dict[str, Any] = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError("NER worker geçersiz yanıt verdi.") from exc
            if not response.get("ok"):
                raise RuntimeError(f"NER inference başarısız: {response.get('error', 'bilinmeyen hata')}")
            return [(int(s), int(e), str(label)) for s, e, label in response.get("entities", [])]

    def anonymize(self, text: str) -> tuple[str, dict[str, str]]:
        from .ner_backend import entities_to_mask
        return entities_to_mask(text, self.detect_entities(text))

    def close(self) -> None:
        proc = getattr(self, "_process", None)
        if proc is None or proc.poll() is not None:
            return
        try:
            if proc.stdin:
                proc.stdin.close()
            proc.terminate()
            proc.wait(timeout=3)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
