"""Python ONNX Runtime backend for optional Turkish NER.

This module is intentionally loaded in a worker process (ner_worker.py), not
inside the FastAPI/application process. A native runtime crash must not bring
its caller down; the caller treats worker failure as a hard error.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable

DEFAULT_MODEL_REPO = "akdeniz27/bert-base-turkish-cased-ner-quantized"
DEFAULT_LABELS = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"]
MAX_SEQUENCE_LENGTH = 512
OVERFLOW_STRIDE = 64


def _load_labels(config_path: str | None) -> list[str]:
    if config_path:
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            raw = cfg.get("id2label") or {}
            if isinstance(raw, dict) and raw:
                labels = [raw.get(str(i), raw.get(i)) for i in range(len(raw))]
                if all(isinstance(x, str) for x in labels):
                    return labels
        except (OSError, ValueError, TypeError):
            pass
    return list(DEFAULT_LABELS)


def entities_to_mask(text: str, entities: Iterable[tuple[int, int, str]]) -> tuple[str, dict[str, str]]:
    """Replace valid character-offset entities from right to left."""
    selected: list[tuple[int, int, str]] = []
    for item in entities:
        try:
            start, end, label = int(item[0]), int(item[1]), str(item[2])
        except (TypeError, ValueError, IndexError):
            continue
        if 0 <= start < end <= len(text) and label in {"KISI", "KURUM", "KONUM"}:
            selected.append((start, end, label))

    selected.sort(key=lambda x: (x[0], x[1]))
    non_overlapping: list[tuple[int, int, str]] = []
    last_end = -1
    for start, end, label in selected:
        if start < last_end:
            continue
        non_overlapping.append((start, end, label))
        last_end = end

    counters: dict[str, int] = {}
    mapping: dict[str, str] = {}
    masked = text
    replacements: list[tuple[int, int, str]] = []
    for start, end, label in non_overlapping:
        counters[label] = counters.get(label, 0) + 1
        placeholder = f"[NER_{label}_{counters[label]}]"
        mapping[placeholder] = text[start:end]
        replacements.append((start, end, placeholder))

    for start, end, placeholder in reversed(replacements):
        masked = masked[:start] + placeholder + masked[end:]
    return masked, mapping


class OnnxNerEngine:
    """CPU-only Turkish NER inference using the official Python ONNX Runtime."""

    def __init__(self, model_repo: str = DEFAULT_MODEL_REPO):
        try:
            import numpy as np
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download
            from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors
        except ImportError as exc:
            raise RuntimeError(
                "NER bağımlılıkları eksik. kvkk-shield 0.3.1 paketinin bağımlılıklarını kurun."
            ) from exc

        self._np = np
        self._model_repo = model_repo

        try:
            model_path = hf_hub_download(model_repo, "model_quantized.onnx")
        except Exception as quantized_error:
            try:
                model_path = hf_hub_download(model_repo, "model.onnx")
            except Exception as model_error:
                raise RuntimeError(
                    "NER ONNX modeli indirilemedi veya önbellekte bulunamadı: "
                    f"{type(model_error).__name__}: {model_error}"
                ) from quantized_error

        config_path = None
        try:
            config_path = hf_hub_download(model_repo, "config.json")
        except Exception:
            pass

        try:
            tokenizer_path = hf_hub_download(model_repo, "tokenizer.json")
            tokenizer = Tokenizer.from_file(tokenizer_path)
        except Exception:
            vocab_path = hf_hub_download(model_repo, "vocab.txt")
            wordpiece = models.WordPiece.from_file(vocab_path, unk_token="[UNK]")
            tokenizer = Tokenizer(wordpiece)
            tokenizer.normalizer = normalizers.BertNormalizer(
                clean_text=False,
                handle_chinese_chars=False,
                strip_accents=False,
                lowercase=False,
            )
            tokenizer.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
            tokenizer.post_processor = processors.BertProcessing(
                ("[SEP]", 3), ("[CLS]", 2)
            )

        tokenizer.enable_truncation(
            max_length=MAX_SEQUENCE_LENGTH,
            stride=OVERFLOW_STRIDE,
        )
        self._tokenizer = tokenizer
        self._labels = _load_labels(config_path)

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        # Conservative graph optimization for broad ARM64 CPU compatibility.
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        options.enable_mem_pattern = False

        try:
            self._session = ort.InferenceSession(
                str(Path(model_path)),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
        except Exception as exc:
            raise RuntimeError(
                f"ONNX NER oturumu açılamadı: {type(exc).__name__}: {exc}"
            ) from exc

        model_inputs = {item.name for item in self._session.get_inputs()}
        required = {"input_ids", "attention_mask"}
        if not required.issubset(model_inputs):
            raise RuntimeError(
                "ONNX modelinde beklenen girişler yok. Bulunan girişler: "
                + ", ".join(sorted(model_inputs))
            )
        self._input_names = model_inputs
        output_names = [item.name for item in self._session.get_outputs()]
        self._output_name = next(
            (name for name in output_names if "logit" in name.lower()),
            output_names[0] if output_names else None,
        )
        if self._output_name is None:
            raise RuntimeError("ONNX modelinde çıktı bulunamadı.")

    @staticmethod
    def _mapped_label(label: str) -> str:
        entity_type = label[2:] if label.startswith(("B-", "I-")) else ""
        return {"PER": "KISI", "ORG": "KURUM", "LOC": "KONUM"}.get(entity_type, "")

    def detect_entities(self, text: str) -> list[tuple[int, int, str]]:
        if not isinstance(text, str):
            raise TypeError("NER girdisi metin olmalıdır.")
        if not text:
            return []

        np = self._np
        encoded = self._tokenizer.encode(text, add_special_tokens=True)
        encodings = [encoded, *getattr(encoded, "overflowing", [])]
        found: list[tuple[int, int, str]] = []

        for chunk in encodings:
            ids = np.asarray([chunk.ids], dtype=np.int64)
            attention = np.asarray([chunk.attention_mask], dtype=np.int64)
            type_ids = np.asarray([chunk.type_ids], dtype=np.int64)
            feed: dict[str, object] = {
                "input_ids": ids,
                "attention_mask": attention,
                "token_type_ids": type_ids,
            }
            feed = {name: value for name, value in feed.items() if name in self._input_names}
            logits = self._session.run([self._output_name], feed)[0]
            if getattr(logits, "ndim", 0) != 3:
                raise RuntimeError("NER modelinin logits çıktısı beklenen [1, sıra, etiket] biçiminde değil.")

            offsets = chunk.offsets
            token_count = min(len(offsets), int(logits.shape[1]))
            raw_entities: list[tuple[int, int, str]] = []
            current_start: int | None = None
            current_end = 0
            current_label = ""

            for i in range(token_count):
                start, end = offsets[i]
                if start == end:
                    continue
                label_index = int(np.argmax(logits[0, i, :]))
                label = self._labels[label_index] if label_index < len(self._labels) else "O"
                mapped = self._mapped_label(label)

                if label.startswith("B-") and mapped:
                    gap = start - current_end
                    if current_start is not None and current_label == mapped and gap in (0, 1):
                        current_end = end
                    else:
                        if current_start is not None:
                            raw_entities.append((current_start, current_end, current_label))
                        current_start, current_end, current_label = start, end, mapped
                elif label.startswith("I-") and mapped and current_start is not None and current_label == mapped:
                    current_end = end
                else:
                    if current_start is not None:
                        raw_entities.append((current_start, current_end, current_label))
                        current_start, current_end, current_label = None, 0, ""

            if current_start is not None:
                raw_entities.append((current_start, current_end, current_label))
            found.extend(raw_entities)

        # Overflow windows overlap; remove duplicate/overlapping spans safely.
        found.sort(key=lambda item: (item[0], item[1]))
        deduped: list[tuple[int, int, str]] = []
        for entity in found:
            if deduped and entity == deduped[-1]:
                continue
            if deduped and entity[0] < deduped[-1][1]:
                previous = deduped[-1]
                if entity[2] == previous[2] and entity[1] > previous[1]:
                    deduped[-1] = (previous[0], entity[1], previous[2])
                continue
            deduped.append(entity)
        return deduped

    def anonymize(self, text: str) -> tuple[str, dict[str, str]]:
        return entities_to_mask(text, self.detect_entities(text))
