from collections.abc import Mapping
from threading import Lock

from ._kvkk_shield import (
    KvkkShield as _RustKvkkShield,
    llm_icin_anonimlestir as _rust_llm_anonimlestir,
    llm_cevabini_coz as _rust_llm_cevabini_coz,
    musteri_cikisi_maskele as _rust_musteri_maskele,
    musteri_tanimla,
    oturumu_temizle,
    tanimli_isimleri_temizle,
)
from .ner_process import NerWorker

_DEFAULT_MODEL_REPO = "akdeniz27/bert-base-turkish-cased-ner-quantized"
_GLOBAL_NER_SHIELDS: dict[str, NerWorker] = {}
_NER_INIT_LOCK = Lock()


def _get_ner_shield(model_repo: str = _DEFAULT_MODEL_REPO) -> NerWorker:
    with _NER_INIT_LOCK:
        worker = _GLOBAL_NER_SHIELDS.get(model_repo)
        if worker is None:
            # The native ONNX runtime runs in a child process. A SIGSEGV there
            # cannot terminate the API process; this call raises and fails closed.
            worker = NerWorker(model_repo)
            _GLOBAL_NER_SHIELDS[model_repo] = worker
        return worker


def _kismi_maskele(metin: str) -> str:
    kelimeler = metin.split()
    maskeli = []
    for k in kelimeler:
        if len(k) > 2:
            maskeli.append(k[0] + "*" * (len(k) - 1))
        elif len(k) == 2:
            maskeli.append(k[0] + "*")
        else:
            maskeli.append("*")
    return " ".join(maskeli)


class KvkkShield:
    """Public compatibility wrapper; regex masking remains in the Rust core."""

    def __init__(self, enable_ner: bool = False, model_repo: str = _DEFAULT_MODEL_REPO):
        self._rust = _RustKvkkShield(enable_ner=False, model_repo=model_repo)
        self._ner = _get_ner_shield(model_repo) if enable_ner else None

    def anonymize(self, text: str) -> tuple[str, dict[str, str]]:
        if self._ner is None:
            return self._rust.anonymize(text)
        ner_masked, ner_mapping = self._ner.anonymize(text)
        regex_masked, regex_mapping = self._rust.anonymize(ner_masked)
        return regex_masked, {**ner_mapping, **regex_mapping}

    def deanonymize(self, text: str, mapping: Mapping[str, str]) -> str:
        if not isinstance(mapping, Mapping):
            raise TypeError("mapping bir Mapping olmalıdır.")
        return self._rust.deanonymize(text, dict(mapping))


def llm_icin_anonimlestir(
    tenant_id: str,
    session_id: str,
    metin: str,
    enable_ner: bool = False,
    model_repo: str = _DEFAULT_MODEL_REPO,
) -> tuple[str, dict[str, str]]:
    """Return masked text and the request-local NER restoration map.

    If the NER worker fails, the exception is deliberately propagated. Callers
    must not send the original text to an external LLM after an NER failure.
    """
    if not enable_ner:
        return _rust_llm_anonimlestir(tenant_id, session_id, metin), {}

    ner_anonim, ner_harita = _get_ner_shield(model_repo).anonymize(metin)
    anonim_metin = _rust_llm_anonimlestir(tenant_id, session_id, ner_anonim)
    return anonim_metin, ner_harita


def llm_cevabini_coz(tenant_id: str, session_id: str, yanit: str, ner_harita: Mapping[str, str]) -> str:
    """Restore the Rust session map and this request's NER map."""
    if not isinstance(ner_harita, Mapping):
        raise TypeError("ner_harita bir Mapping olmalıdır.")
    if any(not isinstance(k, str) or not isinstance(v, str) for k, v in ner_harita.items()):
        raise TypeError("NER haritasındaki anahtarlar ve değerler metin olmalıdır.")
    cozulmus = _rust_llm_cevabini_coz(tenant_id, session_id, yanit)
    for yer_tutucu, gercek_deger in ner_harita.items():
        cozulmus = cozulmus.replace(yer_tutucu, gercek_deger)
    return cozulmus


def musteri_cikisi_maskele(
    tenant_id: str,
    metin: str,
    enable_ner: bool = False,
    model_repo: str = _DEFAULT_MODEL_REPO,
) -> str:
    """Mask customer-facing output; NER errors propagate instead of failing open."""
    if not enable_ner:
        return _rust_musteri_maskele(tenant_id, metin)

    ner_anonim, ner_harita = _get_ner_shield(model_repo).anonymize(metin)
    maskeli_metin = ner_anonim
    for yer_tutucu, gercek_deger in ner_harita.items():
        maskeli_metin = maskeli_metin.replace(yer_tutucu, _kismi_maskele(gercek_deger))
    return _rust_musteri_maskele(tenant_id, maskeli_metin)


__all__ = [
    "KvkkShield",
    "llm_icin_anonimlestir",
    "llm_cevabini_coz",
    "musteri_cikisi_maskele",
    "musteri_tanimla",
    "oturumu_temizle",
    "tanimli_isimleri_temizle",
]
