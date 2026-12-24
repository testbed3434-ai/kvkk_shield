from collections.abc import Mapping
from threading import Lock

from ._kvkk_shield import (
    KvkkShield,
    llm_icin_anonimlestir as _rust_llm_anonimlestir,
    llm_cevabini_coz as _rust_llm_cevabini_coz,
    musteri_cikisi_maskele as _rust_musteri_maskele,
    musteri_tanimla,
    oturumu_temizle,
    tanimli_isimleri_temizle,
)

_GLOBAL_NER_SHIELD = None
_NER_INIT_LOCK = Lock()
_NER_INFERENCE_LOCK = Lock()


def _get_ner_shield(model_repo: str = "akdeniz27/bert-base-turkish-cased-ner-quantized") -> KvkkShield:
    global _GLOBAL_NER_SHIELD
    with _NER_INIT_LOCK:
        if _GLOBAL_NER_SHIELD is None:
            _GLOBAL_NER_SHIELD = KvkkShield(enable_ner=True, model_repo=model_repo)
        return _GLOBAL_NER_SHIELD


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


def llm_icin_anonimlestir(tenant_id: str, session_id: str, metin: str, enable_ner: bool = False, model_repo: str = "akdeniz27/bert-base-turkish-cased-ner-quantized") -> tuple[str, dict[str, str]]:
    """Anonim metni ve yalnızca bu çağrıya ait NER haritasını döndürür."""
    if not enable_ner:
        return _rust_llm_anonimlestir(tenant_id, session_id, metin), {}

    shield = _get_ner_shield(model_repo)
    with _NER_INFERENCE_LOCK:
        ner_anonim, ner_harita = shield.anonymize(metin)
    anonim_metin = _rust_llm_anonimlestir(tenant_id, session_id, ner_anonim)
    return anonim_metin, ner_harita
def llm_cevabini_coz(tenant_id: str, session_id: str, yanit: str, ner_harita: Mapping[str, str]) -> str:
    """Rust oturumunu ve yalnızca bu isteğe ait NER haritasını kullanarak çözer."""
    if not isinstance(ner_harita, Mapping):
        raise TypeError("ner_harita bir Mapping olmalıdır.")
    if any(not isinstance(k, str) or not isinstance(v, str) for k, v in ner_harita.items()):
        raise TypeError("NER haritasındaki anahtarlar ve değerler metin olmalıdır.")
    cozulmus = _rust_llm_cevabini_coz(tenant_id, session_id, yanit)
    for yer_tutucu, gercek_deger in ner_harita.items():
        cozulmus = cozulmus.replace(yer_tutucu, gercek_deger)
    return cozulmus
def musteri_cikisi_maskele(tenant_id: str, metin: str, enable_ner: bool = False, model_repo: str = "akdeniz27/bert-base-turkish-cased-ner-quantized") -> str:
    """Müşteri çıkışını tenant kapsamındaki kurallarla maskeler."""
    if not enable_ner:
        return _rust_musteri_maskele(tenant_id, metin)

    shield = _get_ner_shield(model_repo)
    with _NER_INFERENCE_LOCK:
        ner_anonim, ner_harita = shield.anonymize(metin)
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
