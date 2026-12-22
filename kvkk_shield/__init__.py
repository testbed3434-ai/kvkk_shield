from ._kvkk_shield import (
    KvkkShield,
    llm_icin_anonimlestir as _rust_llm_anonimlestir,
    llm_cevabini_coz as _rust_llm_cevabini_coz,
    musteri_cikisi_maskele as _rust_musteri_maskele,
)

_GLOBAL_NER_SHIELD = None
_SON_NER_HARITA = {}


def _get_ner_shield(model_repo: str = "akdeniz27/bert-base-turkish-cased-ner-quantized") -> KvkkShield:
    global _GLOBAL_NER_SHIELD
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


def llm_icin_anonimlestir(
    metin: str,
    enable_ner: bool = False,
    model_repo: str = "akdeniz27/bert-base-turkish-cased-ner-quantized",
):
    """
    Dış LLM API trafiği için çift yönlü anonimleştirme yapar.
    """
    global _SON_NER_HARITA
    if not enable_ner:
        _SON_NER_HARITA = {}
        return _rust_llm_anonimlestir(metin)

    shield = _get_ner_shield(model_repo)
    ner_anonim, ner_harita = shield.anonymize(metin)
    _SON_NER_HARITA = ner_harita
    return _rust_llm_anonimlestir(ner_anonim)


def llm_cevabini_coz(yanit: str, ek_harita: dict | None = None) -> str:
    """
    Dış LLM'den dönen yanıtı hem Rust çekirdeğindeki hem de AI NER haritasındaki gerçek verilerle geri çözer.
    """
    cozulmus = _rust_llm_cevabini_coz(yanit)
    aktif_harita = ek_harita if ek_harita is not None else _SON_NER_HARITA

    for yer_tutucu, gercek_deger in aktif_harita.items():
        cozulmus = cozulmus.replace(yer_tutucu, gercek_deger)

    return cozulmus


def musteri_cikisi_maskele(
    metin: str,
    enable_ner: bool = False,
    model_repo: str = "akdeniz27/bert-base-turkish-cased-ner-quantized",
) -> str:
    """
    WhatsApp / Telegram / Müşteri çıkışı için tek yönlü kısmi maskeleme yapar.
    """
    if not enable_ner:
        return _rust_musteri_maskele(metin)

    shield = _get_ner_shield(model_repo)
    ner_anonim, ner_harita = shield.anonymize(metin)

    maskeli_metin = ner_anonim
    for yer_tutucu, gercek_deger in ner_harita.items():
        maskeli_metin = maskeli_metin.replace(yer_tutucu, _kismi_maskele(gercek_deger))

    return _rust_musteri_maskele(maskeli_metin)


__all__ = [
    "KvkkShield",
    "llm_icin_anonimlestir",
    "llm_cevabini_coz",
    "musteri_cikisi_maskele",
]
