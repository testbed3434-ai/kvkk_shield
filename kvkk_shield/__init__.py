from ._kvkk_shield import (
    KvkkShield,
    llm_icin_anonimlestir as _rust_llm_anonimlestir,
    llm_cevabini_coz,
    musteri_cikisi_maskele as _rust_musteri_maskele,
)

# Modeli her çağrıda yeniden yüklememek için global tekil (singleton) önbellek
_GLOBAL_NER_SHIELD = None


def _get_ner_shield(model_repo: str = "akdeniz27/bert-base-turkish-cased-ner-quantized") -> KvkkShield:
    global _GLOBAL_NER_SHIELD
    if _GLOBAL_NER_SHIELD is None:
        _GLOBAL_NER_SHIELD = KvkkShield(enable_ner=True, model_repo=model_repo)
    return _GLOBAL_NER_SHIELD


def _kismi_maskele(metin: str) -> str:
    """NER ile yakalanan isim/kurumları müşteri çıkışı için yıldızlı (A**** Y*****) hale getirir."""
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
    enable_ner=True verildiğinde Rust ONNX NER motoru ile isim, kurum ve konumları da yakalar.
    """
    if not enable_ner:
        return _rust_llm_anonimlestir(metin)

    shield = _get_ner_shield(model_repo)
    # 1. Önce AI NER ile isim, kurum ve konumları yer tutucuya çevir
    ner_anonim, ner_harita = shield.anonymize(metin)
    # 2. Ardından mevcut Rust regex/KVKK Madde 6 kurallarını uygula
    sonuc = _rust_llm_anonimlestir(ner_anonim)

    # Mevcut Rust fonksiyonunun dönüş tipine (tuple veya dict/nesne) göre haritayı birleştir
    if isinstance(sonuc, tuple) and len(sonuc) == 2:
        final_metin, regex_harita = sonuc
        if isinstance(regex_harita, dict):
            birlesik_harita = {**ner_harita, **regex_harita}
            return final_metin, birlesik_harita
    return sonuc


def musteri_cikisi_maskele(
    metin: str,
    enable_ner: bool = False,
    model_repo: str = "akdeniz27/bert-base-turkish-cased-ner-quantized",
) -> str:
    """
    WhatsApp / Telegram / Müşteri çıkışı için tek yönlü kısmi maskeleme yapar.
    enable_ner=True verildiğinde yakalanan kişi/kurum adlarını 'A**** Y*****' şeklinde gizler.
    """
    if not enable_ner:
        return _rust_musteri_maskele(metin)

    shield = _get_ner_shield(model_repo)
    ner_anonim, ner_harita = shield.anonymize(metin)

    # Yer tutucuları kısmi yıldızlı maskeye çevir
    maskeli_metin = ner_anonim
    for yer_tutucu, gercek_deger in ner_harita.items():
        maskeli_metin = maskeli_metin.replace(yer_tutucu, _kismi_maskele(gercek_deger))

    # Kalan TCKN, IBAN, telefon ve KVKK Madde 6 verilerini Rust motoruyla maskele
    return _rust_musteri_maskele(maskeli_metin)


__all__ = [
    "KvkkShield",
    "llm_icin_anonimlestir",
    "llm_cevabini_coz",
    "musteri_cikisi_maskele",
]
