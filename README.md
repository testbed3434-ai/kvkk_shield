# kvkk-shield

KVKK ve GDPR uyumlu, Rust çekirdekli yüksek performanslı veri anonimleştirme ve maskeleme kütüphanesi.

## Kurulum
```bash
pip install kvkk-shield
```

## Kullanım
```python
import kvkk_shield

# 1. Dış LLM API trafiği için çift yönlü anonimleştirme
anonim = kvkk_shield.llm_icin_anonimlestir("Ahmet Yılmaz, TCKN: 12345678950")
cevap = kvkk_shield.llm_cevabini_coz("Merhaba [KISI_1], TCKN [TCKN_1] onaylandı.")

# 2. Müşteri / WhatsApp / Telegram çıkış maskeleme
maskeli = kvkk_shield.musteri_cikisi_maskele("Ahmet Yılmaz, Tel: 05321234567")
```
