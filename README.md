# kvkk-shield

**KVKK ve GDPR uyumlu, Rust çekirdekli ve yerleşik ONNX Runtime NER destekli yüksek performanslı veri anonimleştirme ve maskeleme kütüphanesi.**

Dış LLM API'lerine (OpenAI, DeepSeek, Groq, Gemini vb.) ve mesajlaşma botlarına (WhatsApp, Telegram) giden hassas müşteri verilerini milisaniye altı hızda korur.

## Öne Çıkan Özellikler
* **Rust + PyO3 Çekirdek:** Yüksek trafikli webhook ve ajan akışlarını bloklamadan milisaniye altı hızda çalışır.
* **Yerleşik ONNX NER Motoru (`ort`):** Python'da PyTorch/Transformers bağımlılığı olmadan doğrudan Rust içinde Türkçe kişi (`[KISI]`), kurum (`[KURUM]`) ve konum (`[KONUM]`) tespiti yapar.
* **Çift Yönlü Anonimleştirme:** LLM'e giden veriyi yer tutuculara çevirir, LLM yanıtını tekrar orijinal veriye geri döndürür.
* **KVKK Madde 6 Uyumu:** TCKN, IBAN, telefon, kredi kartı, yabancı kimlik/pasaport ve özel nitelikli kişisel verileri yakalar.

## Kurulum

```bash
pip install kvkk-shield
```

## Kullanım

### 1. Hızlı Mod (Sadece Regex + KVKK Madde 6 Sözlüğü)
```python
import kvkk_shield

# Dış LLM API trafiği için çift yönlü anonimleştirme
anonim = kvkk_shield.llm_icin_anonimlestir("TCKN: 12345678950, IBAN: TR330006100519786457841326")
cevap = kvkk_shield.llm_cevabini_coz("Sayın müşterimiz, [TCKN_1] numaralı kaydınız onaylandı.")

# Müşteri / WhatsApp / Telegram çıkış maskeleme
maskeli = kvkk_shield.musteri_cikisi_maskele("Tel: 05321234567, TCKN: 12345678950")
```

### 2. Yapay Zeka NER Modu (`enable_ner=True`)
*(İlk çalışmada Türkçe quantized ONNX NER modelini otomatik olarak önbelleğe indirir.)*

```python
import kvkk_shield

metin = "Müvekkil Mehmet Demir, 12345678950 TCKN ile Kadıköy şubesine başvurdu."

# LLM için hem isim/kurum hem TCKN anonimleştirme ve geri çözme
anonim = kvkk_shield.llm_icin_anonimlestir(metin, enable_ner=True)
# -> "Müvekkil [KISI_1], [TCKN_1] TCKN ile [KONUM_1] şubesine başvurdu."

cozulmus = kvkk_shield.llm_cevabini_coz("Sayın [KISI_1], [KONUM_1] başvurunuz alındı.")
# -> "Sayın Mehmet Demir, Kadıköy başvurunuz alındı."

# Müşteri çıkışı için kısmi yıldızlı maskeleme
maskeli = kvkk_shield.musteri_cikisi_maskele(metin, enable_ner=True)
# -> "Müvekkil M***** D****, 1********** TCKN ile K****** şubesine başvurdu."
```
