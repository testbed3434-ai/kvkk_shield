# kvkk-shield

Rust ve PyO3 tabanlı kişisel veri anonimleştirme ve maskeleme kütüphanesi.

LLM istekleri ve müşteri mesajları öncesinde hassas verilerin tespit edilmesine yardımcı olur.

**Önemli:** Bu kütüphane tek başına KVKK veya GDPR uyumluluğu sağlamaz.

## 0.3.1 değişiklikleri

- Rust uzantısından gömülü ONNX Runtime/NER kodu çıkarıldı.
- İsteğe bağlı Türkçe NER, resmi Python ONNX Runtime CPU paketiyle çalışır.
- NER, ayrı bir Python worker sürecinde yürütülür. Worker segfault alırsa ana API süreci çökmez.
- Worker başlatma veya inference hatasında istisna yükseltilir. NER etkinleştirilmiş bir istek sessizce NER'siz/eksik maskeleme ile devam etmez.
- Uzun metinler 512 token pencereleri ve örtüşme kullanılarak işlenir.
- Rust regex maskeleme ve tenant/session oturum hafızası korunur.

## Özellikler

- Regex tabanlı kişisel veri tespiti.
- İsteğe bağlı Türkçe ONNX NER (PER/ORG/LOC).
- LLM için çift yönlü anonimleştirme ve geri çözme.
- Müşteri çıkışları için tek yönlü KVKK maskeleme.
- Tenant ve oturum bazında süreç içi hafıza.
- Tenant bazında kayıtlı isim yönetimi.

## Güvenlik

tenant_id ve session_id uygulamanın doğrulanmış sunucu tarafı kimlik doğrulama sisteminden alınmalıdır. İstemciden gelen doğrulanmamış tenant kimliğine güvenilmemelidir.

NER worker aynı makinede/aynı container içinde çalışır. Metin worker'a yerel standart giriş borusu üzerinden aktarılır; NER girdisi harici bir NER API'sine gönderilmez. Model dosyaları Hugging Face Hub üzerinden indirilir veya önbellekten alınır.

NER worker başlatılamazsa, çökerse veya zaman aşımına uğrarsa NER çağrısı hata verir. Bu durumda uygulama dış LLM'e orijinal metni göndermemelidir. Uygulama entegrasyonu hatayı fail-closed şekilde ele almalıdır.

Oturum verileri şu an süreç içi bellekte tutulur. Çoklu worker veya sunucu ortamında ortak depo olmadan oturum sürekliliği garanti edilmez.

## Kurulum

```bash
python -m pip install kvkk-shield==0.3.1
```

## Kullanım

```python
import kvkk_shield as ks

tenant_id = authenticated_context.tenant_id
session_id = conversation.id
metin = "TCKN: 12345678950"

# NER kapalı: mevcut Rust regex maskeleme yolu
anonim, ner_harita = ks.llm_icin_anonimlestir(tenant_id, session_id, metin)

# NER açık: NER ayrı worker sürecinde çalışır; hata olursa çağrı exception verir.
anonim, ner_harita = ks.llm_icin_anonimlestir(
    tenant_id, session_id, metin, enable_ner=True
)

# Geri çözme aynı isteğin haritasıyla yapılır.
cozulmus = ks.llm_cevabini_coz(tenant_id, session_id, anonim, ner_harita)
```

## NER ve Veri Yönetimi

Tenant bazında isim yönetimi:

```python
ks.musteri_tanimla(tenant_id, "Ahmet Yılmaz")
ks.tanimli_isimleri_temizle(tenant_id)
ks.oturumu_temizle(tenant_id, session_id)
```

## Platform

0.3.1, Python ONNX Runtime CPU paketini kullanır. ARM tabanlı Linux sistemlerde CPU paketi kullanılır; GPU paketi gerekmez.
