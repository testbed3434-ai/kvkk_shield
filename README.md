# kvkk-shield

Rust ve PyO3 tabanlı kişisel veri anonimleştirme ve maskeleme kütüphanesi.

LLM istekleri ve müşteri mesajları öncesinde hassas verilerin tespit edilmesine yardımcı olur.

ÖNEMLİ: Bu kütüphane tek başına KVKK veya GDPR uyumluluğu sağlamaz.

## Özellikler

- Regex tabanlı kişisel veri tespiti.
- İsteğe bağlı ONNX NER desteği.
- LLM için çift yönlü anonimleştirme ve geri çözme.
- Müşteri çıkışları için tek yönlü maskeleme.
- Tenant ve oturum bazında süreç içi hafıza.
- Tenant bazında kayıtlı isim yönetimi.

## Güvenlik

tenant_id ve session_id uygulamanın doğrulanmış sunucu tarafı kimlik doğrulama sisteminden alınmalıdır.
İstemciden gelen doğrulanmamış tenant kimliğine güvenilmemelidir.
Bu kütüphane tenant yetkilendirmesini kendisi yapmaz.

Oturum verileri şu an süreç içi bellekte tutulur. Çoklu worker veya sunucu ortamında ortak depo olmadan oturum sürekliliği garanti edilmez.

## Kurulum

```powershell
python -m pip install .
```

## Kullanım

Tenant ve oturum kimlikleri doğrulanmış sunucu tarafı uygulama bağlamından alınmalıdır.

```python
import kvkk_shield as ks
tenant_id = authenticated_context.tenant_id
session_id = conversation.id
metin = "TCKN: 12345678950"
anonim, ner_harita = ks.llm_icin_anonimlestir(tenant_id, session_id, metin)
# Anonim metni LLM servisine gönderin.
# Geri çözme: ks.llm_cevabini_coz(tenant_id, session_id, llm_yaniti, ner_harita)
maskeli = ks.musteri_cikisi_maskele(tenant_id, metin)
```

## NER ve Veri Yönetimi

NER destekli anonimleştirme:
```python
anonim, ner_harita = ks.llm_icin_anonimlestir(tenant_id, session_id, metin, enable_ner=True)
# Geri çözme aynı haritayla yapılır.
cozulmus = ks.llm_cevabini_coz(tenant_id, session_id, llm_yaniti, ner_harita)
```

Tenant bazında isim yönetimi:
```python
ks.musteri_tanimla(tenant_id, "Ahmet Yılmaz")
ks.tanimli_isimleri_temizle(tenant_id)
ks.oturumu_temizle(tenant_id, session_id)
```
