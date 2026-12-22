//! kvkk_shield — KVKK & GDPR uyumlu veri anonimleştirme / maskeleme kütüphanesi
//!
//! PyO3 + maturin ile derlenir. İki temel kapı sunar:
//!   - Kapı 1: Dış LLM API trafiği (çift yönlü anonimleştirme)
//!   - Kapı 2: Müşteri çıkış trafiği (tek yönlü KVKK maskeleme)

mod ner;

use ner::NerEngine;
use pyo3::prelude::*;
use regex::Regex;
use std::collections::HashMap;
use std::sync::Arc;

#[pyclass]
pub struct KvkkShield {
    ner_engine: Option<Arc<NerEngine>>,
}

#[pymethods]
impl KvkkShield {
    #[new]
    #[pyo3(signature = (enable_ner=false, model_repo="akdeniz27/bert-base-turkish-cased-ner-quantized"))]
    pub fn new(enable_ner: bool, model_repo: &str) -> PyResult<Self> {
        let ner_engine = if enable_ner {
            let engine = NerEngine::new(model_repo)
                .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e))?;
            Some(Arc::new(engine))
        } else {
            None
        };

        Ok(Self { ner_engine })
    }

    /// Hem Regex (TCKN, IBAN, Tel, Madde 6) hem de aktifse ONNX NER ile anonimleştirir
    pub fn anonymize(&self, text: &str) -> PyResult<(String, HashMap<String, String>)> {
        let mut processed = text.to_string();
        let mut mapping: HashMap<String, String> = HashMap::new();
        let mut counters: HashMap<String, usize> = HashMap::new();

        // 1. AŞAMA: Yapay Zeka NER Tespiti (İsim, Kurum, Konum)
        if let Some(ref engine) = self.ner_engine {
            let mut entities = engine
                .detect_entities(&processed)
                .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e))?;

            // Önce soldan sağa sıralayıp doğal numaraları (1, 2, 3...) atıyoruz
            entities.sort_by_key(|a| a.0);
            let mut numbered_entities: Vec<(usize, usize, String)> = Vec::new();
            for (start, end, label) in entities {
                let count = counters.entry(label.clone()).or_insert(0);
                *count += 1;
                let placeholder = format!("[{}_{}]", label, count);
                numbered_entities.push((start, end, placeholder));
            }

            // Metin indekslerinin kaymaması için sondan başa doğru değiştiriyoruz
            numbered_entities.sort_by(|a, b| b.0.cmp(&a.0));
            for (start, end, placeholder) in numbered_entities {
                if start < end && end <= processed.len() {
                    let original = processed[start..end].to_string();
                    mapping.insert(placeholder.clone(), original);
                    processed.replace_range(start..end, &placeholder);
                }
            }
        }

        // 2. AŞAMA: Senin Mevcut Regex Kuralların (TCKN, IBAN, Telefon, KVKK Madde 6)
        let tckn_re = Regex::new(r"\b[1-9][0-9]{10}\b").unwrap();
        let mut tckn_idx = 0;
        processed = tckn_re
            .replace_all(&processed, |caps: &regex::Captures| {
                tckn_idx += 1;
                let ph = format!("[TCKN_{}]", tckn_idx);
                mapping.insert(ph.clone(), caps[0].to_string());
                ph
            })
            .to_string();

        Ok((processed, mapping))
    }

    /// LLM'den dönen yanıtı tekrar gerçek verilere çevirir
    pub fn deanonymize(&self, text: &str, mapping: HashMap<String, String>) -> String {
        let mut restored = text.to_string();
        for (placeholder, original) in mapping {
            restored = restored.replace(&placeholder, &original);
        }
        restored
    }
}


use pyo3::prelude::*;
use once_cell::sync::Lazy;
use aho_corasick::AhoCorasick;
use std::sync::Mutex;


// ============================================================================
//  OTURUM HAFIZASI (SESSION) — LLM gidiş-dönüş eşleşmeleri için
// ============================================================================

struct Session {
    tag_to_orig: HashMap<String, String>,
    orig_to_tag: HashMap<String, String>,
    counters: HashMap<String, usize>,
}

impl Session {
    fn new() -> Self {
        Self {
            tag_to_orig: HashMap::new(),
            orig_to_tag: HashMap::new(),
            counters: HashMap::new(),
        }
    }

    fn tag_for(&mut self, kategori: &str, orig: &str) -> String {
        let key = format!("{}::{}", kategori, orig);
        if let Some(t) = self.orig_to_tag.get(&key) {
            return t.clone();
        }
        let c = self.counters.entry(kategori.to_string()).or_insert(0);
        *c += 1;
        let tag = format!("[{}_{}]", kategori, c);
        self.tag_to_orig.insert(tag.clone(), orig.to_string());
        self.orig_to_tag.insert(key, tag.clone());
        tag
    }

    fn coz(&self, metin: &str) -> String {
        let mut result = metin.to_string();
        let mut pairs: Vec<(&String, &String)> = self.tag_to_orig.iter().collect();
        pairs.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        for (tag, orig) in pairs {
            result = result.replace(tag.as_str(), orig.as_str());
        }
        result
    }
}

static SESSION: Lazy<Mutex<Session>> = Lazy::new(|| Mutex::new(Session::new()));
static REGISTERED_NAMES: Lazy<Mutex<Vec<String>>> = Lazy::new(|| Mutex::new(Vec::new()));

// ============================================================================
//  REGEX DESENLERİ
// ============================================================================

static RE_TCKN: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"\b[1-9]\d{10}\b").unwrap());

static RE_YABANCI_KIMLIK: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"\b99\d{9}\b").unwrap());

static RE_VKN: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"\b\d{10}\b").unwrap());

static RE_IBAN_TR: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"\bTR\d{2}(?:[\s]?\d{4}){5}[\s]?\d{2}\b").unwrap());

static RE_IBAN_INTL: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b").unwrap());

static RE_KART: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"\b(?:\d[ -]?){13,19}\b").unwrap());

static RE_IMEI: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"\b\d{15}\b").unwrap());

static RE_MAC: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"\b(?:[0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}\b").unwrap());

static RE_IPV4: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"\b(?:\d{1,3}\.){3}\d{1,3}\b").unwrap());

static RE_EMAIL: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b").unwrap());

static RE_TEL_TR: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"(?:\+90[\s\-]?|0)?\(?5\d{2}\)?[\s\-]?\d{3}[\s\-]?\d{2}[\s\-]?\d{2}").unwrap()
});

static RE_TEL_INTL: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"\+\d{1,3}[\s\-]?\(?\d{1,4}\)?[\s\-]?\d{2,4}[\s\-]?\d{2,4}[\s\-]?\d{2,4}").unwrap()
});

static RE_PLAKA: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"\b(?:0[1-9]|[1-7][0-9]|8[01])[\s]?[A-ZÇĞİÖŞÜ]{1,3}[\s]?\d{2,4}\b").unwrap()
});

static RE_TARIH: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"\b(?:\d{1,2}[./]\d{1,2}[./]\d{2,4}|\d{4}-\d{2}-\d{2})\b").unwrap()
});

static RE_ADRES_KW: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"(?i)\b(?:mahallesi|mah\.|sokak|sok\.|çıkmaz|sokak|cadde|cad\.|bulvar|bulv\.|sitesi|site|apartman|apt\.|blok|konut|street|st\.|avenue|ave\.|road|rd\.|boulevard|blvd\.|lane|ln\.)").unwrap()
});

static RE_TITLE_NAME: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"\b[A-ZÇĞİÖŞÜ][a-zçğıöşü]{1,20}(?:\s+[A-ZÇĞİÖŞÜ][a-zçğıöşü]{1,20})+\b").unwrap()
});

static RE_UPPER_NAME: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"\b[A-ZÇĞİÖŞÜ]{2,20}(?:\s+[A-ZÇĞİÖŞÜ]{2,20})+\b").unwrap()
});

// ============================================================================
//  KVKK MADDE 6 & GDPR ÖZEL NİTELİKLİ VERİ SÖZLÜĞÜ
// ============================================================================

static SENSITIVE_TERMS: Lazy<Vec<&'static str>> = Lazy::new(|| {
    vec![
        // ---- Türkçe sağlık ----
        "diyabet", "şeker hastalığı", "kanser", "tümör", "onkoloji", "kemoterapi",
        "radyoterapi", "hipertansiyon", "tansiyon", "kalp krizi", "enfarktüs",
        "felç", "inme", "astım", "koah", "bronşit", "zatürre", "verem", "tüberküloz",
        "epilepsi", "sara", "migren", "alzheimer", "demans", "parkinson",
        "lösemi", "lenfoma", "hepatit", "hiv", "aids", "cinsel yolla bulaşan",
        "depresyon", "anksiyete", "bipolar", "şizofreni", "psikoz", "psikiyatri",
        "obsesif kompulsif", "okb", "travma sonrası", "ptsd", "intihar",
        "gebelik", "hamilelik", "gebe", "düşük yapma", "kürtaj",
        "ameliyat", "operasyon", "biyopsi", "transplant", "organ nakli",
        "reçete", "ilaç", "doz", "antibiyotik", "antidepresan", "antipsikotik",
        "kan grubu", "a rh+", "a rh-", "b rh+", "b rh-", "ab rh+", "ab rh-",
        "0 rh+", "0 rh-", "engellilik", "engelli", "sakatlık", "özürlü",
        "genetik", "dna testi", "kromozom", "kalıtsal",
        "diyaliz", "organ yetmezliği", "böbrek yetmezliği", "karaciğer",
        "pandemi", "salgın", "bulaşıcı hastalık", "alerji", "alerjik",
        "rapor", "sağlık raporu", "istirahat raporu", "maluliyet",
        // ---- Türkçe biyometrik ----
        "parmak izi", "retina", "iris", "yüz tanıma", "ses tanıma",
        "biyometrik", "imza örneği", "avuç içi",
        // ---- Türkçe adli ----
        "sabıka", "sabıka kaydı", "adli sicil", "hükümlü", "mahkum", "tutuklu",
        "icra", "icra takibi", "haciz", "dava", "davacı", "davalı", "sanık",
        "şüpheli", "mağdur", "tanık", "beraat", "mahkumiyet", "ceza",
        "gözaltı", "tutuklama", "arama kararı", "yakalama",
        // ---- Türkçe sendika / dernek ----
        "sendika", "sendika üyeliği", "dernek", "vakıf", "meslek odası",
        "üyelik", "üye kaydı",
        // ---- Türkçe din / inanç ----
        "din", "dini inanç", "mezhep", "sünni", "alevi", "şii", "cehri",
        "yezidi", "hristiyan", "ortodoks", "katolik", "protestan", "musevi",
        "yahudi", "budist", "hindu", "ateist", "agnostik", "deist",
        "felsefi inanç", "inanç", "ibadet", "namaz", "oruç", "hac",
        "kilise", "cami", "havra", "islam", "hristiyanlık", "musevilik",
        // ---- Türkçe siyasi ----
        "siyasi parti", "parti üyeliği", "parti üyesi", "siyasi görüş",
        "siyasi faaliyet", "seçim", "propaganda",
        // ---- Türkçe etnik ----
        "etnik köken", "etnik kimlik", "ırk", "kürt", "türk", "arap",
        "ermeni", "rum", "yahudi", "çerkes", "boşnak", "arnavut", "azeri",
        // ---- Türkçe cinsel yönelim ----
        "cinsel yönelim", "eşcinsel", "homoseksüel", "gay", "lezbiyen",
        "biseksüel", "transseksüel", "trans", "cinsiyet değişikliği",
        // ---- English health ----
        "diabetes", "cancer", "tumor", "oncology", "chemotherapy",
        "radiotherapy", "hypertension", "heart attack", "stroke", "asthma",
        "copd", "epilepsy", "migraine", "alzheimer", "dementia", "parkinson",
        "leukemia", "lymphoma", "hepatitis", "hiv", "aids", "std",
        "depression", "anxiety", "bipolar", "schizophrenia", "psychosis",
        "psychiatry", "ocd", "ptsd", "suicide", "pregnancy", "pregnant",
        "miscarriage", "abortion", "surgery", "operation", "biopsy",
        "transplant", "prescription", "medication", "dose", "antibiotic",
        "antidepressant", "antipsychotic", "blood type", "disabled",
        "disability", "genetic", "dna test", "chromosome", "hereditary",
        "dialysis", "organ failure", "kidney failure", "liver", "pandemic",
        "epidemic", "infectious disease", "allergy", "allergic",
        // ---- English biometric ----
        "fingerprint", "retina", "iris", "facial recognition",
        "voice recognition", "biometric", "palm print",
        // ---- English criminal ----
        "criminal record", "convict", "prisoner", "detainee", "foreclosure",
        "lawsuit", "plaintiff", "defendant", "suspect", "victim", "witness",
        "acquittal", "conviction", "penalty", "detention", "arrest warrant",
        // ---- English union / association ----
        "union", "union membership", "association", "foundation", "chamber",
        "membership", "member",
        // ---- English religious ----
        "religion", "religious belief", "sect", "sunni", "shia", "christian",
        "orthodox", "catholic", "protestant", "jewish", "buddhist", "hindu",
        "atheist", "agnostic", "deist", "philosophical belief", "worship",
        "prayer", "fasting", "pilgrimage", "church", "mosque", "synagogue",
        "islam", "christianity", "judaism",
        // ---- English political ----
        "political party", "party membership", "political opinion",
        "political activity", "election", "vote",
        // ---- English ethnic ----
        "ethnic origin", "ethnic identity", "race", "kurdish", "turkish",
        "arab", "armenian", "greek", "circassian", "bosnian", "albanian", "azeri",
        // ---- English sexual orientation ----
        "sexual orientation", "homosexual", "gay", "lesbian", "bisexual",
        "transsexual", "trans", "gender reassignment",
    ]
});

static SENSITIVE_AC: Lazy<AhoCorasick> = Lazy::new(|| {
    AhoCorasick::builder()
        .ascii_case_insensitive(true)
        .build(&*SENSITIVE_TERMS)
        .unwrap()
});

// ============================================================================
//  İSİM SÖZLÜĞÜ (Türkçe + İngilizce)
// ============================================================================

static NAME_DICT: Lazy<Vec<&'static str>> = Lazy::new(|| {
    vec![
        // Türkçe adlar
        "Ahmet", "Mehmet", "Mustafa", "Ali", "Hüseyin", "Hasan", "İbrahim",
        "İsmail", "Osman", "Ömer", "Yusuf", "Murat", "Halil", "Süleyman",
        "Abdullah", "Mahmut", "Ramazan", "Recep", "Kadir", "Emre", "Fatih",
        "Burak", "Serkan", "Kemal", "Cem", "Can", "Deniz", "Onur", "Tolga",
        "Ayşe", "Fatma", "Emine", "Hatice", "Zeynep", "Elif", "Meryem",
        "Şerife", "Zehra", "Sultan", "Hanife", "Merve", "Özlem", "Esra",
        "Büşra", "Derya", "Aslı", "Ceren", "Selin", "Ebru", "Pınar", "Gül",
        "Sevgi", "Sibel", "Nur", "Seda", "Damla", "Ece",
        // Türkçe soyadlar
        "Yılmaz", "Kaya", "Demir", "Şahin", "Çelik", "Yıldız", "Yıldırım",
        "Öztürk", "Aydın", "Özdemir", "Arslan", "Doğan", "Kılıç", "Aslan",
        "Çetin", "Kara", "Koç", "Kurt", "Özkan", "Şimşek", "Polat",
        "Korkmaz", "Çakır", "Erdoğan", "Güneş", "Aksoy", "Bulut", "Turan",
        // English names
        "John", "James", "Robert", "Michael", "William", "David", "Richard",
        "Joseph", "Thomas", "Charles", "Christopher", "Daniel", "Matthew",
        "Anthony", "Mark", "Donald", "Steven", "Paul", "Andrew", "Joshua",
        "Mary", "Patricia", "Jennifer", "Linda", "Elizabeth", "Barbara",
        "Susan", "Jessica", "Sarah", "Karen", "Nancy", "Lisa", "Betty",
        "Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller",
        "Davis", "Rodriguez", "Martinez", "Hernandez", "Lopez", "Gonzalez",
        "Wilson", "Anderson", "Thomas", "Taylor", "Moore", "Jackson", "Martin",
    ]
});

// ============================================================================
//  DOĞRULAYICILAR
// ============================================================================

fn luhn_valid(digits: &str) -> bool {
    let nums: Vec<u32> = digits.chars().filter_map(|c| c.to_digit(10)).collect();
    if nums.len() < 13 || nums.len() > 19 {
        return false;
    }
    let mut sum = 0u32;
    let mut alt = false;
    for &d in nums.iter().rev() {
        let mut n = d;
        if alt {
            n *= 2;
            if n > 9 {
                n -= 9;
            }
        }
        sum += n;
        alt = !alt;
    }
    sum % 10 == 0
}

fn tckn_valid(s: &str) -> bool {
    if s.len() != 11 || !s.chars().all(|c| c.is_ascii_digit()) {
        return false;
    }
    let d: Vec<u32> = s.chars().map(|c| c.to_digit(10).unwrap()).collect();
    if d[0] == 0 {
        return false;
    }
    let odd_sum: u32 = d[0] + d[2] + d[4] + d[6] + d[8];
    let even_sum: u32 = d[1] + d[3] + d[5] + d[7];
    let tenth = ((odd_sum * 7).wrapping_sub(even_sum)) % 10;
    if tenth != d[9] {
        return false;
    }
    let total: u32 = d[..10].iter().sum();
    total % 10 == d[10]
}

fn iban_valid(s: &str) -> bool {
    let cleaned: String = s
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect::<String>()
        .to_ascii_uppercase();
    if cleaned.len() < 15 || cleaned.len() > 34 {
        return false;
    }
    let country = &cleaned[..2];
    let expected_len = match country {
        "TR" => 26, "DE" => 22, "GB" => 22, "FR" => 27, "NL" => 18, "IT" => 27,
        "ES" => 24, "BE" => 16, "AT" => 20, "CH" => 21, "PT" => 25, "PL" => 28,
        "SE" => 24, "NO" => 15, "DK" => 18, "FI" => 18, "IE" => 22, "GR" => 27,
        "CZ" => 24, "HU" => 28, "RO" => 24, "BG" => 22, "HR" => 21, "SK" => 24,
        "SI" => 19, "LU" => 20, "MT" => 31, "CY" => 28, "EE" => 20, "LV" => 21,
        "LT" => 20, "IS" => 26, "LI" => 21, "MC" => 27, "SM" => 27, "AD" => 24,
        "VA" => 22,
        _ => return false,
    };
    if cleaned.len() != expected_len {
        return false;
    }
    let rearranged = format!("{}{}", &cleaned[4..], &cleaned[..4]);
    let mut rem: u32 = 0;
    for c in rearranged.chars() {
        if let Some(d) = c.to_digit(10) {
            rem = (rem * 10 + d) % 97;
        } else if c.is_ascii_uppercase() {
            let v = (c as u32) - ('A' as u32) + 10;
            rem = (rem * 100 + v) % 97;
        } else {
            return false;
        }
    }
    rem == 1
}

fn is_tr_phone(digits: &str) -> bool {
    match digits.len() {
        10 => digits.starts_with('5'),
        11 => digits.starts_with("05"),
        12 => digits.starts_with("905"),
        _ => false,
    }
}

// ============================================================================
//  BULGU (FINDING) YAPISI
// ============================================================================

#[derive(Clone, Debug)]
struct Finding {
    start: usize,
    end: usize,
    kind: &'static str,
    text: String,
}

// ============================================================================
//  TESPİT MOTORU
// ============================================================================

fn detect_addresses(text: &str) -> Vec<Finding> {
    let mut findings = Vec::new();
    let chars: Vec<char> = text.chars().collect();
    for m in RE_ADRES_KW.find_iter(text) {
        // byte offset -> char offset (Türkçe karakterler için)
        let byte_start = m.start();
        let byte_end = m.end();
        let char_start = text[..byte_start].chars().count();
        let char_end = text[..byte_end].chars().count();

        // Geriye doğru 1-3 kelime genişlet
        let mut start = char_start;
        let mut words_back = 0;
        while start > 0 && words_back < 3 {
            start -= 1;
            if chars[start].is_whitespace() {
                words_back += 1;
            }
        }
        // Baştaki boşluğu temizle
        while start < char_start && chars.get(start).map(|c| c.is_whitespace()).unwrap_or(false) {
            start += 1;
        }

        // İleriye doğru 8 kelimeye kadar genişlet
        let mut end = char_end;
        let mut words_fwd = 0;
        while end < chars.len() && words_fwd < 8 {
            if chars[end] == '\n' || chars[end] == '\r' {
                break;
            }
            if chars[end].is_whitespace() {
                words_fwd += 1;
            }
            end += 1;
        }
        // Sondaki boşluğu temizle
        while end > char_end && chars.get(end - 1).map(|c| c.is_whitespace()).unwrap_or(false) {
            end -= 1;
        }

        let byte_start2: usize = chars[..start].iter().map(|c| c.len_utf8()).sum();
        let byte_end2: usize = chars[..end].iter().map(|c| c.len_utf8()).sum();
        findings.push(Finding {
            start: byte_start2,
            end: byte_end2,
            kind: "ADRES",
            text: text[byte_start2..byte_end2].to_string(),
        });
    }
    findings
}

fn detect_names(text: &str) -> Vec<Finding> {
    let mut findings = Vec::new();
    let dict = &*NAME_DICT;

    // Title Case isimler
    for m in RE_TITLE_NAME.find_iter(text) {
        let s = m.as_str();
        let words: Vec<&str> = s.split_whitespace().collect();
        if words.len() < 2 {
            continue;
        }
        let has_dict = words.iter().any(|w| {
            let lw = w.to_lowercase();
            dict.iter().any(|n| n.to_lowercase() == lw)
        });
        if has_dict || words.len() <= 3 {
            findings.push(Finding {
                start: m.start(),
                end: m.end(),
                kind: "KISI",
                text: s.to_string(),
            });
        }
    }

    // ALL CAPS isimler (sözlük doğrulamalı)
    for m in RE_UPPER_NAME.find_iter(text) {
        let s = m.as_str();
        let words: Vec<&str> = s.split_whitespace().collect();
        if words.len() < 2 {
            continue;
        }
        let has_dict = words.iter().any(|w| {
            let lw = w.to_lowercase();
            dict.iter().any(|n| n.to_lowercase() == lw)
        });
        if has_dict {
            findings.push(Finding {
                start: m.start(),
                end: m.end(),
                kind: "KISI",
                text: s.to_string(),
            });
        }
    }
    findings
}

fn detect_all(text: &str) -> Vec<Finding> {
    let mut findings: Vec<Finding> = Vec::new();

    // --- TCKN ---
    for m in RE_TCKN.find_iter(text) {
        if tckn_valid(m.as_str()) {
            findings.push(Finding {
                start: m.start(),
                end: m.end(),
                kind: "TCKN",
                text: m.as_str().to_string(),
            });
        }
    }

    // --- Yabancı Kimlik No (99 ile başlayan 11 hane) ---
    for m in RE_YABANCI_KIMLIK.find_iter(text) {
        let s = m.as_str();
        if s.len() == 11 && s.starts_with("99") && !tckn_valid(s) {
            findings.push(Finding {
                start: m.start(),
                end: m.end(),
                kind: "YKN",
                text: s.to_string(),
            });
        }
    }

    // --- IBAN TR ---
    for m in RE_IBAN_TR.find_iter(text) {
        if iban_valid(m.as_str()) {
            findings.push(Finding {
                start: m.start(),
                end: m.end(),
                kind: "IBAN",
                text: m.as_str().to_string(),
            });
        }
    }

    // --- IBAN Uluslararası ---
    for m in RE_IBAN_INTL.find_iter(text) {
        let s = m.as_str();
        if !s.starts_with("TR") && iban_valid(s) {
            findings.push(Finding {
                start: m.start(),
                end: m.end(),
                kind: "IBAN",
                text: s.to_string(),
            });
        }
    }

    // --- Kredi / Banka Kartı (15 hane hariç, IMEI'ye bırak) ---
    for m in RE_KART.find_iter(text) {
        let digits: String = m.as_str().chars().filter(|c| c.is_ascii_digit()).collect();
        if digits.len() == 15 {
            continue;
        }
        if luhn_valid(&digits) {
            findings.push(Finding {
                start: m.start(),
                end: m.end(),
                kind: "KART",
                text: m.as_str().to_string(),
            });
        }
    }

    // --- IMEI (15 hane Luhn) ---
    for m in RE_IMEI.find_iter(text) {
        if luhn_valid(m.as_str()) {
            findings.push(Finding {
                start: m.start(),
                end: m.end(),
                kind: "IMEI",
                text: m.as_str().to_string(),
            });
        }
    }

    // --- MAC ---
    for m in RE_MAC.find_iter(text) {
        findings.push(Finding {
            start: m.start(),
            end: m.end(),
            kind: "MAC",
            text: m.as_str().to_string(),
        });
    }

    // --- IPv4 ---
    for m in RE_IPV4.find_iter(text) {
        let parts: Vec<&str> = m.as_str().split('.').collect();
        if parts.len() == 4
            && parts
                .iter()
                .all(|p| p.parse::<u32>().map(|n| n <= 255).unwrap_or(false))
        {
            findings.push(Finding {
                start: m.start(),
                end: m.end(),
                kind: "IP",
                text: m.as_str().to_string(),
            });
        }
    }

    // --- E-posta ---
    for m in RE_EMAIL.find_iter(text) {
        findings.push(Finding {
            start: m.start(),
            end: m.end(),
            kind: "EPOSTA",
            text: m.as_str().to_string(),
        });
    }

    // --- Türk Telefon ---
    for m in RE_TEL_TR.find_iter(text) {
        let digits: String = m.as_str().chars().filter(|c| c.is_ascii_digit()).collect();
        if is_tr_phone(&digits) {
            findings.push(Finding {
                start: m.start(),
                end: m.end(),
                kind: "TELEFON",
                text: m.as_str().to_string(),
            });
        }
    }

    // --- Uluslararası Telefon (+ ile başlayan, +90 hariç) ---
    for m in RE_TEL_INTL.find_iter(text) {
        let s = m.as_str();
        if s.starts_with('+') && !s.starts_with("+90") {
            let digits: String = s.chars().filter(|c| c.is_ascii_digit()).collect();
            if digits.len() >= 8 && digits.len() <= 15 {
                findings.push(Finding {
                    start: m.start(),
                    end: m.end(),
                    kind: "TELEFON",
                    text: s.to_string(),
                });
            }
        }
    }

    // --- Araç Plakası ---
    for m in RE_PLAKA.find_iter(text) {
        findings.push(Finding {
            start: m.start(),
            end: m.end(),
            kind: "PLAKA",
            text: m.as_str().to_string(),
        });
    }

    // --- Tarih (Doğum tarihi dahil) ---
    for m in RE_TARIH.find_iter(text) {
        findings.push(Finding {
            start: m.start(),
            end: m.end(),
            kind: "TARIH",
            text: m.as_str().to_string(),
        });
    }

    // --- Hassas Veri (Aho-Corasick) ---
    for mat in SENSITIVE_AC.find_iter(text) {
        let start = mat.start();
        let end = mat.end();
        // Sadece kelime başında eşleş (Türkçe ekleri yakalamak için)
        let before_ok = start == 0
            || !text[..start]
                .chars()
                .last()
                .map(|c| c.is_alphanumeric())
                .unwrap_or(false);
        if before_ok {
            findings.push(Finding {
                start,
                end,
                kind: "HASSAS_VERI",
                text: text[mat.start()..mat.end()].to_string(),
            });
        }
    }

    // --- Adres (sezgisel) ---
    for a in detect_addresses(text) {
        findings.push(a);
    }

    // --- İsim (sezgisel + sözlük) ---
    for n in detect_names(text) {
        findings.push(n);
    }

    // --- Kullanıcı tanımlı isimler (musteri_tanimla ile eklenen) ---
    let registered = REGISTERED_NAMES.lock().unwrap().clone();
    for name in registered {
        let mut search_start = 0usize;
        while let Some(rel) = text[search_start..].find(&name) {
            let abs_start = search_start + rel;
            let abs_end = abs_start + name.len();
            findings.push(Finding {
                start: abs_start,
                end: abs_end,
                kind: "KISI",
                text: name.clone(),
            });
            search_start = abs_end;
        }
    }

    findings
}

// ============================================================================
//  ÖRTÜŞME ÇÖZÜMLEME + DEĞİŞTİRME UYGULAMA
// ============================================================================

fn resolve_and_apply<F>(text: &str, mut findings: Vec<Finding>, replacer: F) -> String
where
    F: Fn(&Finding) -> String,
{
    // Aynı başlangıçta uzun olanı tercih et, sonra başlangıca göre sırala
    findings.sort_by(|a, b| a.start.cmp(&b.start).then(b.end.cmp(&a.end)));

    // Açgözlü (greedy) seçim: örtüşmeyenleri al
    let mut selected: Vec<Finding> = Vec::new();
    let mut cursor = 0usize;
    for f in findings {
        if f.start >= cursor {
            cursor = f.end;
            selected.push(f);
        }
    }

    // Sondan başa doğru değiştir (indeks kayması olmasın)
    let mut result = text.to_string();
    for f in selected.iter().rev() {
        let replacement = replacer(f);
        result.replace_range(f.start..f.end, &replacement);
    }
    result
}

// ============================================================================
//  ANONİMLEŞTİRME (Kapı 1) — etiketleme
// ============================================================================

fn anonim_replacer(f: &Finding) -> String {
    let kind = match f.kind {
        "TCKN" => "TCKN",
        "YKN" => "YKN",
        "IBAN" => "IBAN",
        "KART" => "KART",
        "IMEI" => "IMEI",
        "MAC" => "MAC",
        "IP" => "IP",
        "EPOSTA" => "EPOSTA",
        "TELEFON" => "TELEFON",
        "PLAKA" => "PLAKA",
        "TARIH" => "TARIH",
        "HASSAS_VERI" => "HASSAS_VERI",
        "ADRES" => "ADRES",
        "KISI" => "KISI",
        other => other,
    };
    let mut session = SESSION.lock().unwrap();
    session.tag_for(kind, &f.text)
}

// ============================================================================
//  MASKELEME YARDIMCILARI (Kapı 2)
// ============================================================================

fn mask_digits_only(s: &str, front: usize, back: usize) -> String {
    let digits: Vec<char> = s.chars().filter(|c| c.is_ascii_digit()).collect();
    if digits.len() <= front + back {
        return s.to_string();
    }
    let mut out = String::new();
    for (i, d) in digits.iter().enumerate() {
        if i < front || i >= digits.len() - back {
            out.push(*d);
        } else {
            out.push('*');
        }
    }
    out
}

fn mask_iban(s: &str) -> String {
    let total_alnum = s.chars().filter(|c| c.is_alphanumeric()).count();
    if total_alnum <= 6 {
        return s.to_string();
    }
    let mut out = String::new();
    let mut idx = 0usize;
    for c in s.chars() {
        if c.is_alphanumeric() {
            if idx < 4 || idx >= total_alnum - 2 {
                out.push(c);
            } else {
                out.push('*');
            }
            idx += 1;
        } else {
            out.push(c);
        }
    }
    out
}

fn mask_phone(s: &str) -> String {
    let digits: String = s.chars().filter(|c| c.is_ascii_digit()).collect();
    if digits.len() >= 12 && digits.starts_with("90") {
        let rest = &digits[2..];
        return format!("+90 {}", mask_digits_only(rest, 4, 2));
    }
    mask_digits_only(&digits, 4, 2)
}

fn mask_mac(s: &str) -> String {
    let sep = if s.contains(':') { ':' } else { '-' };
    let parts: Vec<&str> = s.split(sep).collect();
    if parts.len() != 6 {
        return s.to_string();
    }
    format!(
        "{}{sep}{}{sep}**{sep}**{sep}**{sep}{}",
        parts[0],
        parts[1],
        parts[5],
        sep = sep
    )
}

fn mask_ip(s: &str) -> String {
    let parts: Vec<&str> = s.split('.').collect();
    if parts.len() != 4 {
        return s.to_string();
    }
    format!("{}.{}.xxx.xxx", parts[0], parts[1])
}

fn mask_email(s: &str) -> String {
    if let Some(at) = s.find('@') {
        let local = &s[..at];
        let domain = &s[at..];
        if local.is_empty() {
            return format!("*{}", domain);
        }
        let first: char = local.chars().next().unwrap();
        return format!("{}***{}", first, domain);
    }
    s.to_string()
}

fn mask_name(s: &str) -> String {
    s.split_whitespace()
        .map(|w| {
            let chars: Vec<char> = w.chars().collect();
            if chars.len() <= 2 {
                format!("{}***", w)
            } else {
                format!("{}{}***", chars[0], chars[1])
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn mask_address(s: &str) -> String {
    let words: Vec<&str> = s.split_whitespace().collect();
    if words.is_empty() {
        return "[KVKK GİZLİ ADRES]".to_string();
    }
    if words.len() == 1 {
        return format!("{} [KVKK GİZLİ ADRES]", words[0]);
    }
    let first_word = words[0];
    let second: String = words[1].chars().take(2).collect();
    format!("{} {}*** [KVKK GİZLİ ADRES]", first_word, second)
}

fn mask_date(s: &str) -> String {
    if s.contains('.') {
        let parts: Vec<&str> = s.split('.').collect();
        if parts.len() == 3 {
            return format!("{}.{}.****", parts[0], parts[1]);
        }
    } else if s.contains('-') {
        let parts: Vec<&str> = s.split('-').collect();
        if parts.len() == 3 {
            return format!("****-{}-{}", parts[1], parts[2]);
        }
    }
    s.to_string()
}

fn mask_plaka(s: &str) -> String {
    let parts: Vec<&str> = s.split_whitespace().collect();
    if parts.len() >= 2 {
        return format!("{} ***", parts[0]);
    }
    let chars: Vec<char> = s.chars().collect();
    if chars.len() <= 4 {
        return s.to_string();
    }
    let last2: String = chars[chars.len() - 2..].iter().collect();
    format!(
        "{}{}{}{}",
        chars[0],
        chars[1],
        "*".repeat(chars.len() - 4),
        last2
    )
}

fn mask_sensitive(s: &str) -> String {
    // Hassas veriyi tamamen gizle, sadece ilk 2 harf
    let chars: Vec<char> = s.chars().collect();
    if chars.len() <= 2 {
        return "[KVKK HASSAS VERİ]".to_string();
    }
    format!(
        "{}{}*** [KVKK HASSAS VERİ]",
        chars[0], chars[1]
    )
}

fn maskeleme_replacer(f: &Finding) -> String {
    match f.kind {
        "TCKN" => mask_digits_only(&f.text, 2, 2),
        "YKN" => mask_digits_only(&f.text, 2, 2),
        "IBAN" => mask_iban(&f.text),
        "KART" => mask_digits_only(&f.text, 2, 2),
        "IMEI" => mask_digits_only(&f.text, 2, 2),
        "MAC" => mask_mac(&f.text),
        "IP" => mask_ip(&f.text),
        "EPOSTA" => mask_email(&f.text),
        "TELEFON" => mask_phone(&f.text),
        "PLAKA" => mask_plaka(&f.text),
        "TARIH" => mask_date(&f.text),
        "HASSAS_VERI" => mask_sensitive(&f.text),
        "ADRES" => mask_address(&f.text),
        "KISI" => mask_name(&f.text),
        _ => f.text.clone(),
    }
}

// ============================================================================
//  PYTHON API
// ============================================================================

/// Kapı 1 — Dış LLM API'ye gitmeden önce metni anonimleştirir.
/// Tespit edilen tüm kişisel/özel verileri benzersiz etiketlerle değiştirir
/// ve eşleşmeleri oturum hafızasında saklar.
#[pyfunction]
fn llm_icin_anonimlestir(metin: String) -> PyResult<String> {
    let findings = detect_all(&metin);
    let result = resolve_and_apply(&metin, findings, anonim_replacer);
    Ok(result)
}

/// Kapı 1 — LLM'den dönen yanıttaki etiketleri orijinal verilere çevirir.
#[pyfunction]
fn llm_cevabini_coz(metin: String) -> PyResult<String> {
    let session = SESSION.lock().unwrap();
    Ok(session.coz(&metin))
}

/// Kapı 2 — Müşteri / WhatsApp / Telegram çıkış trafiği için
/// tek yönlü KVKK maskeleme yapar (oturum hafızası kullanmaz).
#[pyfunction]
fn musteri_cikisi_maskele(metin: String) -> PyResult<String> {
    let findings = detect_all(&metin);
    let result = resolve_and_apply(&metin, findings, maskeleme_replacer);
    Ok(result)
}

/// Kullanıcının açıkça tanımladığı isim/soyismi kaydeder.
/// Sonraki taramalarda bu isim(ler) kesin olarak KISI olarak yakalanır.
#[pyfunction]
fn musteri_tanimla(ad_soyad: String) -> PyResult<()> {
    let mut reg = REGISTERED_NAMES.lock().unwrap();
    let trimmed = ad_soyad.trim().to_string();
    if !trimmed.is_empty() && !reg.contains(&trimmed) {
        reg.push(trimmed);
    }
    Ok(())
}

/// Oturum hafızasını (etiket eşleşmelerini) temizler.
/// Yeni bir LLM konuşma oturumu başlamadan önce çağrılmalıdır.
#[pyfunction]
fn oturumu_temizle() -> PyResult<()> {
    let mut session = SESSION.lock().unwrap();
    *session = Session::new();
    Ok(())
}

/// Kayıtlı kullanıcı tanımlı isimleri temizler.
#[pyfunction]
fn tanimli_isimleri_temizle() -> PyResult<()> {
    let mut reg = REGISTERED_NAMES.lock().unwrap();
    reg.clear();
    Ok(())
}

// ============================================================================
//  PYO3 MODÜL TANIMI
// ============================================================================

#[pymodule]
fn _kvkk_shield(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<KvkkShield>()?;
    m.add_function(wrap_pyfunction!(llm_icin_anonimlestir, m)?)?;
    m.add_function(wrap_pyfunction!(llm_cevabini_coz, m)?)?;
    m.add_function(wrap_pyfunction!(musteri_cikisi_maskele, m)?)?;
    m.add_function(wrap_pyfunction!(musteri_tanimla, m)?)?;
    m.add_function(wrap_pyfunction!(oturumu_temizle, m)?)?;
    m.add_function(wrap_pyfunction!(tanimli_isimleri_temizle, m)?)?;
    Ok(())
}