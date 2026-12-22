use hf_hub::api::sync::Api;
use ndarray::Array2;
use ort::environment::Environment;
use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::Tensor;
use std::sync::Mutex;
use tokenizers::models::wordpiece::WordPiece;
use tokenizers::normalizers::BertNormalizer;
use tokenizers::pre_tokenizers::bert::BertPreTokenizer;
use tokenizers::processors::bert::BertProcessing;
use tokenizers::Tokenizer;

pub struct NerEngine {
    _env: Environment,
    session: Mutex<Session>,
    tokenizer: Tokenizer,
    id2label: Vec<String>,
}

impl NerEngine {
    pub fn new(model_repo: &str) -> Result<Self, String> {
        let api = Api::new().map_err(|e| format!("HF API hatası: {}", e))?;
        let repo = api.model(model_repo.to_string());

        let model_path = repo
            .get("model_quantized.onnx")
            .or_else(|_| repo.get("model.onnx"))
            .map_err(|e| format!("ONNX model dosyası bulunamadı: {}", e))?;

        let tokenizer = if let Ok(tok_path) = repo.get("tokenizer.json") {
            Tokenizer::from_file(tok_path)
                .map_err(|e| format!("tokenizer.json yüklenemedi: {}", e))?
        } else {
            let vocab_path = repo
                .get("vocab.txt")
                .map_err(|e| format!("Ne tokenizer.json ne vocab.txt bulunamadı: {}", e))?;

            let wp = WordPiece::from_file(vocab_path.to_str().unwrap_or_default())
                .unk_token("[UNK]".to_string())
                .build()
                .map_err(|e| format!("WordPiece hatası: {}", e))?;

            let mut tok = Tokenizer::new(wp);
            tok.with_normalizer(Some(BertNormalizer::new(false, false, Some(false), false)));
            tok.with_pre_tokenizer(Some(BertPreTokenizer));
            tok.with_post_processor(Some(BertProcessing::new(
                ("[SEP]".to_string(), 3),
                ("[CLS]".to_string(), 2),
            )));
            tok
        };

        let env = ort::init()
            .with_name("kvkk_shield_ner")
            .build()
            .map_err(|e| format!("ORT Environment hatası: {}", e))?;

        let session = Session::builder(&env)
            .map_err(|e| e.to_string())?
            .with_intra_threads(1)
            .map_err(|e| e.to_string())?
            .with_inter_threads(1)
            .map_err(|e| e.to_string())?
            .with_optimization_level(GraphOptimizationLevel::Level1)
            .map_err(|e| e.to_string())?
            .commit_from_file(model_path)
            .map_err(|e| e.to_string())?;

        let id2label = vec![
            "O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC",
        ]
        .into_iter()
        .map(String::from)
        .collect();

        Ok(Self {
            _env: env,
            session: Mutex::new(session),
            tokenizer,
            id2label,
        })
    }

    pub fn detect_entities(&self, text: &str) -> Result<Vec<(usize, usize, String)>, String> {
        let encoding = self
            .tokenizer
            .encode(text, true)
            .map_err(|e| e.to_string())?;

        let ids: Vec<i64> = encoding.get_ids().iter().map(|&x| x as i64).collect();
        let mask: Vec<i64> = encoding
            .get_attention_mask()
            .iter()
            .map(|&x| x as i64)
            .collect();
        let type_ids: Vec<i64> = encoding.get_type_ids().iter().map(|&x| x as i64).collect();
        let offsets = encoding.get_offsets();
        let seq_len = ids.len();

        let input_ids = Array2::from_shape_vec((1, seq_len), ids).map_err(|e| e.to_string())?;
        let attention_mask =
            Array2::from_shape_vec((1, seq_len), mask).map_err(|e| e.to_string())?;
        let token_type_ids =
            Array2::from_shape_vec((1, seq_len), type_ids).map_err(|e| e.to_string())?;

        let mut session = self.session.lock().map_err(|e| e.to_string())?;
        let outputs = session
            .run(ort::inputs![
                "input_ids" => Tensor::from_array(input_ids).map_err(|e| e.to_string())?,
                "attention_mask" => Tensor::from_array(attention_mask).map_err(|e| e.to_string())?,
                "token_type_ids" => Tensor::from_array(token_type_ids).map_err(|e| e.to_string())?,
            ])
            .map_err(|e| e.to_string())?;

        let logits = outputs["logits"]
            .try_extract_array::<f32>()
            .map_err(|e| e.to_string())?;

        let mut entities: Vec<(usize, usize, String)> = Vec::new();
        let mut current_start: Option<usize> = None;
        let mut current_end: usize = 0;
        let mut current_label = String::new();

        for (i, &(start, end)) in offsets.iter().enumerate() {
            if start == end {
                continue;
            }

            let slice = logits.slice(ndarray::s![0, i, ..]);
            let (max_idx, _) = slice
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
                .unwrap_or((0, &0.0));

            let label = self
                .id2label
                .get(max_idx)
                .cloned()
                .unwrap_or_else(|| "O".to_string());

            if let Some(entity_type) = label.strip_prefix("B-") {
                let mapped = match entity_type {
                    "PER" => "KISI".to_string(),
                    "ORG" => "KURUM".to_string(),
                    "LOC" => "KONUM".to_string(),
                    other => other.to_string(),
                };
                let gap = start.saturating_sub(current_end);
                if current_start.is_some() && current_label == mapped && (gap == 0 || gap == 1) {
                    current_end = end;
                } else {
                    if let Some(s) = current_start {
                        entities.push((s, current_end, current_label.clone()));
                    }
                    current_start = Some(start);
                    current_end = end;
                    current_label = mapped;
                }
            } else if let Some(entity_type) = label.strip_prefix("I-") {
                let mapped = match entity_type {
                    "PER" => "KISI",
                    "ORG" => "KURUM",
                    "LOC" => "KONUM",
                    other => other,
                };
                if current_start.is_some() && current_label == mapped {
                    current_end = end;
                }
            } else if let Some(s) = current_start.take() {
                entities.push((s, current_end, current_label.clone()));
            }
        }

        if let Some(s) = current_start {
            entities.push((s, current_end, current_label));
        }

        Ok(entities)
    }
}
