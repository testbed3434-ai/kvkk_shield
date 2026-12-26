"""Real ONNX NER runtime smoke test for Linux ARM64 CI and deployment checks."""
from __future__ import annotations

import unittest

from kvkk_shield import llm_cevabini_coz, llm_icin_anonimlestir


class NerRuntimeSmokeTests(unittest.TestCase):
    def test_real_worker_masks_entities_and_restores_original_turkish_text(self) -> None:
        tenant_id = "kvkk-shield-ci-arm64"
        session_id = "ner-runtime-smoke-20261226"
        source = "Ahmet Yılmaz İstanbul'a gitti. Ankara Üniversitesi'nde çalışıyor."

        masked, ner_mapping = llm_icin_anonimlestir(
            tenant_id,
            session_id,
            source,
            enable_ner=True,
        )

        self.assertEqual(
            set(ner_mapping.values()),
            {"Ahmet Yılmaz", "İstanbul", "Ankara Üniversitesi"},
            msg=f"Beklenen varlıklar bulunamadı. Mapping: {ner_mapping!r}",
        )
        self.assertIn("[NER_KISI_1]", masked)
        self.assertIn("[NER_KONUM_1]'a", masked)
        self.assertIn("[NER_KURUM_1]'nde", masked)
        self.assertNotIn("Ahmet Yılmaz", masked)
        self.assertNotIn("İstanbul", masked)
        self.assertNotIn("Ankara Üniversitesi", masked)

        restored = llm_cevabini_coz(tenant_id, session_id, masked, ner_mapping)
        self.assertEqual(restored, source)


if __name__ == "__main__":
    unittest.main(verbosity=2)
