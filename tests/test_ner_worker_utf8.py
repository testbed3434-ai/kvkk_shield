import io
import json
import unittest

from kvkk_shield.ner_worker import _decode_input_line, _encode_output_line, _iter_input_lines
from kvkk_shield.ner_backend import entities_to_mask


class WorkerUtf8ProtocolTests(unittest.TestCase):
    def test_utf8_request_decodes_turkish_text_exactly(self):
        text = "Ahmet Yılmaz İstanbul'a gitti. Ankara Üniversitesi'nde çalışıyor."
        raw = (json.dumps({"text": text}, ensure_ascii=False) + "\n").encode("utf-8")
        decoded = _decode_input_line(raw)
        self.assertEqual(json.loads(decoded)["text"], text)

    def test_binary_input_stream_preserves_unicode_and_offsets(self):
        text = "Ahmet Yılmaz İstanbul'a gitti. Ankara Üniversitesi'nde çalışıyor."
        payload = {"text": text}
        stream = io.BytesIO((json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8"))
        line = next(_iter_input_lines(stream))
        received = json.loads(line)["text"]
        self.assertEqual(received, text)
        self.assertEqual(len(received), 65)
        self.assertEqual(received[13:21], "İstanbul")
        self.assertEqual(received[31:50], "Ankara Üniversitesi")

    def test_response_is_utf8_json_line(self):
        payload = {"ok": True, "text": "Çağrı, İstanbul ve Yalova"}
        raw = _encode_output_line(payload)
        self.assertTrue(raw.endswith(b"\n"))
        self.assertEqual(json.loads(raw.decode("utf-8")), payload)

    def test_entity_masking_keeps_turkish_suffixes_outside_placeholder(self):
        text = "Ahmet Yılmaz İstanbul'a gitti. Ankara Üniversitesi'nde çalışıyor."
        masked, mapping = entities_to_mask(
            text,
            [(0, 12, "KISI"), (13, 21, "KONUM"), (31, 50, "KURUM")],
        )
        self.assertEqual(
            masked,
            "[NER_KISI_1] [NER_KONUM_1]'a gitti. [NER_KURUM_1]'nde çalışıyor.",
        )
        self.assertEqual(mapping["[NER_KISI_1]"], "Ahmet Yılmaz")
        self.assertEqual(mapping["[NER_KONUM_1]"], "İstanbul")
        self.assertEqual(mapping["[NER_KURUM_1]"], "Ankara Üniversitesi")


if __name__ == "__main__":
    unittest.main()
