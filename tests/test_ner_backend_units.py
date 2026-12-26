import unittest

from kvkk_shield.ner_backend import entities_to_mask


class EntityMaskingTests(unittest.TestCase):
    def test_masks_multiple_entities_from_right_to_left(self):
        text = "Ayşe Yılmaz, Yalova'da çalışıyor."
        masked, mapping = entities_to_mask(
            text,
            [
                (0, 11, "KISI"),
                (13, 19, "KONUM"),
            ],
        )
        self.assertEqual(masked, "[NER_KISI_1], [NER_KONUM_1]'da çalışıyor.")
        self.assertEqual(mapping["[NER_KISI_1]"], "Ayşe Yılmaz")
        self.assertEqual(mapping["[NER_KONUM_1]"], "Yalova")

    def test_handles_turkish_unicode_offsets(self):
        text = "Çağrı Öztürk geldi."
        masked, mapping = entities_to_mask(text, [(0, 12, "KISI")])
        self.assertEqual(masked, "[NER_KISI_1] geldi.")
        self.assertEqual(mapping["[NER_KISI_1]"], "Çağrı Öztürk")

    def test_ignores_invalid_and_overlapping_offsets(self):
        text = "Melek Dağ ve Yalova"
        masked, mapping = entities_to_mask(
            text,
            [
                (0, 9, "KISI"),
                (2, 9, "KISI"),  # overlaps; ignored
                (-1, 5, "KISI"),
                (10, 22, "KONUM"),  # out of range; ignored
                (13, 19, "KONUM"),
            ],
        )
        self.assertEqual(masked, "[NER_KISI_1] ve [NER_KONUM_1]")
        self.assertEqual(mapping["[NER_KISI_1]"], "Melek Dağ")
        self.assertEqual(mapping["[NER_KONUM_1]"], "Yalova")

    def test_unknown_entity_labels_are_not_masked(self):
        text = "Yalova ve Ayşe"
        masked, mapping = entities_to_mask(text, [(0, 6, "MISC"), (10, 14, "KISI")])
        self.assertEqual(masked, "Yalova ve [NER_KISI_1]")
        self.assertEqual(mapping, {"[NER_KISI_1]": "Ayşe"})


if __name__ == "__main__":
    unittest.main()
