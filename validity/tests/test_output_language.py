"""Planning prose must be English while verbatim evidence remains unmodified."""
import unittest
from effectiveness_eva.core.output_language import non_english_planning_fields


class OutputLanguageTests(unittest.TestCase):
    def test_prose_and_evidence_have_different_contracts(self):
        source_text = "\u7814\u7a76\u65b9\u6cd5\u4e0e\u5b9e\u9a8c"
        document = {"claims": [source_text], "evidence": [{"quote": source_text}],
                    "evaluation_pattern": source_text, "description": "Compare against the baseline."}
        self.assertEqual(list(non_english_planning_fields(document)), ["claims/0"])
        self.assertEqual(document["evidence"][0]["quote"], source_text)


if __name__ == "__main__":
    unittest.main()
