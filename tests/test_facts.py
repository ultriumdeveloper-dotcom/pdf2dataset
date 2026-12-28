"""Facts a published table can prove (KDIGO 2024). The examples are made up."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pdf2dataset import facts  # noqa: E402


class Facts(unittest.TestCase):
    def test_provable_mistakes_are_caught(self):
        for q, a in [
            ("A woman of 70 has an eGFR of 47 mL/min/1.73 m\u00b2 for a year.", "This is chronic kidney disease (CKD) stage 3b."),
            ("Her eGFR is 22 ml/min per 1.73 m2.", "She has stage 3b chronic kidney disease."),
            ("an estimated GFR of 72 mL/minute/1.73 m2 with kidney cysts", "This is stage 1 CKD."),
            ("The uACR is 90 mg/mmol.", "This is microalbuminuria."),
        ]:
            self.assertTrue(facts.check(q, a), (q, a))

    def test_good_or_unclear_answers_are_left_alone(self):
        for q, a in [
            ("eGFR of 45 mL/min/1.73 m\u00b2", "This is CKD stage G3a."),
            ("eGFR of 45 mL/min/1.73 m\u00b2", "This is stage 3 chronic kidney disease."),
            ("eGFR fell from 60 mL/min to 35 mL/min", "He now has stage 3b CKD."),
            ("A man with stage 4 CKD", "In CKD, as the GFR falls below 30 mL/minute, stage 4 CKD follows."),
            ("eGFR of 50 mL/min", "He has AKI stage 2 on top of CKD."),
            ("a urine albumin/creatinine ratio of 300 mg/g", "This is macroalbuminuria."),
        ]:
            self.assertFalse(facts.check(q, a), (q, a))


if __name__ == "__main__":
    unittest.main()
