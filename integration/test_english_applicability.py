"""English reports must retain applicability blockers and respect negation."""
import unittest
from research_eva.scoring.effectiveness import _applicability_flags


class EnglishApplicabilityTests(unittest.TestCase):
    def flags(self, reason):
        return _applicability_flags({"reason": reason}, "G001")

    def test_system_requirement_outside_scope(self):
        self.assertTrue(self.flags("The system requirement exceeds the research scope."))
        self.assertTrue(self.flags("The generated experiment is not applicable."))
        self.assertTrue(self.flags("Requirement applicability remains uncertain."))

    def test_negated_concern_is_not_a_blocker(self):
        self.assertFalse(self.flags("The system requirement does not exceed the research scope."))
        self.assertFalse(self.flags("No evidence suggests the system requirement exceeds the scope."))
        self.assertFalse(self.flags("The author experiment is not applicable."))
        self.assertFalse(self.flags("The system experiment tests whether the method exceeds its operating scope."))


if __name__ == "__main__":
    unittest.main()
