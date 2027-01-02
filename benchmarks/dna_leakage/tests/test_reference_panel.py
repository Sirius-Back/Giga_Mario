import unittest

from registry import ALL,MODELS,REFERENCE_PANEL,PLANNED


class Evidence(unittest.TestCase):
    def test_planned_models_are_separate(self):
        self.assertTrue(set(ALL).issubset(REFERENCE_PANEL))
        for task,names in REFERENCE_PANEL.items():
            self.assertTrue(set(names).issubset(set(MODELS)|set(PLANNED["models"])))
        self.assertFalse(set(MODELS)&set(PLANNED["models"]))
