import unittest

from engine_comparison.benchmarks.multimodal import save_chart


class ChartTests(unittest.TestCase):
    def test_incomplete_measurement(self):
        with self.assertRaisesRegex(ValueError, "Missing timing"):
            save_chart({"Total Pipeline": 2.0}, {})
