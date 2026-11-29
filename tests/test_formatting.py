import unittest

from src.formatting import (
    format_count,
    format_decimal,
    format_distance,
    format_percent,
    format_time,
    percentage_point_change,
    safe_relative_change,
)


class FormattingTests(unittest.TestCase):
    def test_distance_and_time_formatting(self):
        self.assertEqual(format_distance(125.4), "125.4 km")
        self.assertEqual(format_time(480), "480 min")
        self.assertEqual(format_percent(85.5555), "85.56%")
        self.assertEqual(format_percent(85.5), "85.5%")
        self.assertEqual(format_decimal(15.5), "15.5")
        self.assertEqual(format_decimal(15.5, fixed=True), "15.50")
        self.assertEqual(format_count(1500, "stores"), "1,500 stores")

    def test_safe_relative_change(self):
        self.assertEqual(safe_relative_change(100, 85), "-15%")
        self.assertEqual(safe_relative_change(0, 10), "N/A")
        self.assertEqual(safe_relative_change(None, 10), "N/A")

    def test_percentage_point_change(self):
        self.assertEqual(
            percentage_point_change(65, 75),
            "+10 percentage points",
        )
        self.assertEqual(
            percentage_point_change(None, 75),
            "N/A",
        )


if __name__ == "__main__":
    unittest.main()
