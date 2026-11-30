"""Тесты правил автоматического размещения баннеров (таблица из ТЗ + границы)."""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clipforge_banner import banner_trigger_times, banner_trigger_times_for_clip


def t(m, s=0.0):
    return m * 60.0 + s


class BannerTriggerTable(unittest.TestCase):
    CASES = [
        (t(0, 8), []),
        (t(0, 10), []),
        (t(0, 12), [6]),
        (t(0, 30), [15]),
        (t(0, 50), [25]),
        (t(1, 0), [30]),
        (t(1, 10), [30]),
        (t(1, 12), [30, 66]),
        (t(1, 20), [30, 70]),
        (t(1, 30), [30, 75]),
        (t(2, 0), [30, 90]),
        (t(2, 30), [30, 90, 135]),
        (t(3, 12), [30, 90, 150, 186]),
    ]

    def test_spec_table(self):
        for duration, expected in self.CASES:
            with self.subTest(duration=duration):
                got = banner_trigger_times(duration)
                self.assertEqual(len(got), len(expected), got)
                for a, b in zip(got, expected):
                    self.assertAlmostEqual(a, b, places=6)


class BannerTriggerBoundaries(unittest.TestCase):
    def test_remainder_exactly_10s_gives_none(self):
        self.assertEqual(banner_trigger_times(70.0), [30.0])

    def test_remainder_just_over_10s_uses_milliseconds(self):
        got = banner_trigger_times(70.001)
        self.assertEqual(len(got), 2)
        self.assertAlmostEqual(got[1], 60.0 + 0.001 / 2 + 5.0, places=6)

    def test_just_below_10s(self):
        self.assertEqual(banner_trigger_times(9.999), [])

    def test_no_rounding_of_duration(self):
        got = banner_trigger_times(12.4)
        self.assertAlmostEqual(got[0], 6.2, places=6)

    def test_exact_minute_has_no_tail_trigger(self):
        self.assertEqual(banner_trigger_times(180.0), [30.0, 90.0, 150.0])

    def test_invalid_input(self):
        for bad in (0, -5, float("nan"), float("inf"), None, "abc"):
            with self.subTest(bad=bad):
                self.assertEqual(banner_trigger_times(bad), [])

    def test_clip_offset_applied(self):
        got = banner_trigger_times_for_clip(100.0, 112.0)
        self.assertEqual(len(got), 1)
        self.assertAlmostEqual(got[0], 106.0, places=6)

    def test_monotonic_and_inside_duration(self):
        for d in (12.0, 61.5, 125.25, 599.9, 3600.0):
            got = banner_trigger_times(d)
            self.assertEqual(got, sorted(got))
            self.assertTrue(all(0 < x < d for x in got))


if __name__ == "__main__":
    unittest.main()
