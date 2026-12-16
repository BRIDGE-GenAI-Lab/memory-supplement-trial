import unittest

from run_trial_v3 import format_duration, format_progress_line


class ProgressFormatTests(unittest.TestCase):
    def test_format_duration_uses_compact_terminal_strings(self):
        self.assertEqual(format_duration(0), "0s")
        self.assertEqual(format_duration(65), "1m 05s")
        self.assertEqual(format_duration(3661), "1h 01m")

    def test_format_progress_line_includes_bar_counts_elapsed_and_eta(self):
        line = format_progress_line(
            completed_cells=12,
            total_cells=144,
            completed_records=12,
            error_count=0,
            parse_error_count=0,
            elapsed_seconds=60,
            bar_width=12,
        )

        self.assertIn("[#-----------]", line)
        self.assertIn("12/144 cells", line)
        self.assertIn("8.3%", line)
        self.assertIn("records=12", line)
        self.assertIn("errors=0", line)
        self.assertIn("parse=0", line)
        self.assertIn("elapsed=1m 00s", line)
        self.assertIn("eta=11m 00s", line)
        self.assertNotIn("\n", line)

    def test_format_progress_line_handles_initial_state(self):
        line = format_progress_line(
            completed_cells=0,
            total_cells=144,
            completed_records=0,
            error_count=0,
            parse_error_count=0,
            elapsed_seconds=0,
            bar_width=10,
        )

        self.assertIn("[----------]", line)
        self.assertIn("0/144 cells", line)
        self.assertIn("0.0%", line)
        self.assertIn("eta=calculating", line)


if __name__ == "__main__":
    unittest.main()
