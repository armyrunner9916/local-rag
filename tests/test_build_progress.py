import contextlib
import io
import unittest

import ingest


class BuildProgressTests(unittest.TestCase):
    def test_records_successful_stage(self):
        timings = {}
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            with ingest.build_phase('embed passages', timings):
                pass
        self.assertIn('embed passages: started', output.getvalue())
        self.assertIn('embed passages: complete', output.getvalue())
        self.assertGreaterEqual(timings['embed passages'], 0)

    def test_records_failed_stage_and_propagates_error(self):
        timings = {}
        output = io.StringIO()
        with contextlib.redirect_stdout(output), self.assertRaisesRegex(RuntimeError, 'failure'):
            with ingest.build_phase('create keyword index', timings):
                raise RuntimeError('failure')
        self.assertIn('create keyword index: failed', output.getvalue())
        self.assertNotIn('create keyword index: complete', output.getvalue())
        self.assertIn('create keyword index', timings)


if __name__ == '__main__':
    unittest.main()
