import contextlib
import io
import unittest
from unittest.mock import patch

import ingest


class BuildProgressTests(unittest.TestCase):
    def test_missing_or_unreadable_sources_stop_before_embedding(self):
        for reason in ("source folder not found", "not found", "unreadable: OSError: broken"):
            with self.subTest(reason=reason), patch('sys.argv', ['ingest.py', '--collection', 'sample']), \
                 patch.object(ingest.R, 'load_config', return_value={}), \
                 patch.object(ingest.R, 'collection_config', return_value={}), \
                 patch.object(ingest, 'Guard'), patch.object(ingest, 'selftest', return_value=True), \
                 patch.object(ingest, 'collect', return_value=([], [('source', reason)])), \
                 patch.object(ingest, 'build_rows', return_value=([{'tokens': 1}], {})), \
                 patch.object(ingest.R, 'ensure_ollama') as ensure, \
                 contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(SystemExit, 'previous table kept'):
                    ingest.main()
                ensure.assert_not_called()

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
