import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

import support_checker as checker
import compare_support


def response(value):
    return {'message': {'content': json.dumps(value)}}


class SupportCheckerTests(unittest.TestCase):
    def test_local_http_does_not_require_certificate_store(self):
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass
            def do_GET(self):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"models": []}')

        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with patch('ssl.create_default_context', side_effect=RuntimeError('bad certificate store')):
                data = checker.local_json(f'http://127.0.0.1:{server.server_port}', '/api/tags')
            self.assertEqual(data, {'models': []})
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_accepts_exact_quote_and_sends_local_json_request(self):
        with patch.object(checker, 'local_json', return_value=response({'supported': True, 'evidence': 'due Friday'})) as post:
            result = checker.check('When?', 'The payment is due Friday.', model='mock')
        self.assertTrue(result['supported'])
        self.assertEqual(post.call_args.args[2]['model'], 'mock')
        self.assertEqual(post.call_args.args[2]['format'], checker.SCHEMA)
        self.assertEqual(post.call_args.args[2]['options']['num_ctx'], 4096)

    def test_qwen35_requests_non_thinking_json(self):
        with patch.object(checker, 'local_json', return_value=response({'supported': False, 'evidence': ''})) as post:
            checker.check('When?', 'No time.', model='qwen3.5:0.8b')
        self.assertIs(post.call_args.args[2]['think'], False)
        with patch.object(checker, 'local_json', return_value=response({'supported': False, 'evidence': ''})) as post:
            checker.check('When?', 'No time.', model='qwen2.5:1.5b')
        self.assertNotIn('think', post.call_args.args[2])

    def test_model_name_normalization_preserves_namespaces(self):
        self.assertEqual(compare_support.canonical_model_name('LiquidAI/lfm2.5-1.2b-instruct'),
                         'liquidai/lfm2.5-1.2b-instruct:latest')
        self.assertEqual(compare_support.canonical_model_name('liquidai/lfm2.5-1.2b-instruct:latest'),
                         'liquidai/lfm2.5-1.2b-instruct:latest')
        self.assertNotEqual(compare_support.canonical_model_name('one/model'),
                            compare_support.canonical_model_name('two/model'))

    def test_memory_snapshot_is_only_for_requested_model(self):
        payload = {'models': [{'name': 'other:latest', 'size': 900},
                              {'name': 'liquidai/model:latest', 'size': 100, 'size_vram': 80, 'context_length': 4096}]}
        result = compare_support.memory_snapshot('LiquidAI/model', payload)
        self.assertEqual(result['size_bytes'], 100)
        self.assertEqual(result['size_vram_bytes'], 80)
        self.assertIsNone(compare_support.memory_snapshot('absent', payload))

    def test_rejects_unsupported_quote_and_invalid_data(self):
        for value in ({'supported': True, 'evidence': 'made up quotation'},
                      {'supported': 'true', 'evidence': 'due Friday'},
                      {'supported': True, 'evidence': ''}):
            with self.subTest(value=value), patch.object(checker, 'local_json', return_value=response(value)):
                with self.assertRaises(ValueError):
                    checker.check('When?', 'The payment is due Friday.')

    def test_unsupported_is_not_a_guess(self):
        with patch.object(checker, 'local_json', return_value=response({'supported': False, 'evidence': 'ignored'})):
            self.assertEqual(checker.check('When?', 'No date given.'), {'supported': False, 'evidence': ''})

    def test_remote_and_credentials_urls_rejected_before_request(self):
        for url in ('https://example.com', 'http://example.com', 'http://user@localhost:11434', 'http://localhost:11434/path'):
            with self.subTest(url=url), patch.object(checker, 'local_json') as post:
                with self.assertRaises(ValueError):
                    checker.check('q', 'p', url=url)
                post.assert_not_called()

    def test_summary_does_not_count_checker_error_as_an_accepted_passage(self):
        rows = [{'question': 'absent?', 'kind': 'unanswerable',
                 'response': {'results': [{'file': 'a.md', 'text': 'some text'}]}}]
        with patch.object(compare_support.S, 'check', side_effect=ValueError('invalid quotation')):
            summary = compare_support.checker_summary(rows, 'mock', 'sample')
        self.assertEqual(summary['unanswerable_with_accepted_passages'], 0)
        self.assertEqual(summary['questions_with_checker_errors'], 1)

    def test_models_receive_same_candidates(self):
        rows = [{'question': 'When?', 'kind': 'answerable', 'expected': ['a.md'], 'expected_text': 'due Friday',
                 'response': {'results': [{'file': 'a.md', 'text': 'The payment is due Friday.'}]}}]
        def verdict(question, passage, model):
            return {'supported': model == 'larger', 'evidence': 'due Friday' if model == 'larger' else ''}
        with patch.object(compare_support.S, 'check', side_effect=verdict) as check:
            smaller = compare_support.checker_summary(rows, 'smaller', 'sample')
            larger = compare_support.checker_summary(rows, 'larger', 'sample')
        self.assertEqual(smaller['supporting_hit3'], 0)
        self.assertEqual(larger['supporting_hit3'], 1)
        self.assertEqual(smaller['candidate_checks'], 1)
        self.assertEqual(larger['candidate_checks'], 1)
        self.assertEqual(check.call_args_list[0].args, check.call_args_list[1].args)


if __name__ == '__main__':
    unittest.main()
