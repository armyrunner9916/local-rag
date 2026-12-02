import json
import unittest
from unittest.mock import Mock, patch

import support_checker as checker
import compare_support


def response(value):
    result = Mock()
    result.json.return_value = {'message': {'content': json.dumps(value)}}
    return result


class SupportCheckerTests(unittest.TestCase):
    def test_accepts_exact_quote_and_sends_local_json_request(self):
        with patch.object(checker.httpx, 'post', return_value=response({'supported': True, 'evidence': 'due Friday'})) as post:
            result = checker.check('When?', 'The payment is due Friday.', model='mock')
        self.assertTrue(result['supported'])
        self.assertFalse(post.call_args.kwargs['trust_env'])
        self.assertEqual(post.call_args.kwargs['json']['model'], 'mock')
        self.assertEqual(post.call_args.kwargs['json']['format'], checker.SCHEMA)

    def test_rejects_unsupported_quote_and_invalid_data(self):
        for value in ({'supported': True, 'evidence': 'made up quotation'},
                      {'supported': 'true', 'evidence': 'due Friday'},
                      {'supported': True, 'evidence': ''}):
            with self.subTest(value=value), patch.object(checker.httpx, 'post', return_value=response(value)):
                with self.assertRaises(ValueError):
                    checker.check('When?', 'The payment is due Friday.')

    def test_unsupported_is_not_a_guess(self):
        with patch.object(checker.httpx, 'post', return_value=response({'supported': False, 'evidence': 'ignored'})):
            self.assertEqual(checker.check('When?', 'No date given.'), {'supported': False, 'evidence': ''})

    def test_remote_and_credentials_urls_rejected_before_request(self):
        for url in ('https://example.com', 'http://example.com', 'http://user@localhost:11434'):
            with self.subTest(url=url), patch.object(checker.httpx, 'post') as post:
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


if __name__ == '__main__':
    unittest.main()
