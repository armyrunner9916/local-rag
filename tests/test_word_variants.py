import unittest
from collections import Counter
from unittest.mock import patch
import rag_search as R


class WordVariantsTests(unittest.TestCase):
    def test_s_form_is_optional_and_conservative(self):
        self.assertEqual(R.evidence_terms('mowing rains', 'mowing in rain'), ['mowing'])
        self.assertEqual(R.evidence_terms('mowing rains', 'mowing in rain', True), ['mowing', 'rain'])
        self.assertEqual(R._tokens('glass bus crisis status', True), ['glass', 'bus', 'crisis', 'status'])
        self.assertEqual(R._tokens('timesheets rains', True), ['timesheet', 'rain'])

    def test_variant_rare_term_changes_the_floor_for_rain(self):
        cfg = {'collections': {'sample': {}}, 'search': {'lexical_normalization': 'simple_s'}}
        hit = {'id':'h', 'file_name':'handbook.md', 'source_path':'handbook.md', 'date':'2025-01-01',
               'page':0, 'vector':[.4796, .8775], 'text':'Rain days: mowing is rescheduled.',
               'status':'final', 'audience':'general', 'doc_kind':'handbook'}
        with patch.object(R, 'load_config', return_value=cfg), patch.object(R, '_live_route', return_value=None), \
             patch.object(R, 'embed_query', return_value=[1., 0.]), patch.object(R, '_hybrid', return_value=[hit]), \
             patch.object(R, 'rare_terms', return_value=['rain']):
            result = R._search('What happens to mowing when it rains?', collection='sample')
        self.assertEqual(result['route'], 'documents')
        self.assertEqual(result['results'][0]['file'], 'handbook.md')

    def test_cache_keys_do_not_mix_modes(self):
        with patch.object(R, 'active_table_name', return_value='v1'), patch.object(R, 'table_name', return_value='t'):
            self.assertNotEqual(R._df_key('a', False), R._df_key('a', True))


if __name__ == '__main__':
    unittest.main()
