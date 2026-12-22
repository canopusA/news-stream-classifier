import json
import tempfile
import unittest
import uuid
from pathlib import Path
from producer.main import SAMPLES, CATEGORIES, load_csv, make_event, parse_args


class ProducerTests(unittest.TestCase):
    def test_event(self):
        event = make_event(SAMPLES[0], 'synthetic')
        uuid.UUID(event['id'])
        self.assertNotEqual(event['id'], make_event(SAMPLES[0], 'synthetic')['id'])
        self.assertEqual(event['source'], 'synthetic')
        self.assertEqual(event['expected_category'], SAMPLES[0][0])
        self.assertTrue(event['created_at'].endswith('+00:00'))
        self.assertEqual(json.loads(json.dumps(event)), event)

    def test_categories(self):
        self.assertEqual({x[0] for x in SAMPLES}, set(CATEGORIES.values()))

    def test_csv(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'test.csv'
            p.write_text('"Class Index","Title","Description"\n4,"New chip","Faster, smaller"\n', encoding='utf8')
            self.assertEqual(load_csv(p), [('Sci/Tech', 'New chip Faster, smaller')])

    def test_bad_csv(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'test.csv'
            p.write_text('5,Title,Body\n', encoding='utf8')
            with self.assertRaises(ValueError):
                load_csv(p)

    def test_arguments(self):
        args = parse_args(['--count', '0', '--rate', '5'])
        self.assertEqual((args.count, args.rate), (0, 5))
