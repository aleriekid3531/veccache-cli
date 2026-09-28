import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from src.veccache import VectorCache, content_hash, cosine, embed_text, main, parse_vector


class HashingTests(unittest.TestCase):
    def test_hash_depends_on_model_and_dim(self):
        base = content_hash('alpha')
        self.assertNotEqual(base, content_hash('alpha', model='other'))
        self.assertNotEqual(base, content_hash('alpha', dim=32))
        self.assertEqual(base, content_hash('alpha'))

    def test_embedding_is_deterministic_and_normalized(self):
        first = embed_text('cron jobs', 32)
        second = embed_text('cron jobs', 32)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 32)
        self.assertAlmostEqual(cosine(first, second), 1.0, places=6)
        self.assertNotEqual(first, embed_text('cron jobs', 64))

    def test_parse_vector_rejects_non_list(self):
        with self.assertRaises(ValueError):
            parse_vector(json.dumps({'x': 1}))


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / 'cache.db'
        self.cache = VectorCache(self.db, dim=16)

    def tearDown(self):
        self.cache.close()
        self.tmp.cleanup()

    def test_get_miss_then_hit(self):
        first = self.cache.get('nightly backup')
        self.assertFalse(first['cache_hit'])
        second = self.cache.get('nightly backup')
        self.assertTrue(second['cache_hit'])
        self.assertEqual(second['hits'], 1)
        self.assertEqual(first['content_hash'], second['content_hash'])
        self.assertEqual(first['vector'], second['vector'])

    def test_put_and_stats(self):
        vector = embed_text('rotate logs', 16)
        key = self.cache.put('rotate logs', vector)
        self.assertEqual(key, content_hash('rotate logs', dim=16))
        stats = self.cache.stats()
        self.assertEqual(stats['entries'], 1)
        self.assertEqual(stats['max_dim'], 16)
        self.assertEqual(self.cache.clear(), 1)
        self.assertEqual(self.cache.stats()['entries'], 0)

    def test_dimension_guard(self):
        with self.assertRaises(ValueError):
            self.cache.put('x', [0.0, 1.0])


class CliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = str(Path(self.tmp.name) / 'cache.db')

    def tearDown(self):
        self.tmp.cleanup()

    def run_cli(self, *args):
        out = io.StringIO()
        err = io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(list(args))
        return code, out.getvalue(), err.getvalue()

    def test_get_json_roundtrip(self):
        code, out, _ = self.run_cli('get', 'cron every minute', '--db', self.db, '--dim', '8', '--json')
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertFalse(payload['cache_hit'])
        self.assertEqual(payload['dim'], 8)
        code, out, _ = self.run_cli('get', 'cron every minute', '--db', self.db, '--dim', '8', '--json')
        self.assertEqual(code, 0)
        self.assertTrue(json.loads(out)['cache_hit'])

    def test_invalid_dimension_exits_two(self):
        code, _, err = self.run_cli('get', 'x', '--db', self.db, '--dim', '0')
        self.assertEqual(code, 2)
        self.assertIn('dim', err)


if __name__ == '__main__':
    unittest.main()
