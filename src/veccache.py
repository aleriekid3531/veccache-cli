'''Deterministic text-to-vector cache backed by SQLite.'''

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sqlite3
import sys
from pathlib import Path

DEFAULT_DB = 'cache.db'
DEFAULT_MODEL = 'hash-v1'
DEFAULT_DIM = 64

SCHEMA = '''
CREATE TABLE IF NOT EXISTS vectors (
    content_hash TEXT PRIMARY KEY,
    text TEXT NOT NULL,
    model TEXT NOT NULL,
    dim INTEGER NOT NULL,
    vector TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    hits INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_vectors_model ON vectors(model, dim);
'''


def content_hash(text: str, model: str = DEFAULT_MODEL, dim: int = DEFAULT_DIM) -> str:
    '''Return the cache key for a text, model, and dimension triple.'''
    if dim <= 0:
        raise ValueError('dim must be positive')
    payload = f'{model}\x00{dim}\x00{text}'.encode('utf-8')
    return hashlib.sha256(payload).hexdigest()


def embed_text(text: str, dim: int = DEFAULT_DIM) -> list[float]:
    '''Build a deterministic normalized vector from SHA-256 blocks.'''
    if dim <= 0:
        raise ValueError('dim must be positive')
    raw = bytearray()
    counter = 0
    while len(raw) < dim:
        block = hashlib.sha256(f'{counter}\x00{text}'.encode('utf-8')).digest()
        raw.extend(block)
        counter += 1
    values = [(byte / 127.5) - 1.0 for byte in raw[:dim]]
    norm = math.sqrt(sum(value * value for value in values)) or 1.0
    return [round(value / norm, 8) for value in values]


def parse_vector(raw: str) -> list[float]:
    '''Parse a JSON vector payload and validate its shape.'''
    data = json.loads(raw)
    if not isinstance(data, list):
        raise ValueError('vector payload is not a list')
    return [float(value) for value in data]


def cosine(left: list[float], right: list[float]) -> float:
    '''Return cosine similarity for two vectors of equal length.'''
    if len(left) != len(right):
        raise ValueError('vector dimensions differ')
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left)) or 1.0
    right_norm = math.sqrt(sum(value * value for value in right)) or 1.0
    return dot / (left_norm * right_norm)


class VectorCache:
    '''SQLite-backed cache for content-addressed vectors.'''

    def __init__(self, db_path: str | Path, dim: int = DEFAULT_DIM) -> None:
        if dim <= 0:
            raise ValueError('dim must be positive')
        self.db_path = Path(db_path)
        self.dim = dim
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> VectorCache:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def get(
        self,
        text: str,
        model: str = DEFAULT_MODEL,
        store_miss: bool = True,
    ) -> dict[str, object]:
        '''Return a cached vector or compute and store one on a miss.'''
        key = content_hash(text, model, self.dim)
        row = self._conn.execute(
            'SELECT content_hash, model, dim, vector, hits FROM vectors WHERE content_hash = ?',
            (key,),
        ).fetchone()
        if row is not None:
            self._conn.execute(
                'UPDATE vectors SET hits = hits + 1 WHERE content_hash = ?',
                (key,),
            )
            self._conn.commit()
            return {
                'cache_hit': True,
                'content_hash': key,
                'model': row['model'],
                'dim': row['dim'],
                'vector': parse_vector(row['vector']),
                'hits': int(row['hits']) + 1,
            }
        vector = embed_text(text, self.dim)
        if store_miss:
            self.put(text, vector, model=model)
        return {
            'cache_hit': False,
            'content_hash': key,
            'model': model,
            'dim': self.dim,
            'vector': vector,
            'hits': 0,
        }

    def put(
        self,
        text: str,
        vector: list[float],
        model: str = DEFAULT_MODEL,
    ) -> str:
        '''Store a vector and return its content hash.'''
        if len(vector) != self.dim:
            raise ValueError(f'expected {self.dim} values, got {len(vector)}')
        key = content_hash(text, model, self.dim)
        payload = json.dumps(vector, separators=(',', ':'))
        self._conn.execute(
            'INSERT INTO vectors(content_hash, text, model, dim, vector) '
            'VALUES(?, ?, ?, ?, ?) '
            'ON CONFLICT(content_hash) DO UPDATE SET '
            'text = excluded.text, model = excluded.model, dim = excluded.dim, vector = excluded.vector',
            (key, text, model, self.dim, payload),
        )
        self._conn.commit()
        return key

    def stats(self) -> dict[str, object]:
        '''Return aggregate cache counters.'''
        row = self._conn.execute(
            'SELECT COUNT(*) AS entries, COALESCE(SUM(hits), 0) AS hits, '
            'COALESCE(MAX(dim), 0) AS max_dim FROM vectors'
        ).fetchone()
        return {
            'entries': int(row['entries']),
            'hits': int(row['hits']),
            'max_dim': int(row['max_dim']),
            'db': str(self.db_path),
        }

    def clear(self) -> int:
        '''Delete all cached rows and return the removed count.'''
        cursor = self._conn.execute('DELETE FROM vectors')
        self._conn.commit()
        return cursor.rowcount


def build_parser() -> argparse.ArgumentParser:
    '''Create the command line parser.'''
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument('--db', default=DEFAULT_DB, help='SQLite database path')
    common.add_argument('--dim', type=int, default=DEFAULT_DIM, help='vector width')

    parser = argparse.ArgumentParser(prog='veccache', description=__doc__)
    subparsers = parser.add_subparsers(dest='command', required=True)

    get_parser = subparsers.add_parser('get', parents=[common], help='read or compute a vector')
    get_parser.add_argument('text', help='source text')
    get_parser.add_argument('--model', default=DEFAULT_MODEL, help='model namespace')
    get_parser.add_argument('--json', action='store_true', dest='as_json', help='print JSON')
    get_parser.add_argument('--no-store', action='store_true', help='skip writes on a miss')

    put_parser = subparsers.add_parser('put', parents=[common], help='store a vector')
    put_parser.add_argument('text', help='source text')
    put_parser.add_argument('--model', default=DEFAULT_MODEL, help='model namespace')
    put_parser.add_argument('--vector', help='JSON vector; generated when omitted')

    subparsers.add_parser('stats', parents=[common], help='print cache counters')
    subparsers.add_parser('clear', parents=[common], help='remove cached rows')
    return parser


def _print_get_result(result: dict[str, object], as_json: bool) -> None:
    if as_json:
        print(json.dumps(result, sort_keys=True))
        return
    hit = 'true' if result['cache_hit'] else 'false'
    hash_value = result['content_hash']
    dim_value = result['dim']
    print(f'hash={hash_value} hit={hit} dim={dim_value}')
    print(json.dumps(result['vector'], separators=(',', ':')))


def main(argv: list[str] | None = None) -> int:
    '''Run the command line interface.'''
    args = build_parser().parse_args(argv)
    try:
        with VectorCache(args.db, args.dim) as cache:
            if args.command == 'get':
                result = cache.get(args.text, model=args.model, store_miss=not args.no_store)
                _print_get_result(result, args.as_json)
                return 0
            if args.command == 'put':
                if args.vector:
                    vector = parse_vector(args.vector)
                    if len(vector) != args.dim:
                        raise ValueError(f'expected {args.dim} values, got {len(vector)}')
                else:
                    vector = embed_text(args.text, args.dim)
                key = cache.put(args.text, vector, model=args.model)
                print(json.dumps({'content_hash': key, 'dim': args.dim, 'stored': True}, sort_keys=True))
                return 0
            if args.command == 'stats':
                print(json.dumps(cache.stats(), sort_keys=True))
                return 0
            if args.command == 'clear':
                print(json.dumps({'removed': cache.clear()}, sort_keys=True))
                return 0
    except (ValueError, sqlite3.Error, json.JSONDecodeError) as exc:
        print(f'veccache: {exc}', file=sys.stderr)
        return 2
    return 1


if __name__ == '__main__':
    raise SystemExit(main())
