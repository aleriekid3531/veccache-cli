# veccache-cli

Content-addressed cache for text-to-vector responses. The CLI stores vectors in SQLite under a SHA-256 key derived from model, dimension, and input text. It is intended for local jobs that call an embedding service repeatedly, such as cron-driven document indexing.

## Quick start

```sh
python -m src.veccache get "summarize nightly backups" --db cache.db --dim 64 --json
```

```json
{"cache_hit": false, "content_hash": "6f...", "dim": 64, "hits": 0, "model": "hash-v1", "vector": [0.12, ...]}
```

The first call computes and stores a deterministic vector. Repeating the call returns the cached vector and increments the hit count.

## How it works

The cache key is `sha256(model, dimension, text)`. The default `hash-v1` backend is a deterministic local stand-in for an external embedding model: it expands SHA-256 blocks into a fixed-width vector and normalizes the result. This keeps tests and offline cron jobs reproducible. The SQLite table stores the key, source text, model, dimension, JSON vector, creation time, and hit count.

## Commands

| Command | Purpose |
| --- | --- |
| `get TEXT --db PATH` | Return a cached vector or compute and store one. |
| `put TEXT --db PATH` | Store a supplied vector or a generated one. |
| `stats --db PATH` | Print entry, hit, and dimension counts as JSON. |
| `clear --db PATH` | Remove all rows from the cache. |

Common flags: `--dim` sets vector width; `--model` changes the namespace; `--json` prints machine-readable output; `--no-store` skips writes on a miss.

## Output format

`get --json` prints:

```json
{"cache_hit": true, "content_hash": "...", "dim": 64, "hits": 3, "model": "hash-v1", "vector": [...]}
```

- `cache_hit` reports whether the row existed before the call.
- `content_hash` is the primary key and is stable for a fixed model and dimension.
- `hits` is the count after the read that produced the response.
- `vector` is a JSON array of floats with length equal to `--dim`.

`stats --json` prints `entries`, `hits`, `max_dim`, and `db`.

## Example cron job

```sh
#!/bin/sh
set -eu
python -m src.veccache get "daily report $(date +%F)" --db /var/lib/veccache/cache.db --dim 64 --json
```

Use a fixed database path and a fixed `--dim` for stable keys across runs. The command exits `2` on invalid dimensions, malformed vectors, or SQLite errors.

## Development

```sh
git clone https://github.com/aleriekid3531/veccache-cli.git
cd veccache-cli
python -m unittest discover -s tests -v
python -m py_compile src/veccache.py
```

The test suite uses `unittest` and temporary SQLite files only. There are no third-party dependencies.

## Project layout

- `src/veccache.py` contains hashing, the deterministic vector backend, the SQLite cache, and the CLI.
- `tests/test_veccache.py` covers key stability, cache hits, statistics, and CLI error paths.
- `pyproject.toml` declares the project metadata; runtime code uses the standard library only.

## Limitations

The local `hash-v1` backend is not a semantic embedding model. Replace the vector source when integrating a hosted model, while keeping the same content-hash key convention. The cache does not evict entries; clear or prune the database externally.
