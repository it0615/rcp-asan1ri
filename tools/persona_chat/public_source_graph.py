"""Read-only SQLite graph built from reviewed public catalog metadata."""

from contextlib import closing, contextmanager
from pathlib import Path
import re
import sqlite3


def _normalize(label):
    return re.sub(r'[^a-z0-9가-힣]', '', label.lower())


def _edges(records):
    result = set()
    for row in records:
        result.add((row['id'], 'scope', row['scope']))
        result.update((row['id'], 'topic', label) for topic in row['topics']
                      if (label := _normalize(topic)))
        if 'place' in row:
            result.add((row['id'], 'place', row['place']))
    return result


def build_public_graph(catalog_path, output):
    from .public_guide import PublicCatalog

    catalog = PublicCatalog(catalog_path)
    with closing(sqlite3.connect(':memory:')) as db:
        db.executescript('''
            CREATE TABLE catalog (sha256 TEXT PRIMARY KEY);
            CREATE TABLE edges (
                source TEXT NOT NULL,
                kind TEXT NOT NULL,
                label TEXT NOT NULL,
                PRIMARY KEY (source, kind, label)
            ) WITHOUT ROWID;
            CREATE INDEX edges_by_node ON edges (kind, label, source);
        ''')
        with db:
            db.execute('INSERT INTO catalog VALUES (?)', (catalog.sha256,))
            db.executemany('INSERT INTO edges VALUES (?, ?, ?)', sorted(_edges(catalog.documents)))
        contents = db.serialize()
    with Path(output).open('xb') as handle:
        handle.write(contents)


@contextmanager
def _read_snapshot(contents):
    with closing(sqlite3.connect(':memory:')) as db:
        db.deserialize(contents)
        db.execute('PRAGMA trusted_schema = OFF')
        db.execute('PRAGMA query_only = ON')
        yield db


class PublicSourceGraph:
    def __init__(self, path, catalog_sha256, records):
        try:
            self._contents = Path(path).read_bytes()
            with _read_snapshot(self._contents) as db:
                digest = db.execute('SELECT sha256 FROM catalog').fetchall()
                edges = set(db.execute('SELECT source, kind, label FROM edges'))
                if digest != [(catalog_sha256,)] or edges != _edges(records):
                    raise ValueError('public source graph does not match the catalog')
        except (OSError, sqlite3.Error) as error:
            raise ValueError('could not read the public source graph') from error
        self.node_count = len(records) + len({(kind, label) for _, kind, label in edges})
        self.edge_count = len(edges)

    def neighbors(self, seed, question, *, named_places, location_requested):
        """Follow a source-to-node-to-source path using query-relevant nodes."""
        compact = _normalize(question)
        try:
            with _read_snapshot(self._contents) as db:
                paths = db.execute('''
                    SELECT entry.kind, entry.label, exit.source
                    FROM edges AS entry
                    JOIN edges AS exit USING (kind, label)
                    WHERE entry.source = ? AND exit.source <> entry.source
                      AND entry.kind IN ('place', 'topic')
                      AND (entry.kind = 'place' OR (
                          SELECT count(*) FROM edges AS all_links
                          WHERE all_links.kind = entry.kind AND all_links.label = entry.label
                      ) <= 4)
                    ORDER BY entry.kind, entry.label, exit.source
                ''', (seed,)).fetchall()
        except sqlite3.Error as error:
            raise ValueError('could not query the public source graph') from error
        return dict.fromkeys(ident for kind, label, ident in paths
                             if (kind == 'place' and (label in named_places
                                                      or (not named_places and location_requested)))
                             or (kind == 'topic' and len(label) >= 3 and label in compact))


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    build_public_graph(args.catalog, args.output)


if __name__ == '__main__':
    main()
