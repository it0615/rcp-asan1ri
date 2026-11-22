"""Bounded retrieval over the evidence-backed public projection of the archive graph."""

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path
import re

from .openai_generation import _unique
from .public_archive import SHA256, _safe_text
from .public_request_plan import _normal, _places, plan_request
from .search import frequencies, rank, terms


_MAX_BYTES = 18_000_000
_MAX_RECORDS = 6000
_MAX_RESULTS = 24
_MAX_HOP_RESULTS = 64
_PIN_NAMES = frozenset(('knowledge_graph_manifest_sha256', 'resident_archive_sha256', 'public_catalog_sha256'))
_GRAPH_IDS = {kind: re.compile(rf'RCP-{kind}-[a-f0-9]{{24}}') for kind in 'MSEP'}


@dataclass(frozen=True)
class GraphPlace:
    id: str
    name: str
    aliases: tuple[str, ...]


@dataclass(frozen=True)
class GraphEvent:
    id: str
    name: str
    aliases: tuple[str, ...]


@dataclass(frozen=True)
class GraphStatement:
    id: str
    memory_id: str
    evidence_ids: tuple[str, ...]
    text: str
    place_ids: tuple[str, ...]
    event_ids: tuple[str, ...]
    topics: tuple[str, ...]


@dataclass(frozen=True)
class GraphSeenContext:
    statement_ids: tuple[str, ...] = ()
    memory_ids: tuple[str, ...] = ()
    event_ids: tuple[str, ...] = ()


def _compact(value):
    return re.sub(r'[^\w]', '', _normal(value))


def _quote_key(value):
    return re.sub(r'\s+', ' ', _normal(value)).strip()


def _id(value, kind):
    if not isinstance(value, str) or not _GRAPH_IDS[kind].fullmatch(value):
        raise ValueError('invalid graph identifier')
    return value


def _list(values, *, maximum, minimum=0):
    if not isinstance(values, list) or not minimum <= len(values) <= maximum:
        raise ValueError('invalid graph list')
    return values


def _strings(values, *, maximum, length, minimum=0):
    result = tuple(_list(values, maximum=maximum, minimum=minimum))
    if not all(_safe_text(value, length) for value in result) or len(set(result)) != len(result):
        raise ValueError('invalid graph strings')
    return result


def _entities(rows, kind, model):
    records = {}
    for row in _list(rows, maximum=_MAX_RECORDS):
        if set(row) != {'id', 'name', 'aliases'} or not _safe_text(row['name'], 100):
            raise ValueError('invalid graph entity')
        ident = _id(row['id'], kind)
        if ident in records:
            raise ValueError('duplicate graph entity')
        records[ident] = model(ident, row['name'], _strings(row['aliases'], maximum=24, length=100))
    return records


def _reference_ids(values, records, *, minimum=0):
    result = _strings(values, maximum=32, length=140, minimum=minimum)
    if any(value not in records for value in result):
        raise ValueError('unknown graph reference')
    return result


class PublicKnowledgeGraph:
    def __init__(self, path, evidence_ids, *, catalog_sha256=None, archive_sha256=None,
                 knowledge_graph_manifest_sha256=None):
        """Verify all edges against the release and every statement against approved evidence text."""
        try:
            with Path(path).open('rb') as handle:
                raw = handle.read(_MAX_BYTES + 1)
            if len(raw) > _MAX_BYTES or not isinstance(evidence_ids, Mapping):
                raise ValueError('unavailable evidence or oversized graph')
            data = json.loads(raw, object_pairs_hook=_unique)
            if (set(data) != {'schema_version', 'source_pins', 'statements', 'places', 'events'}
                    or type(data['schema_version']) is not int or data['schema_version'] != 1):
                raise ValueError('unexpected graph schema')
            pins = data['source_pins']
            if (not isinstance(pins, dict) or pins.keys() != _PIN_NAMES
                    or any(not isinstance(value, str) or not SHA256.fullmatch(value) for value in pins.values())):
                raise ValueError('invalid source pins')
            expected = {'public_catalog_sha256': catalog_sha256, 'resident_archive_sha256': archive_sha256,
                        'knowledge_graph_manifest_sha256': knowledge_graph_manifest_sha256}
            if any(value is not None and pins[key] != value for key, value in expected.items()):
                raise ValueError('source pin does not match the public release')
            approved = {ident: _quote_key(row if isinstance(row, str) else row['text'])
                        for ident, row in evidence_ids.items()}
            self.places = _entities(data['places'], 'P', GraphPlace)
            self.events = _entities(data['events'], 'E', GraphEvent)
            self.statements = {}
            for row in _list(data['statements'], maximum=_MAX_RECORDS, minimum=1):
                statement = self._statement(row, approved)
                if statement.id in self.statements:
                    raise ValueError('duplicate graph statement')
                self.statements[statement.id] = statement
        except (AttributeError, KeyError, OSError, TypeError, UnicodeError, ValueError) as error:
            raise ValueError('invalid public knowledge graph') from error

        by_place, by_event, by_memory, by_evidence = (defaultdict(list) for _ in range(4))
        self._docs = []
        for statement in self.statements.values():
            by_memory[statement.memory_id].append(statement.id)
            for ident in statement.place_ids:
                by_place[ident].append(statement.id)
            for ident in statement.event_ids:
                by_event[ident].append(statement.id)
            for ident in statement.evidence_ids:
                by_evidence[ident].append(statement.id)
            labels = (self.events[ident].name for ident in statement.event_ids)
            topics = list(dict.fromkeys((*statement.topics, *labels)))
            self._docs.append({'id': statement.id, 'text': statement.text, 'topics': topics})
        self._by_place = dict(by_place)
        self._by_event = dict(by_event)
        self._by_memory = dict(by_memory)
        self._by_evidence = dict(by_evidence)
        if self.places.keys() != by_place.keys() or self.events.keys() != by_event.keys():
            raise ValueError('invalid public knowledge graph: unattested entity')
        self._df = frequencies(self._docs)

        aliases, canonical_aliases = defaultdict(set), defaultdict(set)
        for place in self.places.values():
            for alias in (place.name, *place.aliases):
                aliases[alias].add(place.id)
                canonical_aliases[_compact(alias)].add(place.id)
        self.aliases = {alias: tuple(sorted(ids)) for alias, ids in aliases.items()}
        groups = sorted({tuple(sorted(ids)) for ids in canonical_aliases.values() if len(ids) > 1})
        markers = {ids: f'ambiguous:{index}' for index, ids in enumerate(groups)}
        self._place_groups = {ref: ids for ids, ref in markers.items()}
        self._request_aliases = {}
        for alias in aliases:
            ids = tuple(sorted(canonical_aliases[_compact(alias)]))
            self._request_aliases[alias] = (markers[ids],) if ids in markers else ids
        self.sha256 = sha256(raw).hexdigest()
        self.state = {'schema_version': 1, 'sha256': self.sha256, 'source_pins': pins,
                      'statements': len(self.statements), 'memories': len(by_memory),
                      'places': len(self.places), 'events': len(self.events), 'evidence': len(by_evidence)}

    def _statement(self, row, approved):
        if set(row) != {'id', 'memory_id', 'evidence_ids', 'text', 'place_ids', 'event_ids', 'topics'}:
            raise ValueError('invalid statement fields')
        evidence = _reference_ids(row['evidence_ids'], approved, minimum=1)
        if not _safe_text(row['text'], 1600) or not (quote := _quote_key(row['text'])):
            raise ValueError('invalid statement text')
        if not any(quote in approved[ident] for ident in evidence):
            raise ValueError('statement has no exact public support')
        return GraphStatement(_id(row['id'], 'S'), _id(row['memory_id'], 'M'), evidence, row['text'],
                              _reference_ids(row['place_ids'], self.places),
                              _reference_ids(row['event_ids'], self.events),
                              _strings(row['topics'], maximum=24, length=120))

    def mentioned_places(self, question):
        plan = plan_request(question, self._request_aliases)
        if any(ident in self._place_groups for ident in plan.places):
            return ()
        return tuple(self.places[ident] for ident in plan.places)

    def related_evidence(self, *, memory_ids=(), event_ids=()):
        """Return only previously approved excerpts attached by an exact projected ID."""
        statements = dict.fromkeys(statement for refs, index in ((memory_ids, self._by_memory),
                                                               (event_ids, self._by_event))
                                   for ident in refs for statement in index.get(ident, ()))
        return tuple(dict.fromkeys(source for ident in statements for source in self.statements[ident].evidence_ids))

    def catalog_candidates(self, question, evidence_ids, limit=3):
        """Rank statements whose evidence is entirely in the allowed official-source slice."""
        scoped = set(evidence_ids)
        statement_ids = {ident for source in scoped for ident in self._by_evidence.get(source, ())
                         if set(self.statements[ident].evidence_ids) <= scoped}
        documents = [row for row in self._docs if row['id'] in statement_ids]
        return tuple(dict.fromkeys(source for hit in rank(documents, question, limit)
                                   for source in self.statements[hit['id']].evidence_ids))

    def seen_context(self, evidence_ids, *, answer_text='', statement_ids=()):
        """Use only fully cited statements; distinguish claims sharing the same excerpt."""
        cited = set(evidence_ids)
        explicit = set(statement_ids)
        candidates = dict.fromkeys(ident for source in evidence_ids for ident in self._by_evidence.get(source, ()))
        answer = _compact(answer_text)
        confirmed = []
        for ident in candidates:
            statement = self.statements[ident]
            if not set(statement.evidence_ids).issubset(cited):
                continue
            if explicit:
                matches = ident in explicit
            elif any(len(self._by_evidence[source]) == 1 for source in statement.evidence_ids):
                matches = True
            else:
                quote = _compact(statement.text)
                matches = len(quote) >= 8 and quote in answer
            if matches:
                confirmed.append(statement)
        return GraphSeenContext(tuple(row.id for row in confirmed),
                                tuple(dict.fromkeys(row.memory_id for row in confirmed)),
                                tuple(dict.fromkeys(ident for row in confirmed for ident in row.event_ids)))

    def _resolve_named_scope(self, groups, question, terms_without_places, events):
        """Require an unambiguous evidence match before choosing between same-label nodes."""
        places = set()
        query_quote = _quote_key(question)
        query_words = set(terms(terms_without_places))
        for group in groups:
            if len(group) == 1:
                places.add(group[0])
                continue
            # A short alias shared by differently named places carries no identity proof.
            if len({_compact(self.places[ident].name) for ident in group}) != 1:
                return None
            names = {word for ident in group for word in terms(self.places[ident].name)}
            exact, topical = set(), set()
            for ident in group:
                for statement_id in self._by_place[ident]:
                    statement = self.statements[statement_id]
                    if events and not events.intersection(statement.event_ids):
                        continue
                    quote = _quote_key(statement.text)
                    if len(quote) >= 8 and quote in query_quote:
                        exact.add(ident)
                    evidence_words = set(terms(' '.join((statement.text, *statement.topics))))
                    if len((query_words - names) & evidence_words) >= 2:
                        topical.add(ident)
            matching = exact or topical
            if len(matching) != 1:
                return None
            places.update(matching)
        return places

    def search(self, question, *, place_ids=(), event_ids=(), exclude_evidence_ids=(),
               exclude_statement_ids=(), exclude_memory_ids=(), exclude_event_ids=(), limit=8):
        """Rank approved statements and expand one verified Memory/Event hop from the best lexical seed."""
        if type(limit) is not int or not 1 <= limit <= _MAX_RESULTS:
            raise ValueError('invalid graph result limit')
        if not isinstance(question, str) or not question.strip() or len(question) > 4000:
            return ()
        named = plan_request(question, self._request_aliases).places
        raw = _normal(question)
        mentions = _places(raw, self._request_aliases)
        if mentions and not named:
            return ()
        for match in reversed(mentions):
            raw = raw[:match.start] + ' ' + raw[match.end:]
        groups = [self._place_groups.get(ident, (ident,)) for ident in named]
        named_ids = {ident for group in groups for ident in group}
        events = set(event_ids)
        if not events.issubset(self.events):
            return ()
        if place_ids:
            places = set(place_ids)
            if groups and (not places.issubset(named_ids) or any(places.isdisjoint(group) for group in groups)):
                return ()
        else:
            places = self._resolve_named_scope(groups, question, raw, events)
            if places is None:
                return ()
        if not places.issubset(self.places):
            return ()

        rejected = set(exclude_statement_ids)
        rejected.update(ident for source in exclude_evidence_ids for ident in self._by_evidence.get(source, ()))
        rejected.update(ident for memory in exclude_memory_ids for ident in self._by_memory.get(memory, ()))
        rejected.update(ident for event in exclude_event_ids for ident in self._by_event.get(event, ()))
        allowed = self.statements.keys() - rejected
        if places:
            allowed.intersection_update(ident for place in places for ident in self._by_place[place])
        if events:
            allowed.intersection_update(ident for event in events for ident in self._by_event[event])
        documents = [doc for doc in self._docs if doc['id'] in allowed]
        primary = rank(documents, raw, limit, df=self._df if len(documents) == len(self._docs) else None)
        if not primary and (places or events):
            primary = documents[:limit]
        if not primary:
            return ()

        seed = self.statements[primary[0]['id']]
        links = [self._by_event[event] for event in seed.event_ids]
        links.append(self._by_memory[seed.memory_id])
        connected = dict.fromkeys(ident for group in links for ident in islice(group, _MAX_HOP_RESULTS)
                                  if ident in allowed and ident != seed.id)
        order = dict.fromkeys((seed.id, *connected, *(doc['id'] for doc in primary)))
        return tuple(self.statements[ident] for ident in islice(order, limit))
