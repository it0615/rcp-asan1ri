"""Candidate metadata for interpreting a question against the public archive."""

from collections import defaultdict
import re

from .public_request_plan import _EXCLUSION, _QUOTED, _normal, _places
from .search import frequencies, rank, terms


_PLACE_LIMIT = 8
_SOURCE_LIMIT = 3
_TOPIC_LIMIT = 5
_STORIES_PER_KIND = 3
_ARCHIVE_CONTEXT_LIMIT = 12
_ANSWER_TERM_LIMIT = 8
_AREA_KINDS = frozenset(('행정리', '법정리', '행정구역', '마을', '권역', '면'))
_NUMBER_WITH_UNIT = re.compile(r'(?<![\d.])\d[\d,.]*\s*(?:년도?|월|일|대|평|명|반|세대|가구)')


class PublicPlannerContext:
    """Use approved records for lookup and send only metadata to the planner.

    Dialogue metadata must come from the verified server session. Hints are
    allowed search candidates. The answer pipeline still has to find evidence.
    """

    def __init__(self, ontology, catalog, resident_archive=None):
        self.ontology = ontology
        self.catalog = catalog.records
        self.residents = resident_archive.records if resident_archive is not None else {}
        self._place_ids_by_label = defaultdict(set)
        for label, ids in ontology.aliases.items():
            self._place_ids_by_label[_label_key(label)].update(ids)
        for ident, place in ontology.places.items():
            self._place_ids_by_label[_label_key(place.name)].add(ident)
        self._sources = {
            **{ident: self._source(ident, row, 'official', (row.get('place'),))
               for ident, row in self.catalog.items()},
            **{ident: self._source(ident, row, 'resident', row['places'])
               for ident, row in self.residents.items()},
        }
        self._corpora = []
        for records in (self.catalog, self.residents):
            documents = [{'id': ident, 'text': row['text'],
                          'topics': [*row['topics'], row['title']]}
                         for ident, row in records.items()]
            self._corpora.append((documents, frequencies(documents)))
        names = defaultdict(list)
        for alias, ids in ontology.aliases.items():
            for ident in ids:
                names[ident].append(alias)
        self._place_documents = [{'id': ident, 'text': place.name, 'topics': [place.kind, *names[ident]]}
                                 for ident, place in ontology.places.items()]
        self._place_frequencies = frequencies(self._place_documents)
        by_source = defaultdict(list)
        for ident, place in ontology.places.items():
            if place.kind not in _AREA_KINDS:
                for source in place.source_ids:
                    by_source[source].append(ident)
        self._subject_places = {key: tuple(value) for key, value in by_source.items()}

    def _source(self, ident, row, kind, labels):
        place_ids = []
        for name in labels:
            if name:
                matches = self._place_ids_by_label.get(_label_key(name), ())
                if len(matches) == 1:
                    place_ids.extend(matches)
        return {'id': ident, 'title': row['title'], 'kind': kind,
                'topics': tuple(row['topics']), 'place_ids': self._known_places(place_ids)}

    def _known_places(self, ids):
        return list(dict.fromkeys(ident for ident in ids if ident in self.ontology.places))[:_PLACE_LIMIT]

    def _hint(self, ident, words):
        source = self._sources[ident]
        topics = sorted(source['topics'], key=lambda topic: not words.intersection(terms(topic)))
        return {**source, 'topics': topics[:_TOPIC_LIMIT], 'place_ids': list(source['place_ids'])}

    def _story_entries(self, previous):
        for kind, key in (('resident', 'resident_turns'), ('catalog', 'story_turns')):
            turns = list(enumerate(previous.get(key, ()), start=1))
            if len(turns) > _STORIES_PER_KIND:
                turns = [turns[0], *turns[1 - _STORIES_PER_KIND:]]
            for ordinal, turn in turns:
                source_ids = [ident for ident in turn.get('memory_ids', ()) if ident in self._sources]
                if source_ids:
                    yield f'{kind}:{ordinal}', kind, turn, source_ids[:_SOURCE_LIMIT]

    def resolve_story(self, previous, ref):
        """Return a signed turn only for references offered to the current planner."""
        return next((turn for key, _, turn, _ in self._story_entries(previous or {}) if key == ref), None)

    @staticmethod
    def _answer_terms(text, approved_terms, question_terms):
        shared = [term for term in terms(text) if len(term) <= 32 and term in approved_terms]
        return sorted(shared, key=lambda term: term not in question_terms)[:_ANSWER_TERM_LIMIT]

    def archive_context(self, question, previous):
        """Describe cited evidence in chronological order, including earlier non-story answers."""
        turns = previous.get('archive_turns', previous.get('turns', ()))
        words = set(terms(question))
        entries = {}
        for index, turn in enumerate(turns, 1):
            sources, approved_terms = [], {}
            for ident in turn.get('memory_ids', ()):
                if ident not in self._sources:
                    continue
                hint = self._hint(ident, words)
                hint['place_ids'] = hint['place_ids'] or list(self._subject_places.get(ident, ()))
                if ident in self.catalog:
                    row = self.catalog[ident]
                    hint['publisher'] = row.get('publisher')
                    hint['scope_place_ids'] = self._known_places((row.get('scope'),))
                else:
                    row = self.residents[ident]
                    hint['collection'] = row.get('collection')
                    hint['locator'] = row.get('locator')
                hint['numbers_as_written'] = list(dict.fromkeys(_NUMBER_WITH_UNIT.findall(row['text'])))[:6]
                hint['mentioned_place_ids'] = self._known_places(
                    match.ids[0] for match in _places(_normal(row['text']), self.ontology.aliases) if len(match.ids) == 1)
                approved_terms[ident] = set(terms(' '.join([row['text'], row['title'], *row['topics']])))
                sources.append(hint)
            if not sources:
                continue
            places = self._known_places(
                [*turn.get('place_ids', ()), *(p for item in sources for p in item['place_ids'])])
            document_places = self._known_places(place for source in sources
                                                 for place in (*source['mentioned_place_ids'], *source.get('scope_place_ids', ())))
            record = {'ref': f"archive:{turn.get('archive_ordinal', index)}", 'place_ids': places, 'sources': sources,
                      'place_names': {ident: self.ontology.places[ident].name for ident in (*places, *document_places)}}
            if hints := self._answer_terms(turn.get('assistant', ''), set().union(*approved_terms.values()), words):
                record['answer_terms'] = hints
            answer_items = []
            for item in turn.get('archive_items', ()):
                refs = item['source_ids']
                if not refs or not approved_terms.keys() >= set(refs):
                    continue
                packet_terms = set().union(*(approved_terms[ident] for ident in refs))
                hints = self._answer_terms(item['text'], packet_terms, words)
                labels = self._answer_terms(item['label'], packet_terms, words)
                if hints or labels:
                    answer_items.append({'source_ids': refs, 'terms': hints, 'label_terms': labels})
            if answer_items:
                record['answer_items'] = answer_items
            entries[record['ref']] = (record, turn)
        if len(entries) > _ARCHIVE_CONTEXT_LIMIT:
            keys = list(entries)
            fixed = keys[:1] + keys[-4:]
            def relevance(ref):
                entry, _ = entries[ref]
                topics = {word for source in entry['sources'] for word in terms(' '.join([source['title'], *source['topics']]))}
                named = {word for name in entry['place_names'].values() for word in terms(name)}
                return (2 * len(words.intersection(entry.get('answer_terms', ())))
                        + len(words.intersection(topics | named)))

            topical = sorted(keys[1:-4], key=relevance, reverse=True)
            keep = set(fixed + topical[:_ARCHIVE_CONTEXT_LIMIT - len(fixed)])
            entries = {key: value for key, value in entries.items() if key in keep}
        return entries

    def build(self, question, previous=None, *, visit_places=()):
        previous = previous or {}
        query = _normal(question)
        masked = _QUOTED.sub(lambda match: ' ' * len(match[0]), query)
        active, excluded, omitted = [], set(), []
        for place in _places(masked, self.ontology.aliases):
            if marker := _EXCLUSION.match(masked[place.end:]):
                omitted.append((place.start, place.end + marker.end()))
                excluded.update(place.ids)
            else:
                active.extend(place.ids)
        for start, stop in reversed(omitted):
            query = query[:start] + ' ' + query[stop:]
        mentioned = self._known_places(active)
        excluded.difference_update(mentioned)
        words = set(terms(query))
        visit = self._known_places(visit_places)
        stories = [{'ref': ref, 'kind': kind,
                    'active': kind == 'resident' and turn == previous.get('resident_turn'),
                    'place_ids': self._known_places(turn.get('place_ids', ())),
                    'sources': [self._hint(ident, words) for ident in ids]}
                   for ref, kind, turn, ids in self._story_entries(previous)]
        prior = self._known_places([*visit, *(ident for turn in reversed(previous.get('turns', ()))
                                             for ident in turn.get('place_ids', ()))])
        source_hints = [self._hint(row['id'], words) for docs, df in self._corpora
                        for row in rank(docs, query, _SOURCE_LIMIT, df=df)]
        source_hints = [hint for hint in source_hints
                        if not hint['place_ids'] or not excluded.issuperset(hint['place_ids'])]
        lexical = self._known_places([*(ident for hint in source_hints for ident in hint['place_ids']),
                                     *(doc['id'] for doc in rank(self._place_documents, query, _PLACE_LIMIT,
                                                                 df=self._place_frequencies))])
        place_matches = {}
        for match, ids in (('mentioned', mentioned), ('prior', prior), ('lexical', lexical)):
            for ident in ids:
                if match == 'lexical' and ident in excluded:
                    continue
                place_matches.setdefault(ident, match)
        candidates = [{'id': ident, 'name': self.ontology.places[ident].name,
                       'kind': self.ontology.places[ident].kind, 'match': place_matches[ident]}
                      for ident in list(place_matches)[:_PLACE_LIMIT]]
        return {'place_candidates': candidates, 'visit_place_ids': visit,
                'source_candidates': source_hints, 'previous_stories': stories}


def _label_key(label):
    return ''.join(_normal(label).split())
