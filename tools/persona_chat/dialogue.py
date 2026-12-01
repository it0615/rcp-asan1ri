"""Bounded, immutable server dialogue branches; tokens reveal no conversation."""
import copy
import hashlib
import hmac
import re
import secrets
import threading
import time
from collections import OrderedDict


_STORY_TURN_LIMIT = 16
_ARCHIVE_TURN_LIMIT = 16
_CONTRACT_TURN_LIMIT = 24
_CONTRACT_STATUSES = frozenset(("answer", "unknown", "clarification", "greeting", "identity", "out_of_scope"))
_ARCHIVE_ITEM_LIMIT = 8
PUBLIC_TURN_SOURCE_LIMIT = 24
_TABLE_ROW_LIMIT = 32
_TABLE_COLUMN_LIMIT = 10
_TABLE_CELL_LIMIT = 320
_PHOTO_ID_LIMIT = 64
_SAME_CITATION_ONLY = re.compile(
    r'\s*(?:(?:앞서|앞의|이전과)\s*)?(?:같은|동일한)\s*(?:근거|자료|출처|기록)(?:예요|이에요|입니다)[.!。]?\s*'
)


def _archive_focus(earlier, turn, source_ids):
    """Retain the first and most recent cited answers for references across topics."""
    if not source_ids:
        return earlier
    if earlier and earlier[-1]['memory_ids'] == source_ids:
        prior = earlier[-1]
        same_context = all(prior.get(key) == turn.get(key) for key in ('place_ids', 'archive_items', 'answer_table'))
        if same_context and (prior['assistant'] == turn['assistant'] or _SAME_CITATION_ONLY.fullmatch(turn['assistant'])):
            return earlier
    ordinal = earlier[-1].get('archive_ordinal', len(earlier)) + 1 if earlier else 1
    entry = dict(turn, memory_ids=source_ids, archive_ordinal=ordinal)
    return [earlier[0], *([*earlier[1:], entry][1 - _ARCHIVE_TURN_LIMIT:])] if earlier else [entry]


def _approved_ids(ids, permitted):
    if not isinstance(ids, (list, tuple)) or any(not isinstance(ident, str) or ident not in permitted for ident in ids):
        return None
    return list(dict.fromkeys(ids))


def _answer_metadata(items, table, permitted):
    """Keep bounded display metadata tied to this turn's server-approved citations."""
    result, selected = {}, []
    for item in items[:_ARCHIVE_ITEM_LIMIT] if isinstance(items, (list, tuple)) else ():
        if not isinstance(item, dict):
            continue
        label, text = item.get('label'), item.get('text')
        refs = _approved_ids(item.get('source_ids'), permitted)
        if isinstance(label, str) and isinstance(text, str) and text.strip() and refs is not None:
            selected.append({'label': label[:120], 'text': text[:1200], 'source_ids': refs})
    if selected:
        result['archive_items'] = selected
    if not isinstance(table, dict):
        return result
    columns, rows = table.get('columns'), table.get('rows')
    if (not isinstance(columns, list) or not 1 <= len(columns) <= _TABLE_COLUMN_LIMIT
            or any(not isinstance(cell, str) or len(cell) > 120 for cell in columns)
            or not isinstance(rows, list) or not 1 <= len(rows) <= _TABLE_ROW_LIMIT
            or any(not isinstance(row, list) or len(row) != len(columns)
                   or any(not isinstance(cell, str) or len(cell) > _TABLE_CELL_LIMIT for cell in row) for row in rows)
            or sum(len(cell) for row in rows for cell in row) > 6000):
        return result
    row_refs = table.get('row_source_ids')
    if row_refs is None and 'source_id' in table:
        row_refs = [[table['source_id']]] * len(rows)
    if isinstance(row_refs, list) and len(row_refs) == len(rows):
        sources = [_approved_ids(refs, permitted) for refs in row_refs]
        if all(sources):
            result['answer_table'] = {'columns': list(columns), 'rows': [list(row) for row in rows],
                                      'row_source_ids': sources}
    return result


def _contract_item(item, permitted):
    if not isinstance(item, dict):
        return None
    label, text, proof = (item.get(key) for key in ('label', 'text', 'proof'))
    refs = _approved_ids(item.get('source_ids'), permitted)
    if (not isinstance(label, str) or len(label) > 120 or not isinstance(text, str)
            or not 1 <= len(text) <= 1200 or not refs or not isinstance(proof, list)
            or not 1 <= len(proof) <= PUBLIC_TURN_SOURCE_LIMIT):
        return None
    if any(not isinstance(entry, dict) or entry.get('source_id') not in refs
           or not isinstance(entry.get('quote'), str) or not 1 <= len(entry['quote']) <= 1000
           for entry in proof):
        return None
    if {entry['source_id'] for entry in proof} != set(refs):
        return None
    return {'label': label, 'text': text, 'source_ids': refs,
            'proof': [{key: entry[key] for key in ('source_id', 'quote')} for entry in proof]}


def _contract_history(previous, turn, status, items):
    earlier = (previous or {}).get('contract_turns', ())
    ordinal = earlier[-1]['ordinal'] + 1 if earlier else 1
    entry = dict(turn, ordinal=ordinal, status=status)
    if items and status == 'answer':
        safe = [_contract_item(item, turn['memory_ids']) for item in items]
        if len(safe) <= _ARCHIVE_ITEM_LIMIT and all(safe):
            entry['contract_items'] = safe
            entry['archive_items'] = [
                {key: item[key] for key in ('label', 'text', 'source_ids')} for item in safe
            ]
    if not earlier:
        return [entry]
    return [earlier[0], *[*earlier[1:], entry][1 - _CONTRACT_TURN_LIMIT:]]


def _advance_focus(previous, turn, story_kind, place_is_area, preserve_place, archive_source_ids):
    """Keep bounded, evidence-backed references separate from the recent transcript."""
    place = previous.get('place_turn')
    submitted_places = set(turn.get('place_ids', ()))
    prior_places = set(place['place_ids']) if place else set()
    moved = bool(not preserve_place and submitted_places and submitted_places != prior_places)
    reset = turn.get('reset_memory', False)
    resident = previous.get('resident_turns', [])
    current = previous.get('resident_turn')
    oral_place = set(current.get('place_ids', ())) if current else set()
    if reset or (moved and not place_is_area and submitted_places != oral_place):
        current = None
    photos = [] if moved or reset else previous.get('seen_photo_ids', [])
    stories = previous.get('story_turns', [])
    if story_kind == 'resident':
        # Keep the first story addressable even after the recent lineage rolls over.
        signature = turn['memory_ids'], turn.get('graph_statement_ids'), turn['assistant']
        def matches(old):
            return (old['memory_ids'], old.get('graph_statement_ids'), old['assistant']) == signature

        if not resident:
            resident = [turn]
        elif not matches(resident[-1]):
            first, *later = resident
            later = [old for old in later if not matches(old)]
            resident = [first, *(later + [turn])[1 - _STORY_TURN_LIMIT:]]
        current = turn
    elif story_kind == 'catalog':
        # A retelling or a detail from the same record keeps its original story position.
        if not any(old['memory_ids'] == turn['memory_ids'] for old in stories):
            stories = [stories[0], *(stories[1:] + [turn])[1 - _STORY_TURN_LIMIT:]] if stories else [turn]
    archive = previous.get('archive_turns')
    if archive is None:
        archive = []
        for recent in previous.get('turns', ()):
            archive = _archive_focus(archive, recent, recent['memory_ids'])
    active_place = place if preserve_place or not submitted_places else turn
    return {'place_turn': None if reset and not submitted_places else active_place,
            'resident_turn': current, 'resident_turns': resident, 'story_turns': stories,
            'archive_turns': _archive_focus(archive, turn, archive_source_ids),
            'seen_photo_ids': list(dict.fromkeys((*photos, *turn.get('photo_ids', ()))))[-_PHOTO_ID_LIMIT:]}


class DialogueStore:
    def __init__(self,secret,*,max_states=256,max_turns=4,ttl_seconds=28800,clock=time.time,track_focus=False,
                 max_conversations=None,max_snapshots_per_conversation=6):
        if not isinstance(secret,str) or len(secret)<32:raise ValueError('invalid secret')
        limits = (max_states,max_turns,ttl_seconds,max_snapshots_per_conversation)
        if max_conversations is not None:limits += (max_conversations,)
        if any(type(n) is not int or n<=0 for n in limits):raise ValueError('invalid dialogue limits')
        self._key=secret.encode();self._states=OrderedDict();self._lock=threading.RLock()
        self.max_states,self.max_turns,self.ttl_seconds=max_states,max_turns,ttl_seconds
        self._clock=clock
        self._track_focus=track_focus
        self._max_conversations = max_conversations if max_conversations is not None else max_states if track_focus else None
        self._conversations = OrderedDict()
        self._max_snapshots = max_snapshots_per_conversation

    def _session(self,session):
        if not isinstance(session,str) or not session or len(session)>4096:raise ValueError('invalid session')
        return hmac.new(self._key,('dialogue-session:'+session).encode(),hashlib.sha256).hexdigest()

    def _signature(self,nonce,session_key,persona):
        return hmac.new(self._key,('dialogue-v1:'+nonce+':'+session_key+':'+persona).encode(),hashlib.sha256).hexdigest()

    def _purge(self):
        now=self._clock()
        for key in list(self._states):
            if self._states[key]['expires']<=now:self._discard(key)

    def _discard(self, nonce):
        state = self._states.pop(nonce)
        if self._max_conversations is not None:
            key = state['session_key'], state['persona']
            snapshots = self._conversations[key]
            del snapshots[nonce]
            if not snapshots:
                del self._conversations[key]

    def _touch(self, nonce, state):
        self._states.move_to_end(nonce)
        if self._max_conversations is None:
            return
        key = state['session_key'], state['persona']
        snapshots = self._conversations.setdefault(key, OrderedDict())
        snapshots[nonce] = None
        snapshots.move_to_end(nonce)
        self._conversations.move_to_end(key)
        while len(snapshots) > self._max_snapshots:
            self._discard(next(iter(snapshots)))
        while len(self._conversations) > self._max_conversations:
            for stale in tuple(next(iter(self._conversations.values()))):
                self._discard(stale)

    def read(self,token,session,persona):
        if persona not in ('doyun','seoyeon') or not isinstance(token,str) or len(token)>256:return None
        try:
            nonce,signature=token.split('.')
            if len(nonce)!=32 or len(signature)!=64:return None
            session_key=self._session(session)
            if not hmac.compare_digest(signature,self._signature(nonce,session_key,persona)):return None
            with self._lock:
                self._purge();state=self._states.get(nonce)
                if not state or state['session_key']!=session_key or state['persona']!=persona:return None
                self._touch(nonce, state)
                turns=copy.deepcopy(state['turns'])
                photo_query=state.get('photo_query')
                focus=copy.deepcopy(state.get('focus', {}))
            ids=[]
            for turn in reversed(turns):
                if turn['memory_ids']:
                    ids=turn['memory_ids']; break
                if turn.get('reset_memory') is True: break
            return {'turns':turns,'memory_ids':copy.deepcopy(ids),'photo_query':photo_query,**focus}
        except (ValueError,TypeError):return None

    def append(self,session,persona,prior_token,user,assistant,memory_ids,*,reset_memory=False,photo_query=None,
               place_ids=(),photo_ids=(),graph_statement_ids=(),story_kind=None,place_is_area=False,preserve_place=False,
               archive_source_ids=None,archive_items=(),answer_table=None,contract_status=None,contract_items=(),
               contract_snapshot_only=False):
        """Append a signed branch, optionally recording only the contract chronology."""
        session_key=self._session(session)
        if (contract_status is not None and (not self._track_focus or contract_status not in _CONTRACT_STATUSES)
                or not isinstance(contract_items, (list, tuple))
                or type(contract_snapshot_only) is not bool or contract_snapshot_only and contract_status is None):
            raise ValueError('invalid contract history')
        if persona not in ('doyun','seoyeon'):raise ValueError('invalid persona')
        if any(type(flag) is not bool for flag in (reset_memory, place_is_area, preserve_place)):
            raise ValueError('invalid focus marker')
        if photo_query is not None and (not isinstance(photo_query,str) or not photo_query.strip() or len(photo_query)>1000):raise ValueError('invalid photo query')
        if (not isinstance(user,str) or not user.strip() or len(user)>1000 or
            not isinstance(assistant,str) or not assistant.strip() or len(assistant)>1200 or
            not isinstance(memory_ids,list) or len(memory_ids)>(PUBLIC_TURN_SOURCE_LIMIT if self._track_focus else 4) or
            any(not isinstance(i,str) or not i for i in memory_ids) or len(set(memory_ids))!=len(memory_ids)):
            raise ValueError('invalid dialogue turn')
        if archive_source_ids is None:
            archive_source_ids = memory_ids
        if (not isinstance(archive_source_ids, (tuple, list)) or len(archive_source_ids) > len(memory_ids)
                or any(not isinstance(ident, str) or ident not in memory_ids for ident in archive_source_ids)
                or len(set(archive_source_ids)) != len(archive_source_ids)):
            raise ValueError('invalid archive sources')
        archive_source_ids = [ident for ident in memory_ids if ident in archive_source_ids]
        if (not isinstance(place_ids, (tuple, list)) or len(place_ids) > 16
                or any(not isinstance(ident, str) or not 1 <= len(ident) <= 80 for ident in place_ids)):
            raise ValueError('invalid dialogue places')
        if (not isinstance(photo_ids, (tuple, list)) or len(photo_ids) > 16
                or any(not isinstance(ident, str) or not 1 <= len(ident) <= 80 for ident in photo_ids)):
            raise ValueError('invalid dialogue photos')
        if (not isinstance(graph_statement_ids, (tuple, list)) or len(graph_statement_ids) > 16
                or any(not isinstance(ident, str) or not 1 <= len(ident) <= 80 for ident in graph_statement_ids)):
            raise ValueError('invalid dialogue statements')
        if story_kind is not None and (story_kind not in ('resident', 'catalog') or not memory_ids):
            raise ValueError('invalid dialogue story')
        with self._lock:
            previous=self.read(prior_token,session,persona)
            turns=previous['turns'] if previous else []
            anchor=previous['photo_query'] if previous else None
            turn={'user':user,'assistant':assistant,'memory_ids':list(memory_ids)}
            if reset_memory:turn['reset_memory']=True
            if place_ids:turn['place_ids']=list(place_ids)
            if photo_ids:turn['photo_ids']=list(photo_ids)
            if graph_statement_ids:turn['graph_statement_ids']=list(graph_statement_ids)
            if archive_items or answer_table:
                turn.update(_answer_metadata(archive_items, answer_table, archive_source_ids))
            if not contract_snapshot_only:
                turns=(turns+[turn])[-self.max_turns:]
                anchor=photo_query if photo_query is not None else None if reset_memory or memory_ids else anchor
            nonce=secrets.token_hex(16);self._purge()
            self._states[nonce]={'session_key':session_key,'persona':persona,'expires':self._clock()+self.ttl_seconds,'turns':turns,'photo_query':anchor}
            if self._track_focus:
                if contract_snapshot_only:
                    focus = {key: value for key, value in (previous or {}).items()
                             if key not in ('turns', 'memory_ids', 'photo_query')}
                else:
                    focus = _advance_focus(previous or {}, turn, story_kind, place_is_area,
                                           preserve_place, archive_source_ids)
                if contract_status is not None:
                    focus['contract_turns'] = _contract_history(previous, turn, contract_status, contract_items)
                self._states[nonce]['focus'] = focus
            if self._max_conversations is None:
                while len(self._states)>self.max_states:self._states.popitem(last=False)
            else:
                self._touch(nonce, self._states[nonce])
        return nonce+'.'+self._signature(nonce,session_key,persona)

    def forget(self,session):
        session_key=self._session(session)
        with self._lock:
            for nonce in list(self._states):
                if self._states[nonce]['session_key']==session_key:self._discard(nonce)
