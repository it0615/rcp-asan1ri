"""A source-pinned reading edition of photographed book pages for the visitor guide."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from math import log1p
import os
from pathlib import Path
import re

from tools.asan_ontology.retrieval_index import intervals, split_tokens


def fingerprint(text):
    return sha256(text.encode('utf-8')).hexdigest()


@dataclass(frozen=True)
class Reading:
    id: str
    page: str
    raw_start: int
    raw_end: int
    text: str
    status: str
    revision: str


@dataclass(frozen=True)
class Window:
    reading: Reading
    start: int
    end: int
    words: frozenset
    grams: frozenset


def tokens(text):
    words, grams = split_tokens(text)
    return frozenset(words.split()), frozenset(grams.split())


class BookReview:
    """Look up edition offsets independently of the raw OCR's offsets and text."""

    @classmethod
    def configured(cls, engine):
        file = os.environ.get('ASAN_BOOK_REVIEW_FILE')
        pin = os.environ.get('ASAN_BOOK_REVIEW_SHA256')
        if file is None and pin is None:
            return None
        if not file or not pin:
            raise ValueError('The reviewed book edition needs both a file and its SHA-256')
        return cls(engine, Path(file), pin)

    def __init__(self, engine, file, pin, *, check_images=False):
        raw = Path(file).read_bytes()
        if sha256(raw).hexdigest() != pin:
            raise ValueError('Reviewed book edition hash mismatch')
        self.pages = {}
        self.readings = {}
        self.windows = []
        self.by_page = defaultdict(list)
        self.by_term = defaultdict(list)
        for line in raw.splitlines():
            entry = json.loads(line)
            page = entry['evidence_id']
            if page in self.pages:
                raise ValueError('Duplicate reviewed page: ' + page)
            stored = engine.index.execute("SELECT * FROM record WHERE id=? AND kind='book'", (page,)).fetchone()
            if stored is None:
                raise ValueError('Unknown book page: ' + page)
            loc = json.loads(stored['locator'])
            original = stored['text']
            if (loc.get('image_sha256') != entry['image_sha256'] or
                    fingerprint(original) != entry['source_text_sha256']):
                raise ValueError('Original book image or OCR text changed: ' + page)
            if check_images and sha256(Path(loc['image_path']).read_bytes()).hexdigest() != entry['image_sha256']:
                raise ValueError('Source image on disk differs: ' + page)
            if not isinstance(entry['spans'], list):
                raise ValueError('Invalid reviewed spans: ' + page)
            title = loc.get('book_title') or stored['title']
            if title in ('', '.'):
                title = loc.get('title') or stored['source']
            self.pages[page] = (stored['revision'], stored['source'], title, stored['uri'], loc, entry['source_text_sha256'])
            last = 0
            for span in entry['spans']:
                a,b,body,status = (span[k] for k in ('start','end','text','status'))
                if not (type(a) is int and type(b) is int and last <= a < b <= len(original)
                        and isinstance(body,str) and status in {'verified','corrected','withheld'}):
                    raise ValueError('Invalid or overlapping book interval: ' + page)
                last = b
                if status == 'withheld':
                    continue
                if status == 'verified' and (body != original[a:b]):
                    raise ValueError('Verified text differs from source interval: ' + page)
                if not body.strip():
                    raise ValueError('Empty approved book interval: ' + page)
                digest = fingerprint(json.dumps([stored['revision'], entry['source_text_sha256'], a, b, body, status],
                                                ensure_ascii=False,separators=(',',':')))
                ident = f'book-reading:{page}:{a}-{b}:{digest[:16]}'
                reading = Reading(ident, page, a, b, body, status, 'book-reading@'+digest)
                self.readings[ident] = reading
                for start, end in intervals(body, width=260, overlap=40):
                    words, grams = tokens(body[start:end])
                    index = len(self.windows)
                    self.windows.append(Window(reading,start,end,words,grams))
                    self.by_page[page].append(index)
                    terms = words | grams
                    for term in terms:
                        self.by_term[term].append(index)

    def resolve(self, ident, start, end):
        r = self.readings[ident]
        if not (type(start) is int and type(end) is int and 0 <= start < end <= len(r.text)):
            raise ValueError('Invalid reviewed-text interval')
        parent_rev,source,title,uri,locator,ocr_hash = self.pages[r.page]
        loc = dict(locator)
        loc['ocr_review'] = {'parent_id':r.page,'parent_revision':parent_rev,'original_range':[r.raw_start,r.raw_end],
                             'original_text_sha256':ocr_hash,'status':r.status,'edition_revision':r.revision,
                             'method':'visual_transcription_by_ai','human_validated':False}
        return {'id':ident,'evidence_id':ident,'source_id':source,'revision_id':r.revision,'source_revision':r.revision,
                'kind':'book','source_kind':'book','role':'document','speaker':None,'speaker_id':None,
                'status':'visual_reviewed','citation_status':'reviewed_ocr','text':r.text[start:end],
                'start':start,'end':end,'title':title,'uri':uri,'locator':loc,'channels':['reviewed_book']}

    def scores(self, question):
        words, _ = tokens(question)
        scores = Counter()
        informative = set()
        n = len(self.windows)
        for term in words:
            if len(term) < 2:
                continue
            # Korean suffix removal and compound nouns can leave the same literal
            # split differently in the query and the book, e.g. a noun with a particle.
            grams = {term[i:i+2] for i in range(len(term)-1)}
            pool = {idx for g in grams for idx in self.by_term.get(g, ())}
            strengths = {}
            for idx in pool:
                w = self.windows[idx]
                content = w.reading.text[w.start:w.end]
                occurrences = content.count(term)
                strength = (1+log1p(occurrences)) if occurrences else .45*len(grams & w.grams)/len(grams)
                if strength:
                    strengths[idx] = strength
            exact_count = sum(x >= 1 for x in strengths.values())
            weight = log1p((n+1)/(exact_count+1 if exact_count else len(strengths)+1))
            for idx,strength in strengths.items():
                scores[idx] += weight*strength
                if strength >= .4 and len(strengths) <= max(5,n//3):
                    informative.add(idx)
        for idx in list(scores):
            if idx not in informative:
                del scores[idx]
                continue
            w = self.windows[idx]
            _,_,title,_,loc,_ = self.pages[w.reading.page]
            bibliography = title+' '+str(loc.get('author') or '')
            scores[idx] += sum(1.5 for term in words if len(term)>=2 and term in bibliography)
        return scores

    def row(self, index):
        w = self.windows[index]
        return self.resolve(w.reading.id,w.start,w.end)

    def candidates(self, scores, limit=4, *, complete_lead=False):
        ranked = sorted(scores, key=lambda i:(-scores[i], i))[:limit]
        rows = [self.row(i) for i in ranked]
        if not complete_lead:
            return rows
        for rank, index in enumerate(ranked):
            best = self.windows[index]
            text = best.reading.text
            # The overlap may begin in the final few syllables of a sentence. Keep its
            # subject and predicate together, within this one approved reading.
            left = max(0, best.start - 180)
            boundary = left if left == 0 else best.start
            for match in re.finditer(r"""(?:[.!?。！？][”’」』"']*(?=\s)|\n)\s*""",
                                     text[left:best.start + 1]):
                boundary = min(best.start, left + match.end())
            if boundary < best.start:
                rows[rank] = self.resolve(best.reading.id, boundary, best.end)
        return rows

    def _overlapping(self, row):
        for i in self.by_page[row['id']]:
            w = self.windows[i]
            r = w.reading
            if r.raw_start >= row['end'] or r.raw_end <= row['start']:
                continue
            if r.status == 'verified':
                a,b = max(w.start,row['start']-r.raw_start), min(w.end,row['end']-r.raw_start)
                if a >= b:
                    continue
            else:
                # Normalized location only ranks windows; the stored provenance always names
                # the complete original interval when a correction inserted/deleted characters.
                scale = (r.raw_end-r.raw_start)/len(r.text)
                if (r.raw_start+w.start*scale >= row['end'] or
                        r.raw_start+w.end*scale <= row['start']):
                    continue
                a,b = w.start,w.end
            yield i, r.id, a,b

    def project_scene(self, row):
        if row['id'] not in self.pages:
            return [row]
        return [self.resolve(ident,a,b) for _,ident,a,b in self._overlapping(row)]

    def project(self, row, scores):
        """Preserve existing packet positions. Suppressed words must not reach the writer as context."""
        if row['id'] not in self.pages:
            return row
        choices = [(scores.get(i,0), -i, ident, a,b) for i,ident,a,b in self._overlapping(row)]
        if not choices:
            return {**row,'text':'','citation_status':'context_only'}
        _,_,ident,a,b = max(choices)
        return self.resolve(ident,a,b)


if __name__ == '__main__':
    import argparse
    from contextlib import closing
    from types import SimpleNamespace
    from tools.asan_ontology.retrieval_index import OUT, ro
    parser = argparse.ArgumentParser(description='Verify book readings against the pinned index and original images.')
    parser.add_argument('edition', type=Path)
    args = parser.parse_args()
    digest = sha256(args.edition.read_bytes()).hexdigest()
    with closing(ro(OUT/'retrieval.sqlite3')) as db:
        result = BookReview(SimpleNamespace(index=db), args.edition, digest, check_images=True)
    print(json.dumps({'sha256':digest,'pages':len(result.pages),'approved_spans':len(result.readings),
                      'search_windows':len(result.windows)}))
