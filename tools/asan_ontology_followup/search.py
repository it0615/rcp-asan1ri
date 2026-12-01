"""Experimental two-query retrieval with bounded, independently rebound excerpts from wider oral windows."""

from collections import Counter
from contextlib import ExitStack
from math import log1p
import re

import numpy as np

from tools.asan_ontology.retrieve import Retriever
from tools.graphrag_v2.retrieval import _words
from tools.graphrag_v6.search import _query_text
from tools.graphrag_v6_1.__main__ import INDEX, open_guide
from tools.asan_ontology.retrieval_index import digest

MAX_SUPPLEMENT = 8
MAX_EXTRA_CHARS = 1200
MAX_QUOTE = 210
NUMBER = re.compile(r"(?<![0-9])([0-9]+)(?:[.,]([0-9]+))?")


def words(text):
    return set(_words(_query_text(text)))


def numbers(text):
    return {m.group(0) for m in NUMBER.finditer(_query_text(text))}


def clip(text, queries):
    """Choose an actual character interval; keep the source characters and boundaries."""
    if len(text) <= MAX_QUOTE:
        return 0, len(text)
    qs = words(" ".join(queries))
    best = (float("-inf"), 0, 0)
    starts = {0, len(text) - MAX_QUOTE}
    starts.update(
        m.end() for m in re.finditer(r"[.!?]\s+|\n+", text) if m.end() < len(text)
    )
    starts.update(range(MAX_QUOTE // 2, len(text), MAX_QUOTE // 2))
    for a in sorted(starts):
        b = min(a + MAX_QUOTE, len(text))
        score = len(qs & words(text[a:b])) + 0.15 * (b - a) / MAX_QUOTE
        best = max(best, (score, -a, b))
    return -best[1], best[2]


class RankedSources(list):
    def __init__(self, primary, supplement, trace, windows=()):
        super().__init__(primary)
        self.supplement = supplement
        self.trace = trace
        self.windows = windows


class FollowupRetriever(Retriever):
    def __init__(self, graph_path=None, embedding_port=19974, **kwargs):
        super().__init__(graph_path=graph_path, embedding_port=embedding_port, **kwargs)
        self._window_resource = ExitStack()
        try:
            # Opens only the archive's sealed retrieval machinery, with no generator or external calls.
            if (
                digest(INDEX / "oral-windows.npz")
                != "d4d3c85ed64e4aa258f58e710c75d6a3ab908f21bb150d66d850d480ba31a49a"
            ):
                raise ValueError(
                    "The archived oral window vectors do not match their experiment revision"
                )
            self.window_guide = self._window_resource.enter_context(
                open_guide(None, embedding_port)
            )
            self.window_search = self.window_guide.retriever
            self.frequency = Counter()
            for scene in self.window_guide.catalog.scenes.values():
                self.frequency.update(words(scene.text))
            self.scene_count = len(self.window_guide.catalog.scenes)
        except BaseException:
            self.close()
            raise

    def close(self):
        if hasattr(self, "_window_resource"):
            self._window_resource.close()
        super().close()

    def _prior(self, history):
        prior = []
        for ident, (a, b) in self._anchors(history):
            original = self.window_guide.evidence.get(ident)
            if original is None:
                continue
            rebound = self.resolve(ident, a, b)
            if (
                original.revision_id == rebound["revision_id"]
                and original.role == rebound["role"]
                and original.text[a:b] == rebound["text"]
            ):
                prior.append({"quotes": [original.citation(rebound["text"], a, b)]})
        return prior

    def _rank(self, original, resolved, history, context):
        queries = list(dict.fromkeys((original, resolved)))
        normalized_query = _query_text(original)
        raw_hits, raw_trace = super().search(
            normalized_query, context=False, limit=32, graph=False
        )
        _, lookup, window_trace = self.window_search.retrieve(
            original,
            queries=[resolved, normalized_query],
            previous=self._prior(history) if context else (),
            context=False,
            medium="mixed",
        )
        candidates = {}
        wide_positions = {
            key: n for n, key in enumerate(window_trace["final_candidates"])
        }
        for row in raw_hits:
            a, b = clip(row["text"], queries)
            r = self.resolve(row["id"], row["start"] + a, row["start"] + b)
            candidates[(r["id"], r["start"], r["end"])] = r
        for q in lookup.values():
            rid = q["id"]
            a, b = q["offset_in_evidence"]
            row = self.resolve(rid, a, b)
            if (
                row["text"] != q["quote"]
                or row["role"] != q["role"]
                or row["revision_id"] != q["source_revision"]
                or row["source_id"] != q["source_id"]
            ):
                raise ValueError(
                    "Window excerpt and independent source ledger do not match"
                )
            if row["kind"] == "audio" and (
                not row["speaker_id"]
                or row["speaker_id"] != q["locator"].get("speaker_id")
                or row["role"] != "resident"
                or row["citation_status"] != "reviewed_resident"
            ):
                continue
            x, y = clip(row["text"], queries)
            row = self.resolve(rid, a + x, a + y)
            candidates[(rid, row["start"], row["end"])] = row

        raw_rank = {r["id"]: n for n, r in enumerate(raw_hits)}
        broad_ids = {q["id"] for q in lookup.values()}
        tokens = [words(q) for q in queries]
        nums = numbers(original)
        embeddings = [self.encoder.encode_query(q) for q in queries]
        ranked = []
        for r in candidates.values():
            rid = r["id"]
            source_tokens = words(r["text"])
            token_score = max(
                (
                    sum(
                        log1p((self.scene_count + 1) / (1 + self.frequency[w]))
                        for w in source_tokens & qt
                    )
                    / max(1.0, len(qt) ** 0.45)
                    for qt in tokens
                ),
                default=0.0,
            )
            exact_numbers = nums & numbers(r["text"])
            relevant = [
                self.pids[p][3]
                for p in self.by_id[rid]
                if self.pids[p][1] < r["end"] and r["start"] < self.pids[p][2]
            ]
            vectors = self.matrix[relevant]
            sim = max(float(np.max(vectors @ vec)) for vec in embeddings)
            unit = (
                self.window_guide._unit(rid)
                if rid in self.window_guide.evidence
                else None
            )
            wide = 1 / (1 + wide_positions[unit] / 7) if unit in wide_positions else 0.0
            direct = 1 / (1 + raw_rank[rid] / 7) if rid in raw_rank else 0.0
            role_factor = 0.46 if r["citation_status"] == "context_only" else 1.0
            score = role_factor * (
                3.4 * sim
                + 0.85 * min(token_score, 8.0)
                + 1.15 * wide
                + direct
                + 3.0 * bool(exact_numbers)
            )
            r["score"] = round(score, 6)
            r["channels"] = (["original_full_corpus"] if rid in raw_rank else []) + (
                ["verified_window_source"] if rid in broad_ids else []
            )
            ranked.append(r)
        ranked.sort(key=lambda r: (-r["score"], r["id"], r["start"]))
        retained = window_trace["retrieved_windows"]
        rank_inputs = list(dict.fromkeys((original, resolved, normalized_query)))
        window_ranks = {}
        for query in rank_inputs:
            lexical = self.window_search._window_lex(_query_text(query))
            lexical_order = sorted(
                (wid for wid, value in lexical.items() if value),
                key=lambda wid: (-lexical[wid], wid),
            )
            dot = self.window_search.vectors @ self.window_search.encoder.encode_query(
                query
            )
            dense_order = [
                self.window_search.windows[j].id
                for j in np.argsort(-dot, kind="stable")
            ]
            window_ranks[query] = {
                w["id"]: {
                    "lexical_rank": lexical_order.index(w["id"]) + 1
                    if w["id"] in lexical_order
                    else None,
                    "dense_rank": dense_order.index(w["id"]) + 1,
                    "prior_scene_anchor": bool(
                        set(w["scenes"]).intersection(window_trace["prior_units"])
                    ),
                }
                for w in retained
            }
        return ranked, {
            "window_query_ranks": window_ranks,
            "window_selection": "Lexical and dense ranks fused per query, interleaved across original and resolved views with verified previous anchors and overlap suppression.",
            "window_count": len(self.window_search.windows),
            "retrieved_windows": window_trace["retrieved_windows"],
            "wide_eligible_ids": sorted(broad_ids),
            "original_qdrant_hits": raw_trace.get("qdrant_hits", 0),
            "original_query": original,
            "resolved_query": resolved,
            "original_number_forms": sorted(nums),
        }

    def _chronological_windows(self, retrieved):
        blocks = []
        for descriptor in retrieved:
            scenes = [self.window_guide.catalog.scenes[s] for s in descriptor["scenes"]]
            blocks_rows = []
            last = -1
            head = scenes[0]
            for scene in scenes:
                if (
                    scene.speaker_id,
                    scene.revision_id,
                    scene.source_id,
                    scene.sample_rate,
                ) != (
                    head.speaker_id,
                    head.revision_id,
                    head.source_id,
                    head.sample_rate,
                ):
                    raise ValueError(
                        "Oral search window crosses a speaker, source revision or timebase"
                    )
                for rid in scene.row_ids:
                    stored = self.window_guide.evidence[rid]
                    row = self.resolve(rid, 0, len(stored.text))
                    loc = row["locator"]
                    if (
                        row["citation_status"] != "reviewed_resident"
                        or row["role"] != "resident"
                        or row["kind"] != "audio"
                        or row["speaker_id"] != head.speaker_id
                        or row["revision_id"] != head.revision_id
                        or row["source_id"] != head.source_id
                        or row["text"] != stored.text
                        or loc != stored.locator
                        or loc["sample_rate"] != head.sample_rate
                        or loc["start_sample"] < last
                        or loc["end_sample"] <= loc["start_sample"]
                    ):
                        raise ValueError(
                            "Window membership could not be rebound to reviewed source audio"
                        )
                    last = loc["start_sample"]
                    row["channels"] = ["verified_chronological_window"]
                    blocks_rows.append(row)
            blocks.append((descriptor["id"], blocks_rows))
        return blocks

    def search_resolved(
        self,
        original_question,
        resolved_query,
        history=(),
        context=False,
        limit=8,
        *,
        graph=True,
    ):
        if (
            not isinstance(original_question, str)
            or not 1 <= len(original_question.strip()) <= 2400
        ):
            raise ValueError("Provide an original question of up to 2400 characters")
        core, trace = super().search(
            resolved_query, history=history, context=context, limit=limit, graph=graph
        )
        extra, wide = self._rank(
            original_question.strip(), resolved_query.strip(), history, context
        )
        trace.update(two_query_window=wide)
        return RankedSources(
            core, extra, trace, self._chronological_windows(wide["retrieved_windows"])
        ), trace

    def search(self, question, history=(), context=False, limit=8, *, graph=True):
        return self.search_resolved(
            question, question, history, context, limit, graph=graph
        )

    def independent_packet(self, rows):
        original, meta = super().writer_packet(rows)
        if not isinstance(rows, RankedSources):
            return original, meta
        seen = {(r["id"], r["start"], r["end"]) for r in original}
        used_ids = {r["id"] for r in original}
        extra = []
        chars = 0
        for r in rows.supplement:
            key = (r["id"], r["start"], r["end"])
            if (
                r["id"] in used_ids
                or key in seen
                or not r["text"].strip()
                or chars + len(r["text"]) > MAX_EXTRA_CHARS
            ):
                continue
            extra.append(r)
            seen.add(key)
            used_ids.add(r["id"])
            chars += len(r["text"])
            if len(extra) == MAX_SUPPLEMENT:
                break
        rows.trace["two_query_window"].update(
            added_ids=[r["id"] for r in extra],
            extra_characters=chars,
            original_packet_size=len(original),
        )
        return original + extra, meta

    def writer_packet(self, rows):
        if not isinstance(rows, RankedSources):
            return super().writer_packet(rows)
        original, meta = super().writer_packet(rows)
        # The two strongest nonredundant time windows keep their complete source order.
        # Divide the Unicode code-point budget between them. Unused capacity is then
        # available to the other selected windows and to cross-family two-query results.
        base_keys = {(r["id"], r["start"], r["end"]) for r in original}
        selected_keys = set()
        used_ids = set()
        blocks = [[] for _ in rows.windows]
        positions = [0] * len(rows.windows)
        chars = 0

        def extend(i, budget):
            nonlocal chars
            ranked_window = rows.windows[i][1]
            beginning = chars
            while positions[i] < len(ranked_window):
                r = ranked_window[positions[i]]
                key = (r["id"], r["start"], r["end"])
                cost = 0 if key in base_keys or key in selected_keys else len(r["text"])
                if chars - beginning + cost > budget:
                    break
                positions[i] += 1
                if key in selected_keys:
                    continue
                selected_keys.add(key)
                used_ids.add(r["id"])
                blocks[i].append(r)
                chars += cost

        # One third is initially available for cross-family lexical and vector hits.
        # Each of the top two windows can retain an entire short oral exchange.
        primary_budget = MAX_EXTRA_CHARS // 3
        for i in range(min(2, len(blocks))):
            extend(i, primary_budget)
        backfill = []
        base_ids = {r["id"] for r in original}
        window_ids = {r["id"] for _, group in rows.windows for r in group}
        mixed_chars = 0
        for r in rows.supplement:
            if (
                r["id"] in base_ids
                or r["id"] in used_ids
                or r["id"] in window_ids
                or not r["text"].strip()
                or mixed_chars + len(r["text"]) > primary_budget
            ):
                continue
            used_ids.add(r["id"])
            backfill.append(r)
            mixed_chars += len(r["text"])
        chars += mixed_chars
        for i in range(len(blocks)):
            extend(i, MAX_EXTRA_CHARS - chars)

        block_trace = []
        for (wid, source_rows), chosen, count in zip(rows.windows, blocks, positions):
            if not chosen:
                continue
            block_trace.append(
                {
                    "window_id": wid,
                    "revision": chosen[0]["revision_id"],
                    "speaker_id": chosen[0]["speaker_id"],
                    "sample_rate": chosen[0]["locator"]["sample_rate"],
                    "available_rows": len(source_rows),
                    "examined_prefix_rows": count,
                    "evidence_ids": [r["id"] for r in chosen],
                    "sample_intervals": [
                        [r["unit_start"], r["unit_end"]] for r in chosen
                    ],
                    "unquoted_sample_gaps": [
                        max(0, b["unit_start"] - a["unit_end"])
                        for a, b in zip(chosen, chosen[1:])
                    ],
                }
            )
        prefix = [
            r for r in original if (r["id"], r["start"], r["end"]) not in selected_keys
        ]
        ordered = [r for block in blocks for r in block]
        # Preserve the original row's graph metadata when moving its full interval into source order.
        originals = {(r["id"], r["start"], r["end"]): r for r in original}
        for n, r in enumerate(ordered):
            previous = originals.get((r["id"], r["start"], r["end"]))
            if previous:
                ordered[n] = dict(
                    previous,
                    channels=list(dict.fromkeys(previous["channels"] + r["channels"])),
                )
        packet = prefix + backfill + ordered
        final_ref = {
            (r["id"], r["start"], r["end"]): n for n, r in enumerate(packet, 1)
        }
        if len(final_ref) != len(packet):
            raise ValueError("Duplicate final source interval")

        def remap(ref):
            old = original[ref - 1]
            return final_ref[(old["id"], old["start"], old["end"])]

        for scene in meta["episodes"]:
            scene["anchor_refs"] = [remap(ref) for ref in scene["anchor_refs"]]
            for part in scene["parts"]:
                part["ref"] = remap(part["ref"])
                actual = packet[part["ref"] - 1]
                if (
                    actual["id"] != part["evidence_id"]
                    or actual["offset_in_evidence"] != part["offset_in_evidence"]
                ):
                    raise ValueError(
                        "Reordered episode ref disagrees with its original evidence interval"
                    )
        meta["base_refs"] = [remap(i) for i in range(1, meta["base_rows"] + 1)]
        meta["episode_added_refs"] = [
            remap(i) for i in range(meta["base_rows"] + 1, len(original) + 1)
        ]
        for descriptor, block in zip(block_trace, (b for b in blocks if b)):
            descriptor["refs"] = [
                final_ref[(r["id"], r["start"], r["end"])] for r in block
            ]
        rows.trace["two_query_window"].update(
            chronological_blocks=block_trace,
            cross_family_ids=[r["id"] for r in backfill],
            extra_characters=sum(len(r["text"]) for r in packet)
            - sum(len(r["text"]) for r in original),
            added_ids=[r["id"] for r in packet if r["id"] not in base_ids],
            original_packet_size=len(original),
        )
        return packet, meta
