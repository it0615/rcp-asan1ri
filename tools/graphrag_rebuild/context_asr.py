"""Restore research-only interview context with the pinned local Whisper model."""

from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from hashlib import sha256
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import time
import wave

PCM_RATE = 16000
OPTIONS = {
    "language": "ko",
    "task": "transcribe",
    "condition_on_previous_text": False,
    "word_timestamps": True,
    "temperature": 0.0,
    "verbose": None,
}


@dataclass(frozen=True)
class Window:
    source_id: str
    core_start: int
    core_end: int
    read_start: int
    read_end: int
    target_ids: tuple[str, ...]

    @property
    def ident(self) -> str:
        return f"{self.source_id}-{self.core_start:010d}"


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def file_sha(path: Path) -> str:
    with path.open("rb") as stream:
        return sha256_stream(stream)


def sha256_stream(stream) -> str:
    digest = sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def pinned_handoff(root: Path) -> tuple[Path, dict]:
    config_path = root / "config/active-transcription-dataset.json"
    config = json.loads(config_path.read_bytes())
    path = root / config["handoff_manifest_path"]
    if file_sha(path) != config["handoff_manifest_sha256"]:
        raise ValueError("active transcription manifest hash mismatch")
    return path.parent, json.loads(path.read_bytes())["files_sha256"]


def plan_windows(
    targets: list[dict],
    source_lengths: dict[str, int],
    priority_ids: set[str],
    *,
    core_samples: int = PCM_RATE * 24,
    pad_samples: int = PCM_RATE,
) -> list[Window]:
    if core_samples <= 0 or pad_samples < 0:
        raise ValueError("invalid ASR window geometry")
    buckets = defaultdict(set)
    for row in targets:
        source_id = row["source_id"]
        start, end = row["start_sample"], row["end_sample"]
        if not 0 <= start < end <= source_lengths[source_id]:
            raise ValueError("ASR target outside pinned source")
        for index in range(start // core_samples, (end - 1) // core_samples + 1):
            buckets[source_id, index].add(row["segment_id"])
    windows = []
    for (source_id, index), ids in buckets.items():
        length = source_lengths[source_id]
        start = index * core_samples
        end = min(start + core_samples, length)
        windows.append(Window(source_id, start, end, max(0, start - pad_samples),
                              min(end + pad_samples, length), tuple(sorted(ids))))
    return sorted(windows, key=lambda x: (-len(priority_ids.intersection(x.target_ids)), x.core_start, x.source_id))


def _nearest_to_review(timeline: list[dict], seconds: int = 12) -> set[str]:
    reviewed = defaultdict(list)
    for row in timeline:
        if row["stage"] == "reviewed_ready":
            reviewed[row["source_id"]].append((row["start_sample"] + row["end_sample"]) // 2)
    for positions in reviewed.values():
        positions.sort()
    result = set()
    for row in timeline:
        if row["speaker_role"] == "resident":
            continue
        points = reviewed[row["source_id"]]
        midpoint = (row["start_sample"] + row["end_sample"]) // 2
        index = bisect_left(points, midpoint)
        if any(abs(point - midpoint) <= seconds * row["sample_rate"] for point in points[max(0, index - 1):index + 1]):
            result.add(row["segment_id"])
    return result


def _number(value) -> bool:
    return value is not None and math.isfinite(float(value))


def aligned_words(response: dict, turns: list[dict], offset: int, core_start: int,
                  core_end: int, *, sample_rate: int = PCM_RATE):
    """Assign a timed token only where one diarized interval dominates its duration."""
    assigned = defaultdict(list)
    counts = Counter(assigned=0, unattributed=0, outside_core=0, invalid=0)
    for segment in response.get("segments", []):
        low_segment_quality = (
            segment.get("avg_logprob", 0) < -1.0
            or segment.get("compression_ratio", 0) > 2.4
            or segment.get("no_speech_prob", 0) > 0.6
        )
        for word in segment.get("words", []):
            start_sec, end_sec, text = word.get("start"), word.get("end"), word.get("word")
            if not isinstance(text, str) or not text.strip() or not (_number(start_sec) and _number(end_sec)):
                counts["invalid"] += 1
                continue
            start = offset + round(float(start_sec) * sample_rate)
            end = offset + round(float(end_sec) * sample_rate)
            if end <= start:
                counts["invalid"] += 1
                continue
            if not core_start <= (start + end) // 2 < core_end:
                counts["outside_core"] += 1
                continue
            overlaps = [
                (min(end, row["end_sample"]) - max(start, row["start_sample"]), row["segment_id"])
                for row in turns if start < row["end_sample"] and end > row["start_sample"]
            ]
            overlaps.sort(reverse=True)
            duration = end - start
            if not overlaps or overlaps[0][0] < duration * 0.65 or (
                len(overlaps) > 1 and overlaps[1][0] >= duration * 0.30
            ):
                counts["unattributed"] += 1
                continue
            probability = word.get("probability")
            probability = float(probability) if _number(probability) else None
            ident = overlaps[0][1]
            assigned[ident].append({
                "word": text, "start_sample": start, "end_sample": end,
                "probability": probability,
                "uncertain": low_segment_quality or probability is None or probability < 0.45,
            })
            counts["assigned"] += 1
    return dict(assigned), dict(counts)


def _json_bytes(value: dict) -> bytes:
    from rcp_memory.transcribe import _json_scalar

    return (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                       default=_json_scalar) + "\n").encode()


def _atomic(path: Path, content: bytes) -> None:
    scratch = path.with_suffix(path.suffix + ".tmp")
    with scratch.open("wb") as stream:
        stream.write(content)
    scratch.chmod(0o600)
    scratch.replace(path)


def _source_wav(record: dict, root: Path) -> Path:
    entry = record["files"]["wav_path"]
    path = Path(entry["path"])
    if not path.is_file() and path.is_absolute():
        candidates = [root / "data/pcm" / path.name,
                      root / "output/interview-intake/asan1ri-session2-20261023/data/pcm" / path.name]
        path = next((candidate for candidate in candidates if candidate.is_file()), path)
    if not path.is_absolute():
        path = root / path
    if path.stat().st_size != entry["bytes"] or file_sha(path) != entry["sha256"]:
        raise ValueError("PCM does not match pinned source")
    return path


def _refresh_projection(output: Path, targets: list[dict], windows: list[Window], completed: dict) -> dict:
    attempted = Counter()
    expected = Counter()
    failures = Counter()
    matches = defaultdict(list)
    word_counts = Counter()
    for window in windows:
        expected.update(window.target_ids)
        checkpoint = completed.get(window.ident)
        if checkpoint is None:
            continue
        attempted.update(window.target_ids)
        if checkpoint["status"] != "complete":
            failures.update(window.target_ids)
        word_counts.update(checkpoint.get("word_counts", {}))
        for ident, words in checkpoint.get("assigned", {}).items():
            matches[ident].extend(dict(word, unit=window.ident) for word in words)
    rows = []
    for row in sorted(targets, key=lambda item: (item["source_id"], item["start_sample"], item["segment_id"])):
        ident = row["segment_id"]
        words = sorted(matches[ident], key=lambda word: (word["start_sample"], word["end_sample"]))
        text = "".join(word["word"] for word in words).strip()
        if failures[ident]:
            status = "asr_partial_failure" if text else "asr_execution_failed"
        elif attempted[ident] < expected[ident]:
            status = "asr_candidate_partial" if text else "asr_pending"
        elif text:
            status = "asr_candidate_uncertain" if any(word["uncertain"] for word in words) else "asr_candidate"
        else:
            status = "asr_no_aligned_words"
        rows.append({
            **{key: row[key] for key in ("source_id", "segment_id", "sample_rate", "start_sample", "end_sample",
                                         "speaker_id", "speaker_role")},
            "text": text, "status": status, "source": "local_whisper_large_v3_timed_word_alignment",
            "role_attribution": "pinned_diarization_candidate",
            "transcript_audio_reviewed": False,
            "units": sorted({word["unit"] for word in words}), "words": words,
        })
    _atomic(output / "context-asr.jsonl", b"".join(_json_bytes(row) for row in rows))
    summary = {
        "total_windows": len(windows), "attempted_windows": len(completed),
        "window_status": Counter(row["status"] for row in completed.values()),
        "targets": len(rows), "row_status": Counter(row["status"] for row in rows),
        "with_text": sum(bool(row["text"]) for row in rows), "word_counts": word_counts,
        "completed_window_audio_seconds": round(sum((window.read_end - window.read_start) / PCM_RATE
                                                    for window in windows if window.ident in completed), 2),
    }
    _atomic(output / "asr-progress.json", _json_bytes(summary))
    return summary


def run_asr(root: Path, output: Path, *, window_limit: int | None = None) -> dict:
    import numpy as np
    from rcp_memory.transcribe import _default_recognizer

    handoff, manifest = pinned_handoff(root)
    for name in ("segment-index.jsonl", "source-catalog.jsonl"):
        if file_sha(handoff / name) != manifest[name]:
            raise ValueError("ASR handoff hash mismatch")
    timeline = read_jsonl(handoff / "segment-index.jsonl")
    sources = {row["source_id"]: row for row in read_jsonl(handoff / "source-catalog.jsonl")}
    priority = _nearest_to_review(timeline)
    targets = [row for row in timeline if row["speaker_role"] in {"interviewer", "other"}]
    windows = plan_windows(targets, {key: row["num_samples"] for key, row in sources.items()}, priority)
    if not windows:
        raise ValueError("no context windows available")
    receipt_path = root / "data/transcripts/runs/m2-20261016-residents-v1/selection_receipt.json"
    complete = json.loads(receipt_path.with_name("run_complete.json").read_bytes())
    if file_sha(receipt_path) != complete["receipt_sha256"]:
        raise ValueError("stored ASR model receipt changed")
    model = json.loads(receipt_path.read_bytes())["model"]
    model_path = Path(model["path"])
    for filename, expected in model["files"].items():
        path = model_path / filename
        if path.stat().st_size != expected["bytes"] or file_sha(path) != expected["sha256"]:
            raise ValueError("local ASR model does not match receipt")

    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    checkpoint_dir = output / "windows"
    checkpoint_dir.mkdir(mode=0o700, exist_ok=True)
    plan = {
        "algorithm": "whisper-native-windows-word-diarization-v1",
        "model": model, "options": OPTIONS, "version": importlib.metadata.version("mlx-whisper"),
        "timeline_sha256": manifest["segment-index.jsonl"], "source_catalog_sha256": manifest["source-catalog.jsonl"],
        "priority_within_12s": len(priority), "windows": [asdict(window) for window in windows],
    }
    pinned_plan = _json_bytes(plan)
    plan_path = output / "asr-plan.json"
    if plan_path.is_file() and plan_path.read_bytes() != pinned_plan:
        raise ValueError("ASR output already has a different run plan")
    _atomic(plan_path, pinned_plan)
    completed = {}
    for window in windows:
        checkpoint_path = checkpoint_dir / (window.ident + ".json")
        if checkpoint_path.is_file():
            checkpoint = json.loads(checkpoint_path.read_bytes())
            if checkpoint.get("window_id") != window.ident or checkpoint.get("plan_sha256") != sha256(pinned_plan).hexdigest():
                raise ValueError("ASR checkpoint does not match pinned plan")
            completed[window.ident] = checkpoint
    wavs = {source_id: _source_wav(row, root) for source_id, row in sources.items()}
    by_source = defaultdict(list)
    for row in timeline:
        by_source[row["source_id"]].append(row)
    target_ids = {row["segment_id"] for row in targets}
    print(f"ASR plan {len(windows)} windows, {len(targets)} context turns, {len(priority)} near review anchors, "
          f"{len(completed)} resumed", flush=True)
    recognize = _default_recognizer(model_path)
    summary = _refresh_projection(output, targets, windows, completed)
    processed = 0
    plan_sha = sha256(pinned_plan).hexdigest()
    for window in windows:
        if window.ident in completed:
            continue
        if window_limit is not None and processed >= window_limit:
            break
        started = time.monotonic()
        checkpoint = {"window_id": window.ident, "plan_sha256": plan_sha}
        try:
            with wave.open(str(wavs[window.source_id]), "rb") as wav:
                if wav.getframerate() != PCM_RATE or wav.getsampwidth() != 2 or wav.getnchannels() != 1:
                    raise ValueError("pinned PCM format is not mono 16-bit 16 kHz")
                wav.setpos(window.read_start)
                audio = wav.readframes(window.read_end - window.read_start)
            response = recognize(np.frombuffer(audio, dtype="<i2").astype(np.float32) / 32768, **OPTIONS)
            nearby = [row for row in by_source[window.source_id]
                      if row["start_sample"] < window.read_end and row["end_sample"] > window.read_start]
            assigned, word_counts = aligned_words(response, nearby, window.read_start, window.core_start, window.core_end)
            checkpoint.update(
                status="complete", raw_response=response, word_counts=word_counts,
                assigned={key: words for key, words in assigned.items() if key in target_ids},
            )
            payload = _json_bytes(checkpoint)
        except Exception as error:
            checkpoint.update(status="failed", error_type=type(error).__name__)
            payload = _json_bytes(checkpoint)
        _atomic(checkpoint_dir / (window.ident + ".json"), payload)
        completed[window.ident] = checkpoint
        processed += 1
        print(f"{len(completed)}/{len(windows)} {window.ident} {checkpoint['status']} "
              f"{time.monotonic() - started:.2f}s", flush=True)
        if processed <= 3 or processed % 8 == 0:
            summary = _refresh_projection(output, targets, windows, completed)
    return _refresh_projection(output, targets, windows, completed)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--window-limit", type=int)
    args = parser.parse_args()
    summary = run_asr(args.root.resolve(), args.output.resolve(), window_limit=args.window_limit)
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True), flush=True)
    return int(summary["window_status"].get("failed", 0) > 0)


if __name__ == "__main__":
    sys.exit(main())
