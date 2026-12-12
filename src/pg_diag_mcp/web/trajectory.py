"""Turn agent trial logs (bench `run_trial` JSONL, or runs saved by the web console) into the
event stream the web UI renders, and index the logs on disk for replay.

Both sources share one format: a `meta` line, then the `AgentOutcome.events` of the run
(`model`, `tool`, `submit`, `harness`), and for benchmark trials a final `grade` line.
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def parse_output(text: Any) -> Any:
    """Tool outputs are JSON text for profiles A-D; argument errors and profile E may be plain."""
    if not isinstance(text, str):
        return text
    try:
        return json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return text


def _parse_args(raw: Any) -> Any:
    if isinstance(raw, str):
        try:
            return json.loads(raw or "{}")
        except (json.JSONDecodeError, ValueError):
            return raw
    return raw


class EventBuilder:
    """Converts raw run events into UI events.

    Tool results carry no call id in the log, but the agent loop runs a model turn's calls in
    order, so each `tool` record is matched to the next pending call of the latest turn."""

    def __init__(self) -> None:
        self._pending: list[dict[str, Any]] = []
        self._seq = 0

    def _next_id(self) -> str:
        self._seq += 1
        return f"c{self._seq}"

    def model(self, rec: dict[str, Any]) -> dict[str, Any]:
        calls = []
        for c in rec.get("tool_calls") or []:
            fn = c.get("function") or {}
            call = {"id": c.get("id") or self._next_id(), "name": fn.get("name"),
                    "args": _parse_args(fn.get("arguments"))}
            calls.append(call)
        # submit_diagnosis never reaches the tool session, so it is not a pending tool result.
        self._pending = [c for c in calls if c["name"] != "submit_diagnosis"]
        usage = rec.get("usage") or {}
        return {
            "type": "model",
            "step": rec.get("step"),
            "reasoning": rec.get("reasoning_content") or "",
            "content": rec.get("content") or "",
            "tool_calls": calls,
            "latency_s": rec.get("latency_s"),
            "cost_usd": rec.get("cost_usd"),
            "tokens": {"prompt": usage.get("prompt"), "completion": usage.get("completion")},
        }

    def tool(self, rec: dict[str, Any], *, ms: float | None = None) -> dict[str, Any]:
        name = rec.get("name")
        idx = next((i for i, c in enumerate(self._pending) if c["name"] == name), None)
        call = self._pending.pop(idx) if idx is not None else {"id": self._next_id()}
        ev = {
            "type": "tool",
            "call_id": call["id"],
            "name": name,
            "args": _parse_args(rec.get("args")),
            "output": parse_output(rec.get("output")),
            "is_error": bool(rec.get("is_error")),
        }
        if ms is not None:
            ev["ms"] = ms
        return ev

    def convert(self, rec: dict[str, Any]) -> dict[str, Any] | None:
        kind = rec.get("type")
        if kind == "model":
            return self.model(rec)
        if kind == "tool":
            return self.tool(rec)
        if kind == "submit":
            return {"type": "submit", "args": rec.get("args") or {}}
        if kind == "harness":
            return {"type": "note", "content": rec.get("content", "")}
        if kind == "grade":
            return grade_event(rec)
        return None


def grade_event(rec: dict[str, Any]) -> dict[str, Any]:
    """The benchmark grader's verdict: the fix executed on an isolated clone of the database."""
    grade = rec.get("grade") or {}
    record = rec.get("record") or {}
    details = grade.get("details") or {}
    return {
        "type": "grade",
        "status": grade.get("status") or record.get("status"),
        "reason": grade.get("reason") or record.get("reason"),
        "metric": grade.get("metric"),
        "reduction_pct": grade.get("reduction_pct"),
        "baseline_blocks": grade.get("baseline_blocks"),
        "post_fix_blocks": grade.get("post_fix_blocks"),
        "baseline_ms": (details.get("baseline") or {}).get("execution_time_ms"),
        "post_fix_ms": (details.get("post_fix") or {}).get("execution_time_ms"),
        "added_index_bytes": grade.get("added_index_bytes"),
        "equivalence_checks": details.get("equivalence_checks") or [],
        "root_cause_expected": record.get("root_cause_expected"),
        "root_cause_correct": grade.get("root_cause_correct", record.get("root_cause_correct")),
    }


def meta_event(meta: dict[str, Any], *, source: str) -> dict[str, Any]:
    spec = meta.get("model_spec") or {}
    return {
        "type": "start",
        "source": source,
        "model": spec.get("name") or meta.get("model"),
        "profile": meta.get("profile"),
        "scenario": meta.get("scenario"),
        "sql": meta.get("sql"),
        "query_id": meta.get("query_id"),
        "started_utc": meta.get("started_utc"),
    }


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def convert_log(records: Iterable[dict[str, Any]], *, source: str) -> list[dict[str, Any]]:
    builder = EventBuilder()
    events: list[dict[str, Any]] = []
    for rec in records:
        if rec.get("type") == "meta":
            events.append(meta_event(rec, source=source))
            continue
        ev = builder.convert(rec)
        if ev is not None:
            events.append(ev)
    return events


@dataclass(frozen=True)
class TrajectoryInfo:
    id: str
    path: Path
    source: str  # "benchmark" | "web" | "sample"
    model: str | None
    profile: str | None
    scenario: str | None
    sql: str | None
    status: str | None
    reduction_pct: float | None
    steps: int | None
    tool_calls: int | None
    cost_usd: float | None
    started_utc: str | None

    def public(self) -> dict[str, Any]:
        out = {k: v for k, v in self.__dict__.items() if k != "path"}
        out["label"] = self.scenario or (self.sql or "")[:80]
        return out


def _summarize(path: Path, source: str) -> TrajectoryInfo | None:
    meta: dict[str, Any] = {}
    grade: dict[str, Any] = {}
    steps = tool_calls = 0
    for rec in read_jsonl(path):
        kind = rec.get("type")
        if kind == "meta":
            meta = rec
        elif kind == "grade":
            grade = rec
        elif kind == "model":
            steps += 1
        elif kind == "tool":
            tool_calls += 1
    if not meta:
        return None
    record = grade.get("record") or {}
    spec = meta.get("model_spec") or {}
    tid = hashlib.sha256(str(path.resolve()).encode()).hexdigest()[:16]
    return TrajectoryInfo(
        id=tid, path=path, source=source,
        model=spec.get("name") or meta.get("model"),
        profile=meta.get("profile"),
        scenario=meta.get("scenario"),
        sql=meta.get("sql"),
        status=record.get("status") or meta.get("status"),
        reduction_pct=record.get("reduction_pct", (grade.get("grade") or {}).get("reduction_pct")),
        steps=record.get("steps") or steps,
        tool_calls=record.get("tool_calls") or tool_calls,
        cost_usd=record.get("cost_usd", meta.get("cost_usd")),
        started_utc=meta.get("started_utc"),
    )


# A few recorded benchmark runs shipped inside the package, so replay works on a fresh install
# with no results directory. Read relative to this file: it holds in a wheel as in a checkout.
SAMPLES_DIR = Path(__file__).resolve().parent / "samples"


class TrajectoryIndex:
    """Logs under the given directories, indexed by an opaque id (never a client-given path).
    The bundled samples are always listed, as their own group."""

    def __init__(self, benchmark_dirs: Iterable[Path], web_dir: Path | None,
                 samples_dir: Path | None = SAMPLES_DIR) -> None:
        self._sources = [(Path(d), "benchmark") for d in benchmark_dirs]
        if web_dir is not None:
            self._sources.append((Path(web_dir), "web"))
        self._samples = (Path(samples_dir), "sample") if samples_dir is not None else None
        # list() runs in Starlette's thread pool, so concurrent requests share this cache.
        self._cache: dict[Path, tuple[float, TrajectoryInfo | None]] = {}
        self._lock = threading.Lock()

    def _files(self) -> Iterator[tuple[Path, str]]:
        sources = self._sources + ([self._samples] if self._samples is not None else [])
        for root, source in sources:
            if root.is_dir():
                for p in sorted(root.rglob("*.jsonl")):
                    if p.name != "trials.jsonl":  # the batch summary, not a trajectory
                        yield p, source

    def list(self) -> list[TrajectoryInfo]:
        out: list[TrajectoryInfo] = []
        seen: set[Path] = set()
        for path, source in self._files():
            # A log may be deleted between the directory scan and the read: skip it.
            try:
                mtime = path.stat().st_mtime
                with self._lock:
                    hit = self._cache.get(path)
                if hit is None or hit[0] != mtime:
                    hit = (mtime, _summarize(path, source))
                    with self._lock:
                        self._cache[path] = hit
            except FileNotFoundError:
                continue
            seen.add(path)
            if hit[1] is not None:
                out.append(hit[1])
        with self._lock:
            for gone in [p for p in self._cache if p not in seen]:
                del self._cache[gone]
        web = sorted((t for t in out if t.source == "web"),
                     key=lambda t: t.started_utc or "", reverse=True)
        samples = sorted((t for t in out if t.source == "sample"), key=lambda t: t.path.name)
        bench = sorted((t for t in out if t.source == "benchmark"),
                       key=lambda t: (t.scenario or "", t.model or "", t.path.name))
        return web + samples + bench

    def get(self, tid: str) -> TrajectoryInfo | None:
        return next((t for t in self.list() if t.id == tid), None)

    def events(self, tid: str) -> list[dict[str, Any]] | None:
        info = self.get(tid)
        return None if info is None else self.events_of(info)

    @staticmethod
    def events_of(info: TrajectoryInfo) -> list[dict[str, Any]] | None:
        """Events of an entry already looked up with get(); None if its file is gone since."""
        try:
            return convert_log(read_jsonl(info.path), source=info.source)
        except FileNotFoundError:
            return None
