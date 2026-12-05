"""The efficiency changes to state building and dispatch change the CALL COUNT,
never a state or a prompt.

Everything runs against a fake, deterministic model server on loopback: its
answer is a hash of the prompt, so a state is a pure function of its prefix and
any difference in output between two schedules would be a scheduling bug, not
sampling noise. The server sleeps a little per call so that threads genuinely
overlap -- that overlap is what made the old schedule compute shared prefixes
more than once.

    python3.12 -m pytest tests/test_scheduling.py -q -s     (-s prints the counts)
"""

from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import prefix_schedule as ps  # noqa: E402
from memory import Store  # noqa: E402

SAMPLE = ROOT / "outputs" / "deskflow" / "deskflow_release"
N_PAIRS = 5
LATENCY = 0.01


# ------------------------------------------------------------ fake server

class FakeServer:
    """chat/completions -> a hash of the prompt; /tokenize -> a count both
    sides agree on; /embed -> hash-seeded unit vectors. Every call is logged."""

    def __init__(self, port=0):
        self.lock = threading.Lock()
        self.prompts = []           # every generation prompt, in arrival order
        self.scored = []            # (pair-ish id, prompt) for decision calls
        srv = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                out = srv.handle(self.path, body)
                data = json.dumps(out).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", port), H)
        self.httpd.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    @staticmethod
    def _count(messages):
        return len(json.dumps(messages))

    def handle(self, path, body):
        if path.endswith("/embed"):
            vecs = []
            for t in body["texts"]:
                d = hashlib.sha256(t.encode()).digest()
                v = [b - 127.5 for b in d[:16]]
                n = math.sqrt(sum(x * x for x in v))
                vecs.append([x / n for x in v])
            return {"vectors": vecs}
        if path.endswith("/tokenize"):
            return {"count": self._count(body["messages"])}
        prompt = body["messages"][-1]["content"]
        time.sleep(LATENCY)
        h = hashlib.sha256(prompt.encode()).hexdigest()
        so = body.get("structured_outputs")
        if so and "json" in so:       # run_v3 --reason: pick an option by hash
            opts = so["json"]["properties"]["answer"]["enum"]
            content = json.dumps({"reasoning": f"r{h[:8]}",
                                  "answer": opts[int(h, 16) % len(opts)]})
            with self.lock:
                self.scored.append(prompt)
        elif "Output only JSON" in prompt:
            # A-MEM's analysis and evolution calls: valid JSON, and evolution
            # always fires, so its in-place edits of neighbour notes are exercised
            if "should_evolve" in prompt:
                content = json.dumps({
                    "should_evolve": True, "actions": ["strengthen", "update_neighbor"],
                    "suggested_connections": [0], "tags_to_update": [f"t{h[:3]}"],
                    "new_context_neighborhood": [f"ctx {h[:8]}"],
                    "new_tags_neighborhood": [[f"n{h[3:6]}"]]})
            else:
                content = json.dumps({"keywords": [h[:4], h[4:8], h[8:12]],
                                      "context": f"about {h[:10]}",
                                      "tags": [h[12:15], h[15:18], h[18:21]]})
            with self.lock:
                self.prompts.append(prompt)
        else:
            # a state: short, deterministic, never empty
            content = f"field-{h[:6]} | value-{h[6:14]} | known"
            with self.lock:
                self.prompts.append(prompt)
        return {"choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": self._count(body["messages"])}}

    def reset(self):
        with self.lock:
            self.prompts, self.scored = [], []

    def close(self):
        self.httpd.shutdown()


@pytest.fixture(scope="module")
def server():
    s = FakeServer()
    yield s
    s.close()


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    mem = Path(f"{SAMPLE}_mem.jsonl")
    if not mem.exists():
        pytest.skip(f"no sample export at {mem}")
    cases = [json.loads(l) for l in open(mem)][:N_PAIRS]
    # The pairs rows are only copied through to the output. The local export's
    # pairs file may be newer than its mem file, so a missing row is stubbed.
    known = {}
    if Path(f"{SAMPLE}_pairs.jsonl").exists():
        known = {json.loads(l)["pair_id"]: l for l in open(f"{SAMPLE}_pairs.jsonl")}
    def stub(c):
        return json.dumps({"pair_id": c["pair_id"], "cluster": c["cluster"],
                           "family": c["family"], "type": c["type"],
                           "answers_a": c["answers_a"], "answers_b": c["answers_b"],
                           "site": "deskflow", "recall_distance_a": None,
                           "gate": "?"}, sort_keys=True) + "\n"
    pairs = [known.get(c["pair_id"]) or stub(c) for c in cases]
    d = tmp_path_factory.mktemp("sample")
    (d / "s_mem.jsonl").write_text("".join(json.dumps(c) + "\n" for c in cases))
    (d / "s_pairs.jsonl").write_text("".join(pairs))
    return d, cases


def build(server, src, script, method, schedule, extra=(), tag=None, workers=8):
    """Run one builder in a fresh copy of the sample dir; -> (dir, prompts)."""
    d = src.parent / f"{src.name}_{script[:3]}_{method}_{tag or schedule}"
    if d.exists():
        shutil.rmtree(d)
    shutil.copytree(src, d)
    server.reset()
    env = {k: v for k, v in os.environ.items() if not k.startswith("MERIDIAN_")}
    env["MERIDIAN_EMBED"] = server.url + "/embed"
    r = subprocess.run([sys.executable, str(ROOT / script), "--prefix", "s",
                    "--method", method, "--base-url", server.url + "/v1",
                    "--model", "fake", "--workers", str(workers), "--schedule", schedule,
                    *extra], cwd=d, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    return d, list(server.prompts)


def outputs(d, method):
    if method == "resum":
        method = "resum_recursive_v1"
    return {k: (d / f"s_{method}_{k}.jsonl").read_bytes() for k in ("pairs", "arms", "probes")}


def cache(d, method):
    out = {}
    for p in sorted((d / "states").glob(f"s_{method}*.jsonl")):
        for line in open(p):
            r = json.loads(line)
            assert out.get(r["key"], r["state"]) == r["state"], "a key with two states"
            out[r["key"]] = r["state"]
    return out


# ------------------------------------------------------------------ tests

@pytest.mark.parametrize("script,method", [("memory.py", "ledger_check"),
                                           ("memory.py", "resum"),
                                           ("memory.py", "magentic"),
                                           ("memory.py", "acon"),
                                           ("memory.py", "ledger_events"),
                                           ("external.py", "mem0"),
                                           ("external.py", "memgpt"),
                                           ("external.py", "amem")])
def test_new_schedules_are_identical_and_cheaper(server, sample, script, method):
    src, cases = sample
    # the reference: the OLD schedule on one thread, where nothing can overlap,
    # so every prefix key is computed exactly once -- the minimum possible
    ref_dir, ref = build(server, src, script, method, "pair", tag="seq", workers=1)
    # the old schedule as it actually ran: concurrent, no in-flight dedup
    old_dir, old = build(server, src, script, method, "pair")
    assert outputs(old_dir, method) == outputs(ref_dir, method)
    got = {}
    for sched in ("task", "arm"):
        d, new = build(server, src, script, method, sched)
        # identical prompt files, byte for byte, and an identical state cache
        assert outputs(d, method) == outputs(ref_dir, method), sched
        assert cache(d, method) == cache(ref_dir, method), sched
        # exactly the reference's model calls: compare multisets because
        # distinct prefix keys can legitimately produce identical prompts
        assert Counter(new) == Counter(ref), sched
        got[sched] = len(new)
    # the concurrent old schedule sends everything the reference does, plus repeats
    assert not Counter(ref) - Counter(old)
    print(f"\n  {script} {method}, {len(cases)} pairs, 8 workers: old schedule "
          f"{len(old)} calls; task {got['task']}, arm {got['arm']} "
          f"(= one-thread minimum {len(ref)}); saved {len(old) - got['task']} "
          f"= {1 - got['task'] / max(1, len(old)):.1%}")


def test_old_schedule_repeats_calls_the_new_one_does_not(server, sample):
    """On the per-step method the overlap is certain: two pairs of one task start
    together and both write the task's opening ledger."""
    src, _ = sample
    _, old = build(server, src, "memory.py", "ledger_check", "pair", tag="pair2")
    _, new = build(server, src, "memory.py", "ledger_check", "task", tag="task2")
    assert len(new) < len(old)


def test_task_shards_rebuild_nothing_and_match(server, sample):
    """Two task-disjoint shards run as concurrent PROCESSES on one cache dir,
    then the unsharded run writes the prompts from their caches alone."""
    src, _ = sample
    ref, ref_prompts = build(server, src, "memory.py", "ledger_check", "task", tag="ref")
    d = src.parent / f"{src.name}_shards"
    if d.exists():
        shutil.rmtree(d)
    shutil.copytree(src, d)
    server.reset()
    env = {k: v for k, v in os.environ.items() if not k.startswith("MERIDIAN_")}
    base = [sys.executable, str(ROOT / "memory.py"), "--prefix", "s", "--method",
            "ledger_check", "--base-url", server.url + "/v1", "--model", "fake",
            "--workers", "8"]
    procs = [subprocess.Popen(base + ["--shard", f"{i}/2"], cwd=d, env=env,
                              stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
             for i in range(2)]
    assert all(p.wait() == 0 for p in procs)
    assert not (d / "s_ledger_check_arms.jsonl").exists()     # shards write no prompts
    shard_calls = len(server.prompts)
    assert shard_calls == len(ref_prompts)                     # disjoint: no overlap
    server.reset()
    subprocess.run(base, cwd=d, env=env, check=True, capture_output=True)
    assert server.prompts == []                                # finalise is free
    assert outputs(d, "ledger_check") == outputs(ref, "ledger_check")
    assert cache(d, "ledger_check") == cache(ref, "ledger_check")
    assert len(list((d / "states").glob(".done.*"))) == 2


def test_shard_plan_is_task_disjoint_and_complete(sample):
    _, cases = sample
    for n in (1, 2, 3, 7):
        parts = [ps.shard_cases(cases, f"{i}/{n}") for i in range(n)]
        assert sorted(c["pair_id"] for p in parts for c in p) == sorted(c["pair_id"] for c in cases)
        roots = [{ps.root_of(c) for c in p} for p in parts]
        for i in range(n):
            for j in range(i + 1, n):
                assert not roots[i] & roots[j]
        owner, load = ps.shard_plan(cases, n)
        assert sum(load) == ps.prefix_count(cases)


def test_store_computes_a_key_once_and_survives_a_failed_owner(tmp_path):
    st = Store(str(tmp_path / "c.jsonl"))
    calls = Counter()

    def slow():
        calls["n"] += 1
        time.sleep(0.05)
        return "v"
    ts = [threading.Thread(target=lambda: st.compute("k", slow)) for _ in range(16)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert calls["n"] == 1 and st.get("k") == "v"

    started = threading.Event()

    def boom():
        started.set()
        time.sleep(0.05)
        raise RuntimeError("owner died")
    res = {}

    def owner():
        try:
            st.compute("j", boom)
        except RuntimeError:
            res["owner"] = "raised"
    t = threading.Thread(target=owner)
    t.start()
    started.wait()
    res["waiter"] = st.compute("j", lambda: "w")      # takes the key over
    t.join()
    assert res == {"owner": "raised", "waiter": "w"} and st.get("j") == "w"
    # and the file holds each key exactly once
    keys = [json.loads(l)["key"] for l in open(tmp_path / "c.jsonl")]
    assert sorted(keys) == ["j", "k"]


def test_reader_round_robin_matches_one_server(server, sample):
    """run_v3 over a comma-separated --base-url: identical scored rows to one
    server, both arms of a pair on the same server, every server used."""
    src, _ = sample
    d, _ = build(server, src, "memory.py", "ledger_check", "task", tag="rr")
    other = FakeServer()
    try:
        env = {k: v for k, v in os.environ.items() if not k.startswith("MERIDIAN_")}

        def score(urls, res):
            subprocess.run([sys.executable, str(ROOT / "run_v3.py"), "--prefix",
                            "s_ledger_check", "--results", res, "--only", "probes",
                            "--reason", "--base-url", urls, "--model", "fake"],
                           cwd=d, env=env, check=True, capture_output=True)
            rows = [json.loads(l) for l in open(d / res / "s_ledger_check_probes_reason.jsonl")]
            return {r["arm_id"]: r for r in rows}
        server.reset()
        one = score(server.url + "/v1", "r1")
        server.reset()
        other.reset()
        two = score(f"{server.url}/v1,{other.url}/v1", "r2")
        assert one == two
        assert server.scored and other.scored
        from run_v3 import reasoning_prompt
        probes = [json.loads(l) for l in open(d / "s_ledger_check_probes.jsonl")]
        by_prompt = {reasoning_prompt(p["prompt"]): p["pair_id"] for p in probes}
        on_a = {by_prompt[p] for p in server.scored if p in by_prompt}
        on_b = {by_prompt[p] for p in other.scored if p in by_prompt}
        assert on_a and on_b and not on_a & on_b            # a pair never splits
    finally:
        other.close()
