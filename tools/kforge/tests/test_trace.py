import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kforge import trace
from kforge.trace import Span


def cpu(name, t0, t1, n=0, tag="", tid=0):
    return Span(1, tid, "cpu", name, tag, t0, t1, n)


def gpu(t0, t1, tag="main"):
    return Span(1, 9, "gpu", "graph", tag, t0, t1, 0)


def tokens(t, n, name="tokens"):
    return Span(1, 0, "count", name, "", t, t, n)


def verify_step(t):
    """10 ms: 2 ms draft (GPU 1 ms), 6 ms verify (GPU 5 ms), 1 ms sampling after the GPU, 1 ms not covered by a span."""
    return [
        cpu("server.step", t, t + 10000),
        cpu("spec.draft", t, t + 2000),
        cpu("decode", t + 100, t + 1600, 1, "mtp"),
        gpu(t + 500, t + 1500, "mtp"),
        cpu("decode", t + 2000, t + 3000, 4, "main", tid=3),
        cpu("sched.sync", t + 3000, t + 8000, tid=3),
        gpu(t + 2500, t + 7500),
        cpu("server.post", t + 8000, t + 9000),
        cpu("sample", t + 8200, t + 8700),
        tokens(t + 8900, 3, "tokens.verify"),
    ]


def ordered(spans):
    return sorted(spans, key=lambda s: (s.t0, -s.t1))


class TestTrace(unittest.TestCase):
    def test_union(self):
        self.assertEqual(trace.union([(5, 9), (0, 3), (2, 4), (9, 10), (20, 20)]), [(0, 4), (5, 10)])

    def test_time_is_split_by_innermost_host_span_and_gpu_state(self):
        st, = trace.analyze(ordered(verify_step(1000)))
        self.assertEqual(st.kind, "verify")
        self.assertEqual((st.tokens, st.n_main, st.n_draft_calls), (3, 4, 1))
        self.assertEqual(st.gpu_busy, 6000)
        self.assertEqual(dict(st.gpu), {"mtp": 1000, "main": 5000})
        self.assertEqual(st.host["spec.draft"], [0, 500])
        self.assertEqual(st.host["decode[mtp]"], [1000, 500])
        self.assertEqual(st.host["decode[main]"], [500, 500])
        self.assertEqual(st.host["sched.sync"], [4500, 500])
        self.assertEqual(st.host["server.post"], [0, 500])
        self.assertEqual(st.host["sample"], [0, 500])
        self.assertEqual(st.host["server.step"], [0, 1000])

    def test_every_microsecond_is_counted_once(self):
        st, = trace.analyze(ordered(verify_step(0)))
        self.assertEqual(sum(a + b for a, b in st.host.values()), st.wall)
        self.assertEqual(sum(a for a, _ in st.host.values()), st.gpu_busy)

    def test_overlapping_command_buffers_are_not_counted_twice(self):
        spans = [cpu("server.step", 0, 100), cpu("decode", 0, 100, 1, "main"), gpu(10, 60), gpu(40, 90), tokens(95, 1)]
        st, = trace.analyze(ordered(spans))
        self.assertEqual(st.gpu_busy, 80)
        self.assertEqual(st.kind, "one-token")

    def test_command_buffers_are_clipped_to_the_step(self):
        spans = [gpu(-50, 20), cpu("server.step", 0, 100), cpu("decode", 0, 90, 1, "main"), gpu(90, 150), tokens(95, 1),
                 cpu("server.step", 120, 200), cpu("decode", 120, 190, 1, "main"), tokens(195, 1)]
        a, b = trace.analyze(ordered(spans))
        self.assertEqual(a.gpu_busy, 30)
        self.assertEqual(b.gpu_busy, 30)
        self.assertEqual(b.gap, 20)

    def test_report_separates_prompts_and_counts_the_pause_between_steps(self):
        prompt = [cpu("server.step", 0, 50000), cpu("decode", 0, 50000, 512, "main"), tokens(49000, 1)]
        spans = prompt + verify_step(100000) + verify_step(111000)
        rep = trace.report(ordered(spans), skip=0)
        self.assertEqual(rep["prompt"]["steps"], 1)
        r = rep["verify"]
        self.assertEqual(r["steps"], 2)
        self.assertAlmostEqual(r["gap_ms"], 0.5)
        self.assertAlmostEqual(r["tok_s"], 6 / 0.021)
        self.assertAlmostEqual(r["explained"], 0.9)
        self.assertIn("verify steps: 2", trace.format_report(rep))

    def test_a_short_prompt_is_not_a_verify_step(self):
        st, = trace.analyze([cpu("server.step", 0, 100), cpu("decode", 0, 90, 4, "main"), tokens(95, 1)])
        self.assertEqual(st.kind, "prompt")

    def test_load_rejects_mixed_processes_and_broken_lines(self):
        line = {"pid": 1, "tid": 0, "track": "cpu", "name": "a", "tag": "", "t0": 0, "t1": 1, "n": 0}
        for bad in (json.dumps(line) + "\n" + json.dumps({**line, "pid": 2}) + "\n", '{"pid":1,\n'):
            with tempfile.NamedTemporaryFile("w", suffix=".jsonl") as f:
                f.write(bad)
                f.flush()
                with self.assertRaises(ValueError):
                    trace.load(f.name)


if __name__ == "__main__":
    unittest.main()
