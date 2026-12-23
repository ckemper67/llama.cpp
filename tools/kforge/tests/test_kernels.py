import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kforge import kernels, measure


class TestKernels(unittest.TestCase):
    def test_load_makes_layers_equal(self):
        with tempfile.NamedTemporaryFile("w", suffix=".seq") as f:
            f.write("    0     5.50  SCALE node_12 [4,1,1] | CPY cache_k_l3 (view)\n    1     6.00  SCALE node_99 [4,1,1] | CPY cache_k_l7 (view)\n")
            f.flush()
            s = kernels.load(f.name)
        self.assertEqual([us for us, _ in s], [5.5, 6.0])
        self.assertEqual(s[0][1], s[1][1])
        self.assertIn("SCALE node [4,1,1]", s[0][1])

    def test_net_sums_to_the_unprofiled_time(self):
        est, off = kernels.net([(1.0, "a"), (5.0, "b"), (10.0, "c")], 9.0)
        self.assertAlmostEqual(sum(us for us, _ in est), 9.0, places=4)
        self.assertEqual(est[0][0], 0.0)
        self.assertAlmostEqual(off, 3.0, places=4)

    def test_chains_finds_the_repeated_run_and_stops_at_real_work(self):
        layer = [(3.0, "a"), (4.0, "b"), (100.0, "matmul"), (1.0, "c")]
        out = kernels.chains(layer * 10, min_count=8)
        self.assertEqual(out[0], (9, 8.0, ["c", "a", "b"]))
        self.assertFalse(any("matmul" in labels for _, _, labels in out))

    def test_chains_do_not_count_overlaps(self):
        out = kernels.chains([(1.0, "a")] * 20, min_count=2, max_len=2, top=1)
        self.assertEqual(out, [(10, 2.0, ["a", "a"])])

    def test_env_can_name_the_result_directory(self):
        self.assertEqual(measure.expand_env({"A": "{out}/x", "B": "1"}, "/r"), {"A": "/r/x", "B": "1"})


if __name__ == "__main__":
    unittest.main()
