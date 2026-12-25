import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from kforge import steps


def text(depth, rows, units, graph=1, wall=1000):
    """units: [(node, us, label)]"""
    return "".join(f"{graph}\t100\t{rows}\t{n}\t{us}\t{label}\n" for n, us, label in units) + f"#\t{depth}\t{rows}\t{wall}\n"


def load(*parts):
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "units")
        with open(path, "w") as f:
            f.write("".join(parts))
        return steps.load(path)


def layers(rows, us, n=4, label="MUL_MAT+2 ffn_out"):
    return [(10 * i, us, f"{label} [64,{rows},1]") for i in range(n)]


class TestLoad(unittest.TestCase):
    def test_units_belong_to_the_step_that_ends_after_them(self):
        s = load(text(-1, 512, [(0, 99, "A x [1,1,1]")]), text(200, 1, [(5, 2, "A x [1,1,1]")], graph=2, wall=7))
        self.assertEqual(s, [steps.Step(200, 1, 7, {(0, 5): (2.0, "A x [1,1,1]")})])

    def test_two_graphs_of_one_step_stay_apart(self):
        a = "7\t9\t1\t0\t1.0\tA x [1,1,1]\n8\t9\t1\t0\t2.0\tB y [1,1,1]\n#\t0\t1\t5\n"
        self.assertEqual([u for u in load(a)[0].units], [(0, 0), (1, 0)])

    def test_other_text_is_an_error(self):
        with self.assertRaisesRegex(ValueError, ":1:"):
            load("hello\n")


class TestFindings(unittest.TestCase):
    def curve(self, by_rows, **kw):
        return steps.fastest(load(*(text(200, r, layers(r, us, **kw)) for r, us in by_rows.items())))

    def test_fastest_of_the_repeats(self):
        best = steps.fastest(load(text(200, 1, layers(1, 9.0, 1)), text(200, 1, layers(1, 5.0, 1)), text(200, 1, layers(1, 7.0, 1))))
        self.assertEqual(best[(200, 1)][(0, 0)][0], 5.0)

    def test_slow_size_is_found_and_counts_once_per_layer(self):
        (worst, axis, fixed, g), = steps.findings(self.curve({1: 20, 2: 30, 3: 90, 4: 60}))
        self.assertEqual((axis, fixed, g.n), ("rows", 200, 4))
        self.assertEqual(list(g.finding), [3])
        self.assertAlmostEqual(worst, 4 * 40)  # 3 rows cost 50 as 1 + 2

    def test_good_curve_and_small_excess(self):
        self.assertEqual(steps.findings(self.curve({1: 20, 2: 30, 3: 40, 4: 60})), [])
        self.assertEqual(steps.findings(self.curve({1: 2, 2: 3, 3: 9, 4: 6})), [])  # 16 us per step

    def test_different_shapes_are_different_groups(self):
        a = [layers(r, us, 2) + [(100, us, f"MUL_MAT+2 ffn_out [128,{r},1]")] for r, us in ((1, 20), (2, 90))]
        best = steps.fastest(load(text(200, 1, a[0]), text(200, 2, a[1])))
        self.assertEqual(sorted(g.n for g in steps.groups(best, "rows", 200)), [1, 2])

    def test_same_kernel_at_two_kv_lengths_is_one_finding(self):
        best = steps.fastest(load(*(text(d, r, layers(r, us)) for d in (200, 1000) for r, us in ((1, 20), (2, 30), (3, 80 + d / 100)))))
        self.assertEqual([(axis, fixed) for _, axis, fixed, _ in steps.findings(best)], [("rows", 1000)])

    def test_kv_length(self):
        parts = [text(d, 1, [(i, us, f"FLASH_ATTN_EXT attn kv={d} n_kv_max=0") for i in range(3)]) for d, us in ((256, 90), (1024, 40))]
        (worst, axis, fixed, g), = steps.findings(steps.fastest(load(*parts)))
        self.assertEqual((axis, fixed, list(g.finding)), ("kv", 1, [256]))
        self.assertAlmostEqual(worst, 150)


    def test_nodes_move_with_the_kv_length(self):
        a = [(1, 30, "MUL_MAT x [9,1,1]"), (2, 90, "MUL_MAT y [9,1,1]")]
        b = [(1, 90, "MUL_MAT y [9,1,1]"), (2, 30, "MUL_MAT x [9,1,1]")]
        best = steps.fastest(load(text(200, 1, a), text(1000, 1, b)))
        self.assertEqual({g.label: (g.n, g.times) for g in steps.groups(best, "kv", 1)},
                         {"MUL_MAT x [9,1,1]": (1, {200: 30, 1000: 30}), "MUL_MAT y [9,1,1]": (1, {200: 90, 1000: 90})})


class TestMergeDifferences(unittest.TestCase):
    split = layers(3, 9)[1:] + [(0, 5, "MUL_MAT a [64,3,1]"), (1, 5, "ADD b [64,3,1]")]

    def test_same_merges(self):
        self.assertEqual(steps.merge_differences(load(text(200, 1, layers(1, 5)), text(200, 3, layers(3, 9)))), [])

    def test_merge_only_with_one_row(self):
        moved = lambda units, d: [(n + d, us, label) for n, us, label in units]
        s = load(*(text(d, r, moved(u, d)) for d in (200, 1000) for r, u in ((1, layers(1, 5)), (3, self.split), (4, self.split))))
        (rows, a, b), = steps.merge_differences(s)
        self.assertEqual(rows, [3, 4])
        self.assertEqual(a, {"MUL_MAT+2 ffn_out": 1})
        self.assertEqual(b, {"MUL_MAT a": 1, "ADD b": 1})
        # the changed node is no curve, the others are
        self.assertEqual([g.n for g in steps.groups(steps.fastest(s), "rows", 200)], [3])

    def test_merge_that_is_cut_in_some_steps(self):
        s = load(text(200, 1, layers(1, 5)), text(200, 3, self.split), text(200, 3, layers(3, 9)))
        self.assertEqual(steps.merge_differences(s), [])


class TestReport(unittest.TestCase):
    def test_names_the_kernel_and_the_better_way(self):
        t = steps.format_report(load(*(text(200, r, layers(r, us)) for r, us in ((1, 20), (2, 30), (3, 90)))))
        self.assertIn("4 x MUL_MAT+2 ffn_out [64,1,1], KV 200: up to 160 us per step", t)
        self.assertIn("3 rows are slower than 1 + 2", t)


if __name__ == "__main__":
    unittest.main()
