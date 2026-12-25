import os
import re
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kforge import sweep
from kforge.sweep import Op, Tensor

HEADER = """
    enum ggml_op {
        GGML_OP_NONE = 0,

        GGML_OP_DUP, // a comment, with a comma
        GGML_OP_MUL_MAT,
        GGML_OP_FLASH_ATTN_EXT = 7,
        GGML_OP_COUNT,
    };
"""
SQL = """CREATE TABLE IF NOT EXISTS test_backend_ops (
  test_time TEXT,
  build_commit TEXT,
  backend_name TEXT,
  op_name TEXT,
  op_params TEXT,
  test_mode TEXT,
  supported INTEGER,
  passed INTEGER,
  error_message TEXT,
  time_us REAL,
  flops REAL,
  bandwidth_gb_s REAL,
  memory_kb INTEGER,
  n_runs INTEGER,
  device_description TEXT,
  backend_reg_name TEXT
);

INSERT INTO test_backend_ops (test_time, build_commit, backend_name, op_name, op_params, test_mode, supported, passed, error_message, time_us, flops, bandwidth_gb_s, memory_kb, n_runs, device_description, backend_reg_name) VALUES ('2026-12-24T16:46:48Z', '526182208', 'MTL0', 'FLASH_ATTN_EXT', 'name=c0,type=f32,ne=[128,24,1,1],op_params=[0:1035273459,3:10],sources=f32[128,1,24,1]nb[4,12288,512,12288],q8_0[128,256,8,1]nb[34,1088,136,1671168],q8_0[128,256,8,1]nb[34,1088,136,1671168],f16[256,1,24,1],f32[24,1,1,1]', 'perf', '1', '1', '', '19.764388', '0.000000', '27.990774', '580', '57323', '', '');
"""
TYPES = {0: "F32", 1: "F16", 8: "Q8_0"}
OPS = {2: "MUL_MAT", 7: "FLASH_ATTN_EXT"}


def mul_mat(rows=1):
    return Op(2, 0, (32, rows, 1, 1), (0,), (Tensor(8, (64, 32, 1, 1), (34, 68, 2176, 2176)), Tensor(0, (64, rows, 1, 1), (4, 256, 256 * rows, 256 * rows))), "a")


def attn():
    # K and V are permuted views of a cache with 8 heads: the stride of a cell is a row of all heads
    q = Tensor(0, (128, 1, 24, 1), (4, 12288, 512, 12288))
    k = Tensor(8, (128, 16384, 8, 1), (34, 1088, 136, 17825792))
    mask = Tensor(1, (16384, 1, 24, 1), (2, 32768, 32768, 786432))
    return Op(7, 0, (128, 24, 1, 1), (0,), (q, k, k, mask), "b")


class TestSweep(unittest.TestCase):
    def test_enum_names(self):
        self.assertEqual(sweep.enum_names(HEADER, "ggml_op"), {0: "NONE", 1: "DUP", 2: "MUL_MAT", 7: "FLASH_ATTN_EXT", 8: "COUNT"})

    def test_a_line_survives_the_round_trip(self):
        line = sweep.serialize(attn())
        self.assertEqual(sweep.parse(line), attn())
        self.assertEqual(sweep.serialize(sweep.parse(line)), line)

    def test_resize_keeps_the_strides_of_a_view_and_updates_the_others(self):
        o = sweep.with_size(attn(), sweep.AXES["FLASH_ATTN_EXT"]["kv"][1], 256)
        self.assertEqual(o.srcs[1].ne, (128, 256, 8, 1))
        self.assertEqual(o.srcs[1].nb[:3], (34, 1088, 136))
        self.assertEqual(o.srcs[3], Tensor(1, (256, 1, 24, 1), (2, 512, 512, 12288)))
        o = sweep.with_size(mul_mat(), sweep.AXES["MUL_MAT"]["rows"][1], 4)
        self.assertEqual(o, mul_mat(4))

    def test_cases_has_each_shape_once(self):
        c = sweep.cases([mul_mat(1), mul_mat(512)], OPS)
        self.assertEqual(len(c), 1)
        self.assertEqual(sorted(next(iter(c.values()))), [1, 2, 3, 4, 5, 8, 16, 32])

    def test_the_length_of_the_cache_does_not_make_a_new_shape(self):
        o = attn()
        k = o.srcs[1]._replace(ne=(128, 3072, 8, 1), nb=(34, 1088, 136, 3342336))
        mask = Tensor(1, (3072, 1, 24, 1), (2, 6144, 6144, 147456))
        swa = o._replace(srcs=(o.srcs[0], k, k, mask), name="c")
        self.assertEqual(len(sweep.cases([o, swa], OPS)), len(sweep.cases([o], OPS)))

        wide = o._replace(srcs=(o.srcs[0], k._replace(nb=(34, 2176, 136, 3342336)), k, mask))
        self.assertEqual(len(sweep.cases([o, wide], OPS)), 2 * len(sweep.cases([o], OPS)))

    def test_smaller_must_not_be_slower(self):
        # Inkling-2 before the fix of 2026-12-24: the short caches had the wrong kernel
        found = sweep.check({256: 30.6, 768: 30.1, 1024: 21.0, 4096: 53.5}, "kv")
        self.assertEqual(sorted(found), [256, 768])
        self.assertAlmostEqual(found[256].other_us, 21.0)
        # and after it
        self.assertEqual(sweep.check({256: 21.1, 768: 21.1, 1024: 22.5, 4096: 55.1}, "kv"), {})

    def test_split_must_not_be_faster(self):
        found = sweep.check({1: 10.0, 2: 15.0, 4: 40.0, 8: 60.0}, "rows")
        self.assertEqual({n: f.rule for n, f in found.items()}, {4: "split"})
        self.assertAlmostEqual(found[4].other_us, 30.0)
        self.assertEqual(sweep.check({256: 10.0, 512: 30.0}, "kv"), {})

    def test_a_finding_must_come_back(self):
        calls = []

        def run(ops):
            calls.append(len(ops))
            noisy = len(calls) == 1  # one bad time in the first pass only
            return [100.0 if noisy and o.srcs[1].ne[1] == 2 else 10.0 + o.srcs[1].ne[1] for o in ops]

        (_, times, found), = sweep.sweep([mul_mat()], OPS, TYPES, run)
        self.assertEqual(calls, [8, 2])  # the size with the finding and the one it was compared with
        self.assertEqual(times[2], 12.0)
        self.assertEqual(found, {})

        (_, _, found), = sweep.sweep([mul_mat()], OPS, TYPES, lambda ops: [100.0 if o.srcs[1].ne[1] == 2 else 10.0 + o.srcs[1].ne[1] for o in ops])
        self.assertEqual(sorted(found), [2])

    def test_the_f16_twin_has_the_same_layout(self):
        o = sweep.f16_twin(attn(), OPS, TYPES)
        # one head of 128 in F16 is 256 bytes, a cell has 8 of them
        self.assertEqual(o.srcs[1], Tensor(1, (128, 16384, 8, 1), (2, 2048, 256, 33554432)))
        self.assertEqual(o.srcs[2], o.srcs[1])
        self.assertEqual((o.srcs[0], o.srcs[3]), (attn().srcs[0], attn().srcs[3]))
        self.assertIsNone(sweep.f16_twin(o, OPS, TYPES))
        self.assertIsNone(sweep.f16_twin(mul_mat(), OPS, TYPES))

    def test_a_smaller_cache_format_must_not_be_slower(self):
        # NemoChonk before the fix of 2026-12-24: every size spilled, so no size was slower than a larger one
        def run(ops):
            return [(o.srcs[1].ne[1] / 64 + 50) * (3 if o.srcs[1].type == 8 else 1) * o.srcs[0].ne[1] for o in ops]

        res = sweep.sweep([attn()], OPS, TYPES, run)
        self.assertEqual({f.rule for _, _, found in res for f in found.values()}, {"format"})
        self.assertTrue(all(len(found) == len(times) for _, times, found in res))
        self.assertIn("slower than with an F16 cache", sweep.format_report(res, OPS, TYPES))

    def test_ops_count_as_often_as_they_occur(self):
        line = sweep.serialize(mul_mat())
        self.assertEqual(sweep.parse(line).n_tg, 0)
        self.assertEqual(sweep.parse(line + " (view) n_tg=43").n_tg, 43)

        often = mul_mat()._replace(n_tg=40)
        rare = Op(2, 0, (99, 1, 1, 1), (0,), (Tensor(8, (64, 99, 1, 1), (34, 68, 6732, 6732)), mul_mat().srcs[1]), "rare", 1)
        prompt = mul_mat(512)
        (k1, _), (k2, _) = sweep.cases([rare, often, prompt, often], OPS)
        self.assertEqual((k1.n_tg, k2.n_tg), (1, 80))

        # the rare op loses more in one step, the frequent one more in a token
        def run(ops):
            return [(100.0 if o.ne[0] == 99 else 30.0) if o.srcs[1].ne[1] == 1 else 10.0 + o.srcs[1].ne[1] for o in ops]

        t = sweep.format_report(sweep.sweep([rare, often], OPS, TYPES, run), OPS, TYPES)
        self.assertLess(t.index("Q8_0[64,32,1,1]"), t.index("Q8_0[64,99,1,1]"))
        self.assertIn("(40 in the graph of one token)", t)

    def test_ops_of_the_prompt_graph_are_left_out_if_there_are_counts(self):
        decode, prompt = mul_mat()._replace(n_tg=3), mul_mat(512)
        self.assertEqual(sweep.decode_ops([prompt, decode]), [decode])
        self.assertEqual(sweep.decode_ops([prompt, mul_mat()]), [prompt, mul_mat()])

    def test_quick_sizes_are_a_part_of_all_sizes(self):
        full, quick = sweep.cases([attn()], OPS), sweep.cases([attn()], OPS, sweep.quick_axes())
        self.assertEqual(sorted(a for _, a in quick), sorted(a for _, a in full))
        self.assertEqual({tuple(s) for (_, a), s in quick.items() if a == "kv"}, {(256, 768, 1024, 4096)})
        self.assertLess(set(o for s in quick.values() for o in s.values()), set(o for s in full.values() for o in s.values()))

    def test_a_clear_finding_is_timed_twice_and_a_close_one_three_times(self):
        for slow, passes in ((100.0, 2), (12.0 * 1.2, 3)):
            calls = []

            def run(ops):
                calls.append(len(ops))
                return [slow if o.srcs[1].ne[1] == 1 else 10.0 + o.srcs[1].ne[1] for o in ops]

            (_, _, found), = sweep.sweep([mul_mat()], OPS, TYPES, run)
            self.assertEqual((len(calls), sorted(found)), (passes, [1]))

    def test_read_times(self):
        # recorded from test-backend-ops perf --output sql
        us = float(re.search(r"'perf', '1', '1', '', '([\d.]+)'", SQL).group(1))
        self.assertEqual(sweep.read_times(SQL), {"c0": us})
        self.assertEqual(sweep.read_times("noise\n" + SQL + SQL[SQL.index("INSERT"):][:200]), {"c0": us})
        self.assertEqual(sweep.read_times(""), {})


if __name__ == "__main__":
    unittest.main()
