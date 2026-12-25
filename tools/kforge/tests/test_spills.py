import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kforge import spills
from kforge.spills import Count, Kernel


class Desc:
    """One fake instruction of applegpu: the first byte is the opcode."""

    def __init__(self, op, size, mnem, text=None):
        self.op, self.size, self.mnem, self.text = op, size, mnem, text

    def matches(self, n):
        return n & 0xFF == self.op

    def decode_size(self, n):
        return self.size

    def decode_mnem(self, n):
        return self.mnem

    def disassemble(self, n, pc=0):
        return self.text or self.mnem


class FakeGpu:
    instruction_descriptors = [
        Desc(1, 2, "fadd32"), Desc(2, 8, "stack_load"), Desc(3, 8, "stack_store"), Desc(4, 2, "stop"), Desc(5, 2, "trap"),
        Desc(6, 4, "jmp_exec_any", "jmp_exec_any 0x2"),
    ]

    @staticmethod
    def opcode_to_number(b):
        return int.from_bytes(b[:16], "little")


def code(*ops):
    size = {d.op: d.size for d in FakeGpu.instruction_descriptors}
    return b"".join(bytes([op]) + b"\1" * (size.get(op, 2) - 1) for op in ops)


class TestSpills(unittest.TestCase):
    def test_index_has_each_name_once(self):
        k = spills.load_index("1.bin\tbase\ta\n2.bin\tbase\tb_ns=4\n3.bin\tbase\ta\ncut off")
        self.assertEqual(k, [Kernel("1.bin", "base", "a"), Kernel("2.bin", "base", "b_ns=4")])

    def test_decode_finds_the_instructions_the_loop_and_the_end(self):
        lines = spills.decode(code(1, 2, 6, 3, 4, 5, 5) + bytes(32) + code(2), FakeGpu)
        self.assertEqual(lines, [(0, "fadd32", None), (2, "stack_load", None), (10, "jmp_exec_any", 2), (14, "stack_store", None), (22, "stop", None)])
        # the load is in the loop 2..10, the store behind it
        self.assertEqual(spills.count(lines), Count(1, 1, 1, 5, 0))

    def test_an_unknown_instruction_is_counted(self):
        self.assertEqual(spills.count(spills.decode(code(1, 9, 4), FakeGpu)).unknown, 1)

    def test_a_jump_forward_is_no_loop(self):
        self.assertEqual(spills.count([(0, "jmp_exec_none", 20), (4, "stack_load", None), (20, "stop", None)]).in_loop, 0)

    def test_report_puts_loops_first_and_tells_what_it_did_not_read(self):
        t = spills.format_report([
            (Kernel("1", "b", "clean"), Count(0, 0, 0, 100, 0)),
            (Kernel("2", "b", "once"), Count(90, 90, 0, 1000, 0)),
            (Kernel("3", "b", "loop"), Count(5, 5, 10, 300, 0)),
            (Kernel("4", "b", "broken"), None)])
        self.assertIn("4 kernels, 2 with stack accesses", t)
        self.assertLess(t.index("loop\n"), t.index("once\n"))
        self.assertNotIn("clean", t)
        self.assertIn("1 kernels could not be read, the first one is broken", t)


if __name__ == "__main__":
    unittest.main()
