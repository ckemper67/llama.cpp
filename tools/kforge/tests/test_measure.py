import os
import sys
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kforge import measure, router


class FakeLaunchd:
    """launchctl and the HTTP side of the router, with the states that matter: loaded, processing."""

    def __init__(self, loaded=True, processing=False, bootstrap_ok=True):
        self.loaded = loaded
        self.processing = processing
        self.bootstrap_ok = bootstrap_ok
        self.calls = []
        self.exiting = 0  # number of ps calls that still show the model server after the bootout

    def run(self, cmd, **_):
        self.calls.append(cmd[1])
        rc = 0
        out = ""
        if cmd[0] == "ps":
            alive = self.loaded or self.exiting > 0
            if not self.loaded:
                self.exiting -= 1
            out = "    1     0\n" + ("   70     1\n" if self.loaded else "") + ("   71    70\n" if alive else "") + "   99     1\n"
        elif cmd[1] == "bootout":
            rc = 0 if self.loaded else 3
            self.loaded = False
        elif cmd[1] == "bootstrap":
            rc = 0 if self.bootstrap_ok else 5
            self.loaded = self.loaded or self.bootstrap_ok
        elif cmd[1] == "print":
            rc = 0 if self.loaded else 113
            out = "\tstate = running\n\tpid = 70\n" if self.loaded else ""
        return SimpleNamespace(returncode=rc, stderr="", stdout=out)

    def get(self, url, **_):
        if not self.loaded:
            raise ConnectionRefusedError()
        if "/slots" in url:
            return [{"is_processing": False}, {"is_processing": self.processing}]
        return {"data": [{"id": "a", "status": {"value": "loaded", "args": ["bin", "--x", "1"]}},
                         {"id": "b", "status": {"value": "unloaded", "args": ["bin"]}}]}

    def router(self):
        return router.Router(run=self.run, get=self.get, plist="x")


class TestWindow(unittest.TestCase):
    def test_router_is_down_inside_and_up_after(self):
        d = FakeLaunchd()
        with router.Window(d.router(), 1):
            self.assertFalse(d.loaded)
        self.assertTrue(d.loaded)

    def test_router_comes_back_after_an_error_or_interrupt(self):
        for exc in (RuntimeError, KeyboardInterrupt, SystemExit):
            d = FakeLaunchd()
            with self.assertRaises(exc):
                with router.Window(d.router(), 1):
                    raise exc()
            self.assertTrue(d.loaded)

    def test_a_running_request_prevents_the_stop(self):
        d = FakeLaunchd(processing=True)
        with self.assertRaises(router.RouterError):
            with router.Window(d.router(), 1):
                self.fail("must not get here")
        self.assertTrue(d.loaded)
        self.assertNotIn("bootout", d.calls)

    def test_a_router_that_was_down_stays_down(self):
        d = FakeLaunchd(loaded=False)
        with router.Window(d.router(), 1):
            pass
        self.assertFalse(d.loaded)

    def test_the_stop_waits_for_the_model_server(self):
        d = FakeLaunchd()
        d.exiting = 2
        with mock.patch.object(router.time, "sleep"):
            with router.Window(d.router(), 1):
                self.assertLess(d.exiting, 1)

    def test_a_failed_restart_is_reported(self):
        d = FakeLaunchd(bootstrap_ok=False)
        with self.assertRaises(router.RouterError):
            with router.Window(d.router(), 1):
                pass


class TestIdle(unittest.TestCase):
    def test_waits_until_the_machine_settles(self):
        seen = [[(99.0, 5, "x")], [(80.0, 5, "x")], []]
        self.assertEqual(measure.wait_idle(probe=lambda: seen.pop(0), sleep=lambda s: None), [])
        self.assertEqual(seen, [])

    def test_only_the_tolerated_process_may_stay_busy(self):
        a, b = (99.0, 5, "Activity Monitor"), (60.0, 6, "y")
        self.assertEqual(measure.wait_idle(["Activity Monitor"], probe=lambda: [a], sleep=lambda s: None), [])
        self.assertEqual(measure.wait_idle(["Activity Monitor"], probe=lambda: [a, b], sleep=lambda s: None), [b])


class TestRunGroup(unittest.TestCase):
    def test_returns_the_exit_code(self):
        self.assertEqual(measure.run_group(["sh", "-c", "exit 3"], 10), 3)

    def test_a_timeout_also_stops_the_children(self):
        with tempfile.TemporaryDirectory() as d:
            mark = os.path.join(d, "alive")
            self.assertIsNone(measure.run_group(["sh", "-c", f"(sleep 1; touch {mark}) & wait"], 0.3))
            time.sleep(1.2)
            self.assertFalse(os.path.exists(mark))


class TestArgs(unittest.TestCase):
    BASE = ["--cache-disk", "/x", "--cache-disk-max-size", "9", "--port", "51079", "--alias", "q", "--presence-penalty", "-0.2",
            "--spec-draft-n-max", "3", "--mlock", "--override-tensor", "t=CPU"]

    def test_served_instance_options_are_dropped(self):
        a = measure.build_args(self.BASE, 8099)
        for x in ("/x", "9", "51079", "q", "--cache-disk", "--cache-disk-max-size", "--alias"):
            self.assertNotIn(x, a)
        self.assertEqual(a[a.index("--port") + 1], "8099")
        self.assertEqual(a[a.index("--presence-penalty") + 1], "-0.2")
        self.assertIn("--mlock", a)

    def test_override_replaces_removes_and_adds(self):
        a = measure.build_args(self.BASE, 1, {"--spec-draft-n-max": 1, "--override-tensor": None, "--new": "", "--lazy-mode": "off"})
        self.assertEqual(a.count("--spec-draft-n-max"), 1)
        self.assertEqual(a[a.index("--spec-draft-n-max") + 1], "1")
        self.assertNotIn("--override-tensor", a)
        self.assertNotIn("t=CPU", a)
        self.assertEqual(a[a.index("--new") + 1], "--lazy-mode")


if __name__ == "__main__":
    unittest.main()
