"""Take the llama-server router down for a measurement window, and bring it back whatever happens."""

import json
import os
import re
import subprocess
import time
import urllib.request


class RouterError(RuntimeError):
    pass


def get_json(url, timeout=10):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.load(r)


class Router:
    def __init__(self, url="http://127.0.0.1:8090", service="com.ckemper.llamarouter", plist=None, run=subprocess.run, get=get_json):
        self.url = url
        self.service = service
        self.plist = plist or os.path.expanduser(f"~/Library/LaunchAgents/{service}.plist")
        self.domain = f"gui/{os.getuid()}"
        self._run = run
        self._get = get

    def models(self):
        return {m["id"]: m.get("status", {}) for m in self._get(f"{self.url}/models")["data"]}

    def is_up(self):
        try:
            self.models()
            return True
        except OSError:
            return False

    def args(self, model):
        """The command line the router starts this model with, without the program."""
        models = self.models()
        if model not in models:
            raise RouterError(f"the router does not know the model '{model}'")
        return models[model]["args"][1:]

    def busy(self):
        """Loaded models that are processing a request."""
        out = []
        for name, status in self.models().items():
            if status.get("value") in ("loading",):
                out.append(name)
            elif status.get("value") == "loaded":
                if any(s.get("is_processing") for s in self._get(f"{self.url}/slots?model={name}")):
                    out.append(name)
        return out

    def _processes(self):
        """pid -> parent pid of every process."""
        out = self._run(["ps", "-Ao", "pid=,ppid="], capture_output=True, text=True).stdout
        return {int(pid): int(ppid) for pid, ppid in (line.split() for line in out.splitlines())}

    def _service_pids(self):
        """The router and its model servers."""
        out = self._run(["launchctl", "print", f"{self.domain}/{self.service}"], capture_output=True, text=True).stdout
        m = re.search(r"^\s*pid = (\d+)", out, re.M)
        if not m:
            raise RouterError("cannot find the process of the router")
        pid = int(m.group(1))
        return {pid} | {p for p, parent in self._processes().items() if parent == pid}

    def stop(self, timeout=180):
        """Returns when the model servers are gone too: launchd kills the router after a few seconds, while
        a model server can still be writing its prompt cache to disk. It must not be killed."""
        busy = self.busy()
        if busy:
            raise RouterError("requests are running on: " + ", ".join(busy))
        pids = self._service_pids()
        r = self._run(["launchctl", "bootout", f"{self.domain}/{self.service}"], capture_output=True, text=True)
        if r.returncode != 0:
            raise RouterError(f"launchctl bootout failed: {r.stderr.strip()}")
        end = time.monotonic() + timeout
        while self._loaded() or pids & self._processes().keys():
            if time.monotonic() > end:
                raise RouterError("the router did not stop in time")
            time.sleep(0.5)

    def _loaded(self):
        return self._run(["launchctl", "print", f"{self.domain}/{self.service}"], capture_output=True, text=True).returncode == 0

    def start(self, timeout=60):
        if not self._loaded():
            r = self._run(["launchctl", "bootstrap", self.domain, self.plist], capture_output=True, text=True)
            if r.returncode != 0:
                raise RouterError(f"launchctl bootstrap failed: {r.stderr.strip()}\n"
                                  f"start it by hand: launchctl bootstrap {self.domain} {self.plist}")
        end = time.monotonic() + timeout
        while not self.is_up():
            if time.monotonic() > end:
                raise RouterError("the router does not answer after the restart")
            time.sleep(0.5)


class Window:
    """with Window(router, minutes): the router is down inside the block and up again after it.

    A router that was down before stays down.
    """

    def __init__(self, router, minutes):
        self.router = router
        self.seconds = minutes * 60
        self.was_up = False

    def __enter__(self):
        self.was_up = self.router.is_up()
        self.end = time.monotonic() + self.seconds
        if self.was_up:
            try:
                self.router.stop()
            except BaseException:
                self.router.start()
                raise
        return self

    def left(self):
        return self.end - time.monotonic()

    def __exit__(self, *exc):
        if self.was_up:
            self.router.start()
        return False
