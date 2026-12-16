import os
import time
import pytest
import requests
from utils import *

# tests of --kv-disk-dir: the prompt states that are kept on disk across a restart, like the prompt cache does in RAM
#
# the cache stores a prompt of at least 512 tokens that shares nothing with what the disk holds, and restores a state
# that has at least 512 tokens, and 1024 more in common with the new prompt than the slot has. The test model allows 2048
# tokens, and a state over 1 MiB, which the budget tests need, takes about 1750: the prompts have about 1900 tokens.
# The cache stores a second prompt only if it adds 2048 tokens to what the disk holds, so each test stores one prompt.

server = ServerPreset.tinyllama2()


@pytest.fixture(autouse=True)
def stop_servers():
    # the tests start several servers one after the other on the same port: one that is left over breaks the next
    yield
    for s in list(server_instances):
        s.stop()


MIN_TOKENS = 1100  # a prompt below this could not be restored; checked with the usage of the first request

SAVE    = "__TEST_TAG_KV_DISK_SAVE__"
RESTORE = "__TEST_TAG_KV_DISK_RESTORE__"
SKIP    = "__TEST_TAG_KV_DISK_SKIP_OVERSIZE__"


def count_tokens(s: ServerProcess, text: str) -> int:
    res = requests.post(f"http://{s.server_host}:{s.server_port}/tokenize", json={"content": text}, timeout=30)
    assert res.status_code == 200
    return len(res.json()["tokens"])


def make_prompt(s: ServerProcess, name: str, n_tokens: int = 1900) -> str:
    # a distinct text per name, so that two prompts share nothing, sized by what the model counts
    def text(n_words: int) -> str:
        return " ".join(f"{name}{i % 97}x{i}" for i in range(n_words))

    # the words grow longer with their number, so the size is found by adjusting, not by one estimate
    n_words = 256
    for _ in range(30):
        n = count_tokens(s, text(n_words))
        if n_tokens <= n <= n_tokens + 60:
            return text(n_words)
        n_words = max(8, round(n_words * (n_tokens + 20) / n)) + (1 if n < n_tokens else 0)
    pytest.fail("cannot size the prompt")


def configure(tmp_path, space_mb: int | None = None, **kw) -> ServerProcess:
    tmp_path.mkdir(parents=True, exist_ok=True)
    s = ServerPreset.tinyllama2()
    s.n_slots = 1
    s.n_ctx = 2048
    s.n_batch = 2048
    s.n_predict = 2
    s.temperature = 0.0
    s.cache_ram = 0           # the RAM prompt cache would answer instead of the disk
    s.kv_disk_dir = str(tmp_path / "kv")
    s.kv_disk_space_mb = space_mb
    s.debug = True
    s.log_path = str(tmp_path / f"server-{time.time_ns()}.log")
    for k, v in kw.items():
        setattr(s, k, v)
    return s


def read_log(s: ServerProcess) -> str:
    with open(s.log_path) as f:
        return f.read()


def complete(s: ServerProcess, prompt: str, **extra):
    res = s.make_request("POST", "/completion", data={"prompt": prompt, "cache_prompt": True, **extra})
    assert res.status_code == 200
    assert res.body["tokens_evaluated"] >= MIN_TOKENS, "the prompt is too short to be stored, make it longer"
    return res


def wait_for(s: ServerProcess, tag: str, count: int = 1, timeout: float = 20.0):
    # the state is written by the slot loop after the request is done
    t_end = time.time() + timeout
    while time.time() < t_end:
        if read_log(s).count(tag) >= count:
            return
        time.sleep(0.1)
    pytest.fail(f"{tag} x{count} not seen in the server log")


def files(tmp_path, ext: str):
    d = tmp_path / "kv"
    return sorted(p for p in d.iterdir() if p.name.endswith(ext)) if d.is_dir() else []


def store_one(tmp_path, name: str = "alpha", **kw) -> int:
    """ runs a server that stores one prompt on clean exit, returns the size of its state in bytes """
    s = configure(tmp_path, **kw)
    s.start()
    complete(s, make_prompt(s, name))
    assert SAVE not in read_log(s)
    s.stop()
    assert SAVE in read_log(s)
    return max(p.stat().st_size for p in files(tmp_path, ".kv"))


def test_state_survives_a_restart(tmp_path):
    s = configure(tmp_path)
    s.start()
    prompt = make_prompt(s, "alpha")
    first = complete(s, prompt)
    assert first.body["timings"]["cache_n"] == 0
    assert SAVE not in read_log(s)
    s.stop()
    assert SAVE in read_log(s)
    assert len(files(tmp_path, ".kv")) == 1 and len(files(tmp_path, ".tok")) == 1

    s = configure(tmp_path)
    s.start()
    # the same prompt, longer: the slot is empty, the state comes from the disk
    again = complete(s, prompt + " and some more words to say")
    s.stop()
    assert RESTORE in read_log(s)
    assert again.body["timings"]["cache_n"] > 0
    assert again.body["timings"]["prompt_n"] < first.body["timings"]["prompt_n"]


def test_other_configuration_is_not_used_but_kept(tmp_path):
    store_one(tmp_path)
    n_before = len(files(tmp_path, ".kv"))
    assert n_before >= 1

    # a startup option that changes the state changes the tag, the entries are another configuration's
    # (--swa-full would not do: the server drops it for a model without sliding window attention)
    s = configure(tmp_path, ctk="f32")
    s.start()
    prompt = make_prompt(s, "alpha")  # the text that was stored, the model tokenizes it the same way
    res = complete(s, prompt + " and some more words to say")
    s.stop()
    log = read_log(s)
    assert RESTORE not in log
    assert res.body["timings"]["cache_n"] == 0
    # they are listed, not forgotten: they count against the budget and age out
    assert f"{n_before} entries ({n_before} of other configurations)" in log
    assert len(files(tmp_path, ".kv")) >= n_before


# the LoRA config of an entry is not tested here: the only test model with an adapter has a context of 256 tokens, below
# the 512 tokens that the cache stores. It is tested without a model in test-server-component.cpp.


def test_oversized_state_is_skipped_without_evicting(tmp_path):
    size = store_one(tmp_path / "calib", "alpha")
    if size <= 1024 * 1024:
        pytest.skip("the state of the test model is too small to exceed a 1 MiB budget")

    d = tmp_path / "kv"
    d.mkdir()
    keep = d / "notes.txt"   # not a file of the cache, it must be left alone
    keep.write_text("keep me")

    s = configure(tmp_path, space_mb=1)
    s.start()
    complete(s, make_prompt(s, "beta"))
    # the state is over the budget on its own, it is not written and nothing else is touched
    assert SKIP not in read_log(s)
    s.stop()
    assert SKIP in read_log(s)
    assert SAVE not in read_log(s)
    assert files(tmp_path, ".kv") == []
    assert keep.exists()


def fake_entry(directory, tag: str, n_bytes: int, age_s: int, name_tail: str = "00000000000000aa-4096-1"):
    stem = f"kv{tag}-{name_tail}"
    kv, tok = directory / f"{stem}.kv", directory / f"{stem}.tok"
    kv.write_bytes(b"\0" * n_bytes)
    tok.write_bytes(b"\1\0\0\0" * 8)
    t = time.time() - age_s
    os.utime(kv, (t, t))
    os.utime(tok, (t, t))
    return kv, tok


def test_entries_of_other_configurations_age_out_first(tmp_path):
    size = store_one(tmp_path / "calib", "alpha")
    mib = 1024 * 1024
    if size < mib:
        pytest.skip("the state of the test model is too small to measure a budget in MiB")

    d = tmp_path / "kv"
    d.mkdir()
    # another configuration's entry, older than anything the server will write, and files that must not matter
    old_kv, old_tok = fake_entry(d, "deadbeef", mib + 1, age_s=3600)
    stray_kv = d / "kvcafebabe-00000000000000bb-9-9.kv"   # a state file whose token file was never written
    stray_kv.write_bytes(b"\0" * 10)
    keep = d / "notes.txt"
    keep.write_text("keep me")

    # room for the new state, but not for it and the old entry together
    budget_mb = -(-size // mib)
    assert size + mib + 1 > budget_mb * mib

    s = configure(tmp_path, space_mb=budget_mb)
    s.start()
    # listed at startup and not touched yet, the unfinished state file is swept
    assert old_kv.exists() and old_tok.exists()
    assert not stray_kv.exists()
    complete(s, make_prompt(s, "beta"))
    s.stop()
    assert SAVE in read_log(s)

    # the old one made room, the new one is there
    assert not old_kv.exists() and not old_tok.exists()
    assert len(files(tmp_path, ".kv")) >= 1
    assert keep.exists()


def test_ram_cache_spillover_and_exit_flush(tmp_path):
    size = store_one(tmp_path / "calib", "alpha")
    mib = 1024 * 1024
    if size < mib:
        pytest.skip("the state of the test model is too small to size --cache-ram in MiB")

    # fit one state in RAM, but not two
    cache_ram_mb = -(-size // mib)
    if 2 * size <= cache_ram_mb * mib:
        pytest.skip("cannot bound --cache-ram to a single state")

    s = configure(tmp_path, cache_ram=cache_ram_mb)
    s.start()
    alpha = make_prompt(s, "alpha")
    complete(s, alpha)
    complete(s, make_prompt(s, "beta"))
    assert SAVE not in read_log(s)

    # third distinct prompt evicts alpha from RAM cache to disk while running
    complete(s, make_prompt(s, "gamma"))
    wait_for(s, SAVE)
    s.stop()
    assert len(files(tmp_path, ".kv")) == 1

    # alpha was spilled to disk and survives restart
    s = configure(tmp_path, cache_ram=cache_ram_mb)
    s.start()
    again = complete(s, alpha + " and some more words to say")
    s.stop()
    assert RESTORE in read_log(s)
    assert again.body["timings"]["cache_n"] > 0
