import os
import time
import pytest
from utils import *

# tests of --kv-disk-dir: the prompt states that are kept on disk across a restart, like the prompt cache does in RAM
#
# the cache only writes prompts of at least 512 tokens that add 2048 tokens to what the disk holds, and restores a state
# that has at least 1024 more tokens in common with the new prompt than the slot has, so the prompts are long

server = ServerPreset.tinyllama2()

LORA_FILE_URL = "https://huggingface.co/ggml-org-dev/stories15M_MOE/resolve/main/moe_shakespeare15M.gguf"

MIN_TOKENS = 2600  # a prompt below this would not be stored; checked with the usage of the first request

SAVE    = "__TEST_TAG_KV_DISK_SAVE__"
RESTORE = "__TEST_TAG_KV_DISK_RESTORE__"
SKIP    = "__TEST_TAG_KV_DISK_SKIP_OVERSIZE__"


def make_prompt(s: ServerProcess, name: str, n_tokens: int = 3200) -> str:
    # a distinct text per name, so that two prompts share nothing, grown until the model counts enough tokens
    n_words = 256
    while True:
        text = " ".join(f"{name}{i % 97}x{i}" for i in range(n_words))
        res = s.make_request("POST", "/tokenize", data={"content": text})
        assert res.status_code == 200
        if len(res.body["tokens"]) >= n_tokens:
            return text
        n_words *= 2


def configure(tmp_path, space_mb: int | None = None, **kw) -> ServerProcess:
    s = ServerPreset.tinyllama2()
    s.n_slots = 1
    s.n_ctx = 16384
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
    """ runs a server that stores one prompt, returns the size of its state in bytes """
    s = configure(tmp_path, **kw)
    s.start()
    complete(s, make_prompt(s, name))
    complete(s, make_prompt(s, "zz" + name))  # the next task flushes the slot, and its own state is flushed in turn
    wait_for(s, SAVE, 2)
    s.stop()
    return max(p.stat().st_size for p in files(tmp_path, ".kv"))


def test_state_survives_a_restart(tmp_path):
    s = configure(tmp_path)
    s.start()
    prompt = make_prompt(s, "alpha")
    first = complete(s, prompt)
    assert first.body["timings"]["cache_n"] == 0
    wait_for(s, SAVE)
    s.stop()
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
    s = configure(tmp_path, swa_full=True)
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


def test_lora_config_must_match(tmp_path):
    # a state made under an adapter is not the state of a prompt without it
    lora = download_file(LORA_FILE_URL)

    def moe(**kw):
        s = configure(tmp_path, **kw)
        s.model_hf_repo = "ggml-org-dev/stories15M_MOE"
        s.model_hf_file = "stories15M_MOE-F16.gguf"
        s.model_alias = "stories15m-moe"
        s.n_batch = 1024
        s.lora_files = [lora]
        return s

    adapter = [{"id": 0, "scale": 1.0}]

    s = moe()
    s.start()
    prompt = make_prompt(s, "alpha")
    complete(s, prompt, lora=adapter)
    wait_for(s, SAVE)
    s.stop()

    s = moe()
    s.start()
    # no adapter: the stored state is not for this request
    res = complete(s, prompt + " and some more words to say", lora=[{"id": 0, "scale": 0.0}])
    assert RESTORE not in read_log(s)
    assert res.body["timings"]["cache_n"] == 0
    # the adapter again: the state is used
    res = complete(s, prompt + " and some more words to say, again", lora=adapter)
    s.stop()
    assert RESTORE in read_log(s)
    assert res.body["timings"]["cache_n"] > 0


def test_oversized_state_is_skipped_without_evicting(tmp_path):
    size = store_one(tmp_path / "calib", "alpha")
    if size < 2 * 1024 * 1024:
        pytest.skip("the state of the test model is too small to exceed a 1 MiB budget")

    d = tmp_path / "kv"
    d.mkdir()
    keep = d / "notes.txt"   # not a file of the cache, it must be left alone
    keep.write_text("keep me")

    s = configure(tmp_path, space_mb=1)
    s.start()
    complete(s, make_prompt(s, "beta"))
    complete(s, make_prompt(s, "zzbeta"))
    # two flushes were offered, each one is over the budget
    wait_for(s, SKIP, 2)
    s.stop()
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
    complete(s, make_prompt(s, "zzbeta"))
    wait_for(s, SAVE)
    s.stop()

    # the old one made room, the new one is there
    assert not old_kv.exists() and not old_tok.exists()
    assert len(files(tmp_path, ".kv")) >= 1
    assert keep.exists()
