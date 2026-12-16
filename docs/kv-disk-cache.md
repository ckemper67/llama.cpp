# Disk KV cache

`llama-server` can keep the prompt states of its slots in a directory, so that a long prompt survives a restart of the server and a switch of the slot. It is a second tier below the prompt cache in RAM (`--cache-ram`): a state that is evicted from RAM, or that the server never held in RAM because it was just started, can still be read from the disk instead of being processed again.

| Argument | |
|---|---|
| `--kv-disk-dir PATH` | keep prompt states in this directory (default: disabled, env: `LLAMA_ARG_KV_DISK_DIR`) |
| `--kv-disk-space-mb N` | size budget of the directory in MiB, the least recently used states are dropped first (default: 16384, 0 = no limit, env: `LLAMA_ARG_KV_DISK_SPACE_MB`) |

The cache is disabled for multimodal input (with an `--mmproj`): the states of a prompt with images are not stored.

The code is in `tools/server/server-slot-sched.{h,cpp}` (`server_kv_disk`, `server_cache_pick_better`) and `tools/server/server-context.cpp` (`kv_disk_flush`, `kv_disk_restore`, the tag in `load_model`).

## What is stored

One entry is two files in the directory:

```
<tag>-<token hash>-<n tokens>-<unix time>[-l<lora key>].kv    the state of the slot
<tag>-<token hash>-<n tokens>-<unix time>[-l<lora key>].tok   the tokens of the prompt
```

- `<tag>` is `kv` and 8 hex digits, a hash of everything that makes a state valid for this server (see below).
- `<token hash>` is 16 hex digits, only there to make the names distinct; `<n tokens>` and `<unix time>` are for people reading the directory.
- `<lora key>` is 8 hex digits, left out when no adapter is active (see below).
- The `.kv` file is a normal sequence state file (`llama_state_seq_save_file`, which also holds the tokens), followed by two appendices written by the server: the context checkpoints of the slot and the state of the draft context and of the speculative decoding, if there are any. They are the same appendices that the slot save and restore API writes.
- The `.tok` file is the packed tokens (`server_tokens::serialize`). It lets the server list the entries and find the one that shares a prefix with a new prompt without opening the (large) `.kv` file.

The `.kv` file is written first, then the `.tok` file under the name `.tok.tmp` and renamed. **An entry exists when its `.tok` file does**: a crash in between leaves a `.kv` or a `.tok.tmp` that nothing refers to, and the next start removes it.

## When it is written and read

A slot's prompt state is written to disk only when it leaves active memory, rather than after every turn:

- **RAM cache spillover**: when `--cache-ram` evicts its oldest entry (by size or token limit), the evicted state is offered to the disk cache (`kv_disk_save_state`).
- **Slot displacement**: when a slot is about to be cleared or overwritten by another task and cannot be kept in `--cache-ram` (for example with `--cache-ram 0`, or when the state is too large for the RAM budget), the slot state is offered to the disk cache (`kv_disk_flush`).
- **Clean exit or sleep**: on graceful shutdown or when entering sleep (`destroy`), all pending live slots and remaining `--cache-ram` entries are flushed to disk (`kv_disk_flush_all`).

In all three cases, a state is written when all of this holds:

- it has at least 512 tokens (`min_tokens`),
- no entry of the same configuration already holds all but the last 2048 tokens of it (`min_step`), or no entry shares anything with it,
- it fits in the budget (the size is estimated before writing, see below).

When a task is launched and the slot is not as good a starting point as an entry, the entry is read into the slot. The slot's own state is saved to the RAM cache first, so nothing is lost. An entry is used when the shared rule of the prompt cache says so (see below) and it also pays for the file read: it shares at least 512 tokens with the new prompt, and at least 1024 (`min_step / 2`) more than the slot does.

An entry is kept when it is read, and marked as the most recently used. A file that cannot be read (damaged, from an incompatible version, tokens that do not fit the slot) is removed from the cache.

## Which states belong together

A stored state is only valid for the server that made it, and the cache outlives restarts, so everything that changes what a state means is part of the entry:

**The tag** is fixed for the life of a server process and covers the model (description, size, parameter count, and the path, size and modification time of the file), the draft model and the speculative types, the types of the K and V cache (also of the draft), flash attention, `--swa-full`, the RoPE and YaRN options, control vectors and `--override-kv`. A server only uses and rewrites the entries with its own tag. Starting the same directory with another model, another quantization or another cache type is not a mistake: the entries of the other configurations stay in the directory (see the budget below), and are used again when the server is started like it was.

**The LoRA key** is per entry and not per server, because a request can change the adapters (`lora` in the request, `/lora-adapters`). It is 0 without an active adapter, and a hash of the path and the scale of each adapter with a scale otherwise. It is the last part of the file name. An entry is only used for a prompt with the same key, exactly like the RAM cache compares the LoRA configuration of its entries.

A quantization is the same as an adapter in what it does to a state (the values of the K and V cache change); the difference is only when it can change, which is why one is in the tag and the other is in the entry.

## Budget and eviction

At start every file of the cache in the directory is listed, whatever its tag; files that do not follow the naming above are not touched. All of them count against `--kv-disk-space-mb` and are dropped in one order, the least recently used first (the modification time of the `.tok` file, set again when an entry is read). The entries of a configuration that is not used any more are never read, so they become the oldest and are dropped first, without a rule of their own.

- Before a state is written its size is estimated (the states of the target and the draft context, the checkpoints and the tokens), the entries that the new state contains are dropped, and then the least recently used entries until it fits. A state that cannot fit in the budget on its own is skipped, and the other entries are not touched.
- After writing, the real size is checked the same way, because the estimate can be a little low.
- A state that contains older ones of the same configuration (their tokens are a prefix of its tokens) replaces them.
- A smaller budget at the next start drops the oldest entries at once.

## How it relates to the RAM cache

The RAM cache (`server_prompt_cache`, `--cache-ram`) is the first tier, the disk cache (`server_kv_disk`) the second. The server asks the RAM cache first when it launches a task, then the disk.

| | RAM cache | Disk cache |
|---|---|---|
| Lives | in the process | in a directory, across restarts |
| Entry | state, checkpoints, draft state in memory | `.kv` and `.tok` files |
| Matches | an entry with the same LoRA config (`are_lora_equal`) | an entry with the same tag and LoRA key |
| Pick rule | `server_cache_pick_better` | the same function, plus the costs of a file read: 512 tokens shared, 1024 more than the slot |
| Eviction | the oldest first, until the size and token limits fit | the least recently used first, until the budget fits, all configurations together |
| An entry that is read | leaves the cache (the slot's state goes back in later) | stays, marked as used |
| Too large for the limit | skipped, the others are not touched | skipped, the others are not touched |
| What is stored | every state the slot gives up | evicted RAM entries, displaced slot states, and remaining states on clean exit/sleep (512+ tokens, adding 2048 tokens to the disk) |

The rule that both use, `server_cache_pick_better`, prefers a stored prompt that keeps more of itself (`f_keep`) and covers more of the new prompt (`f_sim`) than the slot's own prompt does, and never one that would throw away most of itself (`f_keep` below 0.25). A slot whose whole prompt is shared with the new prompt cannot be beaten, so a stored state never replaces it. Both tiers call the same function, so a hit in RAM and a hit on disk are judged the same way.

The two tiers are independent: `--kv-disk-dir` works with `--cache-ram 0`, and the RAM cache works without a directory.

## Known limits

- A second, different prompt is stored only if it adds 2048 tokens to what the disk holds (all prompts share at least the BOS token with the stored ones). A short conversation next to a stored long one is not stored.
- The disk cache is disabled for multimodal input.
- An adapter that is replaced in place, with the same path and scale, still matches (the LoRA key has no file time, the model file in the tag has).
- The thresholds (512, 2048, 1024) are constants in `server_kv_disk`, not arguments.

## Ideas for a smarter eviction

Not implemented. The disk cache drops the least recently used entry first, and the code was kept so that a better policy is a small change, not a rewrite.

Today the list order of `server_kv_disk::entries` is the eviction order: `touch` moves an entry to the back, and three places drop the front of the list (the trim at start, `reserve` and the check at the end of `add`). The steps to a policy that can be changed:

1. **One place that picks the victim.** The three loops become one `evict(bytes_needed, context)` that asks `pick_victim` for the next entry, and `touch` only updates `t_used`. This is the only change of structure. The tag, the LoRA key, the listing, the sweep and the accounting of the budget stay as they are.
2. **A score, with LRU as the default.** `score(entry, context)` returns a number and the entry with the lowest one is dropped. A score of just `t_used` is today's behavior, so the existing tests stay valid and become the tests of the default policy.
3. **A small struct, like the pick rule.** `server_cache_pick_better` is shared by the two tiers because they pass it a plain struct (`server_cache_cand`), not their own entries. Eviction can do the same: a `server_cache_evict_cand` (bytes, tokens, last use, hits, flags such as "other configuration" and "contained in the incoming state") and a pure `server_cache_pick_victim`. It is tested without files, and the RAM cache, which drops the oldest entry first today, could use it later.

Most inputs exist: `bytes`, `t_used`, `tag` (to tell the entries of another configuration) and `lora`. The number of tokens is in the file name, which matters because the tokens of other configurations' entries are not read. A hit counter would be new; it can live in memory only at first, a counter that survives a restart needs a sidecar file or a rename on every hit. The context argument can also carry the incoming state, as the ds4 KV store does with its eviction score: an entry that overlaps what is being written is cheaper to drop.

Terms a score could use:

- **Value per byte.** The expected saving is about the tokens that a hit does not have to process times the chance of a hit, and the budget is spent in bytes. For a model whose state does not grow with the tokens (sliding window attention, recurrent layers) the two differ a lot.
- **Recency with decay, and hits.** A prompt that was restored three times is worth more than one that was stored once.
- **A discount for other configurations.** Today they age out because nothing touches them; a score can make that a setting.
- **Redundancy.** An entry whose tokens are a prefix of another entry's is dropped first. `drop_contained` does this only when the longer state is written.
- **Pinning.** The ds4 store keeps anchor checkpoints that its score does not let go. That needs a way to mark an entry, for example a part of the file name like the LoRA key.

What counts as valuable depends on the traffic. For long system prompts that many sessions share, tokens times hits is the right value. For one conversation that grows, the replacement of contained entries already does most of the work, and recency is enough.

## Testing

There are two kinds of tests. Neither needs a GPU.

### Unit tests, no model

`tests/test-server-component.cpp` tests `server_kv_disk` and `server_cache_pick_better` on a temporary directory:

```bash
cmake -B build -DLLAMA_BUILD_TESTS=ON
cmake --build build --target test-server-component
./build/bin/test-server-component
```

| Test | What it checks |
|---|---|
| `server_cache_pick_better` | the shared rule: empty slot, equal slot, both ratios, the 0.25 floor, skipped candidates, best of several |
| `server_kv_disk_lora_key` | no key without an active adapter, another key for another adapter or scale |
| `server_kv_disk_match` | entries are matched per LoRA key, `wants`, contained entries are replaced |
| `server_kv_disk_budget` | a state that cannot fit is refused and nothing is dropped, room is made before writing, a written state that is too large is removed |
| `server_kv_disk_listing` | files of other configurations are listed and count, leftovers are swept, other files are left alone, the LoRA key is read back, a smaller budget drops the oldest first |
| `server_kv_disk_find_better` | the file-read costs on top of the shared rule, other LoRA config |

### End to end, with the small test model

`tools/server/tests/unit/test_kv_disk.py` starts a real server (`ServerPreset.tinyllama2`, the same model as the prompt cache tests), with `--kv-disk-dir` in a temporary directory and `--cache-ram 0` so that the RAM cache cannot answer. It looks at the debug log markers and at the directory, like the prompt cache tests look at the markers:

| Marker (`--verbose` / `server.debug = True`) | Written when |
|---|---|
| `__TEST_TAG_KV_DISK_SAVE__` | a state was written |
| `__TEST_TAG_KV_DISK_RESTORE__` | a state was read into a slot |
| `__TEST_TAG_KV_DISK_SKIP_OVERSIZE__` | a state was skipped because it cannot fit in the budget |

| Test | What it checks |
|---|---|
| `test_state_survives_a_restart` | a prompt is stored, the server is restarted, a longer prompt starts from the stored state (`cache_n` > 0) |
| `test_other_configuration_is_not_used_but_kept` | another cache type changes the tag: the entry is listed, not used, not removed |
| `test_oversized_state_is_skipped_without_evicting` | a state over the budget is skipped, files that are not the cache's stay |
| `test_entries_of_other_configurations_age_out_first` | an old entry of another configuration is dropped to make room, a state file without tokens is swept, other files stay |

Run them in the usual way with `tools/server/tests/tests.sh unit/test_kv_disk.py`. That downloads the models of all presets. With less, from `tools/server/tests`:

```bash
# one time: the python environment and the two small models
uv venv && uv pip install -r requirements.txt

PORT=18080 LLAMA_CACHE=~/Library/Caches/llama.cpp \
LLAMA_SERVER_BIN_PATH=../../../build/bin/llama-server \
    .venv/bin/python -m pytest --noconftest unit/test_kv_disk.py -v
```

`--noconftest` skips the fixture that downloads every preset, but also the one that stops the servers after each test, so a plugin or a fixture that does the same is needed when tests fail (a server that is left over holds the port and breaks the next test). `test_kv_disk.py` has such a fixture for its own tests.

Notes on the models:

- The test model has a context of 2048 tokens, so each test stores one prompt of about 1900 tokens (a state of more than 1 MiB, which the budget tests need). The cache stores a second prompt only if it adds 2048 tokens, so one entry is all a test can make.
- The only test model with an adapter has a context of 256 tokens, below the 512 tokens the cache stores, so the LoRA key is covered by the unit tests only.
- `--swa-full` does not change the tag on a model without sliding window attention (the server drops it), use `--cache-type-k f32` to get another tag.

### Writing a test for a change

- A test has to fail when the code is reverted. Break the behavior on purpose (skip the oversize check, ignore the LoRA key) and check that the test that is meant to catch it fails. The tag is checked twice (the entry is not used, and the tokens of other configurations are not read), so no test can tell the two apart.
- To find out why a test fails, read the server log at `server.log_path`: the lines `kv disk cache: ...` tell what was listed, saved, restored or dropped.
