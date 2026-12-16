#include "server-slot-sched.h"

#include "common.h"
#include "llama.h"
#include "log.h"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>

//
// server_prompt
//

server_prompt_reuse server_prompt::get_reuse(int32_t n_prefix, bool has_new_tokens, int32_t n_swa, llama_pos pos_min) const {
    server_prompt_reuse res;
    res.n_past   = n_prefix;
    res.pos_next = tokens.pos_next(n_prefix);

    // the first evaluated token attends to the positions > pos_eval - n_swa, so a SWA state
    // starting at pos_eval - n_swa + 1 is enough, while a state without SWA must end before pos_eval
    const llama_pos pos_eval = res.pos_next - (has_new_tokens ? 0 : 1);

    // a state or a checkpoint is useful when its pos_min is below this threshold
    const auto pos_min_thold = std::max(0, n_swa > 0 ? pos_eval - n_swa + 2 : pos_eval);

    if (pos_min < pos_min_thold) {
        return res;
    }

    // search for a context checkpoint
    const auto it = std::find_if(
        checkpoints.rbegin(),
        checkpoints.rend(),
        [&](const auto & ckpt) {
            const auto & cur = *ckpt;
            // guarantee that a checkpoint will result in at least one token being processed [TAG_PROMPT_LOGITS]
            SRV_TRC("checking checkpoint with [%d, %d] against %d...\n", cur.pos_min, cur.pos_max, pos_min_thold);
            // workaround for [TAG_CHECKPOINTS_FIX_POS_MIN]
            if (cur.pos_max > res.pos_next) {
                return false;
            }
            return cur.pos_min < pos_min_thold || cur.pos_min == 0;
        }
    );

    if (it == checkpoints.rend()) {
        res.n_past   = 0;
        res.pos_next = 0;
        return res;
    }

    const auto & cur = **it;

    res.pos_next = std::min(res.pos_next, std::max(cur.pos_min + 1, cur.pos_max));
    res.n_past   = std::min(tokens.size_up_to_pos(res.pos_next), (size_t) cur.n_tokens);
    res.ckpt     = *it;

    return res;
}

//
// server_prompt_cache
//

size_t server_prompt_cache::size() const {
    size_t res = 0;

    for (const auto & state : states) {
        res += state.size();
    }

    return res;
}

size_t server_prompt_cache::n_tokens() const {
    size_t res = 0;

    for (const auto & state : states) {
        res += state.prompt.n_tokens();
    }

    return res;
}

bool server_prompt_cache::contains(const server_prompt & prompt) const {
    for (auto it = states.begin(); it != states.end(); ++it) {
        const int cur_lcp_len = it->prompt.tokens.get_common_prefix(prompt.tokens);

        if (cur_lcp_len == (int) prompt.tokens.size() && are_lora_equal(it->prompt.lora, prompt.lora)) {
            return true;
        }
    }
    return false;
}

void server_prompt_cache::evict_oldest() {
    auto evicted = std::move(states.front());
    states.pop_front();
    if (on_evict) {
        on_evict(std::move(evicted));
    }
}

server_prompt_cache_state * server_prompt_cache::alloc(const server_prompt & prompt, size_t state_size_tgt, size_t state_size_dft) {
    // first check if the current state is contained fully in the cache
    if (contains(prompt)) {
        SRV_TRC("%s", " - prompt is already in the cache, skipping\n");
        return nullptr;
    }

    // calculate checkpoints size to see if it will fit with the prompt
    size_t checkpoints_size = 0;
    for (const auto & ckpt : prompt.checkpoints) {
        checkpoints_size += ckpt->size();
    }

    const size_t state_size_new = state_size_tgt + state_size_dft + checkpoints_size;

    // skip over-limit entries to avoid disturbing the cache
    if (limit_size > 0 && state_size_new > limit_size) {
        SRV_WRN(" - prompt state size %.3f MiB exceeds cache size limit %.3f MiB, skipping\n",
                state_size_new / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
        return nullptr;
    }

    // remove any cached prompts that are fully contained in the current prompt
    for (auto it = states.begin(); it != states.end();) {
        const int len = it->prompt.tokens.get_common_prefix(prompt.tokens);

        if (len == (int) it->prompt.tokens.size() && are_lora_equal(it->prompt.lora, prompt.lora)) {
            SRV_TRC(" - removing obsolete cached prompt with length %d\n", len);

            it = states.erase(it);
        } else {
            ++it;
        }
    }

    if (limit_size > 0) {
        // make room before allocating the new vectors to avoid breaching the limit
        while (!states.empty() && size() + state_size_new > limit_size) {
            SRV_WRN(" - making room for prompt cache entry, removing oldest entry (size = %.3f MiB)\n",
                    states.front().size() / (1024.0 * 1024.0));

            evict_oldest();
        }
    }

    common_state_data state_data_tgt;
    common_state_data state_data_dft;

    // check if we can allocate enough memory for the new state
    try {
        state_data_tgt.resize(state_size_tgt);
        state_data_dft.resize(state_size_dft);
    } catch (const std::bad_alloc & e) {
        SRV_ERR("failed to allocate memory for prompt cache state: %s\n", e.what());

        limit_size = std::max<size_t>(1, 0.4*size());

        SRV_WRN(" - cache size limit reduced to %.3f MiB\n", limit_size / (1024.0 * 1024.0));

        update();

        return nullptr;
    }

    states.push_back({
        /*.prompt =*/ {
            /*.tokens      =*/ prompt.tokens.clone(),
            /*.checkpoints =*/ prompt.checkpoints,
            /*.lora        =*/ prompt.lora,
        },
        /*.data   =*/ {
            /*.main =*/ std::move(state_data_tgt),
            /*.drft =*/ std::move(state_data_dft),
        },
    });

    return &states.back();
}

int server_cache_pick_better(bool slot_empty, int slot_lcp, size_t slot_size, size_t n_new, const std::vector<server_cache_cand> & cands, int & lcp) {
    lcp = slot_empty ? 0 : slot_lcp;

    float f_keep_best = slot_empty ? -1.0f : float(lcp) / slot_size; // empty slot: any cache entry wins
    float f_sim_best  = float(lcp) / n_new;

    SRV_TRC(" - looking for better prompt, base f_keep = %.3f, f_sim = %.3f\n", f_keep_best, f_sim_best);

    int i_best = -1;

    // find the most similar cached prompt, that would also preserve the most context
    for (size_t i = 0; i < cands.size(); ++i) {
        const auto & cand = cands[i];

        if (cand.lcp < 0) {
            SRV_TRC("   - prompt with length %7zu, skipping, other lora config\n", cand.size);
            continue;
        }

        const float f_keep_cur = float(cand.lcp) / cand.size;
        const float f_sim_cur  = float(cand.lcp) / n_new;

        SRV_TRC("   - prompt with length %7zu, lcp = %7d, f_keep = %.3f, f_sim = %.3f\n", cand.size, cand.lcp, f_keep_cur, f_sim_cur);

        // don't trash large prompts
        if (f_keep_cur < 0.25f) {
            continue;
        }

        if (f_keep_best < f_keep_cur && f_sim_best < f_sim_cur) {
            f_keep_best = f_keep_cur;
            f_sim_best  = f_sim_cur;
            lcp         = cand.lcp;

            i_best = (int) i;
        }
    }

    if (i_best >= 0) {
        SRV_TRC(" - found better prompt with f_keep = %.3f, f_sim = %.3f\n", f_keep_best, f_sim_best);
    }

    return i_best;
}

std::list<server_prompt_cache_state>::const_iterator server_prompt_cache::find_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int & lcp) const {
    // a prompt made with another lora config is cleared before the new one starts, so it counts as empty
    const bool is_empty = prompt.tokens.empty() || lora_should_clear_cache(prompt.lora, lora_new);

    std::vector<server_cache_cand> cands;
    cands.reserve(states.size());

    for (const auto & state : states) {
        server_cache_cand cand;
        cand.size = state.prompt.tokens.size();
        cand.lcp  = lora_should_clear_cache(state.prompt.lora, lora_new) ? -1 : (int) state.prompt.tokens.get_common_prefix(tokens_new);
        cands.push_back(cand);
    }

    const int i_best = server_cache_pick_better(is_empty, is_empty ? 0 : (int) prompt.tokens.get_common_prefix(tokens_new),
            prompt.tokens.size(), tokens_new.size(), cands, lcp);

    return i_best < 0 ? states.cend() : std::next(states.cbegin(), i_best);
}

bool server_prompt_cache::has_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new) const {
    int lcp = 0;

    return find_better(prompt, tokens_new, lora_new, lcp) != states.cend();
}

bool server_prompt_cache::load(server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot) {
    int lcp_best = 0;

    const auto it_found = find_better(prompt, tokens_new, lora_new, lcp_best);

    // an empty erase gives a mutable iterator to the same entry, its prompt is moved out below
    const auto it_best = states.erase(it_found, it_found);

    if (it_best != states.end()) {
        const int64_t t_start = ggml_time_us();

        {
            const auto & data = it_best->data.main;

            const size_t size = data.size();
            const size_t n = llama_state_seq_set_data_ext(ctx_tgt, data.data(), size, id_slot, 0);
            if (n != size) {
                SRV_ERR("failed to restore state with size %zu\n", size);

                return false;
            }
        }

        {
            const auto & data = it_best->data.drft;

            if (!data.empty()) {
                GGML_ASSERT(ctx_dft);

                const size_t size = data.size();
                const size_t n = llama_state_seq_set_data_ext(ctx_dft, data.data(), size, id_slot, 0);
                if (n != size) {
                    SRV_WRN("failed to restore state with size %zu\n", size);

                    return false;
                }
            }
        }

        SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_RESTORE__\n");

        // the whole cached prompt is a prefix of the new one
        if (lcp_best == (int) it_best->prompt.tokens.size()) {
            SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_FULL_RESTORE__\n");
        }

        prompt = std::move(it_best->prompt);

        states.erase(it_best);

        SRV_TRC("slot %d: prompt cache restore took %.2f ms\n", id_slot, (ggml_time_us() - t_start) / 1000.0);
    }

    return true;
}

void server_prompt_cache::update() {
    if (limit_size > 0) {
        while (!states.empty() && size() > limit_size) {
            SRV_WRN(" - cache size limit reached, removing oldest entry (size = %.3f MiB)\n", states.front().size() / (1024.0 * 1024.0));

            evict_oldest();
        }
    }

    // average size per token
    const float size_per_token = std::max<float>(1.0f, float(size()) / (std::max<size_t>(1, n_tokens())));

    // dynamically increase the token limit if it can fit in the memory limit
    const size_t limit_tokens_cur = limit_size > 0 ? std::max<size_t>(limit_tokens, limit_size/size_per_token) : limit_tokens;

    if (limit_tokens > 0) {
        while (!states.empty() && n_tokens() > limit_tokens_cur) {
            SRV_WRN(" - cache token limit (%zu, est: %zu) reached, removing oldest entry (size = %.3f MiB)\n",
                    limit_tokens, limit_tokens_cur, states.front().size() / (1024.0 * 1024.0));

            evict_oldest();
        }
    }

    SRV_TRC(" - cache state: %zu prompts, %.3f MiB (limits: %.3f MiB, %zu tokens, %zu est)\n",
            states.size(), size() / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0), limit_tokens, limit_tokens_cur);

    for (const auto & state : states) {
        SRV_TRC("   - prompt %p: %7d tokens, checkpoints: %2zu, %9.3f MiB\n",
                (const void *)&state, state.prompt.n_tokens(), state.prompt.checkpoints.size(), state.size() / (1024.0 * 1024.0));
    }
}

//
// server_kv_disk
//

namespace fs = std::filesystem;

static int64_t kv_disk_now() {
    return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}

static size_t kv_disk_file_size(const std::string & path) {
    std::error_code ec;
    const auto n = fs::file_size(path, ec);
    return ec ? 0 : (size_t) n;
}

static bool kv_disk_is_hex(const std::string & s, size_t pos, size_t n) {
    if (pos + n > s.size()) {
        return false;
    }
    for (size_t i = pos; i < pos + n; ++i) {
        if (!isxdigit((unsigned char) s[i])) {
            return false;
        }
    }
    return true;
}

// a file of the cache is named kv<8 hex tag>-<16 hex token hash>-<tokens>-<time>[-l<8 hex lora key>] with the
// extension .kv (state), .tok (tokens) or .tok.tmp (tokens while they are written)
static bool kv_disk_parse_name(const std::string & name, std::string & stem, std::string & ext) {
    for (const char * e : { ".tok.tmp", ".tok", ".kv" }) {
        const size_t n = strlen(e);
        if (name.size() > n && name.compare(name.size() - n, n, e) == 0) {
            stem = name.substr(0, name.size() - n);
            ext  = e;
            return stem.size() > 11 && stem.compare(0, 2, "kv") == 0 && kv_disk_is_hex(stem, 2, 8) && stem[10] == '-';
        }
    }
    return false;
}

// files without the lora part were made without an adapter
static uint32_t kv_disk_parse_lora(const std::string & stem) {
    if (stem.size() > 10 && stem[stem.size() - 10] == '-' && stem[stem.size() - 9] == 'l' && kv_disk_is_hex(stem, stem.size() - 8, 8)) {
        return (uint32_t) strtoul(stem.substr(stem.size() - 8).c_str(), nullptr, 16);
    }
    return 0;
}

bool server_kv_disk::init(const std::string & dir_new, const std::string & tag_new, size_t limit_new) {
    dir         = dir_new;
    tag         = tag_new;
    limit_bytes = limit_new;
    entries.clear();

    if (dir.empty()) {
        return false;
    }

    std::error_code ec;
    fs::create_directories(dir, ec);
    if (ec || !fs::is_directory(dir, ec)) {
        SRV_ERR("kv disk cache: cannot use directory '%s'\n", dir.c_str());
        dir.clear();
        return false;
    }

    // every file of the cache is listed, whatever it was made for: they all count against the budget and are dropped
    // least recently used first, so the states of a configuration that is not in use age out by themselves.
    // Only the entries of this configuration (the tag) are read, the others are never used and only need their size.
    // Files that do not follow the naming of the cache are not ours and are left alone.
    std::vector<std::string> stems; // names without extension that have a token file
    std::vector<std::string> leftovers;
    for (const auto & de : fs::directory_iterator(dir, ec)) {
        std::string stem, ext;
        if (!kv_disk_parse_name(de.path().filename().string(), stem, ext)) {
            continue;
        }
        if (ext == ".tok") {
            stems.push_back(stem);
        } else if (ext == ".tok.tmp") {
            leftovers.push_back(de.path().string()); // a token file that was not completed
        } else if (!fs::exists(de.path().parent_path() / (stem + ".tok"), ec)) {
            leftovers.push_back(de.path().string()); // a state file whose token file was never written
        }
    }

    for (const auto & path : leftovers) {
        fs::remove(path, ec);
    }

    for (const auto & stem : stems) {
        const std::string base = (fs::path(dir) / stem).string();

        entry e;
        e.base = base;
        e.tag  = stem.substr(0, 10);
        e.lora = kv_disk_parse_lora(stem);

        const size_t n_kv  = kv_disk_file_size(base + ".kv");
        const size_t n_tok = kv_disk_file_size(base + ".tok");

        bool ok = n_kv > 0 && n_tok > 0 && n_tok % sizeof(llama_token) == 0;
        if (ok && e.tag == tag) {
            std::ifstream ifs(base + ".tok", std::ios::binary);
            llama_tokens packed(n_tok / sizeof(llama_token));
            ifs.read(reinterpret_cast<char *>(packed.data()), n_tok);
            ok = (bool) ifs;
            if (ok) {
                try {
                    e.tokens = server_tokens::deserialize(packed, false);
                } catch (const std::exception &) {
                    ok = false;
                }
            }
            ok = ok && e.tokens.size() > 0;
        }

        if (!ok) {
            // unreadable or half written, nothing refers to it
            fs::remove(base + ".kv", ec);
            fs::remove(base + ".tok", ec);
            continue;
        }

        e.bytes  = n_kv + n_tok;
        e.t_used = (int64_t) std::chrono::duration_cast<std::chrono::seconds>(fs::last_write_time(base + ".tok", ec).time_since_epoch()).count();
        entries.push_back(std::move(e));
    }

    entries.sort([](const entry & a, const entry & b) { return a.t_used < b.t_used; });

    // the budget may be lower than before
    std::error_code ec_drop;
    while (limit_bytes > 0 && !entries.empty() && size() > limit_bytes) {
        SRV_INF("kv disk cache: over budget, removing '%s' (%.1f MiB)\n", entries.front().base.c_str(), entries.front().bytes / (1024.0 * 1024.0));
        fs::remove(entries.front().base + ".kv", ec_drop);
        fs::remove(entries.front().base + ".tok", ec_drop);
        entries.pop_front();
    }

    const size_t n_foreign = std::count_if(entries.begin(), entries.end(), [&](const entry & e) { return e.tag != tag; });

    SRV_INF("kv disk cache: %zu entries (%zu of other configurations), %.1f MiB in '%s' (limit %.1f MiB)\n",
            entries.size(), n_foreign, size() / (1024.0 * 1024.0), dir.c_str(), limit_bytes / (1024.0 * 1024.0));

    return true;
}

size_t server_kv_disk::size() const {
    size_t res = 0;
    for (const auto & e : entries) {
        res += e.bytes;
    }
    return res;
}

uint32_t server_kv_disk::lora_key(const std::vector<common_adapter_lora_info> & loras) {
    // only an adapter with a scale changes the state, and which adapter is told by its file
    uint64_t h = 0;
    bool any = false;
    for (const auto & lora : loras) {
        if (lora.scale == 0.0f) {
            continue;
        }
        any = true;
        uint32_t bits = 0;
        memcpy(&bits, &lora.scale, sizeof(bits));
        const std::string s = lora.path + "|" + std::to_string(bits) + "|";
        h = h == 0 ? 1469598103934665603ull : h;
        for (char c : s) {
            h = (h ^ (uint8_t) c) * 1099511628211ull;
        }
    }
    // 0 is reserved for no adapter
    return any ? std::max<uint32_t>(1, (uint32_t) (h ^ (h >> 32))) : 0;
}

server_kv_disk::entry * server_kv_disk::find_best(const server_tokens & tokens, uint32_t lora, size_t & n_lcp) {
    entry * best = nullptr;
    n_lcp = 0;
    for (auto & e : entries) {
        if (!usable(e, lora)) {
            continue;
        }
        const size_t n = e.tokens.get_common_prefix(tokens);
        if (n > n_lcp) {
            n_lcp = n;
            best  = &e;
        }
    }
    return best;
}

server_kv_disk::entry * server_kv_disk::find_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, size_t & n_lcp) {
    n_lcp = 0;

    const uint32_t lora = lora_key(lora_new);

    // a prompt made with another lora config is cleared before the new one starts, so it counts as empty
    const bool is_empty = prompt.tokens.empty() || lora_should_clear_cache(prompt.lora, lora_new);
    const int  lcp_slot = is_empty ? 0 : (int) prompt.tokens.get_common_prefix(tokens_new);

    std::vector<server_cache_cand> cands;
    cands.reserve(entries.size());
    for (const auto & e : entries) {
        server_cache_cand cand;
        cand.size = e.tokens.size();
        cand.lcp  = usable(e, lora) ? (int) e.tokens.get_common_prefix(tokens_new) : -1;
        cands.push_back(cand);
    }

    int lcp = 0;
    const int i_best = server_cache_pick_better(is_empty, lcp_slot, prompt.tokens.size(), tokens_new.size(), cands, lcp);
    if (i_best < 0) {
        return nullptr;
    }

    // reading a file costs more than copying from the RAM cache, the state has to be clearly better
    if (lcp < min_tokens || (size_t) lcp < (size_t) lcp_slot + (size_t) min_step / 2) {
        return nullptr;
    }

    n_lcp = lcp;

    return &*std::next(entries.begin(), i_best);
}

bool server_kv_disk::wants(const server_tokens & tokens, uint32_t lora) {
    if (!enabled() || (int32_t) tokens.size() < min_tokens) {
        return false;
    }
    size_t n_lcp = 0;
    find_best(tokens, lora, n_lcp);
    return (int64_t) tokens.size() - (int64_t) n_lcp >= min_step || n_lcp == 0;
}

std::string server_kv_disk::make_base(const server_tokens & tokens, uint32_t lora) const {
    // FNV-1a over the packed tokens, plus the length and the time so that a rewrite never collides with a live file
    const std::vector<char> packed = tokens.serialize();
    uint64_t h = 1469598103934665603ull;
    for (char c : packed) {
        h = (h ^ (uint8_t) c) * 1099511628211ull;
    }
    char buf[64];
    int n = snprintf(buf, sizeof(buf), "-%016" PRIx64 "-%zu-%" PRId64, h, tokens.size(), kv_disk_now());
    if (lora != 0 && n > 0 && (size_t) n < sizeof(buf)) {
        // read back by init(), a state without an adapter has no such part
        snprintf(buf + n, sizeof(buf) - n, "-l%08x", (unsigned) lora);
    }
    return (fs::path(dir) / (tag + buf)).string();
}

void server_kv_disk::drop_contained(const server_tokens & tokens, uint32_t lora) {
    std::error_code ec;
    for (auto it = entries.begin(); it != entries.end();) {
        if (usable(*it, lora) && it->tokens.get_common_prefix(tokens) == it->tokens.size()) {
            fs::remove(it->base + ".kv", ec);
            fs::remove(it->base + ".tok", ec);
            it = entries.erase(it);
        } else {
            ++it;
        }
    }
}

bool server_kv_disk::reserve(size_t bytes, const server_tokens & tokens, uint32_t lora) {
    // skip over-limit entries to avoid disturbing the cache
    if (limit_bytes > 0 && bytes > limit_bytes) {
        SRV_DBG("%s", "__TEST_TAG_KV_DISK_SKIP_OVERSIZE__\n");
        SRV_WRN("kv disk cache: prompt state size %.1f MiB exceeds the budget %.1f MiB, skipping\n",
                bytes / (1024.0 * 1024.0), limit_bytes / (1024.0 * 1024.0));
        return false;
    }

    // remove any stored prompts that are fully contained in the current prompt
    drop_contained(tokens, lora);

    // make room before writing to avoid breaching the budget
    std::error_code ec;
    while (limit_bytes > 0 && !entries.empty() && size() + bytes > limit_bytes) {
        SRV_INF("kv disk cache: making room, removing '%s' (%.1f MiB)\n", entries.front().base.c_str(), entries.front().bytes / (1024.0 * 1024.0));
        fs::remove(entries.front().base + ".kv", ec);
        fs::remove(entries.front().base + ".tok", ec);
        entries.pop_front();
    }

    return true;
}

bool server_kv_disk::add(const std::string & base, const server_tokens & tokens, uint32_t lora) {
    std::error_code ec;

    const std::vector<char> packed = tokens.serialize();
    const std::string tok_tmp = base + ".tok.tmp";
    {
        std::ofstream ofs(tok_tmp, std::ios::binary | std::ios::trunc);
        ofs.write(packed.data(), packed.size());
        if (!ofs) {
            fs::remove(base + ".kv", ec);
            fs::remove(tok_tmp, ec);
            return false;
        }
    }
    fs::rename(tok_tmp, base + ".tok", ec);
    if (ec) {
        fs::remove(base + ".kv", ec);
        fs::remove(tok_tmp, ec);
        return false;
    }

    const size_t bytes = kv_disk_file_size(base + ".kv") + kv_disk_file_size(base + ".tok");

    // the size was only estimated before the state was written, so it can still turn out to be too large;
    // dropping everything else to keep it would empty the cache
    if (limit_bytes > 0 && bytes > limit_bytes) {
        SRV_WRN("kv disk cache: written state is %.1f MiB, over the budget %.1f MiB, removed\n",
                bytes / (1024.0 * 1024.0), limit_bytes / (1024.0 * 1024.0));
        fs::remove(base + ".kv", ec);
        fs::remove(base + ".tok", ec);
        return false;
    }

    // entries the new one contains are redundant
    drop_contained(tokens, lora);

    entry e;
    e.base   = base;
    e.tokens = tokens.clone();
    e.bytes  = bytes;
    e.t_used = kv_disk_now();
    e.lora   = lora;
    e.tag    = tag;
    entries.push_back(std::move(e));

    while (limit_bytes > 0 && entries.size() > 1 && size() > limit_bytes) {
        SRV_INF("kv disk cache: over budget, removing '%s' (%.1f MiB)\n", entries.front().base.c_str(), entries.front().bytes / (1024.0 * 1024.0));
        fs::remove(entries.front().base + ".kv", ec);
        fs::remove(entries.front().base + ".tok", ec);
        entries.pop_front();
    }

    return true;
}

void server_kv_disk::touch(entry & e) {
    e.t_used = kv_disk_now();
    std::error_code ec;
    fs::last_write_time(e.base + ".tok", fs::file_time_type::clock::now(), ec);
    // keep the list ordered, oldest first
    for (auto it = entries.begin(); it != entries.end(); ++it) {
        if (&*it == &e) {
            entries.splice(entries.end(), entries, it);
            break;
        }
    }
}

void server_kv_disk::remove(const std::string & base) {
    std::error_code ec;
    fs::remove(base + ".kv", ec);
    fs::remove(base + ".tok", ec);
    entries.remove_if([&](const entry & e) { return e.base == base; });
}

//
// server_slot_sched
//

static std::vector<const server_slot_info *> get_free_slot_infos(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) {
    std::vector<const server_slot_info *> free_slots;
    for (const auto & slot : slots) {
        if (!slot.is_processing && slot.id != exclude_id_slot) {
            free_slots.push_back(&slot);
        }
    }

    std::stable_sort(free_slots.begin(), free_slots.end(), [](const server_slot_info * a, const server_slot_info * b) {
        if ((a->prompt->n_tokens() == 0) != (b->prompt->n_tokens() == 0)) {
            return a->prompt->n_tokens() == 0;
        }
        return a->t_last_used < b->t_last_used;
    });

    free_slots.resize(std::min(free_slots.size(), n_slots_needed));

    return free_slots;
}

std::vector<int> server_slot_sched::get_free_slots(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) const {
    std::vector<int> res;
    for (const auto * slot : get_free_slot_infos(slots, n_slots_needed, exclude_id_slot)) {
        res.push_back(slot->id);
    }

    return res;
}

server_slot_plan server_slot_sched::select(const std::vector<server_slot_info> & slots, const server_task & task, const std::vector<common_adapter_lora_info> & lora, const server_prompt_cache * prompt_cache) const {
    const server_slot_info * ret = nullptr;

    bool update_cache = false;

    // if a specific slot is requested, use it (still goes through cache update logic below)
    if (task.id_slot != -1 && !slots.empty()) {
        // note: allow id_slot to be out of bounds (wrap around)
        const int id_slot = task.id_slot % slots.size();

        for (const auto & slot : slots) {
            if (slot.id == id_slot) {
                ret = &slot;
                break;
            }
        }

        if (ret) {
            // a busy slot is returned untouched, the caller defers the task
            if (ret->is_processing) {
                return { ret->id, false };
            }

            SLT_INF(*ret, "selected slot by id (%d)\n", task.id_slot);
        }
    }

    // find the slot that has at least n% prompt similarity
    if (slot_prompt_similarity != 0.0f) {
        float f_sim_best = 0;

        for (const auto & slot : slots) {
            if (task.id_slot != -1 && slot.id != task.id_slot) {
                continue;
            }

            // skip the slot if it is not available
            if (slot.is_processing) {
                SLT_TRC(slot, " - skipping, is_processing = %d\n", slot.is_processing);
                continue;
            }

            const auto & tokens = slot.prompt->tokens;

            // skip the slot if it does not contains cached tokens
            if (tokens.empty()) {
                SLT_TRC(slot, "%s", " - skipping, slot is empty\n");
                continue;
            }

            // the task would clear this slot, its state cannot be reused with another lora config
            if (lora_should_clear_cache(slot.prompt->lora, lora)) {
                SLT_TRC(slot, "%s", " - skipping, other lora config\n");
                continue;
            }

            // fraction of the Longest Common Prefix length with respect to the input prompt length
            const size_t lcp_len = tokens.get_common_prefix(task.tokens);
            const float f_sim_cur = float(lcp_len) / task.tokens.size();

            SLT_TRC(slot, " - checking sim = %.3f (%zu/%zu) > %.3f\n", f_sim_cur, lcp_len, task.tokens.size(), slot_prompt_similarity);

            // select the current slot if the criteria match
            if (f_sim_cur > f_sim_best && f_sim_cur > slot_prompt_similarity) {
                f_sim_best = f_sim_cur;

                ret = &slot;
            }
        }

        if (ret != nullptr) {
            // empty slot: nothing to keep, avoid 0/0
            const float f_keep = ret->prompt->tokens.size() > 0 ?
                (f_sim_best*task.tokens.size()) / ret->prompt->tokens.size() : 0.0f;

            if (task.id_slot == -1) {
                SLT_INF(*ret, "selected slot by LCP similarity, f_sim_best = %.3f (> %.3f thold), f_keep = %.3f\n",
                        f_sim_best, slot_prompt_similarity, f_keep);
            }

            // if we are about to lose a large portion of the existing context - save it in the prompt cache
            if (f_keep < 0.5f) {
                update_cache = true;
            }
        }
    }

    // find an empty slot, or the one that has been least recently used
    if (ret == nullptr) {
        const auto free_slots = get_free_slot_infos(slots, 1, -1);

        if (!free_slots.empty()) {
            ret = free_slots[0];

            SLT_INF(*ret, "selected slot by LRU, n_tokens = %d, t_last = %" PRId64 "\n", ret->prompt->n_tokens(), ret->t_last_used);

            update_cache = true;
        }
    }

    if (ret == nullptr) {
        return {};
    }

    // cache prompts only for the tasks that reuse them
    if (task.is_stateless()) {
        return { ret->id, false };
    }

    // the checks above only tell if the outgoing state is worth saving
    // the cache can still hold a better start for this task, so ask it
    if (prompt_cache != nullptr) {
        update_cache = update_cache || prompt_cache->has_better(*ret->prompt, task.tokens, lora);
    }

    return { ret->id, update_cache };
}
