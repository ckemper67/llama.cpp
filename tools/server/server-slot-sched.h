#pragma once

#include "server-common.h"
#include "server-task.h"

#include <functional>
#include <list>
#include <memory>
#include <vector>

// which prompt goes to which slot: slot prompt state, prompt cache and slot selection

// what a cached prompt can give to a new prompt
struct server_prompt_reuse {
    int32_t   n_past   = 0; // tokens to keep
    llama_pos pos_next = 0;

    // restore this checkpoint first, nullptr when the live state is used as it is
    std::shared_ptr<const common_prompt_checkpoint> ckpt;
};

struct server_prompt {
    server_tokens tokens;

    // a checkpoint does not change after it is created, so the prompt cache shares it with the slot instead of a copy
    std::list<std::shared_ptr<const common_prompt_checkpoint>> checkpoints;

    // the lora config that the tokens were processed with, it follows the state to the prompt cache and back
    // TODO: slot files do not store it
    std::vector<common_adapter_lora_info> lora;

    void clear() {
        tokens.clear();
        checkpoints.clear();
    }

    int n_tokens() const {
        return tokens.size();
    }

    server_prompt clone() const {
        return server_prompt {
            tokens.clone(),
            checkpoints,
            lora,
        };
    }

    // n_prefix: tokens shared with the new prompt, must be > 0
    // has_new_tokens: the new prompt is longer than n_prefix
    // n_swa: 0 if a state must end right before the next token (no SWA, or recurrent)
    // pos_min: min position of the live state
    // n_past == 0 without a checkpoint means that nothing can be reused
    server_prompt_reuse get_reuse(int32_t n_prefix, bool has_new_tokens, int32_t n_swa, llama_pos pos_min) const;
};

struct server_prompt_data {
    common_state_data main;
    common_state_data drft;

    size_t size() const {
        return main.size() + drft.size();
    }
};

struct server_prompt_cache_state {
    server_prompt prompt;
    server_prompt_data data;

    size_t size() const {
        size_t res = data.size();

        for (const auto & ckpt : prompt.checkpoints) {
            res += ckpt->size();
        }

        return res;
    }
};

// a stored prompt that may replace the slot prompt, lcp < 0 marks one that must not be used (other lora config)
struct server_cache_cand {
    int    lcp  = -1; // tokens shared with the new prompt
    size_t size = 0;  // tokens of the stored prompt
};

// The rule that decides which stored prompt is a better starting point than the slot prompt, shared by the RAM and
// the disk tier so that both judge a hit the same way. A stored prompt wins when it keeps a larger part of itself
// (f_keep) and covers a larger part of the new prompt (f_sim) than the slot prompt, and it is not mostly thrown away.
// slot_empty: the slot prompt is empty or was made with another lora config, any stored prompt wins over it
// returns the index of the candidate, -1 if none beats the slot prompt; lcp is the shared prefix of the winner,
// or of the slot prompt if there is none
int server_cache_pick_better(bool slot_empty, int slot_lcp, size_t slot_size, size_t n_new, const std::vector<server_cache_cand> & cands, int & lcp);

struct server_prompt_cache {
    server_prompt_cache(int32_t limit_size_mib, size_t limit_tokens) {
        this->limit_size   = 1024ull*1024ull*(limit_size_mib < 0 ? 0 : limit_size_mib);
        this->limit_tokens = limit_tokens;
    }

    std::list<server_prompt_cache_state> states;

    // in bytes, 0 = no limit
    size_t limit_size = 0;

    // in tokens, 0 = no limit
    size_t limit_tokens = 0;

    std::function<void(server_prompt_cache_state &&)> on_evict;

    size_t size() const;

    size_t n_tokens() const;

    bool contains(const server_prompt & prompt) const;

    void evict_oldest();

    server_prompt_cache_state * alloc(const server_prompt & prompt, size_t state_size_main, size_t state_size_drft);

    // the cached state that is a better starting point than `prompt` for `tokens_new`, states.end() if none
    // lcp: the common prefix of that state with `tokens_new`
    // lora_new: the lora config of the new prompt, the states made with another config are skipped
    std::list<server_prompt_cache_state>::const_iterator find_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int & lcp) const;

    bool has_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new) const;

    // restore the result of find_better into the slot `id_slot`
    bool load(server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot);

    void update();
};

// a persistent tier for slot states: one state file and one token file per entry, found again by prompt prefix,
// kept inside a size budget by dropping the least recently used entries
struct server_kv_disk {
    struct entry {
        std::string   base; // path without extension, <base>.kv is the slot file, <base>.tok the packed tokens
        server_tokens tokens;
        size_t        bytes = 0;
        int64_t       t_used = 0; // unix seconds, also the file mtime of the token file
        uint32_t      lora = 0;   // lora_key of the config the state was made with, the last part of the file name
        std::string   tag;        // the configuration of the server that made it, the first part of the file name
    };

    // an entry can be used with the tag of this server and the lora config of the prompt; the others stay listed, count
    // against the budget and are dropped like all entries, tokens is not even read for them
    bool usable(const entry & e, uint32_t lora) const { return e.tag == tag && e.lora == lora; }

    // identifies the lora config of a state: 0 without an active adapter, a hash of the path and the scale of each
    // active adapter otherwise. A stored state is only used with the config it was made with.
    static uint32_t lora_key(const std::vector<common_adapter_lora_info> & loras);

    std::string dir;
    std::string tag; // identifies the model and the startup options that change the state, entries of another tag are not used
    size_t limit_bytes = 0; // 0 = no limit
    int32_t min_tokens = 512;  // shorter prompts are not worth a file
    int32_t min_step   = 2048; // new tokens that make a stored prompt worth another file

    std::list<entry> entries;

    bool enabled() const { return !dir.empty(); }

    // creates the directory and lists the entries that belong to the tag
    bool init(const std::string & dir, const std::string & tag, size_t limit_bytes);

    size_t size() const;

    // the entry made with the lora config that shares the longest prefix with the tokens, nullptr if none shares anything
    entry * find_best(const server_tokens & tokens, uint32_t lora, size_t & n_lcp);

    // the stored state that is a better starting point than `prompt` for `tokens_new`, nullptr if none
    // it is chosen by server_cache_pick_better, and has to pay for reading a file: it must share min_tokens
    // tokens and min_step / 2 more than the slot prompt does
    // n_lcp: the common prefix of that state with `tokens_new`
    entry * find_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, size_t & n_lcp);

    // true if no entry made with the lora config already holds all but min_step tokens of the prompt
    bool wants(const server_tokens & tokens, uint32_t lora);

    // names a new file for the tokens, the caller writes <base>.kv
    std::string make_base(const server_tokens & tokens, uint32_t lora) const;

    // makes room for a state of `bytes` before it is written: drops the entries the new one contains, then the least
    // recently used ones until it fits in the budget. false if it can never fit, nothing is dropped then.
    bool reserve(size_t bytes, const server_tokens & tokens, uint32_t lora);

    // registers a written <base>.kv, writes <base>.tok and drops entries the new one contains or that exceed the budget
    // false if the files do not fit in the budget on their own, they are removed then
    bool add(const std::string & base, const server_tokens & tokens, uint32_t lora);

    void touch(entry & e);
    void remove(const std::string & base);

    // drops the entries made with the lora config that the tokens contain, their state is redundant
    void drop_contained(const server_tokens & tokens, uint32_t lora);
};

// what the scheduler needs to know about a slot
struct server_slot_info {
    int id = -1;
    const server_task * task = nullptr; // only for logging

    bool is_processing = false;
    int64_t t_last_used = -1;

    const server_prompt * prompt = nullptr;
};

struct server_slot_plan {
    // -1 if no slot is available; a busy slot if the task asks for it by id, the caller defers the task
    int id_slot = -1;

    // save the slot state to the prompt cache, then load the best match for the task
    bool update_cache = false;
};

// decides only, the caller applies the plan
struct server_slot_sched {
    float slot_prompt_similarity = 0.0f;

    // idle slots that lose the least by being reused: empty slots first, then the least recently used ones
    std::vector<int> get_free_slots(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) const;

    // lora: the lora config of the task
    // prompt_cache: nullptr if disabled
    server_slot_plan select(const std::vector<server_slot_info> & slots, const server_task & task, const std::vector<common_adapter_lora_info> & lora, const server_prompt_cache * prompt_cache) const;
};
