#ifndef DS4_DFLASH2_H
#define DS4_DFLASH2_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DS4_DFLASH2_LAYERS 5u
#define DS4_DFLASH2_WIN 2048u
#define DS4_DFLASH2_BLOCK_SIZE 8u
#define DS4_DFLASH2_NUM_DRAFT 7u
#define DS4_DFLASH2_MAX_TOPK 32u

typedef struct {
    uint32_t hidden_size;
    uint32_t num_layers;
    uint32_t intermediate_size;
    uint32_t num_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t vocab_size;
    uint32_t sliding_window;
    uint32_t block_size;
    uint32_t n_draft;
    int32_t target_layer_ids[DS4_DFLASH2_LAYERS];
    int32_t mask_token_id;
    uint32_t conv_kernel_size;
    uint32_t conv_group_size;
    uint32_t conv_groups;
    uint32_t conv_dyn;
    uint32_t selector_rank;
    uint32_t selector_top_k;
    bool is_causal;
    float rms_norm_eps;
    float rope_theta;
    float output_multiplier;
} ds4_dflash2_config;

typedef struct {
    uint16_t *ln1;    /* [H] BF16 */
    uint16_t *ln2;    /* [H] BF16 */
    uint16_t *q_norm; /* [HD] BF16 */
    uint16_t *k_norm; /* [HD] BF16 */
    uint16_t *abase;  /* [2][2][H] BF16 */
    uint16_t *mbase;  /* [2][2][H] BF16 */
    uint16_t *akp;    /* [conv_dyn][H] BF16 */
    uint16_t *mkp;    /* [conv_dyn][H] BF16 */
    uint16_t *qkv;    /* [q_dim + 2 * kv_dim][H] BF16 (kv_slice at offset q_dim * H) */
    uint16_t *o;      /* [H][q_dim] BF16 */
    uint16_t *gate;   /* [I][H] BF16 */
    uint16_t *up;     /* [I][H] BF16 */
    uint16_t *down;   /* [H][I] BF16 */
} ds4_dflash2_layer_host;

typedef struct {
    ds4_dflash2_config cfg;
    uint16_t *fc;          /* [H][5 * H] BF16 */
    uint16_t *hidden_norm; /* [H] BF16 */
    uint16_t *final_norm;  /* [H] BF16 */
    uint16_t *sel_hp;      /* [selector_rank][H] BF16 */
    uint16_t *sel_pred;    /* [V][selector_rank] BF16 */
    uint16_t *sel_succ;    /* [V][selector_rank] BF16 */
    ds4_dflash2_layer_host layers[DS4_DFLASH2_LAYERS];
    float *rope_inv;       /* [head_dim / 2] F32 */
} ds4_dflash2_model;

typedef struct {
    ds4_dflash2_config cfg;
    uint16_t *rk[DS4_DFLASH2_LAYERS]; /* [n_kv_heads][sliding_window][head_dim] BF16 */
    uint16_t *rv[DS4_DFLASH2_LAYERS]; /* [n_kv_heads][sliding_window][head_dim] BF16 */
    uint32_t kv_pos;
} ds4_dflash2_cpu_state;

ds4_dflash2_model *ds4_dflash2_load(const char *path, char *err, size_t errlen);
void ds4_dflash2_free(ds4_dflash2_model *m);
int ds4_dflash2_tap_slot(const ds4_dflash2_model *m, int layer);

ds4_dflash2_cpu_state *ds4_dflash2_cpu_state_alloc(const ds4_dflash2_config *cfg);
void ds4_dflash2_cpu_state_free(ds4_dflash2_cpu_state *st);
void ds4_dflash2_cpu_state_reset(ds4_dflash2_cpu_state *st);

void ds4_dflash2_cpu_commit_kv(
        const ds4_dflash2_model *m,
        ds4_dflash2_cpu_state *st,
        const uint16_t *tap_bf16,
        uint32_t n_tokens,
        int32_t pos0);

void ds4_dflash2_cpu_draft_block(
        const ds4_dflash2_model *m,
        const ds4_dflash2_cpu_state *st,
        const float *h_embed_block,
        int32_t pos0,
        float *hf_out);

void ds4_dflash2_cpu_select(
        const ds4_dflash2_model *m,
        const float *hf,
        const float *logits,
        const uint32_t *suppress_bits,
        uint32_t suppress_words,
        uint32_t V,
        int32_t prev_tok,
        int32_t *out_toks);

typedef struct {
    uint32_t max_ngram;
    uint32_t min_ngram;
    uint32_t max_draft;
    uint32_t miss_streak;
    uint32_t cooldown_left;
    uint64_t lookup_hits;
    uint64_t lookup_drafted;
    uint64_t lookup_accepted;
} ds4_dflash2_lookup;

void ds4_dflash2_lookup_init(ds4_dflash2_lookup *lk);
void ds4_dflash2_lookup_reset(ds4_dflash2_lookup *lk);
uint32_t ds4_dflash2_lookup_propose(
        ds4_dflash2_lookup *lk,
        const int *history,
        size_t history_len,
        int cur_token,
        int eos_token,
        bool ignore_eos,
        int *out_drafts,
        uint32_t out_cap);
void ds4_dflash2_lookup_note_result(ds4_dflash2_lookup *lk, uint32_t accepted_drafts);

#ifdef __cplusplus
}
#endif

#endif
