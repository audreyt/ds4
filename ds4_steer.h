#ifndef DS4_STEER_H
#define DS4_STEER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    DS4_STEER_MAX_SPECS = 16,
    DS4_STEER_SITE_ATTN = 0,
    DS4_STEER_SITE_FFN  = 1
};

typedef struct {
    float scale;
    float attn;
    float ffn;
    float alpha;
    float tau_shift;
    int   norm_mode; /* -1 = file default (0 for .f32, meta preserve_norm for safetensors), 0 = off, 1 = on */
    bool  has_attn;
    bool  has_ffn;
    bool  has_norm;
    bool  has_alpha;
    bool  has_tau_shift;
} ds4_steer_spec_opts;

typedef struct {
    uint32_t layer;
    uint32_t site;          /* DS4_STEER_SITE_ATTN or DS4_STEER_SITE_FFN */
    uint32_t preserve_norm; /* 0 or 1 */
    uint32_t n_sub;         /* count of subblock (in, out, scale) vectors */
    uint32_t sub_off;       /* starting element index in sub_in / sub_out / sub_scale */
    uint32_t n_cast;        /* count of CAST components */
    uint32_t cast_off;      /* starting element index in cast_gate / cast_add / cast_params */
} ds4_steer_stage;

typedef struct {
    uint32_t n_layers;
    uint32_t n_embd;
    uint32_t n_specs;
    uint32_t n_stages;
    uint32_t n_sub_total;
    uint32_t n_cast_total;
    uint64_t total_host_bytes;

    /* Per (layer * 2 + site) contiguous slice of stages[]. */
    uint32_t *layer_site_stage_off;   /* [n_layers * 2] */
    uint32_t *layer_site_stage_cnt;   /* [n_layers * 2] */
    uint8_t  *layer_has_attn;         /* [n_layers] */
    uint8_t  *layer_has_ffn;          /* [n_layers] */

    ds4_steer_stage *stages;          /* [n_stages], grouped by (layer, site, spec_index) */

    float *sub_in;                    /* [n_sub_total * n_embd] */
    float *sub_out;                   /* [n_sub_total * n_embd] */
    float *sub_scale;                 /* [n_sub_total] */

    float *cast_gate;                 /* [n_cast_total * n_embd], L2 unit-normalized per vector */
    float *cast_add;                  /* [n_cast_total * n_embd] */
    float *cast_params;               /* [n_cast_total * 4]: { eff_tau, cap, eff_alpha, 0.0f } */
} ds4_steer_bank;

/* Parse "FILE[:scale=S,attn=A,ffn=F,norm=0|1,alpha=AL,tau_shift=TS]".
 * Returns true on success; writes a diagnostic to err on failure. */
bool ds4_steer_parse_spec(
        const char          *raw,
        char                *path_out,
        size_t               path_cap,
        ds4_steer_spec_opts *opts_out,
        char                *err,
        size_t               err_cap);

/* Load and pack one or more stackable steer specifications (.steer.safetensors
 * steer_v1 / steer_v2 CAST or legacy raw .f32).
 * If expected_n_layers == 0 or expected_n_embd == 0, they are inferred from
 * the first safetensors specification. */
ds4_steer_bank *ds4_steer_bank_load(
        const char *const *specs,
        int                n_specs,
        uint32_t           expected_n_layers,
        uint32_t           expected_n_embd,
        char              *err,
        size_t             err_cap);

/* Convenience helper accepting CLI specs (if n_cli > 0) or $DS4_STEER
 * separated by ';' or newline. Returns NULL with err[0] == '\0' if empty. */
ds4_steer_bank *ds4_steer_bank_load_with_env(
        const char *const *cli_specs,
        int                n_cli_specs,
        uint32_t           expected_n_layers,
        uint32_t           expected_n_embd,
        char              *err,
        size_t             err_cap);

void ds4_steer_bank_free(ds4_steer_bank *bank);

static inline bool ds4_steer_bank_has_attn(const ds4_steer_bank *b, uint32_t layer) {
    return b && b->layer_has_attn && layer < b->n_layers && b->layer_has_attn[layer] != 0;
}

static inline bool ds4_steer_bank_has_ffn(const ds4_steer_bank *b, uint32_t layer) {
    return b && b->layer_has_ffn && layer < b->n_layers && b->layer_has_ffn[layer] != 0;
}

/* CPU reference execution matching Metal & CUDA shaders.
 * y is [n_tokens, bank->n_embd] float32 modified in place. */
void ds4_steer_apply_cpu(
        const ds4_steer_bank *bank,
        float                *y,
        uint32_t              n_tokens,
        uint32_t              layer,
        uint32_t              site,
        uint64_t             *cast_fired_out,
        uint64_t             *cast_total_out);

#ifdef __cplusplus
}
#endif

#endif /* DS4_STEER_H */
