#define _POSIX_C_SOURCE 200809L
#include "ds4_dflash2.h"

#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

static void dfl_set_err(char *err, size_t errlen, const char *fmt, ...) {
    if (!err || errlen == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, errlen, fmt, ap);
    va_end(ap);
}

static void *dfl_calloc(size_t n, size_t sz) {
    if (n == 0) n = 1;
    return calloc(n, sz);
}

static inline float bf16_to_f32(uint16_t u) {
    uint32_t bits = (uint32_t)u << 16;
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static float f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x03ffu;
    uint32_t bits;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            exp = 127u - 14u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03ffu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

/* ------------------------------------------------------------------------- */
/* Minimal strict JSON helpers for config.json and safetensors header         */
/* ------------------------------------------------------------------------- */

typedef struct {
    const char *p;
    const char *end;
} jcur;

static void j_ws(jcur *c) {
    while (c->p < c->end) {
        unsigned char ch = (unsigned char)*c->p;
        if (ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r') c->p++;
        else break;
    }
}

static bool j_consume(jcur *c, char ch) {
    j_ws(c);
    if (c->p < c->end && *c->p == ch) {
        c->p++;
        return true;
    }
    return false;
}

static bool j_string(jcur *c, char *out, size_t cap) {
    j_ws(c);
    if (c->p >= c->end || *c->p != '"') return false;
    c->p++;
    size_t len = 0;
    while (c->p < c->end) {
        char ch = *c->p++;
        if (ch == '"') {
            if (out && cap > 0) out[len < cap ? len : cap - 1] = '\0';
            return true;
        }
        if (ch == '\\') {
            if (c->p >= c->end) return false;
            char esc = *c->p++;
            switch (esc) {
                case '"': case '\\': case '/': ch = esc; break;
                case 'b': ch = '\b'; break;
                case 'f': ch = '\f'; break;
                case 'n': ch = '\n'; break;
                case 'r': ch = '\r'; break;
                case 't': ch = '\t'; break;
                case 'u':
                    if (c->p + 4 > c->end) return false;
                    c->p += 4;
                    ch = '?';
                    break;
                default: return false;
            }
        }
        if (out && len + 1 < cap) out[len] = ch;
        len++;
    }
    return false;
}

static bool j_int64(jcur *c, int64_t *out) {
    j_ws(c);
    if (c->p >= c->end) return false;
    const char *start = c->p;
    if (*c->p == '-') c->p++;
    if (c->p >= c->end || !isdigit((unsigned char)*c->p)) {
        c->p = start;
        return false;
    }
    while (c->p < c->end && isdigit((unsigned char)*c->p)) c->p++;
    if (c->p < c->end && (*c->p == '.' || *c->p == 'e' || *c->p == 'E')) {
        c->p = start;
        return false;
    }
    char buf[64];
    size_t n = (size_t)(c->p - start);
    if (n >= sizeof(buf)) return false;
    memcpy(buf, start, n);
    buf[n] = '\0';
    errno = 0;
    char *end = NULL;
    long long v = strtoll(buf, &end, 10);
    if (errno == ERANGE || end != buf + n) return false;
    *out = (int64_t)v;
    return true;
}

static bool j_double(jcur *c, double *out) {
    j_ws(c);
    if (c->p >= c->end) return false;
    const char *start = c->p;
    if (*c->p == '-') c->p++;
    if (c->p >= c->end || !isdigit((unsigned char)*c->p)) {
        c->p = start;
        return false;
    }
    while (c->p < c->end && isdigit((unsigned char)*c->p)) c->p++;
    if (c->p < c->end && *c->p == '.') {
        c->p++;
        if (c->p >= c->end || !isdigit((unsigned char)*c->p)) return false;
        while (c->p < c->end && isdigit((unsigned char)*c->p)) c->p++;
    }
    if (c->p < c->end && (*c->p == 'e' || *c->p == 'E')) {
        c->p++;
        if (c->p < c->end && (*c->p == '+' || *c->p == '-')) c->p++;
        if (c->p >= c->end || !isdigit((unsigned char)*c->p)) return false;
        while (c->p < c->end && isdigit((unsigned char)*c->p)) c->p++;
    }
    char buf[128];
    size_t n = (size_t)(c->p - start);
    if (n >= sizeof(buf)) return false;
    memcpy(buf, start, n);
    buf[n] = '\0';
    errno = 0;
    char *end = NULL;
    double v = strtod(buf, &end);
    if (errno == ERANGE || end != buf + n || !isfinite(v)) return false;
    *out = v;
    return true;
}

static bool j_bool(jcur *c, bool *out) {
    j_ws(c);
    if (c->p + 4 <= c->end && memcmp(c->p, "true", 4) == 0) {
        c->p += 4;
        *out = true;
        return true;
    }
    if (c->p + 5 <= c->end && memcmp(c->p, "false", 5) == 0) {
        c->p += 5;
        *out = false;
        return true;
    }
    return false;
}

static bool j_null(jcur *c) {
    j_ws(c);
    if (c->p + 4 <= c->end && memcmp(c->p, "null", 4) == 0) {
        c->p += 4;
        return true;
    }
    return false;
}

static bool j_skip(jcur *c) {
    j_ws(c);
    if (c->p >= c->end) return false;
    char ch = *c->p;
    if (ch == '"') return j_string(c, NULL, 0);
    if (ch == '{') {
        c->p++;
        if (j_consume(c, '}')) return true;
        for (;;) {
            if (!j_string(c, NULL, 0)) return false;
            if (!j_consume(c, ':')) return false;
            if (!j_skip(c)) return false;
            if (j_consume(c, '}')) return true;
            if (!j_consume(c, ',')) return false;
        }
    }
    if (ch == '[') {
        c->p++;
        if (j_consume(c, ']')) return true;
        for (;;) {
            if (!j_skip(c)) return false;
            if (j_consume(c, ']')) return true;
            if (!j_consume(c, ',')) return false;
        }
    }
    if (ch == 't' || ch == 'f') {
        bool b;
        return j_bool(c, &b);
    }
    if (ch == 'n') return j_null(c);
    double d;
    return j_double(c, &d);
}

static char *read_whole_file(const char *path, size_t *out_len) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return NULL;
    }
    long sz = ftell(fp);
    if (sz < 0 || sz > (64L * 1024L * 1024L)) {
        fclose(fp);
        return NULL;
    }
    rewind(fp);
    char *buf = (char *)malloc((size_t)sz + 1u);
    if (!buf) {
        fclose(fp);
        return NULL;
    }
    size_t got = fread(buf, 1, (size_t)sz, fp);
    fclose(fp);
    if (got != (size_t)sz) {
        free(buf);
        return NULL;
    }
    buf[sz] = '\0';
    if (out_len) *out_len = (size_t)sz;
    return buf;
}

static bool parse_dflash_subconfig(jcur *c, ds4_dflash2_config *cfg, char *err, size_t errlen) {
    if (!j_consume(c, '{')) {
        dfl_set_err(err, errlen, "dflash_config is not an object");
        return false;
    }
    if (j_consume(c, '}')) return true;
    for (;;) {
        char key[128];
        if (!j_string(c, key, sizeof(key)) || !j_consume(c, ':')) {
            dfl_set_err(err, errlen, "malformed key in dflash_config");
            return false;
        }
        int64_t iv = 0;
        double dv = 0.0;
        if (strcmp(key, "block_size") == 0 && !j_null(c)) {
            if (!j_int64(c, &iv) || iv < 2) return false;
            cfg->block_size = (uint32_t)iv;
        } else if (strcmp(key, "mask_token_id") == 0 && !j_null(c)) {
            if (!j_int64(c, &iv) || iv < 0) return false;
            cfg->mask_token_id = (int32_t)iv;
        } else if (strcmp(key, "conv_kernel_size") == 0 && !j_null(c)) {
            if (!j_int64(c, &iv) || iv < 1) return false;
            cfg->conv_kernel_size = (uint32_t)iv;
        } else if (strcmp(key, "conv_group_size") == 0 && !j_null(c)) {
            if (!j_int64(c, &iv) || iv < 1) return false;
            cfg->conv_group_size = (uint32_t)iv;
        } else if (strcmp(key, "selector_rank") == 0 && !j_null(c)) {
            if (!j_int64(c, &iv) || iv < 1) return false;
            cfg->selector_rank = (uint32_t)iv;
        } else if (strcmp(key, "selector_top_k") == 0 && !j_null(c)) {
            if (!j_int64(c, &iv) || iv < 1) return false;
            cfg->selector_top_k = (uint32_t)iv;
        } else if (strcmp(key, "output_multiplier") == 0 && !j_null(c)) {
            if (!j_double(c, &dv)) return false;
            cfg->output_multiplier = (float)dv;
        } else if (strcmp(key, "target_layer_ids") == 0) {
            if (!j_consume(c, '[')) return false;
            uint32_t idx = 0;
            if (!j_consume(c, ']')) {
                for (;;) {
                    if (!j_int64(c, &iv)) return false;
                    if (idx < DS4_DFLASH2_LAYERS) cfg->target_layer_ids[idx] = (int32_t)iv;
                    idx++;
                    if (j_consume(c, ']')) break;
                    if (!j_consume(c, ',')) return false;
                }
            }
            if (idx != DS4_DFLASH2_LAYERS) {
                dfl_set_err(err, errlen, "dflash2: expected 5 target_layer_ids, got %u", idx);
                return false;
            }
        } else {
            if (!j_skip(c)) return false;
        }
        if (j_consume(c, '}')) return true;
        if (!j_consume(c, ',')) return false;
    }
}

static bool parse_config_json(const char *path, ds4_dflash2_config *cfg, char *err, size_t errlen) {
    size_t len = 0;
    char *raw = read_whole_file(path, &len);
    if (!raw) {
        dfl_set_err(err, errlen, "cannot read DFlash2 config '%s': %s", path, strerror(errno));
        return false;
    }

    memset(cfg, 0, sizeof(*cfg));
    cfg->sliding_window = 2048u;
    cfg->block_size = 8u;
    cfg->is_causal = true;
    cfg->rms_norm_eps = 1e-6f;
    cfg->rope_theta = 10000000.0f;
    cfg->output_multiplier = 1.0f;
    cfg->mask_token_id = 248077;
    cfg->conv_kernel_size = 2u;
    cfg->conv_group_size = 16u;
    cfg->selector_rank = 256u;
    cfg->selector_top_k = 16u;
    cfg->target_layer_ids[0] = 19;
    cfg->target_layer_ids[1] = 23;
    cfg->target_layer_ids[2] = 27;
    cfg->target_layer_ids[3] = 31;
    cfg->target_layer_ids[4] = 35;

    jcur c = { raw, raw + len };
    if (!j_consume(&c, '{')) {
        free(raw);
        dfl_set_err(err, errlen, "DFlash2 config is not a JSON object");
        return false;
    }
    bool ok = true;
    if (!j_consume(&c, '}')) {
        for (;;) {
            char key[128];
            if (!j_string(&c, key, sizeof(key)) || !j_consume(&c, ':')) {
                ok = false;
                break;
            }
            int64_t iv = 0;
            double dv = 0.0;
            bool bv = false;
            if (strcmp(key, "hidden_size") == 0 && !j_null(&c)) {
                ok = j_int64(&c, &iv) && iv > 0;
                if (ok) cfg->hidden_size = (uint32_t)iv;
            } else if (strcmp(key, "num_hidden_layers") == 0 && !j_null(&c)) {
                ok = j_int64(&c, &iv) && iv > 0;
                if (ok) cfg->num_layers = (uint32_t)iv;
            } else if (strcmp(key, "intermediate_size") == 0 && !j_null(&c)) {
                ok = j_int64(&c, &iv) && iv > 0;
                if (ok) cfg->intermediate_size = (uint32_t)iv;
            } else if (strcmp(key, "num_attention_heads") == 0 && !j_null(&c)) {
                ok = j_int64(&c, &iv) && iv > 0;
                if (ok) cfg->num_heads = (uint32_t)iv;
            } else if (strcmp(key, "num_key_value_heads") == 0 && !j_null(&c)) {
                ok = j_int64(&c, &iv) && iv > 0;
                if (ok) cfg->num_kv_heads = (uint32_t)iv;
            } else if (strcmp(key, "head_dim") == 0 && !j_null(&c)) {
                ok = j_int64(&c, &iv) && iv > 0;
                if (ok) cfg->head_dim = (uint32_t)iv;
            } else if ((strcmp(key, "vocab_size") == 0 || strcmp(key, "draft_vocab_size") == 0) && !j_null(&c)) {
                ok = j_int64(&c, &iv) && iv > 0;
                if (ok) cfg->vocab_size = (uint32_t)iv;
            } else if (strcmp(key, "sliding_window") == 0 && !j_null(&c)) {
                ok = j_int64(&c, &iv) && iv > 0;
                if (ok) cfg->sliding_window = (uint32_t)iv;
            } else if (strcmp(key, "block_size") == 0 && !j_null(&c)) {
                ok = j_int64(&c, &iv) && iv >= 2;
                if (ok) cfg->block_size = (uint32_t)iv;
            } else if (strcmp(key, "is_causal") == 0 && !j_null(&c)) {
                ok = j_bool(&c, &bv);
                if (ok) cfg->is_causal = bv;
            } else if (strcmp(key, "rms_norm_eps") == 0 && !j_null(&c)) {
                ok = j_double(&c, &dv) && dv > 0.0;
                if (ok) cfg->rms_norm_eps = (float)dv;
            } else if (strcmp(key, "rope_theta") == 0 && !j_null(&c)) {
                ok = j_double(&c, &dv) && dv > 0.0;
                if (ok) cfg->rope_theta = (float)dv;
            } else if (strcmp(key, "dflash_config") == 0) {
                ok = parse_dflash_subconfig(&c, cfg, err, errlen);
            } else {
                ok = j_skip(&c);
            }
            if (!ok) break;
            if (j_consume(&c, '}')) break;
            if (!j_consume(&c, ',')) {
                ok = false;
                break;
            }
        }
    }
    free(raw);
    if (!ok) {
        if (err && err[0] == '\0') dfl_set_err(err, errlen, "malformed DFlash2 config '%s'", path);
        return false;
    }

    if (cfg->hidden_size != 2048u || cfg->num_layers != DS4_DFLASH2_LAYERS ||
        cfg->intermediate_size != 6144u || cfg->num_heads != 16u ||
        cfg->num_kv_heads != 2u || cfg->head_dim != 128u ||
        cfg->block_size != DS4_DFLASH2_BLOCK_SIZE ||
        cfg->conv_kernel_size != 2u || cfg->conv_group_size == 0u ||
        (cfg->hidden_size % cfg->conv_group_size) != 0u ||
        cfg->selector_rank == 0u || cfg->selector_top_k == 0u ||
        cfg->selector_top_k > DS4_DFLASH2_MAX_TOPK) {
        dfl_set_err(err, errlen,
                    "unsupported DFlash2 geometry (H=%u L=%u I=%u NH=%u NKV=%u HD=%u B=%u)",
                    cfg->hidden_size, cfg->num_layers, cfg->intermediate_size,
                    cfg->num_heads, cfg->num_kv_heads, cfg->head_dim, cfg->block_size);
        return false;
    }
    cfg->n_draft = cfg->block_size - 1u;
    cfg->conv_groups = cfg->hidden_size / cfg->conv_group_size;
    cfg->conv_dyn = 4u * cfg->conv_groups;
    return true;
}

typedef enum {
    ST_DTYPE_NONE = 0,
    ST_DTYPE_BF16,
    ST_DTYPE_F16,
    ST_DTYPE_F32
} st_dtype;

typedef struct {
    char name[160];
    st_dtype dtype;
    uint32_t ndim;
    uint64_t shape[4];
    uint64_t off0;
    uint64_t off1;
} st_entry;

static bool parse_st_entry(jcur *c, const char *name, st_entry *e) {
    memset(e, 0, sizeof(*e));
    snprintf(e->name, sizeof(e->name), "%s", name);
    if (!j_consume(c, '{')) return false;
    if (j_consume(c, '}')) return false;
    bool got_dt = false, got_sh = false, got_off = false;
    for (;;) {
        char k[64];
        if (!j_string(c, k, sizeof(k)) || !j_consume(c, ':')) return false;
        if (strcmp(k, "dtype") == 0) {
            char dt[32];
            if (!j_string(c, dt, sizeof(dt))) return false;
            if (strcmp(dt, "BF16") == 0) e->dtype = ST_DTYPE_BF16;
            else if (strcmp(dt, "F16") == 0) e->dtype = ST_DTYPE_F16;
            else if (strcmp(dt, "F32") == 0) e->dtype = ST_DTYPE_F32;
            else return false;
            got_dt = true;
        } else if (strcmp(k, "shape") == 0) {
            if (!j_consume(c, '[')) return false;
            if (!j_consume(c, ']')) {
                for (;;) {
                    int64_t d = 0;
                    if (!j_int64(c, &d) || d <= 0 || e->ndim >= 4u) return false;
                    e->shape[e->ndim++] = (uint64_t)d;
                    if (j_consume(c, ']')) break;
                    if (!j_consume(c, ',')) return false;
                }
            }
            got_sh = e->ndim > 0;
        } else if (strcmp(k, "data_offsets") == 0) {
            int64_t a = 0, b = 0;
            if (!j_consume(c, '[') || !j_int64(c, &a) || !j_consume(c, ',') ||
                !j_int64(c, &b) || !j_consume(c, ']') || a < 0 || b < a) {
                return false;
            }
            e->off0 = (uint64_t)a;
            e->off1 = (uint64_t)b;
            got_off = true;
        } else {
            if (!j_skip(c)) return false;
        }
        if (j_consume(c, '}')) break;
        if (!j_consume(c, ',')) return false;
    }
    return got_dt && got_sh && got_off;
}

static const st_entry *find_entry(const st_entry *entries, size_t n, const char *name) {
    for (size_t i = 0; i < n; i++) {
        if (strcmp(entries[i].name, name) == 0) return &entries[i];
    }
    return NULL;
}

static bool load_tensor_bf16(
        FILE *fp,
        uint64_t data_base,
        uint64_t file_size,
        const st_entry *entries,
        size_t n_entries,
        const char *name,
        uint32_t expected_ndim,
        const uint64_t *expected_shape,
        uint16_t *dst_buf,
        uint16_t **out_ptr,
        char *err,
        size_t errlen) {
    const st_entry *e = find_entry(entries, n_entries, name);
    if (!e) {
        dfl_set_err(err, errlen, "DFlash2 missing tensor '%s'", name);
        return false;
    }
    if (e->ndim != expected_ndim) {
        dfl_set_err(err, errlen, "DFlash2 tensor '%s' ndim=%u expected %u", name, e->ndim, expected_ndim);
        return false;
    }
    uint64_t numel = 1;
    for (uint32_t i = 0; i < expected_ndim; i++) {
        if (e->shape[i] != expected_shape[i]) {
            dfl_set_err(err, errlen, "DFlash2 tensor '%s' shape[%u]=%llu expected %llu",
                        name, i, (unsigned long long)e->shape[i], (unsigned long long)expected_shape[i]);
            return false;
        }
        numel *= expected_shape[i];
    }
    const uint64_t elem_sz = (e->dtype == ST_DTYPE_F32) ? 4u : 2u;
    const uint64_t want_bytes = numel * elem_sz;
    if (e->off1 - e->off0 != want_bytes || data_base + e->off1 > file_size) {
        dfl_set_err(err, errlen, "DFlash2 tensor '%s' truncated or byte-size mismatch", name);
        return false;
    }
    uint16_t *out = dst_buf ? dst_buf : (uint16_t *)malloc((size_t)(numel * sizeof(uint16_t)));
    if (!out) {
        dfl_set_err(err, errlen, "DFlash2 out of memory loading '%s'", name);
        return false;
    }
    if (fseek(fp, (long)(data_base + e->off0), SEEK_SET) != 0) {
        if (!dst_buf) free(out);
        dfl_set_err(err, errlen, "DFlash2 fseek failed for '%s'", name);
        return false;
    }
    if (e->dtype == ST_DTYPE_BF16) {
        if (fread(out, 2, (size_t)numel, fp) != (size_t)numel) {
            if (!dst_buf) free(out);
            dfl_set_err(err, errlen, "DFlash2 fread failed for '%s'", name);
            return false;
        }
    } else if (e->dtype == ST_DTYPE_F16) {
        uint16_t *tmp = (uint16_t *)malloc((size_t)(numel * 2u));
        if (!tmp || fread(tmp, 2, (size_t)numel, fp) != (size_t)numel) {
            free(tmp);
            if (!dst_buf) free(out);
            dfl_set_err(err, errlen, "DFlash2 F16 read failed for '%s'", name);
            return false;
        }
        for (uint64_t i = 0; i < numel; i++) out[i] = f32_to_bf16(f16_to_f32(tmp[i]));
        free(tmp);
    } else {
        float *tmp = (float *)malloc((size_t)(numel * sizeof(float)));
        if (!tmp || fread(tmp, sizeof(float), (size_t)numel, fp) != (size_t)numel) {
            free(tmp);
            if (!dst_buf) free(out);
            dfl_set_err(err, errlen, "DFlash2 F32 read failed for '%s'", name);
            return false;
        }
        for (uint64_t i = 0; i < numel; i++) out[i] = f32_to_bf16(tmp[i]);
        free(tmp);
    }
    if (out_ptr) *out_ptr = out;
    return true;
}

ds4_dflash2_model *ds4_dflash2_load(const char *path, char *err, size_t errlen) {
    if (err && errlen > 0) err[0] = '\0';
    if (!path || !path[0]) {
        dfl_set_err(err, errlen, "empty DFlash2 path");
        return NULL;
    }
    struct stat st;
    if (stat(path, &st) != 0) {
        dfl_set_err(err, errlen, "cannot stat DFlash2 path '%s': %s", path, strerror(errno));
        return NULL;
    }

    char cfg_path[1024];
    char st_path[1024];
    if (S_ISDIR(st.st_mode)) {
        snprintf(cfg_path, sizeof(cfg_path), "%s/config.json", path);
        snprintf(st_path, sizeof(st_path), "%s/model.safetensors", path);
    } else {
        snprintf(st_path, sizeof(st_path), "%s", path);
        const char *slash = strrchr(path, '/');
        if (slash) {
            size_t dlen = (size_t)(slash - path);
            if (dlen + 16 >= sizeof(cfg_path)) {
                dfl_set_err(err, errlen, "DFlash2 path too long");
                return NULL;
            }
            memcpy(cfg_path, path, dlen);
            cfg_path[dlen] = '\0';
            strcat(cfg_path, "/config.json");
        } else {
            snprintf(cfg_path, sizeof(cfg_path), "config.json");
        }
    }

    ds4_dflash2_model *m = (ds4_dflash2_model *)dfl_calloc(1u, sizeof(*m));
    if (!m) {
        dfl_set_err(err, errlen, "out of memory allocating ds4_dflash2_model");
        return NULL;
    }
    if (!parse_config_json(cfg_path, &m->cfg, err, errlen)) {
        ds4_dflash2_free(m);
        return NULL;
    }

    FILE *fp = fopen(st_path, "rb");
    if (!fp) {
        dfl_set_err(err, errlen, "cannot open '%s': %s", st_path, strerror(errno));
        ds4_dflash2_free(m);
        return NULL;
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        dfl_set_err(err, errlen, "fseek failed on '%s'", st_path);
        ds4_dflash2_free(m);
        return NULL;
    }
    uint64_t file_size = (uint64_t)ftell(fp);
    rewind(fp);

    uint64_t hlen = 0;
    if (file_size < 16u || fread(&hlen, sizeof(uint64_t), 1, fp) != 1 ||
        hlen == 0u || hlen > (64ull << 20) || 8u + hlen > file_size) {
        fclose(fp);
        dfl_set_err(err, errlen, "invalid safetensors header in '%s'", st_path);
        ds4_dflash2_free(m);
        return NULL;
    }
    char *hdr = (char *)malloc((size_t)hlen + 1u);
    if (!hdr || fread(hdr, 1, (size_t)hlen, fp) != (size_t)hlen) {
        free(hdr);
        fclose(fp);
        dfl_set_err(err, errlen, "cannot read safetensors header in '%s'", st_path);
        ds4_dflash2_free(m);
        return NULL;
    }
    hdr[hlen] = '\0';
    const uint64_t data_base = 8u + hlen;

    st_entry *entries = NULL;
    size_t n_entries = 0, cap_entries = 0;
    jcur c = { hdr, hdr + hlen };
    bool hdr_ok = j_consume(&c, '{');
    if (hdr_ok && !j_consume(&c, '}')) {
        for (;;) {
            char name[160];
            if (!j_string(&c, name, sizeof(name)) || !j_consume(&c, ':')) {
                hdr_ok = false;
                break;
            }
            if (strcmp(name, "__metadata__") == 0) {
                if (!j_skip(&c)) { hdr_ok = false; break; }
            } else {
                st_entry e;
                if (!parse_st_entry(&c, name, &e)) { hdr_ok = false; break; }
                if (n_entries == cap_entries) {
                    size_t nc = cap_entries ? cap_entries * 2u : 128u;
                    st_entry *gr = (st_entry *)realloc(entries, nc * sizeof(st_entry));
                    if (!gr) { hdr_ok = false; break; }
                    entries = gr;
                    cap_entries = nc;
                }
                entries[n_entries++] = e;
            }
            if (j_consume(&c, '}')) break;
            if (!j_consume(&c, ',')) { hdr_ok = false; break; }
        }
    }
    free(hdr);
    if (!hdr_ok) {
        free(entries);
        fclose(fp);
        dfl_set_err(err, errlen, "malformed safetensors JSON in '%s'", st_path);
        ds4_dflash2_free(m);
        return NULL;
    }

    const uint64_t H = m->cfg.hidden_size;
    const uint64_t I = m->cfg.intermediate_size;
    const uint64_t V = m->cfg.vocab_size;
    const uint64_t Qdim = (uint64_t)m->cfg.num_heads * m->cfg.head_dim;
    const uint64_t KVdim = (uint64_t)m->cfg.num_kv_heads * m->cfg.head_dim;
    const uint64_t HD = m->cfg.head_dim;
    const uint64_t DYN = m->cfg.conv_dyn;
    const uint64_t RK = m->cfg.selector_rank;

    const uint64_t sh_fc[2] = { H, 5u * H };
    const uint64_t sh_h[1] = { H };
    const uint64_t sh_hp[2] = { RK, H };
    const uint64_t sh_cb[2] = { V, RK };
    bool ok = true;
    ok = ok && load_tensor_bf16(fp, data_base, file_size, entries, n_entries, "fc.weight", 2, sh_fc, NULL, &m->fc, err, errlen);
    ok = ok && load_tensor_bf16(fp, data_base, file_size, entries, n_entries, "hidden_norm.weight", 1, sh_h, NULL, &m->hidden_norm, err, errlen);
    ok = ok && load_tensor_bf16(fp, data_base, file_size, entries, n_entries, "norm.weight", 1, sh_h, NULL, &m->final_norm, err, errlen);
    ok = ok && load_tensor_bf16(fp, data_base, file_size, entries, n_entries, "candidate_selector.hidden_projection.weight", 2, sh_hp, NULL, &m->sel_hp, err, errlen);
    ok = ok && load_tensor_bf16(fp, data_base, file_size, entries, n_entries, "candidate_selector.predecessor_codebook", 2, sh_cb, NULL, &m->sel_pred, err, errlen);
    ok = ok && load_tensor_bf16(fp, data_base, file_size, entries, n_entries, "candidate_selector.successor_codebook", 2, sh_cb, NULL, &m->sel_succ, err, errlen);

    for (uint32_t l = 0; l < m->cfg.num_layers && ok; l++) {
        ds4_dflash2_layer_host *lw = &m->layers[l];
        char nm[160];
        const uint64_t sh_hd[1] = { HD };
        const uint64_t sh_bk[3] = { 2u, 2u, H };
        const uint64_t sh_kp[2] = { DYN, H };
        const uint64_t sh_qp[2] = { Qdim, H };
        const uint64_t sh_kvp[2] = { KVdim, H };
        const uint64_t sh_op[2] = { H, Qdim };
        const uint64_t sh_gu[2] = { I, H };
        const uint64_t sh_dn[2] = { H, I };

        snprintf(nm, sizeof(nm), "layers.%u.input_layernorm.weight", l);
        ok = ok && load_tensor_bf16(fp, data_base, file_size, entries, n_entries, nm, 1, sh_h, NULL, &lw->ln1, err, errlen);
        snprintf(nm, sizeof(nm), "layers.%u.post_attention_layernorm.weight", l);
        ok = ok && load_tensor_bf16(fp, data_base, file_size, entries, n_entries, nm, 1, sh_h, NULL, &lw->ln2, err, errlen);
        snprintf(nm, sizeof(nm), "layers.%u.self_attn.q_norm.weight", l);
        ok = ok && load_tensor_bf16(fp, data_base, file_size, entries, n_entries, nm, 1, sh_hd, NULL, &lw->q_norm, err, errlen);
        snprintf(nm, sizeof(nm), "layers.%u.self_attn.k_norm.weight", l);
        ok = ok && load_tensor_bf16(fp, data_base, file_size, entries, n_entries, nm, 1, sh_hd, NULL, &lw->k_norm, err, errlen);
        snprintf(nm, sizeof(nm), "layers.%u.attention_conv.base_kernel", l);
        ok = ok && load_tensor_bf16(fp, data_base, file_size, entries, n_entries, nm, 3, sh_bk, NULL, &lw->abase, err, errlen);
        snprintf(nm, sizeof(nm), "layers.%u.mlp_conv.base_kernel", l);
        ok = ok && load_tensor_bf16(fp, data_base, file_size, entries, n_entries, nm, 3, sh_bk, NULL, &lw->mbase, err, errlen);
        snprintf(nm, sizeof(nm), "layers.%u.attention_conv.kernel_projection.weight", l);
        ok = ok && load_tensor_bf16(fp, data_base, file_size, entries, n_entries, nm, 2, sh_kp, NULL, &lw->akp, err, errlen);
        snprintf(nm, sizeof(nm), "layers.%u.mlp_conv.kernel_projection.weight", l);
        ok = ok && load_tensor_bf16(fp, data_base, file_size, entries, n_entries, nm, 2, sh_kp, NULL, &lw->mkp, err, errlen);

        lw->qkv = (uint16_t *)malloc((size_t)((Qdim + 2u * KVdim) * H * sizeof(uint16_t)));
        if (!lw->qkv) {
            dfl_set_err(err, errlen, "out of memory allocating DFlash2 qkv");
            ok = false;
            break;
        }
        snprintf(nm, sizeof(nm), "layers.%u.self_attn.q_proj.weight", l);
        ok = ok && load_tensor_bf16(fp, data_base, file_size, entries, n_entries, nm, 2, sh_qp, lw->qkv, NULL, err, errlen);
        snprintf(nm, sizeof(nm), "layers.%u.self_attn.k_proj.weight", l);
        ok = ok && load_tensor_bf16(fp, data_base, file_size, entries, n_entries, nm, 2, sh_kvp,
                                    lw->qkv + Qdim * H, NULL, err, errlen);
        snprintf(nm, sizeof(nm), "layers.%u.self_attn.v_proj.weight", l);
        ok = ok && load_tensor_bf16(fp, data_base, file_size, entries, n_entries, nm, 2, sh_kvp,
                                    lw->qkv + (Qdim + KVdim) * H, NULL, err, errlen);

        snprintf(nm, sizeof(nm), "layers.%u.self_attn.o_proj.weight", l);
        ok = ok && load_tensor_bf16(fp, data_base, file_size, entries, n_entries, nm, 2, sh_op, NULL, &lw->o, err, errlen);
        snprintf(nm, sizeof(nm), "layers.%u.mlp.gate_proj.weight", l);
        ok = ok && load_tensor_bf16(fp, data_base, file_size, entries, n_entries, nm, 2, sh_gu, NULL, &lw->gate, err, errlen);
        snprintf(nm, sizeof(nm), "layers.%u.mlp.up_proj.weight", l);
        ok = ok && load_tensor_bf16(fp, data_base, file_size, entries, n_entries, nm, 2, sh_gu, NULL, &lw->up, err, errlen);
        snprintf(nm, sizeof(nm), "layers.%u.mlp.down_proj.weight", l);
        ok = ok && load_tensor_bf16(fp, data_base, file_size, entries, n_entries, nm, 2, sh_dn, NULL, &lw->down, err, errlen);
    }

    free(entries);
    fclose(fp);
    if (!ok) {
        ds4_dflash2_free(m);
        return NULL;
    }

    m->rope_inv = (float *)malloc((size_t)(m->cfg.head_dim / 2u) * sizeof(float));
    if (!m->rope_inv) {
        ds4_dflash2_free(m);
        dfl_set_err(err, errlen, "out of memory allocating DFlash2 rope_inv");
        return NULL;
    }
    for (uint32_t i = 0; i < m->cfg.head_dim / 2u; i++) {
        m->rope_inv[i] = (float)pow((double)m->cfg.rope_theta,
                                    -(double)(2u * i) / (double)m->cfg.head_dim);
    }
    return m;
}

void ds4_dflash2_free(ds4_dflash2_model *m) {
    if (!m) return;
    free(m->fc);
    free(m->hidden_norm);
    free(m->final_norm);
    free(m->sel_hp);
    free(m->sel_pred);
    free(m->sel_succ);
    free(m->rope_inv);
    for (uint32_t l = 0; l < DS4_DFLASH2_LAYERS; l++) {
        free(m->layers[l].ln1);
        free(m->layers[l].ln2);
        free(m->layers[l].q_norm);
        free(m->layers[l].k_norm);
        free(m->layers[l].abase);
        free(m->layers[l].mbase);
        free(m->layers[l].akp);
        free(m->layers[l].mkp);
        free(m->layers[l].qkv);
        free(m->layers[l].o);
        free(m->layers[l].gate);
        free(m->layers[l].up);
        free(m->layers[l].down);
    }
    free(m);
}

int ds4_dflash2_tap_slot(const ds4_dflash2_model *m, int layer) {
    if (!m) return -1;
    for (uint32_t k = 0; k < DS4_DFLASH2_LAYERS; k++) {
        if (m->cfg.target_layer_ids[k] == layer) return (int)k;
    }
    return -1;
}

ds4_dflash2_cpu_state *ds4_dflash2_cpu_state_alloc(const ds4_dflash2_config *cfg) {
    if (!cfg) return NULL;
    ds4_dflash2_cpu_state *st = (ds4_dflash2_cpu_state *)dfl_calloc(1u, sizeof(*st));
    if (!st) return NULL;
    st->cfg = *cfg;
    const size_t plane = (size_t)cfg->num_kv_heads * cfg->sliding_window * cfg->head_dim * sizeof(uint16_t);
    for (uint32_t l = 0; l < cfg->num_layers; l++) {
        st->rk[l] = (uint16_t *)dfl_calloc(1u, plane);
        st->rv[l] = (uint16_t *)dfl_calloc(1u, plane);
        if (!st->rk[l] || !st->rv[l]) {
            ds4_dflash2_cpu_state_free(st);
            return NULL;
        }
    }
    return st;
}

void ds4_dflash2_cpu_state_free(ds4_dflash2_cpu_state *st) {
    if (!st) return;
    for (uint32_t l = 0; l < DS4_DFLASH2_LAYERS; l++) {
        free(st->rk[l]);
        free(st->rv[l]);
    }
    free(st);
}

void ds4_dflash2_cpu_state_reset(ds4_dflash2_cpu_state *st) {
    if (!st) return;
    const size_t plane = (size_t)st->cfg.num_kv_heads * st->cfg.sliding_window * st->cfg.head_dim * sizeof(uint16_t);
    for (uint32_t l = 0; l < st->cfg.num_layers; l++) {
        if (st->rk[l]) memset(st->rk[l], 0, plane);
        if (st->rv[l]) memset(st->rv[l], 0, plane);
    }
    st->kv_pos = 0;
}

/* ------------------------------------------------------------------------- */
/* Exact CPU reference implementation                                        */
/* ------------------------------------------------------------------------- */

static void cpu_linear_bf16_x_bf16(
        const uint16_t *w, const uint16_t *x, uint32_t M, uint32_t N, uint32_t K, float *y) {
    for (uint32_t m = 0; m < M; m++) {
        const uint16_t *xr = x + (size_t)m * K;
        float *yr = y + (size_t)m * N;
        for (uint32_t n = 0; n < N; n++) {
            const uint16_t *wr = w + (size_t)n * K;
            double acc = 0.0;
            for (uint32_t k = 0; k < K; k++) acc += (double)bf16_to_f32(wr[k]) * (double)bf16_to_f32(xr[k]);
            yr[n] = (float)acc;
        }
    }
}

static void cpu_linear_bf16_x_f32(
        const uint16_t *w, const float *x, uint32_t M, uint32_t N, uint32_t K, float *y) {
    for (uint32_t m = 0; m < M; m++) {
        const float *xr = x + (size_t)m * K;
        float *yr = y + (size_t)m * N;
        for (uint32_t n = 0; n < N; n++) {
            const uint16_t *wr = w + (size_t)n * K;
            double acc = 0.0;
            for (uint32_t k = 0; k < K; k++) acc += (double)bf16_to_f32(wr[k]) * (double)xr[k];
            yr[n] = (float)acc;
        }
    }
}

static void cpu_rmsnorm(const float *x, const uint16_t *w, uint32_t N, float eps, float *y) {
    double ss = 0.0;
    for (uint32_t i = 0; i < N; i++) ss += (double)x[i] * (double)x[i];
    float inv = (float)(1.0 / sqrt(ss / (double)N + (double)eps));
    for (uint32_t i = 0; i < N; i++) y[i] = x[i] * inv * bf16_to_f32(w[i]);
}

static void cpu_norm_rope(
        const float *src, const uint16_t *w, const float *rope_inv,
        uint32_t HD, int32_t pos, float eps, float *dst) {
    float normed[256];
    cpu_rmsnorm(src, w, HD, eps, normed);
    const uint32_t half = HD / 2u;
    for (uint32_t i = 0; i < half; i++) {
        double ang = (double)pos * (double)rope_inv[i];
        float cs = (float)cos(ang);
        float sn = (float)sin(ang);
        float a = normed[i];
        float b = normed[i + half];
        dst[i] = a * cs - b * sn;
        dst[i + half] = b * cs + a * sn;
    }
}

void ds4_dflash2_cpu_commit_kv(
        const ds4_dflash2_model *m,
        ds4_dflash2_cpu_state *st,
        const uint16_t *tap_bf16,
        uint32_t n_tokens,
        int32_t pos0) {
    if (!m || !st || !tap_bf16 || n_tokens == 0u) return;
    const uint32_t H = m->cfg.hidden_size;
    const uint32_t NKV = m->cfg.num_kv_heads;
    const uint32_t HD = m->cfg.head_dim;
    const uint32_t Qdim = m->cfg.num_heads * HD;
    const uint32_t KVdim = NKV * HD;
    const uint32_t WIN = m->cfg.sliding_window;

    float *yfc = (float *)malloc((size_t)H * sizeof(float));
    float *ctx = (float *)malloc((size_t)H * sizeof(float));
    float *kv = (float *)malloc((size_t)(2u * KVdim) * sizeof(float));
    float *krot = (float *)malloc((size_t)HD * sizeof(float));

    for (uint32_t t = 0; t < n_tokens; t++) {
        const uint16_t *tap = tap_bf16 + (size_t)t * (5u * H);
        cpu_linear_bf16_x_bf16(m->fc, tap, 1u, H, 5u * H, yfc);
        cpu_rmsnorm(yfc, m->hidden_norm, H, m->cfg.rms_norm_eps, ctx);
        const uint32_t slot = (uint32_t)(pos0 + (int32_t)t) & (WIN - 1u);
        for (uint32_t l = 0; l < m->cfg.num_layers; l++) {
            const ds4_dflash2_layer_host *lw = &m->layers[l];
            const uint16_t *kv_w = lw->qkv + (size_t)Qdim * H;
            cpu_linear_bf16_x_f32(kv_w, ctx, 1u, 2u * KVdim, H, kv);
            for (uint32_t hk = 0; hk < NKV; hk++) {
                cpu_norm_rope(kv + (size_t)hk * HD, lw->k_norm, m->rope_inv, HD,
                              pos0 + (int32_t)t, m->cfg.rms_norm_eps, krot);
                uint16_t *kdst = st->rk[l] + ((size_t)hk * WIN + slot) * HD;
                uint16_t *vdst = st->rv[l] + ((size_t)hk * WIN + slot) * HD;
                for (uint32_t d = 0; d < HD; d++) {
                    kdst[d] = f32_to_bf16(krot[d]);
                    vdst[d] = f32_to_bf16(kv[KVdim + (size_t)hk * HD + d]);
                }
            }
        }
    }
    st->kv_pos = (uint32_t)(pos0 + (int32_t)n_tokens);
    free(krot);
    free(kv);
    free(ctx);
    free(yfc);
}

void ds4_dflash2_cpu_draft_block(
        const ds4_dflash2_model *m,
        const ds4_dflash2_cpu_state *st,
        const float *h_embed_block,
        int32_t pos0,
        float *hf_out) {
    if (!m || !st || !h_embed_block || !hf_out) return;
    const uint32_t B = m->cfg.block_size;
    const uint32_t H = m->cfg.hidden_size;
    const uint32_t I = m->cfg.intermediate_size;
    const uint32_t NH = m->cfg.num_heads;
    const uint32_t NKV = m->cfg.num_kv_heads;
    const uint32_t HD = m->cfg.head_dim;
    const uint32_t WIN = m->cfg.sliding_window;
    const uint32_t Qdim = NH * HD;
    const uint32_t KVdim = NKV * HD;
    const uint32_t QKVdim = Qdim + 2u * KVdim;
    const uint32_t GS = m->cfg.conv_group_size;
    const uint32_t GRP = m->cfg.conv_groups;
    const uint32_t DYN = m->cfg.conv_dyn;

    float *h = (float *)malloc((size_t)B * H * sizeof(float));
    float *x1 = (float *)malloc((size_t)B * H * sizeof(float));
    float *xin = (float *)malloc((size_t)B * H * sizeof(float));
    float *dyn = (float *)malloc((size_t)B * DYN * sizeof(float));
    float *qkv = (float *)malloc((size_t)B * QKVdim * sizeof(float));
    float *q = (float *)malloc((size_t)B * Qdim * sizeof(float));
    float *kb = (float *)malloc((size_t)B * KVdim * sizeof(float));
    float *vb = (float *)malloc((size_t)B * KVdim * sizeof(float));
    float *att = (float *)malloc((size_t)B * Qdim * sizeof(float));
    float *proj = (float *)malloc((size_t)B * H * sizeof(float));
    float *act = (float *)malloc((size_t)B * I * sizeof(float));
    float *gt = (float *)malloc((size_t)B * I * sizeof(float));
    float *up = (float *)malloc((size_t)B * I * sizeof(float));

    memcpy(h, h_embed_block, (size_t)B * H * sizeof(float));
    for (uint32_t t = 0; t < B; t++) {
        cpu_rmsnorm(h + (size_t)t * H, m->layers[0].ln1, H, m->cfg.rms_norm_eps, x1 + (size_t)t * H);
    }

    const float scale = 1.0f / sqrtf((float)HD);
    const int32_t ctx_k0 = pos0 > (int32_t)(WIN - 1u) ? (pos0 - (int32_t)(WIN - 1u)) : 0;

    for (uint32_t l = 0; l < m->cfg.num_layers; l++) {
        const ds4_dflash2_layer_host *lw = &m->layers[l];

        /* Attention gconv side 0 */
        cpu_linear_bf16_x_f32(lw->akp, x1, B, DYN, H, dyn);
        for (uint32_t t = 0; t < B; t++) {
            for (uint32_t c = 0; c < H; c++) {
                uint32_t g = c / GS;
                float v = (bf16_to_f32(lw->abase[c]) + dyn[(size_t)t * DYN + g]) * x1[(size_t)t * H + c];
                if (t > 0) {
                    v += (bf16_to_f32(lw->abase[H + c]) + dyn[(size_t)t * DYN + GRP + g]) * x1[(size_t)(t - 1u) * H + c];
                }
                xin[(size_t)t * H + c] = v;
            }
        }

        /* QKV + QK-Norm + NeoX RoPE */
        cpu_linear_bf16_x_f32(lw->qkv, xin, B, QKVdim, H, qkv);
        for (uint32_t t = 0; t < B; t++) {
            const float *src = qkv + (size_t)t * QKVdim;
            for (uint32_t hq = 0; hq < NH; hq++) {
                cpu_norm_rope(src + (size_t)hq * HD, lw->q_norm, m->rope_inv, HD,
                              pos0 + (int32_t)t, m->cfg.rms_norm_eps, q + ((size_t)t * NH + hq) * HD);
            }
            for (uint32_t hk = 0; hk < NKV; hk++) {
                cpu_norm_rope(src + Qdim + (size_t)hk * HD, lw->k_norm, m->rope_inv, HD,
                              pos0 + (int32_t)t, m->cfg.rms_norm_eps, kb + ((size_t)t * NKV + hk) * HD);
                memcpy(vb + ((size_t)t * NKV + hk) * HD, src + Qdim + KVdim + (size_t)hk * HD, HD * sizeof(float));
            }
        }

        /* Sliding-Window Causal GQA attention */
        const uint32_t ratio = NH / NKV;
        for (uint32_t t = 0; t < B; t++) {
            int32_t min_k = pos0 + (int32_t)t - (int32_t)(WIN - 1u);
            if (min_k < ctx_k0) min_k = ctx_k0;
            uint32_t n_ctx_keys = pos0 > min_k ? (uint32_t)(pos0 - min_k) : 0u;
            uint32_t n_blk_keys = m->cfg.is_causal ? (t + 1u) : B;
            uint32_t n_tot = n_ctx_keys + n_blk_keys;
            float *scores = (float *)malloc((size_t)n_tot * sizeof(float));
            for (uint32_t hq = 0; hq < NH; hq++) {
                uint32_t hk = hq / ratio;
                const float *qv = q + ((size_t)t * NH + hq) * HD;
                float mx = -INFINITY;
                for (uint32_t idx = 0; idx < n_ctx_keys; idx++) {
                    int32_t kp = min_k + (int32_t)idx;
                    uint32_t slot = (uint32_t)kp & (WIN - 1u);
                    const uint16_t *kr = st->rk[l] + ((size_t)hk * WIN + slot) * HD;
                    double dot = 0.0;
                    for (uint32_t d = 0; d < HD; d++) dot += (double)qv[d] * (double)bf16_to_f32(kr[d]);
                    float sc = (float)dot * scale;
                    scores[idx] = sc;
                    if (sc > mx) mx = sc;
                }
                for (uint32_t j = 0; j < n_blk_keys; j++) {
                    const float *kr = kb + ((size_t)j * NKV + hk) * HD;
                    double dot = 0.0;
                    for (uint32_t d = 0; d < HD; d++) dot += (double)qv[d] * (double)kr[d];
                    float sc = (float)dot * scale;
                    scores[n_ctx_keys + j] = sc;
                    if (sc > mx) mx = sc;
                }
                double sum_e = 0.0;
                for (uint32_t i = 0; i < n_tot; i++) {
                    scores[i] = expf(scores[i] - mx);
                    sum_e += (double)scores[i];
                }
                float inv_l = sum_e > 0.0 ? (float)(1.0 / sum_e) : 0.0f;
                float *ao = att + ((size_t)t * NH + hq) * HD;
                memset(ao, 0, HD * sizeof(float));
                for (uint32_t idx = 0; idx < n_ctx_keys; idx++) {
                    int32_t kp = min_k + (int32_t)idx;
                    uint32_t slot = (uint32_t)kp & (WIN - 1u);
                    const uint16_t *vr = st->rv[l] + ((size_t)hk * WIN + slot) * HD;
                    float wgt = scores[idx] * inv_l;
                    for (uint32_t d = 0; d < HD; d++) ao[d] += wgt * bf16_to_f32(vr[d]);
                }
                for (uint32_t j = 0; j < n_blk_keys; j++) {
                    const float *vr = vb + ((size_t)j * NKV + hk) * HD;
                    float wgt = scores[n_ctx_keys + j] * inv_l;
                    for (uint32_t d = 0; d < HD; d++) ao[d] += wgt * vr[d];
                }
            }
            free(scores);
        }

        /* O proj + side 1 gconv + residual + ln2 */
        cpu_linear_bf16_x_f32(lw->o, att, B, H, Qdim, proj);
        for (uint32_t t = 0; t < B; t++) {
            for (uint32_t c = 0; c < H; c++) {
                uint32_t g = c / GS;
                float v = (bf16_to_f32(lw->abase[2u * H + c]) + dyn[(size_t)t * DYN + 2u * GRP + g]) * proj[(size_t)t * H + c];
                if (t > 0) {
                    v += (bf16_to_f32(lw->abase[3u * H + c]) + dyn[(size_t)t * DYN + 3u * GRP + g]) * proj[(size_t)(t - 1u) * H + c];
                }
                h[(size_t)t * H + c] += v;
            }
            cpu_rmsnorm(h + (size_t)t * H, lw->ln2, H, m->cfg.rms_norm_eps, x1 + (size_t)t * H);
        }

        /* MLP gconv side 0 + SwiGLU + Down */
        cpu_linear_bf16_x_f32(lw->mkp, x1, B, DYN, H, dyn);
        for (uint32_t t = 0; t < B; t++) {
            for (uint32_t c = 0; c < H; c++) {
                uint32_t g = c / GS;
                float v = (bf16_to_f32(lw->mbase[c]) + dyn[(size_t)t * DYN + g]) * x1[(size_t)t * H + c];
                if (t > 0) {
                    v += (bf16_to_f32(lw->mbase[H + c]) + dyn[(size_t)t * DYN + GRP + g]) * x1[(size_t)(t - 1u) * H + c];
                }
                xin[(size_t)t * H + c] = v;
            }
        }
        cpu_linear_bf16_x_f32(lw->gate, xin, B, I, H, gt);
        cpu_linear_bf16_x_f32(lw->up, xin, B, I, H, up);
        for (size_t i = 0; i < (size_t)B * I; i++) {
            float gv = gt[i];
            act[i] = (gv / (1.0f + expf(-gv))) * up[i];
        }
        cpu_linear_bf16_x_f32(lw->down, act, B, H, I, proj);

        /* MLP side 1 gconv + residual + next norm */
        const bool is_final = (l + 1u == m->cfg.num_layers);
        const uint16_t *next_ln = is_final ? m->final_norm : m->layers[l + 1u].ln1;
        for (uint32_t t = 0; t < B; t++) {
            for (uint32_t c = 0; c < H; c++) {
                uint32_t g = c / GS;
                float v = (bf16_to_f32(lw->mbase[2u * H + c]) + dyn[(size_t)t * DYN + 2u * GRP + g]) * proj[(size_t)t * H + c];
                if (t > 0) {
                    v += (bf16_to_f32(lw->mbase[3u * H + c]) + dyn[(size_t)t * DYN + 3u * GRP + g]) * proj[(size_t)(t - 1u) * H + c];
                }
                h[(size_t)t * H + c] += v;
            }
            if (!is_final) {
                cpu_rmsnorm(h + (size_t)t * H, next_ln, H, m->cfg.rms_norm_eps, x1 + (size_t)t * H);
            } else if (t > 0u) {
                cpu_rmsnorm(h + (size_t)t * H, next_ln, H, m->cfg.rms_norm_eps, hf_out + (size_t)(t - 1u) * H);
            }
        }
    }

    free(up); free(gt); free(act); free(proj); free(att);
    free(vb); free(kb); free(q); free(qkv); free(dyn);
    free(xin); free(x1); free(h);
}

void ds4_dflash2_cpu_select(
        const ds4_dflash2_model *m,
        const float *hf,
        const float *logits,
        const uint32_t *suppress_bits,
        uint32_t suppress_words,
        uint32_t V,
        int32_t prev_tok,
        int32_t *out_toks) {
    if (!m || !hf || !logits || !out_toks) return;
    const uint32_t nd = m->cfg.n_draft;
    const uint32_t H = m->cfg.hidden_size;
    const uint32_t RK = m->cfg.selector_rank;
    const uint32_t TK = m->cfg.selector_top_k;
    const float mul = m->cfg.output_multiplier;

    float *hp = (float *)malloc((size_t)nd * RK * sizeof(float));
    float *top_v = (float *)malloc((size_t)nd * TK * sizeof(float));
    int32_t *top_i = (int32_t *)malloc((size_t)nd * TK * sizeof(int32_t));
    cpu_linear_bf16_x_f32(m->sel_hp, hf, nd, RK, H, hp);

    for (uint32_t j = 0; j < nd; j++) {
        float *tv = top_v + (size_t)j * TK;
        int32_t *ti = top_i + (size_t)j * TK;
        for (uint32_t t = 0; t < TK; t++) {
            tv[t] = -INFINITY;
            ti[t] = 0x7fffffff;
        }
        const float *row = logits + (size_t)j * V;
        for (uint32_t v = 0; v < V; v++) {
            uint32_t word = v >> 5;
            if (suppress_bits && word < suppress_words && ((suppress_bits[word] >> (v & 31u)) & 1u) != 0u) {
                continue;
            }
            float val = row[v] * mul;
            if (!isfinite(val)) continue;
            uint32_t pos = TK;
            while (pos > 0u) {
                float prev_v = tv[pos - 1u];
                int32_t prev_i = ti[pos - 1u];
                if (val > prev_v || (val == prev_v && (int32_t)v < prev_i)) {
                    pos--;
                } else {
                    break;
                }
            }
            if (pos < TK) {
                for (uint32_t s = TK - 1u; s > pos; s--) {
                    tv[s] = tv[s - 1u];
                    ti[s] = ti[s - 1u];
                }
                tv[pos] = val;
                ti[pos] = (int32_t)v;
            }
        }
    }

    float *a = (float *)malloc((size_t)RK * sizeof(float));
    const int32_t v_cb = (int32_t)(m->cfg.vocab_size < V ? m->cfg.vocab_size : V);
    int32_t cur = prev_tok;
    for (uint32_t j = 0; j < nd; j++) {
        const float *hj = hp + (size_t)j * RK;
        if (cur >= 0 && cur < v_cb) {
            const uint16_t *pr = m->sel_pred + (size_t)cur * RK;
            for (uint32_t r = 0; r < RK; r++) a[r] = bf16_to_f32(pr[r]) * hj[r];
        } else {
            memset(a, 0, (size_t)RK * sizeof(float));
        }
        float bv = -INFINITY;
        int32_t chosen = 0;
        bool have = false;
        for (uint32_t c = 0; c < TK; c++) {
            int32_t cand = top_i[(size_t)j * TK + c];
            float tval = top_v[(size_t)j * TK + c];
            if (cand < 0 || cand >= v_cb || !isfinite(tval)) continue;
            const uint16_t *sr = m->sel_succ + (size_t)cand * RK;
            float sm = 0.0f;
            for (uint32_t r = 0; r < RK; r++) sm += a[r] * bf16_to_f32(sr[r]);
            float sc = tval + sm;
            if (!have || sc > bv) {
                bv = sc;
                chosen = cand;
                have = true;
            }
        }
        out_toks[j] = chosen;
        cur = chosen;
    }

    free(a);
    free(top_i);
    free(top_v);
    free(hp);
}

void ds4_dflash2_lookup_init(ds4_dflash2_lookup *lk) {
    if (!lk) return;
    memset(lk, 0, sizeof(*lk));
    lk->max_ngram = 6u;
    lk->min_ngram = 3u;
    lk->max_draft = DS4_DFLASH2_NUM_DRAFT;
}

void ds4_dflash2_lookup_reset(ds4_dflash2_lookup *lk) {
    if (!lk) return;
    lk->miss_streak = 0u;
    lk->cooldown_left = 0u;
}

uint32_t ds4_dflash2_lookup_propose(
        ds4_dflash2_lookup *lk,
        const int *history,
        size_t history_len,
        int cur_token,
        int eos_token,
        bool ignore_eos,
        int *out_drafts,
        uint32_t out_cap) {
    if (!history || !out_drafts || out_cap == 0u) return 0u;
    const char *no_lookup = getenv("DS4_DFLASH2_NO_LOOKUP");
    if (no_lookup && no_lookup[0] && no_lookup[0] != '0') return 0u;
    if (lk && lk->cooldown_left > 0u) {
        lk->cooldown_left--;
        return 0u;
    }

    const uint32_t min_n = (lk && lk->min_ngram >= 2u) ? lk->min_ngram : 3u;
    uint32_t max_n = (lk && lk->max_ngram >= min_n) ? lk->max_ngram : 6u;
    uint32_t cap = (lk && lk->max_draft > 0u && lk->max_draft < out_cap) ? lk->max_draft : out_cap;
    if (history_len + 1u < min_n) return 0u;
    if ((size_t)max_n > history_len) max_n = (uint32_t)history_len;

    const size_t max_window = 32768u;
    const size_t scan_lo = (history_len > max_window) ? (history_len - max_window) : 0u;

    for (uint32_t n = max_n; n >= min_n; n--) {
        const size_t prefix = (size_t)n - 1u;
        const size_t pat_start = history_len - prefix;
        if (history_len < (size_t)n + 1u) continue;
        const size_t search_hi = history_len - (size_t)n - 1u;
        if (search_hi < scan_lo) continue;
        for (size_t i = search_hi + 1u; i-- > scan_lo; ) {
            if (history[i + prefix] != cur_token) continue;
            if (prefix > 0u && memcmp(history + i, history + pat_start, prefix * sizeof(int)) != 0) {
                continue;
            }
            const size_t cont_pos = i + (size_t)n;
            const size_t avail = history_len - cont_pos;
            uint32_t take = avail < (size_t)cap ? (uint32_t)avail : cap;
            uint32_t emitted = 0u;
            for (uint32_t k = 0u; k < take; k++) {
                const int tok = history[cont_pos + k];
                out_drafts[emitted++] = tok;
                if (!ignore_eos && tok == eos_token) break;
            }
            if (emitted > 0u) {
                if (lk) {
                    lk->lookup_hits++;
                    lk->lookup_drafted += emitted;
                }
                return emitted;
            }
            break;
        }
    }
    return 0u;
}

void ds4_dflash2_lookup_note_result(ds4_dflash2_lookup *lk, uint32_t accepted_drafts) {
    if (!lk) return;
    if (accepted_drafts > 0u) {
        lk->miss_streak = 0u;
        lk->cooldown_left = 0u;
        lk->lookup_accepted += accepted_drafts;
    } else {
        lk->miss_streak++;
        if (lk->miss_streak >= 2u) {
            lk->cooldown_left = (lk->miss_streak >= 4u) ? 8u : 4u;
        }
    }
}
