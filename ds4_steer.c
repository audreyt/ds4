#include "ds4_steer.h"

#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void steer_set_err(char *err, size_t err_cap, const char *fmt, ...) {
    if (!err || err_cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, err_cap, fmt, ap);
    va_end(ap);
}

static bool ascii_ieq(const char *a, const char *b) {
    while (*a && *b) {
        if (tolower((unsigned char)*a) != tolower((unsigned char)*b)) return false;
        a++;
        b++;
    }
    return *a == '\0' && *b == '\0';
}

static bool ends_with_ci(const char *s, const char *suffix) {
    size_t sl = strlen(s);
    size_t fl = strlen(suffix);
    if (sl < fl) return false;
    return ascii_ieq(s + sl - fl, suffix);
}

static bool parse_finite_float_str(const char *s, float *out) {
    if (!s || !s[0]) return false;
    errno = 0;
    char *end = NULL;
    double v = strtod(s, &end);
    if (errno == ERANGE || end == s || !end || *end != '\0') return false;
    if (!isfinite(v)) return false;
    float f = (float)v;
    if (!isfinite(f)) return false;
    *out = f;
    return true;
}

static bool parse_bool01_str(const char *s, int *out) {
    if (!s || !s[0]) return false;
    if (strcmp(s, "1") == 0 || ascii_ieq(s, "true") || ascii_ieq(s, "yes") || ascii_ieq(s, "on")) {
        *out = 1;
        return true;
    }
    if (strcmp(s, "0") == 0 || ascii_ieq(s, "false") || ascii_ieq(s, "no") || ascii_ieq(s, "off")) {
        *out = 0;
        return true;
    }
    return false;
}

bool ds4_steer_parse_spec(
        const char          *raw,
        char                *path_out,
        size_t               path_cap,
        ds4_steer_spec_opts *opts_out,
        char                *err,
        size_t               err_cap) {
    if (err && err_cap > 0) err[0] = '\0';
    if (!raw || !raw[0]) {
        steer_set_err(err, err_cap, "empty --steer specification");
        return false;
    }
    if (!path_out || path_cap == 0 || !opts_out) {
        steer_set_err(err, err_cap, "invalid arguments to ds4_steer_parse_spec");
        return false;
    }

    memset(opts_out, 0, sizeof(*opts_out));
    opts_out->scale = 1.0f;
    opts_out->attn = 1.0f;
    opts_out->ffn = 1.0f;
    opts_out->alpha = 1.0f;
    opts_out->tau_shift = 0.0f;
    opts_out->norm_mode = -1;

    const char *last_colon = strrchr(raw, ':');
    bool has_opts = false;
    if (last_colon) {
        size_t colon_pos = (size_t)(last_colon - raw);
        bool win_drive = (colon_pos == 1 &&
                          isalpha((unsigned char)raw[0]) != 0 &&
                          (raw[2] == '\0' || raw[2] == '/' || raw[2] == '\\'));
        if (!win_drive) {
            has_opts = true;
            if (colon_pos == 0) {
                steer_set_err(err, err_cap, "missing file path in --steer spec: %s", raw);
                return false;
            }
            if (colon_pos >= path_cap) {
                steer_set_err(err, err_cap, "steer path exceeds %zu bytes", path_cap);
                return false;
            }
            memcpy(path_out, raw, colon_pos);
            path_out[colon_pos] = '\0';

            const char *opts = last_colon + 1;
            if (!opts[0]) {
                steer_set_err(err, err_cap, "trailing ':' without options in --steer spec: %s", raw);
                return false;
            }
            const char *cur = opts;
            for (;;) {
                const char *comma = strchr(cur, ',');
                size_t len = comma ? (size_t)(comma - cur) : strlen(cur);
                if (len == 0) {
                    steer_set_err(err, err_cap, "empty clause in --steer options: %s", raw);
                    return false;
                }
                char clause[256];
                if (len >= sizeof(clause)) {
                    steer_set_err(err, err_cap, "--steer option clause too long");
                    return false;
                }
                memcpy(clause, cur, len);
                clause[len] = '\0';

                char *eq = strchr(clause, '=');
                if (!eq || eq == clause || eq[1] == '\0') {
                    steer_set_err(err, err_cap, "invalid --steer option '%s' (expected key=value)", clause);
                    return false;
                }
                *eq = '\0';
                const char *key = clause;
                const char *val = eq + 1;

                if (ascii_ieq(key, "scale")) {
                    if (!parse_finite_float_str(val, &opts_out->scale)) {
                        steer_set_err(err, err_cap, "invalid float for scale: %s", val);
                        return false;
                    }
                } else if (ascii_ieq(key, "attn")) {
                    if (!parse_finite_float_str(val, &opts_out->attn)) {
                        steer_set_err(err, err_cap, "invalid float for attn: %s", val);
                        return false;
                    }
                    opts_out->has_attn = true;
                } else if (ascii_ieq(key, "ffn")) {
                    if (!parse_finite_float_str(val, &opts_out->ffn)) {
                        steer_set_err(err, err_cap, "invalid float for ffn: %s", val);
                        return false;
                    }
                    opts_out->has_ffn = true;
                } else if (ascii_ieq(key, "norm")) {
                    int bval = 0;
                    if (!parse_bool01_str(val, &bval)) {
                        steer_set_err(err, err_cap, "invalid norm flag '%s' (expected 0 or 1)", val);
                        return false;
                    }
                    opts_out->has_norm = true;
                    opts_out->norm_mode = bval;
                } else if (ascii_ieq(key, "alpha")) {
                    if (!parse_finite_float_str(val, &opts_out->alpha)) {
                        steer_set_err(err, err_cap, "invalid float for alpha: %s", val);
                        return false;
                    }
                    opts_out->has_alpha = true;
                } else if (ascii_ieq(key, "tau_shift")) {
                    if (!parse_finite_float_str(val, &opts_out->tau_shift)) {
                        steer_set_err(err, err_cap, "invalid float for tau_shift: %s", val);
                        return false;
                    }
                    opts_out->has_tau_shift = true;
                } else {
                    steer_set_err(err, err_cap,
                                  "unknown --steer option key '%s' (expected scale, attn, ffn, norm, alpha, tau_shift)",
                                  key);
                    return false;
                }

                if (!comma) break;
                cur = comma + 1;
            }
        }
    }
    if (!has_opts) {
        size_t plen = strlen(raw);
        if (plen >= path_cap) {
            steer_set_err(err, err_cap, "steer path exceeds %zu bytes", path_cap);
            return false;
        }
        memcpy(path_out, raw, plen + 1);
    }
    return true;
}

static bool read_entire_file(
        const char *path,
        uint8_t   **buf_out,
        size_t     *size_out,
        char       *err,
        size_t      err_cap) {
    *buf_out = NULL;
    *size_out = 0;
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        steer_set_err(err, err_cap, "cannot open steer file '%s': %s", path, strerror(errno));
        return false;
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        steer_set_err(err, err_cap, "cannot seek steer file '%s': %s", path, strerror(errno));
        fclose(fp);
        return false;
    }
    long fsz = ftell(fp);
    if (fsz < 0 || fseek(fp, 0, SEEK_SET) != 0) {
        steer_set_err(err, err_cap, "cannot determine size of steer file '%s'", path);
        fclose(fp);
        return false;
    }
    size_t sz = (size_t)fsz;
    if (sz == 0 || sz > (size_t)(512u * 1024u * 1024u)) {
        steer_set_err(err, err_cap, "invalid size (%zu bytes) for steer file '%s'", sz, path);
        fclose(fp);
        return false;
    }
    uint8_t *buf = (uint8_t *)malloc(sz);
    if (!buf) {
        steer_set_err(err, err_cap, "out of memory reading '%s'", path);
        fclose(fp);
        return false;
    }
    if (fread(buf, 1, sz, fp) != sz) {
        steer_set_err(err, err_cap, "short read on steer file '%s'", path);
        free(buf);
        fclose(fp);
        return false;
    }
    fclose(fp);
    *buf_out = buf;
    *size_out = sz;
    return true;
}

static bool looks_like_safetensors_buf(const uint8_t *buf, size_t sz) {
    if (sz < 10) return false;
    uint64_t hdr_len = 0;
    memcpy(&hdr_len, buf, sizeof(uint64_t));
    if (hdr_len == 0 || hdr_len > 64ull * 1024ull * 1024ull || 8ull + hdr_len > (uint64_t)sz) return false;
    for (size_t i = 8; i < 8u + (size_t)hdr_len; i++) {
        uint8_t c = buf[i];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') continue;
        return c == '{';
    }
    return false;
}

static float f16_to_f32_steer(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    union { uint32_t u; float f; } v;
    if (exp == 0) {
        if (mant == 0) {
            v.u = sign;
            return v.f;
        }
        exp = 127u - 15u + 1u;
        while ((mant & 0x400u) == 0u) {
            mant <<= 1;
            exp--;
        }
        mant &= 0x3ffu;
        v.u = sign | (exp << 23) | (mant << 13);
        return v.f;
    }
    if (exp == 31u) {
        v.u = sign | 0x7f800000u | (mant << 13);
        return v.f;
    }
    v.u = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
    return v.f;
}

static float bf16_to_f32_steer(uint16_t b) {
    union { uint32_t u; float f; } v;
    v.u = (uint32_t)b << 16;
    return v.f;
}

/* ---- Minimal self-contained safetensors JSON header parser -------------- */

typedef struct {
    const char *p;
    const char *end;
} json_cur;

static void json_skip_ws(json_cur *c) {
    while (c->p < c->end) {
        char ch = *c->p;
        if (ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r') c->p++;
        else break;
    }
}

static bool json_parse_string_buf(json_cur *c, char *out, size_t cap) {
    json_skip_ws(c);
    if (c->p >= c->end || *c->p != '"') return false;
    c->p++;
    size_t len = 0;
    while (c->p < c->end) {
        unsigned char ch = (unsigned char)*c->p++;
        if (ch == '"') {
            if (out && cap > 0) out[len < cap ? len : cap - 1] = '\0';
            return true;
        }
        if (ch < 0x20u) return false;
        if (ch == '\\') {
            if (c->p >= c->end) return false;
            char esc = *c->p++;
            switch (esc) {
            case '"': ch = '"'; break;
            case '\\': ch = '\\'; break;
            case '/': ch = '/'; break;
            case 'b': ch = '\b'; break;
            case 'f': ch = '\f'; break;
            case 'n': ch = '\n'; break;
            case 'r': ch = '\r'; break;
            case 't': ch = '\t'; break;
            case 'u': {
                if (c->end - c->p < 4) return false;
                uint32_t cp = 0;
                for (int i = 0; i < 4; i++) {
                    char h = c->p[i];
                    cp <<= 4;
                    if (h >= '0' && h <= '9') cp |= (uint32_t)(h - '0');
                    else if (h >= 'a' && h <= 'f') cp |= (uint32_t)(h - 'a' + 10);
                    else if (h >= 'A' && h <= 'F') cp |= (uint32_t)(h - 'A' + 10);
                    else return false;
                }
                c->p += 4;
                if (out && cap > 0) {
                    if (cp < 0x80u) {
                        if (len + 1 < cap) out[len++] = (char)cp;
                    } else if (cp < 0x800u) {
                        if (len + 2 < cap) {
                            out[len++] = (char)(0xc0u | (cp >> 6));
                            out[len++] = (char)(0x80u | (cp & 0x3fu));
                        }
                    } else {
                        if (len + 3 < cap) {
                            out[len++] = (char)(0xe0u | (cp >> 12));
                            out[len++] = (char)(0x80u | ((cp >> 6) & 0x3fu));
                            out[len++] = (char)(0x80u | (cp & 0x3fu));
                        }
                    }
                }
                continue;
            }
            default:
                return false;
            }
        }
        if (out && cap > 0 && len + 1 < cap) {
            out[len++] = (char)ch;
        }
    }
    return false;
}

static bool json_parse_int64(json_cur *c, int64_t *out) {
    json_skip_ws(c);
    if (c->p >= c->end) return false;
    bool neg = false;
    if (*c->p == '-') {
        neg = true;
        c->p++;
    }
    if (c->p >= c->end || !isdigit((unsigned char)*c->p)) return false;
    uint64_t v = 0;
    while (c->p < c->end && isdigit((unsigned char)*c->p)) {
        uint64_t d = (uint64_t)(*c->p - '0');
        if (v > (UINT64_MAX - d) / 10u) return false;
        v = v * 10u + d;
        c->p++;
    }
    if (c->p < c->end && (*c->p == '.' || *c->p == 'e' || *c->p == 'E')) return false;
    if (neg) {
        if (v > (uint64_t)INT64_MAX + 1u) return false;
        *out = -(int64_t)v;
    } else {
        if (v > (uint64_t)INT64_MAX) return false;
        *out = (int64_t)v;
    }
    return true;
}

static bool json_skip_value(json_cur *c) {
    json_skip_ws(c);
    if (c->p >= c->end) return false;
    char ch = *c->p;
    if (ch == '"') {
        return json_parse_string_buf(c, NULL, 0);
    }
    if (ch == '{') {
        c->p++;
        json_skip_ws(c);
        if (c->p < c->end && *c->p == '}') {
            c->p++;
            return true;
        }
        for (;;) {
            if (!json_parse_string_buf(c, NULL, 0)) return false;
            json_skip_ws(c);
            if (c->p >= c->end || *c->p != ':') return false;
            c->p++;
            if (!json_skip_value(c)) return false;
            json_skip_ws(c);
            if (c->p >= c->end) return false;
            if (*c->p == ',') { c->p++; continue; }
            if (*c->p == '}') { c->p++; return true; }
            return false;
        }
    }
    if (ch == '[') {
        c->p++;
        json_skip_ws(c);
        if (c->p < c->end && *c->p == ']') {
            c->p++;
            return true;
        }
        for (;;) {
            if (!json_skip_value(c)) return false;
            json_skip_ws(c);
            if (c->p >= c->end) return false;
            if (*c->p == ',') { c->p++; continue; }
            if (*c->p == ']') { c->p++; return true; }
            return false;
        }
    }
    if (c->end - c->p >= 4 && memcmp(c->p, "true", 4) == 0) { c->p += 4; return true; }
    if (c->end - c->p >= 5 && memcmp(c->p, "false", 5) == 0) { c->p += 5; return true; }
    if (c->end - c->p >= 4 && memcmp(c->p, "null", 4) == 0) { c->p += 4; return true; }
    if (ch == '-' || isdigit((unsigned char)ch)) {
        if (*c->p == '-') c->p++;
        if (c->p >= c->end || !isdigit((unsigned char)*c->p)) return false;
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
        return true;
    }
    return false;
}

typedef enum {
    ST_DTYPE_NONE = 0,
    ST_DTYPE_F32,
    ST_DTYPE_F16,
    ST_DTYPE_BF16
} st_dtype;

typedef struct {
    char     name[64];
    st_dtype dtype;
    int      ndim;
    int64_t  shape[4];
    uint64_t off_start;
    uint64_t off_end;
} st_tensor_info;

typedef struct {
    char           format[32];
    char           site[32];
    int64_t        hidden_size;
    int64_t        num_layers;
    int            preserve_norm; /* -1 unset, 0 false, 1 true */
    st_tensor_info *tensors;
    int             n_tensors;
    int             cap_tensors;
} st_header;

static void st_header_free(st_header *h) {
    if (!h) return;
    free(h->tensors);
    memset(h, 0, sizeof(*h));
}

static bool st_parse_metadata(json_cur *c, st_header *h, char *err, size_t err_cap) {
    json_skip_ws(c);
    if (c->p >= c->end || *c->p != '{') {
        steer_set_err(err, err_cap, "__metadata__ is not a JSON object");
        return false;
    }
    c->p++;
    json_skip_ws(c);
    if (c->p < c->end && *c->p == '}') {
        c->p++;
        return true;
    }
    for (;;) {
        char key[64];
        if (!json_parse_string_buf(c, key, sizeof(key))) {
            steer_set_err(err, err_cap, "invalid key in __metadata__");
            return false;
        }
        json_skip_ws(c);
        if (c->p >= c->end || *c->p != ':') return false;
        c->p++;
        json_skip_ws(c);

        if (strcmp(key, "format") == 0) {
            if (!json_parse_string_buf(c, h->format, sizeof(h->format))) return false;
        } else if (strcmp(key, "site") == 0) {
            if (!json_parse_string_buf(c, h->site, sizeof(h->site))) return false;
        } else if (strcmp(key, "hidden_size") == 0 || strcmp(key, "num_layers") == 0) {
            int64_t iv = -1;
            if (c->p < c->end && *c->p == '"') {
                char buf[64];
                if (!json_parse_string_buf(c, buf, sizeof(buf))) return false;
                char *end = NULL;
                iv = strtoll(buf, &end, 10);
                if (!buf[0] || !end || *end != '\0') return false;
            } else {
                if (!json_parse_int64(c, &iv)) return false;
            }
            if (iv <= 0) return false;
            if (strcmp(key, "hidden_size") == 0) h->hidden_size = iv;
            else h->num_layers = iv;
        } else if (strcmp(key, "preserve_norm") == 0) {
            if (c->p < c->end && *c->p == '"') {
                char buf[32];
                int bv = 0;
                if (!json_parse_string_buf(c, buf, sizeof(buf)) || !parse_bool01_str(buf, &bv)) {
                    steer_set_err(err, err_cap, "invalid preserve_norm string in __metadata__");
                    return false;
                }
                h->preserve_norm = bv;
            } else if (c->end - c->p >= 4 && memcmp(c->p, "true", 4) == 0) {
                c->p += 4;
                h->preserve_norm = 1;
            } else if (c->end - c->p >= 5 && memcmp(c->p, "false", 5) == 0) {
                c->p += 5;
                h->preserve_norm = 0;
            } else {
                int64_t iv = 0;
                if (!json_parse_int64(c, &iv)) return false;
                h->preserve_norm = (iv != 0) ? 1 : 0;
            }
        } else {
            if (!json_skip_value(c)) return false;
        }

        json_skip_ws(c);
        if (c->p >= c->end) return false;
        if (*c->p == ',') { c->p++; continue; }
        if (*c->p == '}') { c->p++; return true; }
        return false;
    }
}

static bool st_parse_tensor_entry(
        json_cur       *c,
        const char     *name,
        st_tensor_info *info,
        char           *err,
        size_t          err_cap) {
    memset(info, 0, sizeof(*info));
    snprintf(info->name, sizeof(info->name), "%s", name);
    bool have_dtype = false, have_shape = false, have_offsets = false;

    json_skip_ws(c);
    if (c->p >= c->end || *c->p != '{') return false;
    c->p++;
    json_skip_ws(c);
    if (c->p < c->end && *c->p == '}') { c->p++; return false; }

    for (;;) {
        char key[32];
        if (!json_parse_string_buf(c, key, sizeof(key))) return false;
        json_skip_ws(c);
        if (c->p >= c->end || *c->p != ':') return false;
        c->p++;
        json_skip_ws(c);

        if (strcmp(key, "dtype") == 0) {
            char dt[16];
            if (!json_parse_string_buf(c, dt, sizeof(dt))) return false;
            if (strcmp(dt, "F32") == 0) info->dtype = ST_DTYPE_F32;
            else if (strcmp(dt, "F16") == 0) info->dtype = ST_DTYPE_F16;
            else if (strcmp(dt, "BF16") == 0) info->dtype = ST_DTYPE_BF16;
            else {
                steer_set_err(err, err_cap, "unsupported dtype '%s' for tensor '%s'", dt, name);
                return false;
            }
            have_dtype = true;
        } else if (strcmp(key, "shape") == 0) {
            if (c->p >= c->end || *c->p != '[') return false;
            c->p++;
            json_skip_ws(c);
            info->ndim = 0;
            if (c->p < c->end && *c->p != ']') {
                for (;;) {
                    int64_t dim = 0;
                    if (!json_parse_int64(c, &dim) || dim <= 0 || info->ndim >= 4) return false;
                    info->shape[info->ndim++] = dim;
                    json_skip_ws(c);
                    if (c->p >= c->end) return false;
                    if (*c->p == ',') { c->p++; continue; }
                    if (*c->p == ']') break;
                    return false;
                }
            }
            if (c->p >= c->end || *c->p != ']') return false;
            c->p++;
            have_shape = true;
        } else if (strcmp(key, "data_offsets") == 0) {
            if (c->p >= c->end || *c->p != '[') return false;
            c->p++;
            int64_t s0 = -1, s1 = -1;
            if (!json_parse_int64(c, &s0) || s0 < 0) return false;
            json_skip_ws(c);
            if (c->p >= c->end || *c->p != ',') return false;
            c->p++;
            if (!json_parse_int64(c, &s1) || s1 < s0) return false;
            json_skip_ws(c);
            if (c->p >= c->end || *c->p != ']') return false;
            c->p++;
            info->off_start = (uint64_t)s0;
            info->off_end = (uint64_t)s1;
            have_offsets = true;
        } else {
            if (!json_skip_value(c)) return false;
        }

        json_skip_ws(c);
        if (c->p >= c->end) return false;
        if (*c->p == ',') { c->p++; continue; }
        if (*c->p == '}') { c->p++; break; }
        return false;
    }

    if (!have_dtype || !have_shape || !have_offsets) {
        steer_set_err(err, err_cap, "incomplete tensor entry '%s'", name);
        return false;
    }
    return true;
}

static bool st_parse_header(
        const char *json_str,
        size_t      json_len,
        st_header  *h,
        char       *err,
        size_t      err_cap) {
    memset(h, 0, sizeof(*h));
    h->preserve_norm = -1;
    h->hidden_size = -1;
    h->num_layers = -1;

    json_cur c = { json_str, json_str + json_len };
    json_skip_ws(&c);
    if (c.p >= c.end || *c.p != '{') {
        steer_set_err(err, err_cap, "safetensors header is not a JSON object");
        return false;
    }
    c.p++;
    json_skip_ws(&c);
    if (c.p < c.end && *c.p == '}') {
        steer_set_err(err, err_cap, "empty safetensors header");
        return false;
    }
    bool have_meta = false;
    for (;;) {
        char key[64];
        if (!json_parse_string_buf(&c, key, sizeof(key))) {
            steer_set_err(err, err_cap, "invalid top-level key in safetensors JSON");
            st_header_free(h);
            return false;
        }
        json_skip_ws(&c);
        if (c.p >= c.end || *c.p != ':') {
            steer_set_err(err, err_cap, "expected ':' after key '%s'", key);
            st_header_free(h);
            return false;
        }
        c.p++;
        if (strcmp(key, "__metadata__") == 0) {
            have_meta = true;
            if (!st_parse_metadata(&c, h, err, err_cap)) {
                st_header_free(h);
                return false;
            }
        } else {
            st_tensor_info ti;
            if (!st_parse_tensor_entry(&c, key, &ti, err, err_cap)) {
                if (err && err[0] == '\0') {
                    steer_set_err(err, err_cap, "malformed tensor entry '%s'", key);
                }
                st_header_free(h);
                return false;
            }
            if (h->n_tensors == h->cap_tensors) {
                int new_cap = h->cap_tensors ? h->cap_tensors * 2 : 16;
                st_tensor_info *grown = (st_tensor_info *)realloc(
                    h->tensors, (size_t)new_cap * sizeof(st_tensor_info));
                if (!grown) {
                    st_header_free(h);
                    return false;
                }
                h->tensors = grown;
                h->cap_tensors = new_cap;
            }
            h->tensors[h->n_tensors++] = ti;
        }
        json_skip_ws(&c);
        if (c.p >= c.end) {
            steer_set_err(err, err_cap, "unterminated safetensors JSON object");
            st_header_free(h);
            return false;
        }
        if (*c.p == ',') { c.p++; continue; }
        if (*c.p == '}') { c.p++; break; }
        steer_set_err(err, err_cap, "syntax error in safetensors JSON object");
        st_header_free(h);
        return false;
    }
    json_skip_ws(&c);
    if (c.p != c.end) {
        steer_set_err(err, err_cap, "trailing data after safetensors JSON object");
        st_header_free(h);
        return false;
    }
    if (!have_meta) {
        steer_set_err(err, err_cap, "missing __metadata__ in safetensors header");
        st_header_free(h);
        return false;
    }
    return true;
}

static const st_tensor_info *st_find_tensor(const st_header *h, const char *name) {
    for (int i = 0; i < h->n_tensors; i++) {
        if (strcmp(h->tensors[i].name, name) == 0) return &h->tensors[i];
    }
    return NULL;
}

static bool st_read_tensor_f32(
        const st_tensor_info *ti,
        const uint8_t        *blob,
        size_t                blob_sz,
        float               **data_out,
        size_t               *count_out,
        char                 *err,
        size_t                err_cap) {
    *data_out = NULL;
    *count_out = 0;
    if (!ti || ti->ndim <= 0) {
        steer_set_err(err, err_cap, "invalid tensor descriptor");
        return false;
    }
    uint64_t elems = 1;
    for (int i = 0; i < ti->ndim; i++) {
        if (ti->shape[i] <= 0) return false;
        if (elems > UINT64_MAX / (uint64_t)ti->shape[i]) {
            steer_set_err(err, err_cap, "tensor '%s' element count overflow", ti->name);
            return false;
        }
        elems *= (uint64_t)ti->shape[i];
    }
    uint64_t elem_bytes = (ti->dtype == ST_DTYPE_F32) ? 4u : 2u;
    if (elems > UINT64_MAX / elem_bytes ||
        ti->off_end < ti->off_start ||
        (ti->off_end - ti->off_start) != elems * elem_bytes ||
        ti->off_end > (uint64_t)blob_sz) {
        steer_set_err(err, err_cap, "out-of-bounds byte offsets for tensor '%s'", ti->name);
        return false;
    }
    size_t n = (size_t)elems;
    float *out = (float *)malloc(n * sizeof(float));
    if (!out) {
        steer_set_err(err, err_cap, "out of memory allocating tensor '%s'", ti->name);
        return false;
    }
    const uint8_t *src = blob + ti->off_start;
    if (ti->dtype == ST_DTYPE_F32) {
        memcpy(out, src, n * sizeof(float));
    } else if (ti->dtype == ST_DTYPE_F16) {
        for (size_t i = 0; i < n; i++) {
            uint16_t raw = (uint16_t)src[2u * i] | ((uint16_t)src[2u * i + 1u] << 8);
            out[i] = f16_to_f32_steer(raw);
        }
    } else {
        for (size_t i = 0; i < n; i++) {
            uint16_t raw = (uint16_t)src[2u * i] | ((uint16_t)src[2u * i + 1u] << 8);
            out[i] = bf16_to_f32_steer(raw);
        }
    }
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(out[i])) {
            steer_set_err(err, err_cap, "non-finite float in tensor '%s'", ti->name);
            free(out);
            return false;
        }
    }
    *data_out = out;
    *count_out = n;
    return true;
}

static bool vec_is_nonzero(const float *v, uint32_t D) {
    for (uint32_t d = 0; d < D; d++) {
        if (v[d] != 0.0f) return true;
    }
    return false;
}

typedef struct {
    bool     present;
    bool     symmetric;
    uint32_t preserve_norm;
    uint32_t K;
    float   *in_vecs;    /* [L, K, D] */
    float   *out_vecs;   /* [L, K, D] or NULL if symmetric (uses in_vecs) */
    float   *scales;     /* [L, K], already multiplied by site mult */
    uint8_t *active;     /* [L] */

    bool     cast_present;
    uint32_t M;
    float   *gate_vecs;  /* [L, M, D], unit-normalized in FP64 */
    float   *add_vecs;   /* [L, M, D] */
    float   *tau;        /* [L, M] */
    float   *cap;        /* [L, M] */
    float   *alpha;      /* [L, M], already multiplied by site mult * alpha */
    uint8_t *cast_active;/* [L] */
} loaded_site_spec;

static void loaded_site_free(loaded_site_spec *s) {
    if (!s) return;
    free(s->in_vecs);
    free(s->out_vecs);
    free(s->scales);
    free(s->active);
    free(s->gate_vecs);
    free(s->add_vecs);
    free(s->tau);
    free(s->cap);
    free(s->alpha);
    free(s->cast_active);
    memset(s, 0, sizeof(*s));
}

typedef struct {
    loaded_site_spec sites[2]; /* [ATTN, FFN] */
} loaded_spec_data;

static bool load_v1_subblock(
        const st_header *h,
        const uint8_t   *blob,
        size_t           blob_sz,
        const char      *prefix,
        uint32_t         L,
        uint32_t         D,
        float            site_mult,
        loaded_site_spec *out,
        char            *err,
        size_t           err_cap) {
    char k_in[32], k_out[32], k_sc[32];
    snprintf(k_in, sizeof(k_in), "%s_in", prefix);
    snprintf(k_out, sizeof(k_out), "%s_out", prefix);
    snprintf(k_sc, sizeof(k_sc), "%s_scale", prefix);

    const st_tensor_info *ti_in = st_find_tensor(h, k_in);
    const st_tensor_info *ti_out = st_find_tensor(h, k_out);
    const st_tensor_info *ti_sc = st_find_tensor(h, k_sc);
    if (!ti_in) {
        if (ti_out || ti_sc) {
            steer_set_err(err, err_cap, "invalid steer file: '%s'/'%s' present without '%s'",
                          k_out, k_sc, k_in);
            return false;
        }
        out->present = false;
        return true;
    }

    uint32_t K = 0;
    if (ti_in->ndim == 3 && (uint64_t)ti_in->shape[0] == L && (uint64_t)ti_in->shape[2] == D) {
        K = (uint32_t)ti_in->shape[1];
    } else if (ti_in->ndim == 2 && (uint64_t)ti_in->shape[0] == L && (uint64_t)ti_in->shape[1] == D) {
        K = 1u;
    } else {
        steer_set_err(err, err_cap, "invalid shape for '%s' (expected [%u, K, %u])", k_in, L, D);
        return false;
    }

    size_t n_in = 0;
    if (!st_read_tensor_f32(ti_in, blob, blob_sz, &out->in_vecs, &n_in, err, err_cap)) {
        return false;
    }
    out->present = true;
    out->K = K;

    if (ti_out) {
        uint32_t K_out = 0;
        if (ti_out->ndim == 3 && (uint64_t)ti_out->shape[0] == L && (uint64_t)ti_out->shape[2] == D) {
            K_out = (uint32_t)ti_out->shape[1];
        } else if (ti_out->ndim == 2 && (uint64_t)ti_out->shape[0] == L && (uint64_t)ti_out->shape[1] == D) {
            K_out = 1u;
        }
        if (K_out != K) {
            steer_set_err(err, err_cap, "shape mismatch between '%s' and '%s'", k_in, k_out);
            return false;
        }
        size_t n_out = 0;
        if (!st_read_tensor_f32(ti_out, blob, blob_sz, &out->out_vecs, &n_out, err, err_cap)) {
            return false;
        }
        out->symmetric = false;
    } else {
        out->symmetric = true;
    }

    size_t lk = (size_t)L * K;
    out->scales = (float *)malloc(lk * sizeof(float));
    if (!out->scales) return false;
    for (size_t i = 0; i < lk; i++) out->scales[i] = site_mult;

    if (ti_sc) {
        float *sc_raw = NULL;
        size_t n_sc = 0;
        if (!st_read_tensor_f32(ti_sc, blob, blob_sz, &sc_raw, &n_sc, err, err_cap)) {
            return false;
        }
        if (ti_sc->ndim == 1 && (uint64_t)ti_sc->shape[0] == L) {
            for (uint32_t l = 0; l < L; l++) {
                float sv = sc_raw[l] * site_mult;
                if (!isfinite(sv)) {
                    steer_set_err(err, err_cap, "non-finite effective scale in '%s'", k_sc);
                    free(sc_raw);
                    return false;
                }
                for (uint32_t k = 0; k < K; k++) out->scales[(size_t)l * K + k] = sv;
            }
        } else if (ti_sc->ndim == 2 && (uint64_t)ti_sc->shape[0] == L && (uint64_t)ti_sc->shape[1] == K) {
            for (size_t i = 0; i < lk; i++) {
                float sv = sc_raw[i] * site_mult;
                if (!isfinite(sv)) {
                    steer_set_err(err, err_cap, "non-finite effective scale in '%s'", k_sc);
                    free(sc_raw);
                    return false;
                }
                out->scales[i] = sv;
            }
        } else {
            steer_set_err(err, err_cap, "invalid shape for '%s' (expected [%u] or [%u, %u])",
                          k_sc, L, L, K);
            free(sc_raw);
            return false;
        }
        free(sc_raw);
    }

    out->active = (uint8_t *)calloc(L, 1);
    if (!out->active) return false;
    for (uint32_t l = 0; l < L; l++) {
        for (uint32_t k = 0; k < K; k++) {
            if (out->scales[(size_t)l * K + k] == 0.0f) continue;
            size_t off = ((size_t)l * K + k) * D;
            const float *pv = out->symmetric ? (out->in_vecs + off) : (out->out_vecs + off);
            if (vec_is_nonzero(out->in_vecs + off, D) && vec_is_nonzero(pv, D)) {
                out->active[l] = 1;
                break;
            }
        }
    }
    return true;
}

static bool load_v2_scalar_lm(
        const st_header *h,
        const uint8_t   *blob,
        size_t           blob_sz,
        const char      *name,
        uint32_t         L,
        uint32_t         M,
        float            default_val,
        float            mult,
        float            shift,
        float          **out_ptr,
        char            *err,
        size_t           err_cap) {
    size_t lm = (size_t)L * M;
    float *res = (float *)malloc(lm * sizeof(float));
    if (!res) return false;
    const st_tensor_info *ti = st_find_tensor(h, name);
    if (!ti) {
        float def_v = default_val * mult + shift;
        if (!isfinite(def_v)) {
            steer_set_err(err, err_cap, "non-finite default scalar '%s'", name);
            free(res);
            return false;
        }
        for (size_t i = 0; i < lm; i++) res[i] = def_v;
        *out_ptr = res;
        return true;
    }

    float *raw = NULL;
    size_t n_raw = 0;
    if (!st_read_tensor_f32(ti, blob, blob_sz, &raw, &n_raw, err, err_cap)) {
        free(res);
        return false;
    }
    if (ti->ndim == 1 && (uint64_t)ti->shape[0] == L) {
        for (uint32_t l = 0; l < L; l++) {
            float v = raw[l] * mult + shift;
            if (!isfinite(v)) {
                steer_set_err(err, err_cap, "non-finite float in '%s'", name);
                free(raw);
                free(res);
                return false;
            }
            for (uint32_t m = 0; m < M; m++) res[(size_t)l * M + m] = v;
        }
    } else if (ti->ndim == 2 && (uint64_t)ti->shape[0] == L && (uint64_t)ti->shape[1] == M) {
        for (size_t i = 0; i < lm; i++) {
            float v = raw[i] * mult + shift;
            if (!isfinite(v)) {
                steer_set_err(err, err_cap, "non-finite float in '%s'", name);
                free(raw);
                free(res);
                return false;
            }
            res[i] = v;
        }
    } else {
        steer_set_err(err, err_cap, "invalid shape for '%s' (expected [%u] or [%u, %u])",
                      name, L, L, M);
        free(raw);
        free(res);
        return false;
    }
    free(raw);
    *out_ptr = res;
    return true;
}

static bool load_v2_cast_subblock(
        const st_header  *h,
        const uint8_t    *blob,
        size_t            blob_sz,
        const char       *prefix,
        uint32_t          L,
        uint32_t          D,
        float             alpha_mult,
        float             tau_shift,
        loaded_site_spec *out,
        char             *err,
        size_t            err_cap) {
    char k_g[32], k_a[32], k_t[32], k_c[32], k_al[32];
    snprintf(k_g, sizeof(k_g), "%s_gate", prefix);
    snprintf(k_a, sizeof(k_a), "%s_add", prefix);
    snprintf(k_t, sizeof(k_t), "%s_tau", prefix);
    snprintf(k_c, sizeof(k_c), "%s_cap", prefix);
    snprintf(k_al, sizeof(k_al), "%s_alpha", prefix);

    const st_tensor_info *ti_g = st_find_tensor(h, k_g);
    const st_tensor_info *ti_a = st_find_tensor(h, k_a);
    if (!ti_g && !ti_a) {
        if (st_find_tensor(h, k_t) || st_find_tensor(h, k_c) || st_find_tensor(h, k_al)) {
            steer_set_err(err, err_cap, "invalid steer_v2: '%s' scalars present without '_gate'", prefix);
            return false;
        }
        out->cast_present = false;
        return true;
    }
    if (!ti_g || !ti_a) {
        steer_set_err(err, err_cap, "invalid steer_v2: both '%s' and '%s' required", k_g, k_a);
        return false;
    }

    uint32_t M = 0, Ma = 0;
    if (ti_g->ndim == 3 && (uint64_t)ti_g->shape[0] == L && (uint64_t)ti_g->shape[2] == D) M = (uint32_t)ti_g->shape[1];
    else if (ti_g->ndim == 2 && (uint64_t)ti_g->shape[0] == L && (uint64_t)ti_g->shape[1] == D) M = 1u;
    if (ti_a->ndim == 3 && (uint64_t)ti_a->shape[0] == L && (uint64_t)ti_a->shape[2] == D) Ma = (uint32_t)ti_a->shape[1];
    else if (ti_a->ndim == 2 && (uint64_t)ti_a->shape[0] == L && (uint64_t)ti_a->shape[1] == D) Ma = 1u;
    if (M == 0 || M != Ma) {
        steer_set_err(err, err_cap, "invalid or mismatched shapes for '%s' and '%s'", k_g, k_a);
        return false;
    }

    size_t n_g = 0, n_a = 0;
    if (!st_read_tensor_f32(ti_g, blob, blob_sz, &out->gate_vecs, &n_g, err, err_cap)) return false;
    if (!st_read_tensor_f32(ti_a, blob, blob_sz, &out->add_vecs, &n_a, err, err_cap)) return false;

    /* Normalize each gate vector to L2 unit length in FP64. */
    for (uint32_t l = 0; l < L; l++) {
        for (uint32_t m = 0; m < M; m++) {
            float *gptr = out->gate_vecs + ((size_t)l * M + m) * D;
            double ss = 0.0;
            for (uint32_t d = 0; d < D; d++) ss += (double)gptr[d] * (double)gptr[d];
            double norm = sqrt(ss);
            if (norm > 0.0) {
                for (uint32_t d = 0; d < D; d++) gptr[d] = (float)((double)gptr[d] / norm);
            }
        }
    }

    if (!load_v2_scalar_lm(h, blob, blob_sz, k_t, L, M, 0.0f, 1.0f, tau_shift, &out->tau, err, err_cap) ||
        !load_v2_scalar_lm(h, blob, blob_sz, k_c, L, M, 1.0f, 1.0f, 0.0f, &out->cap, err, err_cap) ||
        !load_v2_scalar_lm(h, blob, blob_sz, k_al, L, M, 1.0f, alpha_mult, 0.0f, &out->alpha, err, err_cap)) {
        return false;
    }
    for (size_t i = 0; i < (size_t)L * M; i++) {
        if (out->cap[i] < 0.0f) {
            steer_set_err(err, err_cap, "invalid negative cap in '%s'", k_c);
            return false;
        }
    }

    out->cast_present = true;
    out->M = M;
    out->cast_active = (uint8_t *)calloc(L, 1);
    if (!out->cast_active) return false;
    for (uint32_t l = 0; l < L; l++) {
        for (uint32_t m = 0; m < M; m++) {
            size_t idx = (size_t)l * M + m;
            if (out->alpha[idx] == 0.0f || out->cap[idx] <= 0.0f) continue;
            size_t off = idx * D;
            if (vec_is_nonzero(out->gate_vecs + off, D) && vec_is_nonzero(out->add_vecs + off, D)) {
                out->cast_active[l] = 1;
                break;
            }
        }
    }
    return true;
}

ds4_steer_bank *ds4_steer_bank_load(
        const char *const *specs,
        int                n_specs,
        uint32_t           expected_n_layers,
        uint32_t           expected_n_embd,
        char              *err,
        size_t             err_cap) {
    if (err && err_cap > 0) err[0] = '\0';
    if (n_specs <= 0 || !specs) return NULL;
    if (n_specs > DS4_STEER_MAX_SPECS) {
        steer_set_err(err, err_cap, "too many --steer specs (%d > max %d)", n_specs, DS4_STEER_MAX_SPECS);
        return NULL;
    }

    loaded_spec_data *loaded = (loaded_spec_data *)calloc((size_t)n_specs, sizeof(loaded_spec_data));
    if (!loaded) return NULL;

    uint32_t L = expected_n_layers;
    uint32_t D = expected_n_embd;

    for (int sidx = 0; sidx < n_specs; sidx++) {
        char path[2048];
        ds4_steer_spec_opts opts;
        if (!ds4_steer_parse_spec(specs[sidx], path, sizeof(path), &opts, err, err_cap)) {
            for (int k = 0; k < n_specs; k++) {
                loaded_site_free(&loaded[k].sites[0]);
                loaded_site_free(&loaded[k].sites[1]);
            }
            free(loaded);
            return NULL;
        }
        uint8_t *file_buf = NULL;
        size_t file_sz = 0;
        if (!read_entire_file(path, &file_buf, &file_sz, err, err_cap)) {
            for (int k = 0; k < n_specs; k++) {
                loaded_site_free(&loaded[k].sites[0]);
                loaded_site_free(&loaded[k].sites[1]);
            }
            free(loaded);
            return NULL;
        }

        const bool is_st = ends_with_ci(path, ".safetensors") ||
                           (!ends_with_ci(path, ".f32") && looks_like_safetensors_buf(file_buf, file_sz));
        if (is_st) {
            if (file_sz < 8) {
                steer_set_err(err, err_cap, "truncated safetensors steer file: %s", path);
                free(file_buf);
                goto fail_loaded;
            }
            uint64_t hdr_len = 0;
            memcpy(&hdr_len, file_buf, sizeof(uint64_t));
            if (hdr_len == 0 || hdr_len > 64ull * 1024ull * 1024ull || 8ull + hdr_len > (uint64_t)file_sz) {
                steer_set_err(err, err_cap, "invalid safetensors header length in %s", path);
                free(file_buf);
                goto fail_loaded;
            }
            st_header h;
            if (!st_parse_header((const char *)(file_buf + 8), (size_t)hdr_len, &h, err, err_cap)) {
                free(file_buf);
                goto fail_loaded;
            }
            if (strcmp(h.format, "steer_v1") != 0 && strcmp(h.format, "steer_v2") != 0) {
                steer_set_err(err, err_cap,
                              "unsupported steer format '%s' in %s (expected steer_v1 or steer_v2)",
                              h.format[0] ? h.format : "<missing>", path);
                st_header_free(&h);
                free(file_buf);
                goto fail_loaded;
            }
            if (h.site[0] && strcmp(h.site, "subblock") != 0) {
                steer_set_err(err, err_cap, "unsupported steer site '%s' in %s", h.site, path);
                st_header_free(&h);
                free(file_buf);
                goto fail_loaded;
            }
            if (h.num_layers <= 0 || h.hidden_size <= 0) {
                steer_set_err(err, err_cap, "missing hidden_size/num_layers metadata in %s", path);
                st_header_free(&h);
                free(file_buf);
                goto fail_loaded;
            }
            if (L == 0) L = (uint32_t)h.num_layers;
            if (D == 0) D = (uint32_t)h.hidden_size;
            if ((uint32_t)h.num_layers != L || (uint32_t)h.hidden_size != D) {
                steer_set_err(err, err_cap,
                              "dimension mismatch in %s (file [%lld, %lld], expected [%u, %u])",
                              path, (long long)h.num_layers, (long long)h.hidden_size, L, D);
                st_header_free(&h);
                free(file_buf);
                goto fail_loaded;
            }
            uint32_t eff_norm = (opts.has_norm ? opts.norm_mode : (h.preserve_norm == 1 ? 1 : 0)) ? 1u : 0u;
            float attn_mult = opts.scale * (opts.has_attn ? opts.attn : 1.0f);
            float ffn_mult = opts.scale * (opts.has_ffn ? opts.ffn : 1.0f);
            float alpha_extra = opts.has_alpha ? opts.alpha : 1.0f;
            float tau_shift = opts.has_tau_shift ? opts.tau_shift : 0.0f;

            loaded[sidx].sites[0].preserve_norm = eff_norm;
            loaded[sidx].sites[1].preserve_norm = eff_norm;

            const uint8_t *blob = file_buf + 8 + hdr_len;
            size_t blob_sz = file_sz - 8 - (size_t)hdr_len;
            if (!load_v1_subblock(&h, blob, blob_sz, "attn", L, D, attn_mult,
                                  &loaded[sidx].sites[0], err, err_cap) ||
                !load_v1_subblock(&h, blob, blob_sz, "ffn", L, D, ffn_mult,
                                  &loaded[sidx].sites[1], err, err_cap)) {
                st_header_free(&h);
                free(file_buf);
                goto fail_loaded;
            }
            if (strcmp(h.format, "steer_v2") == 0) {
                if (!load_v2_cast_subblock(&h, blob, blob_sz, "attn", L, D,
                                           attn_mult * alpha_extra, tau_shift,
                                           &loaded[sidx].sites[0], err, err_cap) ||
                    !load_v2_cast_subblock(&h, blob, blob_sz, "ffn", L, D,
                                           ffn_mult * alpha_extra, tau_shift,
                                           &loaded[sidx].sites[1], err, err_cap)) {
                    st_header_free(&h);
                    free(file_buf);
                    goto fail_loaded;
                }
            }
            if (!loaded[sidx].sites[0].present && !loaded[sidx].sites[1].present &&
                !loaded[sidx].sites[0].cast_present && !loaded[sidx].sites[1].cast_present) {
                steer_set_err(err, err_cap, "steer file contains no attn or ffn tensors: %s", path);
                st_header_free(&h);
                free(file_buf);
                goto fail_loaded;
            }
            st_header_free(&h);
        } else {
            if (L == 0 || D == 0) {
                steer_set_err(err, err_cap, "cannot infer [num_layers, hidden_size] for raw .f32: %s", path);
                free(file_buf);
                goto fail_loaded;
            }
            size_t want_bytes = (size_t)L * D * sizeof(float);
            if (file_sz != want_bytes) {
                steer_set_err(err, err_cap, "invalid raw .f32 size (expected %zu for [%u, %u], got %zu): %s",
                              want_bytes, L, D, file_sz, path);
                free(file_buf);
                goto fail_loaded;
            }
            float *raw_f = (float *)malloc(want_bytes);
            if (!raw_f) {
                free(file_buf);
                goto fail_loaded;
            }
            memcpy(raw_f, file_buf, want_bytes);
            for (size_t i = 0; i < (size_t)L * D; i++) {
                if (!isfinite(raw_f[i])) {
                    steer_set_err(err, err_cap, "non-finite float in raw .f32 file: %s", path);
                    free(raw_f);
                    free(file_buf);
                    goto fail_loaded;
                }
            }
            uint32_t eff_norm = (opts.has_norm && opts.norm_mode != 0) ? 1u : 0u;
            float attn_mult = opts.scale * (opts.has_attn ? opts.attn : 0.0f);
            float ffn_mult = opts.scale * (opts.has_ffn ? opts.ffn : 1.0f);

            for (int site = 0; site < 2; site++) {
                loaded_site_spec *st = &loaded[sidx].sites[site];
                float mult = (site == 0) ? attn_mult : ffn_mult;
                st->present = true;
                st->symmetric = true;
                st->preserve_norm = eff_norm;
                st->K = 1u;
                st->in_vecs = (float *)malloc(want_bytes);
                st->scales = (float *)malloc(L * sizeof(float));
                st->active = (uint8_t *)calloc(L, 1);
                if (!st->in_vecs || !st->scales || !st->active) {
                    free(raw_f);
                    free(file_buf);
                    goto fail_loaded;
                }
                memcpy(st->in_vecs, raw_f, want_bytes);
                for (uint32_t l = 0; l < L; l++) {
                    st->scales[l] = mult;
                    if (mult != 0.0f && vec_is_nonzero(st->in_vecs + (size_t)l * D, D)) {
                        st->active[l] = 1;
                    }
                }
            }
            free(raw_f);
        }
        free(file_buf);
    }

    /* Count active stages and packed components across all specs in stacking order. */
    uint32_t total_stages = 0, total_sub = 0, total_cast = 0;
    for (uint32_t l = 0; l < L; l++) {
        for (uint32_t site = 0; site < 2u; site++) {
            for (int sidx = 0; sidx < n_specs; sidx++) {
                const loaded_site_spec *st = &loaded[sidx].sites[site];
                bool sub_on = st->present && st->active && st->active[l];
                bool cast_on = st->cast_present && st->cast_active && st->cast_active[l];
                if (!sub_on && !cast_on) continue;
                total_stages++;
                if (sub_on) total_sub += st->K;
                if (cast_on) total_cast += st->M;
            }
        }
    }

    ds4_steer_bank *bank = (ds4_steer_bank *)calloc(1, sizeof(ds4_steer_bank));
    if (!bank) goto fail_loaded;
    bank->n_layers = L;
    bank->n_embd = D;
    bank->n_specs = (uint32_t)n_specs;
    bank->n_stages = total_stages;
    bank->n_sub_total = total_sub;
    bank->n_cast_total = total_cast;

    bank->layer_site_stage_off = (uint32_t *)calloc((size_t)L * 2u, sizeof(uint32_t));
    bank->layer_site_stage_cnt = (uint32_t *)calloc((size_t)L * 2u, sizeof(uint32_t));
    bank->layer_has_attn = (uint8_t *)calloc(L, 1);
    bank->layer_has_ffn = (uint8_t *)calloc(L, 1);
    if (!bank->layer_site_stage_off || !bank->layer_site_stage_cnt ||
        !bank->layer_has_attn || !bank->layer_has_ffn) {
        ds4_steer_bank_free(bank);
        goto fail_loaded;
    }

    if (total_stages > 0) {
        bank->stages = (ds4_steer_stage *)calloc(total_stages, sizeof(ds4_steer_stage));
        if (!bank->stages) { ds4_steer_bank_free(bank); goto fail_loaded; }
    }
    if (total_sub > 0) {
        bank->sub_in = (float *)malloc((size_t)total_sub * D * sizeof(float));
        bank->sub_out = (float *)malloc((size_t)total_sub * D * sizeof(float));
        bank->sub_scale = (float *)malloc((size_t)total_sub * sizeof(float));
        if (!bank->sub_in || !bank->sub_out || !bank->sub_scale) {
            ds4_steer_bank_free(bank);
            goto fail_loaded;
        }
    }
    if (total_cast > 0) {
        bank->cast_gate = (float *)malloc((size_t)total_cast * D * sizeof(float));
        bank->cast_add = (float *)malloc((size_t)total_cast * D * sizeof(float));
        bank->cast_params = (float *)malloc((size_t)total_cast * 4u * sizeof(float));
        if (!bank->cast_gate || !bank->cast_add || !bank->cast_params) {
            ds4_steer_bank_free(bank);
            goto fail_loaded;
        }
    }

    uint32_t stage_cur = 0, sub_cur = 0, cast_cur = 0;
    for (uint32_t l = 0; l < L; l++) {
        for (uint32_t site = 0; site < 2u; site++) {
            uint32_t ls_idx = l * 2u + site;
            bank->layer_site_stage_off[ls_idx] = stage_cur;
            uint32_t cnt = 0;
            for (int sidx = 0; sidx < n_specs; sidx++) {
                const loaded_site_spec *st = &loaded[sidx].sites[site];
                bool sub_on = st->present && st->active && st->active[l];
                bool cast_on = st->cast_present && st->cast_active && st->cast_active[l];
                if (!sub_on && !cast_on) continue;

                ds4_steer_stage *stg = &bank->stages[stage_cur++];
                stg->layer = l;
                stg->site = site;
                stg->preserve_norm = st->preserve_norm;
                cnt++;

                if (sub_on) {
                    uint32_t K = st->K;
                    size_t src_v = (size_t)l * K * D;
                    size_t dst_v = (size_t)sub_cur * D;
                    memcpy(bank->sub_in + dst_v, st->in_vecs + src_v, (size_t)K * D * sizeof(float));
                    memcpy(bank->sub_out + dst_v,
                           (st->symmetric ? st->in_vecs : st->out_vecs) + src_v,
                           (size_t)K * D * sizeof(float));
                    memcpy(bank->sub_scale + sub_cur, st->scales + (size_t)l * K,
                           (size_t)K * sizeof(float));
                    stg->n_sub = K;
                    stg->sub_off = sub_cur;
                    sub_cur += K;
                }
                if (cast_on) {
                    uint32_t M = st->M;
                    size_t src_v = (size_t)l * M * D;
                    size_t dst_v = (size_t)cast_cur * D;
                    memcpy(bank->cast_gate + dst_v, st->gate_vecs + src_v, (size_t)M * D * sizeof(float));
                    memcpy(bank->cast_add + dst_v, st->add_vecs + src_v, (size_t)M * D * sizeof(float));
                    for (uint32_t m = 0; m < M; m++) {
                        size_t s_m = (size_t)l * M + m;
                        size_t d_m = (size_t)cast_cur + m;
                        bank->cast_params[4u * d_m + 0u] = st->tau[s_m];
                        bank->cast_params[4u * d_m + 1u] = st->cap[s_m];
                        bank->cast_params[4u * d_m + 2u] = st->alpha[s_m];
                        bank->cast_params[4u * d_m + 3u] = 0.0f;
                    }
                    stg->n_cast = M;
                    stg->cast_off = cast_cur;
                    cast_cur += M;
                }
            }
            bank->layer_site_stage_cnt[ls_idx] = cnt;
            if (cnt > 0) {
                if (site == DS4_STEER_SITE_ATTN) bank->layer_has_attn[l] = 1;
                else bank->layer_has_ffn[l] = 1;
            }
        }
    }

    bank->total_host_bytes =
        (uint64_t)total_sub * (2ull * D + 1ull) * sizeof(float) +
        (uint64_t)total_cast * (2ull * D + 4ull) * sizeof(float) +
        (uint64_t)total_stages * sizeof(ds4_steer_stage);

    for (int k = 0; k < n_specs; k++) {
        loaded_site_free(&loaded[k].sites[0]);
        loaded_site_free(&loaded[k].sites[1]);
    }
    free(loaded);
    return bank;

fail_loaded:
    for (int k = 0; k < n_specs; k++) {
        loaded_site_free(&loaded[k].sites[0]);
        loaded_site_free(&loaded[k].sites[1]);
    }
    free(loaded);
    return NULL;
}

ds4_steer_bank *ds4_steer_bank_load_with_env(
        const char *const *cli_specs,
        int                n_cli_specs,
        uint32_t           expected_n_layers,
        uint32_t           expected_n_embd,
        char              *err,
        size_t             err_cap) {
    if (err && err_cap > 0) err[0] = '\0';
    if (n_cli_specs > 0 && cli_specs) {
        return ds4_steer_bank_load(cli_specs, n_cli_specs, expected_n_layers, expected_n_embd, err, err_cap);
    }
    const char *env = getenv("DS4_STEER");
    if (!env || !env[0]) return NULL;

    size_t env_len = strlen(env);
    char *copy = (char *)malloc(env_len + 1u);
    if (!copy) {
        steer_set_err(err, err_cap, "out of memory parsing DS4_STEER");
        return NULL;
    }
    memcpy(copy, env, env_len + 1u);
    const char *env_specs[DS4_STEER_MAX_SPECS];
    int n_env = 0;
    char *cur = copy;
    while (*cur) {
        while (*cur == ';' || *cur == '\n' || *cur == '\r' || *cur == ' ' || *cur == '\t') cur++;
        if (!*cur) break;
        char *start = cur;
        while (*cur && *cur != ';' && *cur != '\n' && *cur != '\r') cur++;
        char *end = cur;
        if (*cur) *cur++ = '\0';
        while (end > start && (end[-1] == ' ' || end[-1] == '\t')) *--end = '\0';
        if (*start) {
            if (n_env >= DS4_STEER_MAX_SPECS) {
                steer_set_err(err, err_cap, "too many specs in DS4_STEER (max %d)", DS4_STEER_MAX_SPECS);
                free(copy);
                return NULL;
            }
            env_specs[n_env++] = start;
        }
    }
    ds4_steer_bank *bank = NULL;
    if (n_env > 0) {
        bank = ds4_steer_bank_load(env_specs, n_env, expected_n_layers, expected_n_embd, err, err_cap);
    }
    free(copy);
    return bank;
}

void ds4_steer_bank_free(ds4_steer_bank *bank) {
    if (!bank) return;
    free(bank->layer_site_stage_off);
    free(bank->layer_site_stage_cnt);
    free(bank->layer_has_attn);
    free(bank->layer_has_ffn);
    free(bank->stages);
    free(bank->sub_in);
    free(bank->sub_out);
    free(bank->sub_scale);
    free(bank->cast_gate);
    free(bank->cast_add);
    free(bank->cast_params);
    memset(bank, 0, sizeof(*bank));
    free(bank);
}

void ds4_steer_apply_cpu(
        const ds4_steer_bank *bank,
        float                *y,
        uint32_t              n_tokens,
        uint32_t              layer,
        uint32_t              site,
        uint64_t             *cast_fired_out,
        uint64_t             *cast_total_out) {
    if (!bank || !y || n_tokens == 0 || layer >= bank->n_layers || site > 1u) return;
    uint32_t ls_idx = layer * 2u + site;
    uint32_t s0 = bank->layer_site_stage_off[ls_idx];
    uint32_t sn = bank->layer_site_stage_cnt[ls_idx];
    if (sn == 0) return;

    const uint32_t D = bank->n_embd;
    float *y_in = (float *)malloc((size_t)D * sizeof(float));
    if (!y_in) return;

    for (uint32_t t = 0; t < n_tokens; t++) {
        float *row = y + (size_t)t * D;
        for (uint32_t s = 0; s < sn; s++) {
            const ds4_steer_stage *stg = &bank->stages[s0 + s];
            memcpy(y_in, row, (size_t)D * sizeof(float));

            float norm_before = 0.0f;
            if (stg->preserve_norm || stg->n_cast > 0u) {
                float ss = 0.0f;
                for (uint32_t d = 0; d < D; d++) ss += y_in[d] * y_in[d];
                norm_before = sqrtf(ss);
            }

            bool any_edit = false;
            for (uint32_t k = 0; k < stg->n_sub; k++) {
                uint32_t idx = stg->sub_off + k;
                float sc = bank->sub_scale[idx];
                if (sc == 0.0f) continue;
                const float *iv = bank->sub_in + (size_t)idx * D;
                const float *ov = bank->sub_out + (size_t)idx * D;
                float dot = 0.0f;
                for (uint32_t d = 0; d < D; d++) dot += iv[d] * y_in[d];
                float wk = sc * dot;
                if (wk != 0.0f) {
                    any_edit = true;
                    for (uint32_t d = 0; d < D; d++) row[d] -= wk * ov[d];
                }
            }

            for (uint32_t m = 0; m < stg->n_cast; m++) {
                uint32_t idx = stg->cast_off + m;
                float tau = bank->cast_params[4u * idx + 0u];
                float cap = bank->cast_params[4u * idx + 1u];
                float al = bank->cast_params[4u * idx + 2u];
                if (al == 0.0f || cap <= 0.0f) continue;
                const float *gv = bank->cast_gate + (size_t)idx * D;
                const float *av = bank->cast_add + (size_t)idx * D;
                float gdot = 0.0f;
                for (uint32_t d = 0; d < D; d++) gdot += gv[d] * y_in[d];
                float cos_val = (norm_before > 1e-8f) ? (gdot / norm_before) : 0.0f;
                if (cast_total_out) (*cast_total_out)++;
                float excess = cos_val - tau;
                if (excess > 0.0f) {
                    float clamped = excess < cap ? excess : cap;
                    float coeff = al * clamped;
                    if (coeff != 0.0f) {
                        any_edit = true;
                        if (cast_fired_out) (*cast_fired_out)++;
                        for (uint32_t d = 0; d < D; d++) row[d] += coeff * av[d];
                    }
                }
            }

            if (stg->preserve_norm && any_edit) {
                float ss_after = 0.0f;
                for (uint32_t d = 0; d < D; d++) ss_after += row[d] * row[d];
                float norm_after = sqrtf(ss_after);
                if (norm_after > 1e-8f) {
                    float ratio = norm_before / norm_after;
                    for (uint32_t d = 0; d < D; d++) row[d] *= ratio;
                }
            }
        }
    }

    free(y_in);
}
