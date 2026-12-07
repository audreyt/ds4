#include "ds4_opencc.h"

#include <ctype.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef _WIN32
#include <dlfcn.h>
#include <sys/stat.h>
#endif

#define DS4_OPENCC_MAX_BUFFERED_CHARS 64u
#define DS4_OPENCC_MIN_TAIL_CHARS 32u

typedef void *(*ds4_opencc_open_fn)(const char *);
typedef int (*ds4_opencc_close_fn)(void *);
typedef char *(*ds4_opencc_convert_utf8_fn)(void *, const char *, size_t);
typedef void (*ds4_opencc_convert_utf8_free_fn)(char *);
typedef const char *(*ds4_opencc_error_fn)(void);

struct ds4_opencc {
    pthread_mutex_t mu;
    void *dl;
    void *handle;
    ds4_opencc_open_fn fn_open;
    ds4_opencc_close_fn fn_close;
    ds4_opencc_convert_utf8_fn fn_convert;
    ds4_opencc_convert_utf8_free_fn fn_free;
    ds4_opencc_error_fn fn_error;
};

static const char *const DS4_OPENCC_PRESETS[] = {
    "hk2s",  "hk2sp", "hk2t", "jp2t", "s2hk", "s2hkp",
    "s2jp",  "s2t",   "s2tw", "s2twp", "t2hk", "t2jp",
    "t2s",   "t2tw",  "tw2s", "tw2sp", "tw2t",
};

static const char *const DS4_OPENCC_DATA_DIRS[] = {
    "/opt/homebrew/share/opencc",
    "/opt/homebrew/opt/opencc/share/opencc",
    "/usr/local/share/opencc",
    "/usr/local/opt/opencc/share/opencc",
    "/usr/share/opencc",
};

static bool opencc_streq_icase(const char *a, const char *b) {
    if (!a || !b) return false;
    while (*a && *b) {
        if (tolower((unsigned char)*a) != tolower((unsigned char)*b)) return false;
        a++;
        b++;
    }
    return *a == '\0' && *b == '\0';
}

static bool opencc_has_json_suffix(const char *s, size_t n) {
    return n >= 5 && opencc_streq_icase(s + n - 5, ".json");
}

static bool opencc_is_regular_file(const char *path) {
#ifdef _WIN32
    FILE *fp = fopen(path, "rb");
    if (!fp) return false;
    fclose(fp);
    return true;
#else
    struct stat st;
    if (stat(path, &st) != 0) return false;
    return S_ISREG(st.st_mode);
#endif
}

static void opencc_set_err(char *err, size_t errlen, const char *msg) {
    if (err && errlen > 0) snprintf(err, errlen, "%s", msg ? msg : "");
}

static char *opencc_strdup_n(const char *s, size_t n) {
    char *p = malloc(n + 1);
    if (!p) abort();
    if (n > 0 && s) memcpy(p, s, n);
    p[n] = '\0';
    return p;
}

static bool opencc_expand_tilde(const char *in, char *out, size_t outcap) {
    if (in[0] != '~') {
        return snprintf(out, outcap, "%s", in) < (int)outcap;
    }
    if (in[1] != '\0' && in[1] != '/' && in[1] != '\\') {
        return snprintf(out, outcap, "%s", in) < (int)outcap;
    }
    const char *home = getenv("HOME");
    if (!home || !home[0]) {
        return snprintf(out, outcap, "%s", in) < (int)outcap;
    }
    return snprintf(out, outcap, "%s%s", home, in + 1) < (int)outcap;
}

bool ds4_opencc_parse_spec(
        const char *spec,
        bool *disabled_out,
        char *resolved_out,
        size_t resolved_cap,
        char *err,
        size_t errlen) {
    if (disabled_out) *disabled_out = false;
    if (resolved_out && resolved_cap > 0) resolved_out[0] = '\0';
    if (err && errlen > 0) err[0] = '\0';

    if (!spec || !spec[0]) {
        opencc_set_err(err, errlen,
                       "OpenCC config must be 'none', a preset (such as s2tw), or a .json path");
        return false;
    }
    size_t len = strlen(spec);
    if (isspace((unsigned char)spec[0]) || isspace((unsigned char)spec[len - 1])) {
        opencc_set_err(err, errlen,
                       "OpenCC config cannot have leading or trailing whitespace");
        return false;
    }
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)spec[i];
        if (c < 0x20 || c == 0x7f) {
            opencc_set_err(err, errlen,
                           "OpenCC config must not contain control characters");
            return false;
        }
    }

    if (opencc_streq_icase(spec, "none") ||
        opencc_streq_icase(spec, "off") ||
        strcmp(spec, "0") == 0 ||
        opencc_streq_icase(spec, "false")) {
        if (disabled_out) *disabled_out = true;
        return true;
    }

    bool has_path_sep = (strchr(spec, '/') != NULL) ||
                        (strchr(spec, '\\') != NULL) ||
                        (spec[0] == '~');
    if (has_path_sep) {
        char expanded[2048];
        if (!opencc_expand_tilde(spec, expanded, sizeof(expanded))) {
            opencc_set_err(err, errlen, "OpenCC config path is too long");
            return false;
        }
        if (!opencc_is_regular_file(expanded)) {
            if (err && errlen > 0) {
                snprintf(err, errlen, "OpenCC config file not found: %s", spec);
            }
            return false;
        }
        if (resolved_out && resolved_cap > 0) {
            if (snprintf(resolved_out, resolved_cap, "%s", expanded) >= (int)resolved_cap) {
                opencc_set_err(err, errlen, "OpenCC resolved config path too long");
                return false;
            }
        }
        return true;
    }

    bool is_json = opencc_has_json_suffix(spec, len);
    if (is_json && opencc_is_regular_file(spec)) {
        if (resolved_out && resolved_cap > 0) {
            if (snprintf(resolved_out, resolved_cap, "%s", spec) >= (int)resolved_cap) {
                opencc_set_err(err, errlen, "OpenCC config path too long");
                return false;
            }
        }
        return true;
    }

    if (!is_json) {
        bool valid_preset = false;
        for (size_t i = 0; i < sizeof(DS4_OPENCC_PRESETS) / sizeof(DS4_OPENCC_PRESETS[0]); i++) {
            if (strcmp(spec, DS4_OPENCC_PRESETS[i]) == 0) {
                valid_preset = true;
                break;
            }
        }
        if (!valid_preset) {
            if (err && errlen > 0) {
                snprintf(err, errlen,
                         "unknown OpenCC config '%s'; expected preset (such as s2tw), none, or .json path",
                         spec);
            }
            return false;
        }
    }

    char filename[512];
    if (is_json) {
        if (snprintf(filename, sizeof(filename), "%s", spec) >= (int)sizeof(filename)) {
            opencc_set_err(err, errlen, "OpenCC config filename too long");
            return false;
        }
    } else {
        if (snprintf(filename, sizeof(filename), "%s.json", spec) >= (int)sizeof(filename)) {
            opencc_set_err(err, errlen, "OpenCC config filename too long");
            return false;
        }
    }

    const char *env_dir = getenv("OPENCC_DATA_DIR");
    if (env_dir && env_dir[0]) {
        char candidate[2048];
        if (snprintf(candidate, sizeof(candidate), "%s/%s", env_dir, filename) < (int)sizeof(candidate) &&
            opencc_is_regular_file(candidate)) {
            if (resolved_out && resolved_cap > 0) {
                if (snprintf(resolved_out, resolved_cap, "%s", candidate) >= (int)resolved_cap) {
                    opencc_set_err(err, errlen, "OpenCC resolved config path too long");
                    return false;
                }
            }
            return true;
        }
    }

    for (size_t i = 0; i < sizeof(DS4_OPENCC_DATA_DIRS) / sizeof(DS4_OPENCC_DATA_DIRS[0]); i++) {
        char candidate[2048];
        if (snprintf(candidate, sizeof(candidate), "%s/%s",
                     DS4_OPENCC_DATA_DIRS[i], filename) < (int)sizeof(candidate) &&
            opencc_is_regular_file(candidate)) {
            if (resolved_out && resolved_cap > 0) {
                if (snprintf(resolved_out, resolved_cap, "%s", candidate) >= (int)resolved_cap) {
                    opencc_set_err(err, errlen, "OpenCC resolved config path too long");
                    return false;
                }
            }
            return true;
        }
    }

    if (resolved_out && resolved_cap > 0) {
        if (snprintf(resolved_out, resolved_cap, "%s", filename) >= (int)resolved_cap) {
            opencc_set_err(err, errlen, "OpenCC resolved config path too long");
            return false;
        }
    }
    return true;
}

static bool opencc_load_symbols(
        void *dl,
        ds4_opencc_open_fn *fn_open,
        ds4_opencc_close_fn *fn_close,
        ds4_opencc_convert_utf8_fn *fn_convert,
        ds4_opencc_convert_utf8_free_fn *fn_free,
        ds4_opencc_error_fn *fn_error) {
#ifdef _WIN32
    (void)dl; (void)fn_open; (void)fn_close; (void)fn_convert; (void)fn_free; (void)fn_error;
    return false;
#else
    void *s_open = dlsym(dl, "opencc_open");
    void *s_close = dlsym(dl, "opencc_close");
    void *s_conv = dlsym(dl, "opencc_convert_utf8");
    void *s_free = dlsym(dl, "opencc_convert_utf8_free");
    void *s_err = dlsym(dl, "opencc_error");
    if (!s_open || !s_close || !s_conv || !s_free) return false;
    memcpy(fn_open, &s_open, sizeof(s_open));
    memcpy(fn_close, &s_close, sizeof(s_close));
    memcpy(fn_convert, &s_conv, sizeof(s_conv));
    memcpy(fn_free, &s_free, sizeof(s_free));
    if (s_err) memcpy(fn_error, &s_err, sizeof(s_err));
    else *fn_error = NULL;
    return true;
#endif
}

static void *opencc_dlopen_library(
        ds4_opencc_open_fn *fn_open,
        ds4_opencc_close_fn *fn_close,
        ds4_opencc_convert_utf8_fn *fn_convert,
        ds4_opencc_convert_utf8_free_fn *fn_free,
        ds4_opencc_error_fn *fn_error) {
#ifdef _WIN32
    (void)fn_open; (void)fn_close; (void)fn_convert; (void)fn_free; (void)fn_error;
    return NULL;
#else
    const char *env_lib = getenv("OPENCC_LIB");
    if (env_lib && env_lib[0]) {
        void *dl = dlopen(env_lib, RTLD_LAZY | RTLD_LOCAL);
        if (!dl) return NULL;
        if (opencc_load_symbols(dl, fn_open, fn_close, fn_convert, fn_free, fn_error)) {
            return dl;
        }
        dlclose(dl);
        return NULL;
    }

    static const char *const candidates[] = {
#ifdef __APPLE__
        "/opt/homebrew/lib/libopencc.dylib",
        "/opt/homebrew/opt/opencc/lib/libopencc.dylib",
        "/usr/local/lib/libopencc.dylib",
        "/usr/local/opt/opencc/lib/libopencc.dylib",
        "libopencc.dylib",
#else
        "libopencc.so",
        "libopencc.so.1.4",
        "libopencc.so.1.1",
        "libopencc.so.1",
        "/usr/lib/libopencc.so",
        "/usr/lib/libopencc.so.1.4",
        "/usr/lib/libopencc.so.1.1",
        "/usr/lib/x86_64-linux-gnu/libopencc.so",
        "/usr/lib/x86_64-linux-gnu/libopencc.so.1.4",
        "/usr/lib/x86_64-linux-gnu/libopencc.so.1.1",
        "/usr/lib/aarch64-linux-gnu/libopencc.so",
        "/usr/lib/aarch64-linux-gnu/libopencc.so.1.4",
        "/usr/lib/aarch64-linux-gnu/libopencc.so.1.1",
        "/usr/lib64/libopencc.so",
        "/usr/lib64/libopencc.so.1.4",
        "/usr/lib64/libopencc.so.1.1",
#endif
    };

    for (size_t i = 0; i < sizeof(candidates) / sizeof(candidates[0]); i++) {
        const char *cand = candidates[i];
        if (cand[0] == '/' && !opencc_is_regular_file(cand)) continue;
        void *dl = dlopen(cand, RTLD_LAZY | RTLD_LOCAL);
        if (!dl) continue;
        if (opencc_load_symbols(dl, fn_open, fn_close, fn_convert, fn_free, fn_error)) {
            return dl;
        }
        dlclose(dl);
    }
    return NULL;
#endif
}

bool ds4_opencc_lib_available(void) {
#ifdef _WIN32
    return false;
#else
    ds4_opencc_open_fn f1 = NULL;
    ds4_opencc_close_fn f2 = NULL;
    ds4_opencc_convert_utf8_fn f3 = NULL;
    ds4_opencc_convert_utf8_free_fn f4 = NULL;
    ds4_opencc_error_fn f5 = NULL;
    void *dl = opencc_dlopen_library(&f1, &f2, &f3, &f4, &f5);
    if (!dl) return false;
    dlclose(dl);
    return true;
#endif
}

ds4_opencc *ds4_opencc_open(const char *spec, char *err, size_t errlen) {
    if (err && errlen > 0) err[0] = '\0';
    bool disabled = false;
    char resolved[2048];
    if (!ds4_opencc_parse_spec(spec, &disabled, resolved, sizeof(resolved), err, errlen)) {
        return NULL;
    }
    if (disabled) return NULL;

#ifdef _WIN32
    if (err && errlen > 0) {
        snprintf(err, errlen, "OpenCC requested ('%s') but dynamic libopencc is unsupported on this OS", spec);
    }
    return NULL;
#else
    ds4_opencc_open_fn f_open = NULL;
    ds4_opencc_close_fn f_close = NULL;
    ds4_opencc_convert_utf8_fn f_conv = NULL;
    ds4_opencc_convert_utf8_free_fn f_free = NULL;
    ds4_opencc_error_fn f_err = NULL;
    void *dl = opencc_dlopen_library(&f_open, &f_close, &f_conv, &f_free, &f_err);
    if (!dl) {
        if (err && errlen > 0) {
#ifdef __APPLE__
            const char *hint = "brew install opencc";
#else
            const char *hint = "install libopencc / opencc data files or set OPENCC_LIB";
#endif
            snprintf(err, errlen,
                     "OpenCC requested ('%s') but libopencc was not found (%s)",
                     spec, hint);
        }
        return NULL;
    }

    void *handle = f_open(resolved);
    if (!handle || handle == (void *)(intptr_t)-1) {
        const char *detail = f_err ? f_err() : NULL;
        if (err && errlen > 0) {
            snprintf(err, errlen, "cannot open OpenCC config '%s': %s",
                     spec, (detail && detail[0]) ? detail : "opencc_open failed");
        }
        dlclose(dl);
        return NULL;
    }

    ds4_opencc *cc = calloc(1, sizeof(*cc));
    if (!cc) abort();
    pthread_mutex_init(&cc->mu, NULL);
    cc->dl = dl;
    cc->handle = handle;
    cc->fn_open = f_open;
    cc->fn_close = f_close;
    cc->fn_convert = f_conv;
    cc->fn_free = f_free;
    cc->fn_error = f_err;
    return cc;
#endif
}

void ds4_opencc_close(ds4_opencc *cc) {
    if (!cc) return;
#ifndef _WIN32
    pthread_mutex_lock(&cc->mu);
    if (cc->fn_close && cc->handle) {
        cc->fn_close(cc->handle);
        cc->handle = NULL;
    }
    if (cc->dl) {
        dlclose(cc->dl);
        cc->dl = NULL;
    }
    pthread_mutex_unlock(&cc->mu);
#endif
    pthread_mutex_destroy(&cc->mu);
    free(cc);
}

static bool opencc_is_ascii(const char *text, size_t len) {
    for (size_t i = 0; i < len; i++) {
        if ((unsigned char)text[i] >= 0x80u) return false;
    }
    return true;
}

char *ds4_opencc_convert(
        ds4_opencc *cc,
        const char *text,
        size_t len,
        size_t *out_len) {
    if (!text || len == 0) {
        if (out_len) *out_len = 0;
        return opencc_strdup_n("", 0);
    }
    if (!cc || opencc_is_ascii(text, len)) {
        if (out_len) *out_len = len;
        return opencc_strdup_n(text, len);
    }

    pthread_mutex_lock(&cc->mu);
    char *converted = cc->handle ? cc->fn_convert(cc->handle, text, len) : NULL;
    if (!converted) {
        pthread_mutex_unlock(&cc->mu);
        if (out_len) *out_len = len;
        return opencc_strdup_n(text, len);
    }
    size_t clen = strlen(converted);
    char *copy = opencc_strdup_n(converted, clen);
    cc->fn_free(converted);
    pthread_mutex_unlock(&cc->mu);

    if (out_len) *out_len = clen;
    return copy;
}

static bool opencc_is_key_cp(uint32_t cp) {
    if ((cp >= 0x4E00u && cp <= 0x9FFFu) ||
        (cp >= 0x3400u && cp <= 0x4DBFu) ||
        (cp >= 0xF900u && cp <= 0xFAFFu) ||
        (cp >= 0x20000u && cp <= 0x323AFu) ||
        cp == 0x3007u) {
        return true;
    }
    return cp == 0x00B7u || cp == '-' || (cp >= 'A' && cp <= 'Z');
}

/* Decode next complete UTF-8 codepoint inside buf[off..len].
 * Returns 0 iff remaining bytes form an incomplete leading UTF-8 prefix.
 * Returns step >= 1 otherwise (1 for invalid lead/continuation byte). */
static size_t opencc_next_utf8_cp(
        const char *buf,
        size_t len,
        size_t off,
        uint32_t *cp_out) {
    if (off >= len) return 0;
    const uint8_t b0 = (uint8_t)buf[off];
    if (b0 < 0x80u) {
        *cp_out = b0;
        return 1;
    }
    size_t need = 0;
    uint32_t min_cp = 0;
    uint32_t cp = 0;
    if ((b0 & 0xE0u) == 0xC0u) {
        need = 2;
        min_cp = 0x80u;
        cp = b0 & 0x1Fu;
    } else if ((b0 & 0xF0u) == 0xE0u) {
        need = 3;
        min_cp = 0x800u;
        cp = b0 & 0x0Fu;
    } else if ((b0 & 0xF8u) == 0xF0u) {
        need = 4;
        min_cp = 0x10000u;
        cp = b0 & 0x07u;
    } else {
        *cp_out = 0xFFFDu;
        return 1;
    }
    if (off + need > len) {
        /* Incomplete trailing sequence only if existing bytes look like valid continuations. */
        for (size_t k = 1; off + k < len; k++) {
            if (((uint8_t)buf[off + k] & 0xC0u) != 0x80u) {
                *cp_out = 0xFFFDu;
                return 1;
            }
        }
        return 0;
    }
    for (size_t k = 1; k < need; k++) {
        uint8_t bk = (uint8_t)buf[off + k];
        if ((bk & 0xC0u) != 0x80u) {
            *cp_out = 0xFFFDu;
            return 1;
        }
        cp = (cp << 6) | (bk & 0x3Fu);
    }
    if (cp < min_cp || cp > 0x10FFFFu || (cp >= 0xD800u && cp <= 0xDFFFu)) {
        *cp_out = 0xFFFDu;
        return 1;
    }
    *cp_out = cp;
    return need;
}

static void opencc_buf_reserve(char **buf, size_t *cap, size_t need) {
    if (need <= *cap) return;
    size_t ncap = *cap ? *cap : 256u;
    while (ncap < need) ncap *= 2u;
    char *np = realloc(*buf, ncap);
    if (!np) abort();
    *buf = np;
    *cap = ncap;
}

static void opencc_out_append(
        char **out,
        size_t *out_len,
        size_t *out_cap,
        const char *piece,
        size_t piece_len) {
    if (piece_len == 0) return;
    opencc_buf_reserve(out, out_cap, *out_len + piece_len + 1u);
    memcpy(*out + *out_len, piece, piece_len);
    *out_len += piece_len;
    (*out)[*out_len] = '\0';
}

void ds4_opencc_stream_init(ds4_opencc_stream *st, ds4_opencc *cc) {
    if (!st) return;
    memset(st, 0, sizeof(*st));
    st->cc = cc;
}

void ds4_opencc_stream_reset(ds4_opencc_stream *st) {
    if (!st) return;
    st->len = 0;
    if (st->buf) st->buf[0] = '\0';
}

void ds4_opencc_stream_free(ds4_opencc_stream *st) {
    if (!st) return;
    free(st->buf);
    memset(st, 0, sizeof(*st));
}

static size_t opencc_find_safe_cut(
        ds4_opencc *cc,
        const char *buf,
        const size_t *cp_off,
        size_t n_cp,
        const char *full,
        size_t full_len) {
    size_t max_cut = n_cp - DS4_OPENCC_MIN_TAIL_CHARS;
    size_t min_cut = max_cut > 24u ? max_cut - 24u : 1u;
    size_t total_bytes = cp_off[n_cp];
    for (size_t cut = max_cut; cut >= min_cut; cut--) {
        size_t cut_bytes = cp_off[cut];
        size_t head_len = 0, tail_len = 0;
        char *head = ds4_opencc_convert(cc, buf, cut_bytes, &head_len);
        char *tail = ds4_opencc_convert(cc, buf + cut_bytes, total_bytes - cut_bytes, &tail_len);
        bool match = (head_len + tail_len == full_len) &&
                     (memcmp(full, head, head_len) == 0) &&
                     (memcmp(full + head_len, tail, tail_len) == 0);
        free(head);
        free(tail);
        if (match) return cut_bytes;
        if (cut == min_cut) break;
    }
    return 0;
}

char *ds4_opencc_stream_feed(
        ds4_opencc_stream *st,
        const char *text,
        size_t len,
        size_t *out_len) {
    if (out_len) *out_len = 0;
    if (!st) return opencc_strdup_n("", 0);
    if (!st->cc) {
        if (out_len) *out_len = len;
        return opencc_strdup_n(text ? text : "", len);
    }

    if (text && len > 0) {
        opencc_buf_reserve(&st->buf, &st->cap, st->len + len + 1u);
        memcpy(st->buf + st->len, text, len);
        st->len += len;
        st->buf[st->len] = '\0';
    }
    if (st->len == 0) return opencc_strdup_n("", 0);

    size_t complete_len = 0;
    size_t last_non_key_end = 0;
    while (complete_len < st->len) {
        uint32_t cp = 0;
        size_t step = opencc_next_utf8_cp(st->buf, st->len, complete_len, &cp);
        if (step == 0) break;
        complete_len += step;
        if (!opencc_is_key_cp(cp)) last_non_key_end = complete_len;
    }

    char *out = NULL;
    size_t olen = 0;
    size_t ocap = 0;

    if (last_non_key_end > 0) {
        size_t conv_len = 0;
        char *conv = ds4_opencc_convert(st->cc, st->buf, last_non_key_end, &conv_len);
        opencc_out_append(&out, &olen, &ocap, conv, conv_len);
        free(conv);

        size_t rem = st->len - last_non_key_end;
        if (rem > 0) memmove(st->buf, st->buf + last_non_key_end, rem);
        st->len = rem;
        st->buf[st->len] = '\0';
        complete_len -= last_non_key_end;
    }

    /* Long unbroken Han run guard matching Splash _MAX_BUFFERED_CHARS / _MIN_TAIL_CHARS. */
    size_t *cp_off = NULL;
    size_t cp_cap = 0;
    while (complete_len > 0) {
        size_t n_cp = 0;
        size_t pos = 0;
        if (cp_cap < complete_len + 1u) {
            cp_cap = complete_len + 1u;
            free(cp_off);
            cp_off = malloc(cp_cap * sizeof(size_t));
            if (!cp_off) abort();
        }
        cp_off[0] = 0;
        while (pos < complete_len) {
            uint32_t cp = 0;
            size_t step = opencc_next_utf8_cp(st->buf, complete_len, pos, &cp);
            if (step == 0) break;
            pos += step;
            cp_off[++n_cp] = pos;
        }
        if (n_cp < DS4_OPENCC_MAX_BUFFERED_CHARS) break;

        if (opencc_is_ascii(st->buf, complete_len)) {
            size_t cut_bytes = cp_off[n_cp - 1u];
            opencc_out_append(&out, &olen, &ocap, st->buf, cut_bytes);
            size_t rem = st->len - cut_bytes;
            if (rem > 0) memmove(st->buf, st->buf + cut_bytes, rem);
            st->len = rem;
            st->buf[st->len] = '\0';
            complete_len -= cut_bytes;
            break;
        }

        size_t full_len = 0;
        char *full = ds4_opencc_convert(st->cc, st->buf, complete_len, &full_len);
        size_t cut_bytes = opencc_find_safe_cut(st->cc, st->buf, cp_off, n_cp, full, full_len);
        free(full);
        if (cut_bytes == 0) break;

        size_t piece_len = 0;
        char *piece = ds4_opencc_convert(st->cc, st->buf, cut_bytes, &piece_len);
        opencc_out_append(&out, &olen, &ocap, piece, piece_len);
        free(piece);

        size_t rem = st->len - cut_bytes;
        if (rem > 0) memmove(st->buf, st->buf + cut_bytes, rem);
        st->len = rem;
        st->buf[st->len] = '\0';
        complete_len -= cut_bytes;
    }
    free(cp_off);

    if (!out) out = opencc_strdup_n("", 0);
    if (out_len) *out_len = olen;
    return out;
}

char *ds4_opencc_stream_flush(ds4_opencc_stream *st, size_t *out_len) {
    if (!st || st->len == 0) {
        if (out_len) *out_len = 0;
        return opencc_strdup_n("", 0);
    }
    char *res = ds4_opencc_convert(st->cc, st->buf, st->len, out_len);
    st->len = 0;
    st->buf[0] = '\0';
    return res;
}
