#ifndef DS4_OPENCC_H
#define DS4_OPENCC_H

#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ds4_opencc ds4_opencc;

typedef struct {
    ds4_opencc *cc;
    char *buf;
    size_t len;
    size_t cap;
} ds4_opencc_stream;

/* Parse a preset name (e.g. "s2tw"), a .json path, or "none"/"off"/"0"/"false".
 * On disabled configs sets *disabled_out = true and returns true.
 * On syntax or missing-path error fills err and returns false. */
bool ds4_opencc_parse_spec(
        const char *spec,
        bool *disabled_out,
        char *resolved_out,
        size_t resolved_cap,
        char *err,
        size_t errlen);

/* Return true when a native libopencc shared library can be loaded via dlopen. */
bool ds4_opencc_lib_available(void);

/* Open a thread-safe OpenCC converter via dynamic libopencc loading.
 * If spec is "none"/"off"/"0"/"false", returns NULL with err[0] == '\0'.
 * On error, returns NULL with a diagnostic message in err. */
ds4_opencc *ds4_opencc_open(const char *spec, char *err, size_t errlen);
void ds4_opencc_close(ds4_opencc *cc);

/* Convert len bytes of UTF-8 text using cc (pass-through copy when cc == NULL
 * or pure ASCII). Caller frees the returned NUL-terminated buffer. */
char *ds4_opencc_convert(
        ds4_opencc *cc,
        const char *text,
        size_t len,
        size_t *out_len);

/* Incremental chunk-boundary-safe streaming converter matching Splash's
 * OpenCCStreamFilter semantics (buffers only active Han/key tails and any
 * incomplete trailing UTF-8 sequence). Caller frees returned buffers. */
void ds4_opencc_stream_init(ds4_opencc_stream *st, ds4_opencc *cc);
void ds4_opencc_stream_reset(ds4_opencc_stream *st);
void ds4_opencc_stream_free(ds4_opencc_stream *st);
char *ds4_opencc_stream_feed(
        ds4_opencc_stream *st,
        const char *text,
        size_t len,
        size_t *out_len);
char *ds4_opencc_stream_flush(ds4_opencc_stream *st, size_t *out_len);

#ifdef __cplusplus
}
#endif

#endif
