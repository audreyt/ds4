#include "ds4_ane.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures = 0;

static void check(int cond, const char *name) {
    if (!cond) {
        fprintf(stderr, "FAIL: %s\n", name);
        failures++;
    }
}

typedef struct {
    int mock_fd;
    int major;
    int minor;
    int patch;
    int lookup_hits;
    int load_calls;
    int proc_calls;
    int exec_calls;
    uint32_t next_prog_id;
    uint32_t next_proc_id;
    int cached_valid;
    uint8_t cached_digest[32];
    uint32_t cached_prog_id;
    uint32_t last_exec_prog;
    uint32_t last_exec_proc;
    uint32_t last_exec_count;
} mock_ane_state;

static int mock_open_dev(void *ctx, const char *path) {
    (void)path;
    mock_ane_state *st = (mock_ane_state *)ctx;
    if (st->mock_fd < 0) {
        errno = ENOENT;
        return -1;
    }
    return st->mock_fd;
}

static void mock_close_dev(void *ctx, int fd) {
    (void)ctx;
    (void)fd;
}

static int mock_query_version(void *ctx, int fd, int *major, int *minor, int *patch,
                              char *name, size_t name_cap) {
    (void)fd;
    mock_ane_state *st = (mock_ane_state *)ctx;
    *major = st->major;
    *minor = st->minor;
    *patch = st->patch;
    snprintf(name, name_cap, "ane");
    return 0;
}

static int mock_prog_lookup(void *ctx, int fd, struct ds4_ane_prog_lookup *req) {
    (void)fd;
    mock_ane_state *st = (mock_ane_state *)ctx;
    const uint8_t *d = (const uint8_t *)(uintptr_t)req->digest_ptr;
    if (st->cached_valid && req->digest_len == 32u &&
        memcmp(d, st->cached_digest, 32u) == 0) {
        req->found_out = 1u;
        req->prog_id_out = st->cached_prog_id;
        st->lookup_hits++;
    } else {
        req->found_out = 0u;
        req->prog_id_out = 0u;
    }
    return 0;
}

static int mock_prog_load(void *ctx, int fd, struct ds4_ane_prog_load *req) {
    (void)fd;
    mock_ane_state *st = (mock_ane_state *)ctx;
    st->load_calls++;
    req->prog_id_out = ++st->next_prog_id;
    return 0;
}

static int mock_proc_create(void *ctx, int fd, struct ds4_ane_proc_create *req) {
    (void)fd;
    mock_ane_state *st = (mock_ane_state *)ctx;
    st->proc_calls++;
    req->proc_id_out = ++st->next_proc_id + (req->prog_id * 10u);
    return 0;
}

static int mock_exec(void *ctx, int fd, struct ds4_ane_exec *req) {
    (void)fd;
    mock_ane_state *st = (mock_ane_state *)ctx;
    st->exec_calls++;
    st->last_exec_prog = req->prog_id;
    st->last_exec_proc = req->proc_id;
    st->last_exec_count = req->count;
    return 0;
}

static ds4_ane_ops make_mock_ops(mock_ane_state *st) {
    ds4_ane_ops ops = {
        .open_dev = mock_open_dev,
        .close_dev = mock_close_dev,
        .query_version = mock_query_version,
        .ioctl_prog_lookup = mock_prog_lookup,
        .ioctl_prog_load = mock_prog_load,
        .ioctl_proc_create = mock_proc_create,
        .ioctl_exec = mock_exec,
        .ctx = st,
    };
    return ops;
}

static int cpu_shared_expert_ref(void *user_data,
                                 const float *x,
                                 float *y,
                                 uint32_t n_tokens,
                                 uint32_t hidden_dim) {
    int *called = (int *)user_data;
    if (called) *called = 1;
    for (uint32_t i = 0; i < n_tokens * hidden_dim; i++) {
        float g = x[i];
        float s = g / (1.0f + expf(-g));
        y[i] = s * (0.5f * g);
    }
    return 0;
}

int main(void) {
    /* 1. Missing device fallback must be non-fatal and report unavailable cleanly. */
    ds4_ane_probe_info info;
    int rc = ds4_ane_probe(NULL, "/nonexistent/accel/ane0", &info);
    check(rc < 0 && info.available == 0 && info.supports_h14 == 0, "missing dev probe");

    /* Verify DS4_ANE=1 clean status log does not fail when hardware is absent. */
    setenv("DS4_ANE", "1", 1);
    setenv("DS4_ANE_DEVICE", "/nonexistent/accel/ane0", 1);
    ds4_ane_log_status();
    unsetenv("DS4_ANE_DEVICE");

    /* 2. Reject ABI v1 (M1 driver) cleanly. */
    mock_ane_state m1 = { .mock_fd = 42, .major = 1, .minor = 0, .patch = 0 };
    ds4_ane_ops m1_ops = make_mock_ops(&m1);
    rc = ds4_ane_probe(&m1_ops, "/dev/accel/accel0", &info);
    check(rc == -EPROTO && !info.available && !info.supports_h14, "reject abi v1");

    /* 3. Accept H14 ABI v2 and verify PROG_LOOKUP miss -> LOAD -> EXEC + cache hit. */
    mock_ane_state m2 = { .mock_fd = 42, .major = 2, .minor = 1, .patch = 0, .next_prog_id = 100 };
    ds4_ane_ops m2_ops = make_mock_ops(&m2);
    ds4_ane_ctx *ctx = ds4_ane_open(&m2_ops, "/dev/accel/accel0", &info);
    check(ctx != NULL && info.available && info.supports_h14 && !info.supports_async_fence,
          "h14 abi v2 probe");

    const uint8_t digest[32] = { 0x11, 0x22, 0x33, 0x44 };
    struct ds4_ane_section sec = { .id = 0u, .bo_handle = 7u, .size = 4096u, .offset = 0u };
    struct ds4_ane_generic_bind gbind = { .buffer_id = 1u, .bo_handle = 8u, .type = 0u, .size = 2048u };
    uint32_t prog_id = 0, proc_id = 0;
    int hit = -1;
    rc = ds4_ane_load_or_lookup_program(ctx, digest, &sec, 1u, &gbind, 1u,
                                        &prog_id, &proc_id, &hit);
    check(rc == 0 && hit == 0 && prog_id == 101u && m2.load_calls == 1 && m2.proc_calls == 1,
          "prog lookup miss -> load -> proc_create");

    /* Simulate second call hitting PROG_LOOKUP cache and skipping PROG_LOAD. */
    memcpy(m2.cached_digest, digest, 32u);
    m2.cached_valid = 1;
    m2.cached_prog_id = prog_id;
    uint32_t prog_id2 = 0, proc_id2 = 0;
    int hit2 = -1;
    rc = ds4_ane_load_or_lookup_program(ctx, digest, NULL, 0u, NULL, 0u,
                                        &prog_id2, &proc_id2, &hit2);
    check(rc == 0 && hit2 == 1 && prog_id2 == 101u && m2.load_calls == 1 && m2.lookup_hits == 1,
          "prog lookup hit skips load");

    /* 4. Async shared-expert EXEC dispatch + wait cleanly completes and increments ioctl count. */
    struct ds4_ane_exec_io ios[2] = {
        { .buffer_id = 0u, .bo_handle = 10u, .type = 0u, .size = 1024u },
        { .buffer_id = 1u, .bo_handle = 11u, .type = 1u, .size = 1024u },
    };
    rc = ds4_ane_submit_shared_expert_async(ctx, prog_id2, proc_id2, ios, 2u,
                                            NULL, NULL, NULL, NULL, 1u, 512u);
    check(rc == 0, "async ioctl submit");
    int wait_status = -1;
    rc = ds4_ane_wait_shared_expert(ctx, &wait_status);
    check(rc == 0 && wait_status == 0 && m2.exec_calls == 1 && m2.last_exec_count == 2u,
          "async ioctl wait");
    ds4_ane_close(ctx);

    /* 5. Async ABI v3 hook detection and fallback shared-expert compute when fd unavailable. */
    mock_ane_state m3 = { .mock_fd = 43, .major = 3, .minor = 0, .patch = 0 };
    ds4_ane_ops m3_ops = make_mock_ops(&m3);
    rc = ds4_ane_probe(&m3_ops, "/dev/accel/accel0", &info);
    check(rc == 0 && info.supports_h14 && info.supports_async_fence, "h14 abi v3 async fence");

    ds4_ane_ctx *no_hw = ds4_ane_open(NULL, "/nonexistent/accel/ane0", &info);
    check(no_hw != NULL && !info.available, "no-hw ctx open");
    float x[4] = { 1.0f, -1.0f, 2.0f, 0.0f };
    float y[4] = { 0 };
    int fn_called = 0;
    rc = ds4_ane_submit_shared_expert_async(no_hw, 0u, 0u, NULL, 0u,
                                            cpu_shared_expert_ref, &fn_called,
                                            x, y, 1u, 4u);
    check(rc == 0, "async fallback submit");
    rc = ds4_ane_wait_shared_expert(no_hw, &wait_status);
    check(rc == 0 && wait_status == 0 && fn_called == 1 && fabsf(y[3]) < 1e-6f && y[0] > 0.3f,
          "async fallback swiglu result");
    ds4_ane_close(no_hw);

    if (failures) {
        fprintf(stderr, "test_ane_h14: %d failure(s)\n", failures);
        return 1;
    }
    printf("test_ane_h14: all checks passed\n");
    return 0;
}
