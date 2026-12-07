#include "ds4_ane.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#ifdef __linux__
#include <sys/ioctl.h>
#if defined(__has_include)
#if __has_include(<drm/drm.h>)
#include <drm/drm.h>
#define DS4_HAS_LINUX_DRM_H 1
#endif
#endif
#ifndef DS4_HAS_LINUX_DRM_H
#define DRM_IOCTL_BASE 'd'
#define DRM_COMMAND_BASE 0x40u
#define DRM_IOWR(nr, type) _IOWR(DRM_IOCTL_BASE, (nr), type)
struct drm_version {
    int version_major;
    int version_minor;
    int version_patchlevel;
    size_t name_len;
    char *name;
    size_t date_len;
    char *date;
    size_t desc_len;
    char *desc;
};
#define DRM_IOCTL_VERSION DRM_IOWR(0x00u, struct drm_version)
#endif
#endif

/* Verify UAPI struct sizes match kernel ane_accel.h ABI v2+ layout verbatim. */
typedef char ds4_ane_chk_bo_init[sizeof(struct ds4_ane_bo_init) == 24 ? 1 : -1];
typedef char ds4_ane_chk_bo_free[sizeof(struct ds4_ane_bo_free) == 8 ? 1 : -1];
typedef char ds4_ane_chk_section[sizeof(struct ds4_ane_section) == 24 ? 1 : -1];
typedef char ds4_ane_chk_bind[sizeof(struct ds4_ane_generic_bind) == 24 ? 1 : -1];
typedef char ds4_ane_chk_prog_load[sizeof(struct ds4_ane_prog_load) == 32 ? 1 : -1];
typedef char ds4_ane_chk_proc_create[sizeof(struct ds4_ane_proc_create) == 8 ? 1 : -1];
typedef char ds4_ane_chk_exec_io[sizeof(struct ds4_ane_exec_io) == 32 ? 1 : -1];
typedef char ds4_ane_chk_exec[sizeof(struct ds4_ane_exec) == 32 ? 1 : -1];
typedef char ds4_ane_chk_prog_lookup[sizeof(struct ds4_ane_prog_lookup) == 24 ? 1 : -1];

struct ds4_ane_ctx {
    ds4_ane_ops ops;
    ds4_ane_probe_info info;
    int fd;

    pthread_t worker;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    int worker_started;
    int stop;
    int job_pending;
    int job_done;
    int job_status;

    uint32_t job_prog_id;
    uint32_t job_proc_id;
    const struct ds4_ane_exec_io *job_ios;
    uint32_t job_io_count;
    ds4_ane_shared_expert_fn job_fn;
    void *job_user_data;
    const float *job_x;
    float *job_y;
    uint32_t job_n_tokens;
    uint32_t job_hidden_dim;
};

static int sys_open_dev(void *ctx, const char *path) {
    (void)ctx;
    if (!path || !path[0]) {
        errno = EINVAL;
        return -1;
    }
    return open(path, O_RDWR | O_CLOEXEC);
}

static void sys_close_dev(void *ctx, int fd) {
    (void)ctx;
    if (fd >= 0) close(fd);
}

#ifdef __linux__
static int sys_query_version(void *ctx, int fd, int *major, int *minor, int *patch,
                             char *name, size_t name_cap) {
    (void)ctx;
    char kname[64] = {0};
    struct drm_version v;
    memset(&v, 0, sizeof(v));
    v.name_len = sizeof(kname) - 1u;
    v.name = kname;
    if (ioctl(fd, DRM_IOCTL_VERSION, &v) < 0) return -errno;
    if (major) *major = v.version_major;
    if (minor) *minor = v.version_minor;
    if (patch) *patch = v.version_patchlevel;
    if (name && name_cap) {
        size_t len = v.name_len < name_cap - 1u ? v.name_len : name_cap - 1u;
        memcpy(name, kname, len);
        name[len] = '\0';
    }
    return 0;
}

static int sys_ioctl_prog_lookup(void *ctx, int fd, struct ds4_ane_prog_lookup *req) {
    (void)ctx;
    unsigned long cmd = DRM_IOWR(DRM_COMMAND_BASE + DS4_ANE_CMD_PROG_LOOKUP,
                                 struct ds4_ane_prog_lookup);
    return ioctl(fd, cmd, req) < 0 ? -errno : 0;
}

static int sys_ioctl_prog_load(void *ctx, int fd, struct ds4_ane_prog_load *req) {
    (void)ctx;
    unsigned long cmd = DRM_IOWR(DRM_COMMAND_BASE + DS4_ANE_CMD_PROG_LOAD,
                                 struct ds4_ane_prog_load);
    return ioctl(fd, cmd, req) < 0 ? -errno : 0;
}

static int sys_ioctl_proc_create(void *ctx, int fd, struct ds4_ane_proc_create *req) {
    (void)ctx;
    unsigned long cmd = DRM_IOWR(DRM_COMMAND_BASE + DS4_ANE_CMD_PROC_CREATE,
                                 struct ds4_ane_proc_create);
    return ioctl(fd, cmd, req) < 0 ? -errno : 0;
}

static int sys_ioctl_exec(void *ctx, int fd, struct ds4_ane_exec *req) {
    (void)ctx;
    unsigned long cmd = DRM_IOWR(DRM_COMMAND_BASE + DS4_ANE_CMD_EXEC,
                                 struct ds4_ane_exec);
    return ioctl(fd, cmd, req) < 0 ? -errno : 0;
}
#else
static int sys_query_version(void *ctx, int fd, int *major, int *minor, int *patch,
                             char *name, size_t name_cap) {
    (void)ctx; (void)fd; (void)major; (void)minor; (void)patch;
    (void)name; (void)name_cap;
    return -ENOTSUP;
}

static int sys_ioctl_prog_lookup(void *ctx, int fd, struct ds4_ane_prog_lookup *req) {
    (void)ctx; (void)fd; (void)req;
    return -ENOTSUP;
}

static int sys_ioctl_prog_load(void *ctx, int fd, struct ds4_ane_prog_load *req) {
    (void)ctx; (void)fd; (void)req;
    return -ENOTSUP;
}

static int sys_ioctl_proc_create(void *ctx, int fd, struct ds4_ane_proc_create *req) {
    (void)ctx; (void)fd; (void)req;
    return -ENOTSUP;
}

static int sys_ioctl_exec(void *ctx, int fd, struct ds4_ane_exec *req) {
    (void)ctx; (void)fd; (void)req;
    return -ENOTSUP;
}
#endif

static void resolve_ops(const ds4_ane_ops *override, ds4_ane_ops *out) {
    memset(out, 0, sizeof(*out));
    out->open_dev = (override && override->open_dev) ? override->open_dev : sys_open_dev;
    out->close_dev = (override && override->close_dev) ? override->close_dev : sys_close_dev;
    out->query_version = (override && override->query_version) ? override->query_version : sys_query_version;
    out->ioctl_prog_lookup = (override && override->ioctl_prog_lookup)
        ? override->ioctl_prog_lookup : sys_ioctl_prog_lookup;
    out->ioctl_prog_load = (override && override->ioctl_prog_load)
        ? override->ioctl_prog_load : sys_ioctl_prog_load;
    out->ioctl_proc_create = (override && override->ioctl_proc_create)
        ? override->ioctl_proc_create : sys_ioctl_proc_create;
    out->ioctl_exec = (override && override->ioctl_exec) ? override->ioctl_exec : sys_ioctl_exec;
    out->ctx = override ? override->ctx : NULL;
}

int ds4_ane_env_enabled(void) {
    const char *v = getenv("DS4_ANE");
    return v && strcmp(v, "1") == 0;
}

const char *ds4_ane_default_device_path(void) {
    const char *env = getenv("DS4_ANE_DEVICE");
    return (env && env[0]) ? env : "/dev/accel/accel0";
}

static int probe_opened(const ds4_ane_ops *ops, int fd, const char *path,
                        ds4_ane_probe_info *out) {
    int major = 0, minor = 0, patch = 0;
    char kname[32] = {0};
    int qrc = ops->query_version(ops->ctx, fd, &major, &minor, &patch,
                                 kname, sizeof(kname));
    if (qrc < 0) {
        snprintf(out->reason, sizeof(out->reason),
                 "DRM_IOCTL_VERSION failed: %s", strerror(-qrc));
        return qrc;
    }
    out->abi_major = major;
    out->abi_minor = minor;
    out->abi_patch = patch;
    snprintf(out->driver_name, sizeof(out->driver_name), "%s", kname[0] ? kname : "ane");
    if ((uint32_t)major < DS4_ANE_ABI_M2_MAJOR) {
        snprintf(out->reason, sizeof(out->reason),
                 "ABI v%d unsupported (need H14 ABI >= %u on %s)",
                 major, DS4_ANE_ABI_M2_MAJOR, path);
        return -EPROTO;
    }
    out->available = 1;
    out->supports_h14 = 1;
    out->supports_async_fence = ((uint32_t)major >= DS4_ANE_ABI_ASYNC_FENCE_MAJOR) ? 1 : 0;
    snprintf(out->reason, sizeof(out->reason),
             "H14 ANE ready (%s ABI v%d.%d.%d%s)",
             out->driver_name, major, minor, patch,
             out->supports_async_fence ? ", async-fence" : "");
    return 0;
}

int ds4_ane_probe(const ds4_ane_ops *ops_in, const char *dev_path, ds4_ane_probe_info *out) {
    if (!out) return -EINVAL;
    memset(out, 0, sizeof(*out));
    out->enabled_by_env = ds4_ane_env_enabled();
    const char *path = (dev_path && dev_path[0]) ? dev_path : ds4_ane_default_device_path();
    snprintf(out->device_path, sizeof(out->device_path), "%s", path);

    ds4_ane_ops ops;
    resolve_ops(ops_in, &ops);

    errno = 0;
    int fd = ops.open_dev(ops.ctx, path);
    if (fd < 0) {
        int err = errno ? errno : ENOENT;
        snprintf(out->reason, sizeof(out->reason),
                 "open(%s) failed: %s", path, strerror(err));
        return -err;
    }
    int rc = probe_opened(&ops, fd, path, out);
    ops.close_dev(ops.ctx, fd);
    return rc;
}

void ds4_ane_log_status(void) {
    if (!ds4_ane_env_enabled()) return;
    ds4_ane_probe_info info;
    if (ds4_ane_probe(NULL, NULL, &info) == 0 && info.available) {
        fprintf(stderr, "ds4 ane: %s (%s)\n", info.reason, info.device_path);
    } else {
        fprintf(stderr, "ds4 ane: ANE: not present, GPU-only (%s)\n",
                info.reason[0] ? info.reason : "unavailable");
    }
}

static void *ane_worker_main(void *arg) {
    ds4_ane_ctx *ctx = (ds4_ane_ctx *)arg;
    pthread_mutex_lock(&ctx->mu);
    for (;;) {
        while (!ctx->stop && !ctx->job_pending) {
            pthread_cond_wait(&ctx->cv, &ctx->mu);
        }
        if (ctx->stop) break;
        const uint32_t prog_id = ctx->job_prog_id;
        const uint32_t proc_id = ctx->job_proc_id;
        const struct ds4_ane_exec_io *ios = ctx->job_ios;
        const uint32_t count = ctx->job_io_count;
        ds4_ane_shared_expert_fn fn = ctx->job_fn;
        void *user_data = ctx->job_user_data;
        const float *x = ctx->job_x;
        float *y = ctx->job_y;
        const uint32_t n_tokens = ctx->job_n_tokens;
        const uint32_t hidden_dim = ctx->job_hidden_dim;
        ctx->job_pending = 0;
        pthread_mutex_unlock(&ctx->mu);

        int rc = 0;
        if (ctx->fd >= 0 && count > 0u) {
            rc = ds4_ane_exec_sync(ctx, prog_id, proc_id, 4u, 2000u, ios, count);
        } else if (fn) {
            rc = fn(user_data, x, y, n_tokens, hidden_dim);
        } else {
            rc = -ENOSYS;
        }

        pthread_mutex_lock(&ctx->mu);
        ctx->job_status = rc;
        ctx->job_done = 1;
        pthread_cond_broadcast(&ctx->cv);
    }
    pthread_mutex_unlock(&ctx->mu);
    return NULL;
}

ds4_ane_ctx *ds4_ane_open(const ds4_ane_ops *ops_in,
                          const char *dev_path,
                          ds4_ane_probe_info *info_out) {
    ds4_ane_ctx *ctx = (ds4_ane_ctx *)calloc(1u, sizeof(*ctx));
    if (!ctx) return NULL;
    ctx->fd = -1;
    resolve_ops(ops_in, &ctx->ops);
    ctx->info.enabled_by_env = ds4_ane_env_enabled();
    const char *path = (dev_path && dev_path[0]) ? dev_path : ds4_ane_default_device_path();
    snprintf(ctx->info.device_path, sizeof(ctx->info.device_path), "%s", path);

    errno = 0;
    int fd = ctx->ops.open_dev(ctx->ops.ctx, path);
    if (fd >= 0) {
        if (probe_opened(&ctx->ops, fd, path, &ctx->info) == 0) {
            ctx->fd = fd;
        } else {
            ctx->ops.close_dev(ctx->ops.ctx, fd);
        }
    } else {
        int err = errno ? errno : ENOENT;
        snprintf(ctx->info.reason, sizeof(ctx->info.reason),
                 "open(%s) failed: %s", path, strerror(err));
    }

    pthread_mutex_init(&ctx->mu, NULL);
    pthread_cond_init(&ctx->cv, NULL);
    if (pthread_create(&ctx->worker, NULL, ane_worker_main, ctx) == 0) {
        ctx->worker_started = 1;
    }
    if (info_out) *info_out = ctx->info;
    return ctx;
}

void ds4_ane_close(ds4_ane_ctx *ctx) {
    if (!ctx) return;
    if (ctx->worker_started) {
        pthread_mutex_lock(&ctx->mu);
        ctx->stop = 1;
        pthread_cond_broadcast(&ctx->cv);
        pthread_mutex_unlock(&ctx->mu);
        pthread_join(ctx->worker, NULL);
    }
    pthread_cond_destroy(&ctx->cv);
    pthread_mutex_destroy(&ctx->mu);
    if (ctx->fd >= 0) {
        ctx->ops.close_dev(ctx->ops.ctx, ctx->fd);
        ctx->fd = -1;
    }
    free(ctx);
}

int ds4_ane_load_or_lookup_program(ds4_ane_ctx *ctx,
                                   const uint8_t digest32[32],
                                   const struct ds4_ane_section *sections,
                                   uint32_t section_count,
                                   const struct ds4_ane_generic_bind *generics,
                                   uint32_t generic_count,
                                   uint32_t *prog_id_out,
                                   uint32_t *proc_id_out,
                                   int *cache_hit_out) {
    if (!ctx || ctx->fd < 0 || !digest32 || !prog_id_out || !proc_id_out) return -EINVAL;
    if (section_count > DS4_ANE_MAX_SECTIONS || generic_count > DS4_ANE_MAX_BINDS) return -EINVAL;

    struct ds4_ane_prog_lookup lk;
    memset(&lk, 0, sizeof(lk));
    lk.digest_ptr = (uint64_t)(uintptr_t)digest32;
    lk.digest_len = 32u;
    int rc = ctx->ops.ioctl_prog_lookup(ctx->ops.ctx, ctx->fd, &lk);
    if (rc < 0) return rc;

    uint32_t prog_id = 0;
    int cache_hit = 0;
    if (lk.found_out) {
        prog_id = lk.prog_id_out;
        cache_hit = 1;
    } else {
        if (!sections || section_count == 0u) return -EINVAL;
        struct ds4_ane_prog_load pl;
        memset(&pl, 0, sizeof(pl));
        pl.sections_ptr = (uint64_t)(uintptr_t)sections;
        pl.generic_ptr = generics ? (uint64_t)(uintptr_t)generics : 0ull;
        pl.section_count = section_count;
        pl.generic_count = generic_count;
        rc = ctx->ops.ioctl_prog_load(ctx->ops.ctx, ctx->fd, &pl);
        if (rc < 0) return rc;
        prog_id = pl.prog_id_out;
    }

    struct ds4_ane_proc_create pc;
    memset(&pc, 0, sizeof(pc));
    pc.prog_id = prog_id;
    rc = ctx->ops.ioctl_proc_create(ctx->ops.ctx, ctx->fd, &pc);
    if (rc < 0) return rc;

    *prog_id_out = prog_id;
    *proc_id_out = pc.proc_id_out;
    if (cache_hit_out) *cache_hit_out = cache_hit;
    return 0;
}

int ds4_ane_exec_sync(ds4_ane_ctx *ctx,
                      uint32_t prog_id,
                      uint32_t proc_id,
                      uint32_t priority,
                      uint32_t timeout_ms,
                      const struct ds4_ane_exec_io *ios,
                      uint32_t count) {
    if (!ctx || ctx->fd < 0 || !ios || count == 0u || count > DS4_ANE_MAX_BINDS) return -EINVAL;
    struct ds4_ane_exec ex;
    memset(&ex, 0, sizeof(ex));
    ex.prog_id = prog_id;
    ex.proc_id = proc_id;
    ex.priority = priority;
    ex.timeout_ms = timeout_ms;
    ex.count = count;
    ex.io_ptr = (uint64_t)(uintptr_t)ios;
    return ctx->ops.ioctl_exec(ctx->ops.ctx, ctx->fd, &ex);
}

int ds4_ane_submit_shared_expert_async(ds4_ane_ctx *ctx,
                                       uint32_t prog_id,
                                       uint32_t proc_id,
                                       const struct ds4_ane_exec_io *ios,
                                       uint32_t count,
                                       ds4_ane_shared_expert_fn fn,
                                       void *user_data,
                                       const float *x,
                                       float *y,
                                       uint32_t n_tokens,
                                       uint32_t hidden_dim) {
    if (!ctx || !ctx->worker_started) return -EINVAL;
    if (count > DS4_ANE_MAX_BINDS) return -EINVAL;
    if (!(ctx->fd >= 0 && count > 0u) && !fn) return -EINVAL;

    pthread_mutex_lock(&ctx->mu);
    ctx->job_done = 0;
    ctx->job_status = 0;
    ctx->job_prog_id = prog_id;
    ctx->job_proc_id = proc_id;
    ctx->job_ios = ios;
    ctx->job_io_count = count;
    ctx->job_fn = fn;
    ctx->job_user_data = user_data;
    ctx->job_x = x;
    ctx->job_y = y;
    ctx->job_n_tokens = n_tokens;
    ctx->job_hidden_dim = hidden_dim;
    ctx->job_pending = 1;
    pthread_cond_broadcast(&ctx->cv);
    pthread_mutex_unlock(&ctx->mu);
    return 0;
}

int ds4_ane_wait_shared_expert(ds4_ane_ctx *ctx, int *status_out) {
    if (!ctx || !ctx->worker_started) return -EINVAL;
    pthread_mutex_lock(&ctx->mu);
    while (!ctx->job_done) {
        pthread_cond_wait(&ctx->cv, &ctx->mu);
    }
    int status = ctx->job_status;
    pthread_mutex_unlock(&ctx->mu);
    if (status_out) *status_out = status;
    return status;
}
