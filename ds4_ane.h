#ifndef DS4_ANE_H
#define DS4_ANE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Linux Apple H14 ANE (/dev/accel/accel*) UAPI definitions matching
 * drivers/accel/ane / uapi/drm/ane_accel.h ABI v2+ (T6021 / M2 Max).
 */
#define DS4_ANE_ABI_M2_MAJOR          2u
#define DS4_ANE_ABI_ASYNC_FENCE_MAJOR 3u
#define DS4_ANE_MAX_SECTIONS          16u
#define DS4_ANE_MAX_BINDS             64u

#define DS4_ANE_CMD_BO_INIT           0x1u
#define DS4_ANE_CMD_BO_FREE           0x2u
#define DS4_ANE_CMD_SUBMIT            0x3u
#define DS4_ANE_CMD_PROG_LOAD         0x4u
#define DS4_ANE_CMD_PROC_CREATE       0x5u
#define DS4_ANE_CMD_EXEC              0x6u
#define DS4_ANE_CMD_PROG_LOOKUP       0x7u

struct ds4_ane_bo_init {
    uint32_t handle;
    uint32_t pad;
    uint64_t size;
    uint64_t offset;
};

struct ds4_ane_bo_free {
    uint32_t handle;
    uint32_t pad;
};

struct ds4_ane_section {
    uint32_t id;
    uint32_t bo_handle;
    uint64_t size;
    uint64_t offset;
};

struct ds4_ane_generic_bind {
    uint32_t buffer_id;
    uint32_t bo_handle;
    uint32_t type;
    uint32_t pad;
    uint64_t size;
};

struct ds4_ane_prog_load {
    uint64_t sections_ptr;
    uint64_t generic_ptr;
    uint32_t section_count;
    uint32_t generic_count;
    uint32_t prog_id_out;
    uint32_t pad;
};

struct ds4_ane_proc_create {
    uint32_t prog_id;
    uint32_t proc_id_out;
};

struct ds4_ane_exec_io {
    uint32_t buffer_id;
    uint32_t bo_handle;
    uint32_t type;
    uint32_t flags;
    uint64_t dma;
    uint64_t size;
};

struct ds4_ane_exec {
    uint32_t prog_id;
    uint32_t proc_id;
    uint32_t priority;
    uint32_t timeout_ms;
    uint32_t count;
    uint32_t pad;
    uint64_t io_ptr;
};

struct ds4_ane_prog_lookup {
    uint64_t digest_ptr;
    uint32_t digest_len;
    uint32_t pad;
    uint32_t found_out;
    uint32_t prog_id_out;
};

typedef struct {
    int available;
    int enabled_by_env;
    int abi_major;
    int abi_minor;
    int abi_patch;
    int supports_h14;
    int supports_async_fence;
    char device_path[128];
    char driver_name[32];
    char reason[128];
} ds4_ane_probe_info;

/*
 * Injectable device operations table so unit tests can verify UAPI calls,
 * ABI v2/v3 version gating, PROG_LOOKUP caching, and async worker overlap
 * without kernel hardware present. NULL falls back to real Linux ioctl ops.
 */
typedef struct {
    int (*open_dev)(void *ctx, const char *path);
    void (*close_dev)(void *ctx, int fd);
    int (*query_version)(void *ctx, int fd, int *major, int *minor, int *patch,
                         char *name, size_t name_cap);
    int (*ioctl_prog_lookup)(void *ctx, int fd, struct ds4_ane_prog_lookup *req);
    int (*ioctl_prog_load)(void *ctx, int fd, struct ds4_ane_prog_load *req);
    int (*ioctl_proc_create)(void *ctx, int fd, struct ds4_ane_proc_create *req);
    int (*ioctl_exec)(void *ctx, int fd, struct ds4_ane_exec *req);
    void *ctx;
} ds4_ane_ops;

typedef struct ds4_ane_ctx ds4_ane_ctx;

typedef int (*ds4_ane_shared_expert_fn)(void *user_data,
                                        const float *x,
                                        float *y,
                                        uint32_t n_tokens,
                                        uint32_t hidden_dim);

int ds4_ane_env_enabled(void);
const char *ds4_ane_default_device_path(void);
int ds4_ane_probe(const ds4_ane_ops *ops, const char *dev_path, ds4_ane_probe_info *out);
void ds4_ane_log_status(void);

ds4_ane_ctx *ds4_ane_open(const ds4_ane_ops *ops,
                          const char *dev_path,
                          ds4_ane_probe_info *info_out);
void ds4_ane_close(ds4_ane_ctx *ctx);

int ds4_ane_load_or_lookup_program(ds4_ane_ctx *ctx,
                                   const uint8_t digest32[32],
                                   const struct ds4_ane_section *sections,
                                   uint32_t section_count,
                                   const struct ds4_ane_generic_bind *generics,
                                   uint32_t generic_count,
                                   uint32_t *prog_id_out,
                                   uint32_t *proc_id_out,
                                   int *cache_hit_out);

int ds4_ane_exec_sync(ds4_ane_ctx *ctx,
                      uint32_t prog_id,
                      uint32_t proc_id,
                      uint32_t priority,
                      uint32_t timeout_ms,
                      const struct ds4_ane_exec_io *ios,
                      uint32_t count);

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
                                       uint32_t hidden_dim);

int ds4_ane_wait_shared_expert(ds4_ane_ctx *ctx, int *status_out);

#ifdef __cplusplus
}
#endif

#endif
