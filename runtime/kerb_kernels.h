#ifndef KERB_KERNELS_H
#define KERB_KERNELS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Handles exchanged with generated Kerb C99. Tensor and weights handles
 * carry small integer ids that index fixed-capacity arena tables inside
 * kerb_kernels.c; generated code never sees kernel-internal pointers.
 * Single-threaded execution model: the runtime arena tables (weights,
 * tensors, slices, and interned strings) use unsynchronized static globals
 * bounded by fixed process-lifetime caps (KERB_MAX_WEIGHTS=256,
 * KERB_MAX_TENSORS=16384, KERB_MAX_SLICES=131072, KERB_MAX_STRINGS=4194304);
 * generated Kerb programs must not spawn threads calling runtime APIs, and
 * arena slots are reclaimed only at process exit. */
typedef struct {
    const char *data;
    int64_t len;
} KerbStr;

typedef struct {
    int64_t id;
    int64_t size;
} KerbWeights;

typedef struct {
    int64_t id;
    int64_t rank;
    int64_t dims[4];
} KerbTensor;

typedef struct {
    int64_t id;
    int64_t len;
} KerbSlice;

typedef struct {
    bool is_ok;
    KerbWeights value;
    KerbStr err;
} KerbToolResultWeights;

typedef struct {
    bool is_ok;
    KerbStr value;
    KerbStr err;
} KerbToolResultStr;

typedef struct {
    bool is_ok;
    bool value;
    KerbStr err;
} KerbToolResultBool;

/* Strings returned by value (kerb_fs_read, kerb_exec_cmd, kerb_exec_argv,
 * kerb_env_get, kerb_str_concat, kerb_int_to_str, kerb_arg_at) are owned by
 * the runtime string arena for the lifetime of the process and must not be
 * freed by callers. err.data on failure points to a string literal and must
 * not be freed. Tensor/weights arena entries are owned by the runtime for
 * the lifetime of the process. SIMD dispatch selects AVX2+FMA -> ARM NEON ->
 * portable scalar C99 (override with -DKERB_FORCE_SCALAR). */

/* weights_open: requires path.len > 0.
 * Ensures ok -> value.size is the file size; err -> err.len > 0.
 * weights_close releases the mapping (UnmapViewOfFile on _WIN32, munmap on POSIX)
 * and invalidates every previously derived tensor view for that weights handle
 * (further access through stale views fails closed with id == -1 / NULL data). */
KerbToolResultWeights kerb_weights_open(KerbStr path);
void kerb_weights_close(KerbWeights w);

/* weights_slice_f32: requires offset >= 0, rows > 0, cols > 0, and
 * offset + rows * cols * 4 <= w.size.
 * Ensures result.dims[0] == rows && result.dims[1] == cols (zero-copy view;
 * on invalid input result.id == -1). */
KerbTensor kerb_weights_slice_f32(KerbWeights w, int64_t offset, int64_t rows, int64_t cols);

/* weights_slice_f32_3d / weights_slice_f32_4d: zero-copy 3D/4D f32 views. */
KerbTensor kerb_weights_slice_f32_3d(KerbWeights w, int64_t offset, int64_t d0, int64_t d1, int64_t d2);
KerbTensor kerb_weights_slice_f32_4d(KerbWeights w, int64_t offset, int64_t b, int64_t h, int64_t t, int64_t d);

/* weights_dequant_q4: requires offset >= 0, rows > 0, cols > 0,
 * (rows * cols) % 2 == 0, rows * cols <= INT64_MAX, and
 * offset + (rows * cols) / 2 <= w.size.
 * Each byte unpacks to two f32 elements, low nibble first, converted
 * directly from the unsigned nibble value (0..15).
 * Ensures result.dims[0] == rows && result.dims[1] == cols (on invalid
 * input result.id == -1). */
KerbTensor kerb_weights_dequant_q4(KerbWeights w, int64_t offset, int64_t rows, int64_t cols);

/* matmul: requires a.dims[1] == b.dims[0]. Ensures result.dims[0] == a.dims[0] &&
 * result.dims[1] == b.dims[1] (on invalid input result.id == -1). */
KerbTensor kerb_matmul_f32(KerbTensor a, KerbTensor b);

/* 4D batched tensor operations (AVX2/FMA + OpenMP in kerb_kernels.c). */
KerbTensor kerb_matmul_batched_4d_f32(KerbTensor a, KerbTensor b);
KerbTensor kerb_transpose_4d_last2_f32(KerbTensor x);
KerbTensor kerb_scale_4d_f32(KerbTensor x, float factor);
KerbTensor kerb_softmax_4d_f32(KerbTensor x);
int64_t kerb_tensor_print_4d_f32(KerbTensor t);

/* tensor_add: requires a.rows == b.rows && a.cols == b.cols.
 * Ensures result.rows == a.rows && result.cols == a.cols. */
KerbTensor kerb_tensor_add_f32(KerbTensor a, KerbTensor b);

/* relu: ensures result.rows == x.rows && result.cols == x.cols. */
KerbTensor kerb_relu_f32(KerbTensor x);

/* softmax: row-wise. Ensures result.rows == x.rows && result.cols == x.cols. */
KerbTensor kerb_softmax_f32(KerbTensor x);

/* tensor_print: writes t row-by-row to stdout, space-separated %.7g
 * values with a newline after each row. Ensures result == 0 (an
 * invalid handle prints nothing and still returns 0). */
int64_t kerb_tensor_print_f32(KerbTensor t);

/* Tensor construction/inspection for embedders and tests: creates an
 * owned copy of data (result.id == -1 on invalid dims/allocation
 * failure or arena exhaustion); data accessor returns NULL for an
 * invalid handle. */
KerbTensor kerb_tensor_create_f32(const float *data, int64_t rows, int64_t cols);
const float *kerb_tensor_data_f32(KerbTensor tensor);

/* fs_read: requires path.len > 0. Ensures ok -> value is the file
 * contents; err -> err.len > 0. */
KerbToolResultStr kerb_fs_read(KerbStr path);

/* fs_write / fs_append: requires path.len > 0. Ensures ok -> value == true. */
KerbToolResultBool kerb_fs_write(KerbStr path, KerbStr content);
KerbToolResultBool kerb_fs_append(KerbStr path, KerbStr content);

/* exec_cmd: requires cmd.len > 0. Runs the command via popen and
 * captures stdout; a non-zero exit status is an err result. */
KerbToolResultStr kerb_exec_cmd(KerbStr cmd);

/* print: writes msg to stdout. Ensures result == 0. */
int64_t kerb_print(KerbStr msg);

/* path_safe: pure sandbox predicate. Rejects NUL bytes and ".." segments,
 * canonicalizes root and target via realpath (nearest existing parent for
 * non-existent paths, relative paths resolved against CWD), and requires
 * resolved target to equal root or start with root + "/". */
bool kerb_path_safe(KerbStr root, KerbStr target);

/* cmd_allowed: pure sandbox predicate for legacy shell strings. Rejects NUL
 * bytes, shell metacharacters (&, >, <, $, `, ;, |, \n, \r, (, )), and
 * shell quoting/escaping (", ', \), rejects wrapper programs (sh, bash, dash,
 * zsh, env, xargs, interpreters, ...) and dangerous flags/clusters/=-flags or
 * normalized paths resolving to sensitive system roots, and requires cmd to
 * match prefix on a word boundary (exact match or followed by ' '). */
bool kerb_cmd_allowed(KerbStr prefix, KerbStr cmd);

/* kerb_loop_cutpoint: no-op cut-point marker emitted around generated
 * while loops so Stage 6 (angr) can identify loop headers/exits and
 * force stack-homed live variables without -O3 unrolling. */
void kerb_loop_cutpoint(int64_t phase, int64_t loop_id, void **ptrs, int64_t count);

/* Verified slices: zero-initialized constructors, value-copy clone helpers,
 * checked accessors (for C tests), and zero-cost proven-unchecked inline
 * accessors (for Stage 4 C99). OOM/arena exhaustion fails closed via abort(). */
#define KERB_MAX_SLICES 131072
extern void *g_kerb_slice_ptrs[KERB_MAX_SLICES];

KerbSlice kerb_slice_zeros_int(int64_t n);
KerbSlice kerb_slice_zeros_f32(int64_t n);
KerbSlice kerb_slice_zeros_bool(int64_t n);
KerbSlice kerb_slice_zeros_str(int64_t n);
KerbSlice kerb_slice_clone_i64(KerbSlice s);
KerbSlice kerb_slice_clone_f32(KerbSlice s);
KerbSlice kerb_slice_clone_bool(KerbSlice s);
KerbSlice kerb_slice_clone_str(KerbSlice s);
int64_t kerb_slice_get_int(KerbSlice s, int64_t idx);
void kerb_slice_set_int(KerbSlice s, int64_t idx, int64_t val);
float kerb_slice_get_f32(KerbSlice s, int64_t idx);
void kerb_slice_set_f32(KerbSlice s, int64_t idx, float val);
bool kerb_slice_get_bool(KerbSlice s, int64_t idx);
void kerb_slice_set_bool(KerbSlice s, int64_t idx, bool val);
KerbStr kerb_slice_get_str(KerbSlice s, int64_t idx);
void kerb_slice_set_str(KerbSlice s, int64_t idx, KerbStr val);

static inline int64_t kerb_slice_get_int_unchecked(KerbSlice s, int64_t idx) {
    return ((const int64_t *)g_kerb_slice_ptrs[s.id])[idx];
}
static inline void kerb_slice_set_int_unchecked(KerbSlice s, int64_t idx, int64_t val) {
    ((int64_t *)g_kerb_slice_ptrs[s.id])[idx] = val;
}
static inline float kerb_slice_get_f32_unchecked(KerbSlice s, int64_t idx) {
    return ((const float *)g_kerb_slice_ptrs[s.id])[idx];
}
static inline void kerb_slice_set_f32_unchecked(KerbSlice s, int64_t idx, float val) {
    ((float *)g_kerb_slice_ptrs[s.id])[idx] = val;
}
static inline bool kerb_slice_get_bool_unchecked(KerbSlice s, int64_t idx) {
    return ((const bool *)g_kerb_slice_ptrs[s.id])[idx];
}
static inline void kerb_slice_set_bool_unchecked(KerbSlice s, int64_t idx, bool val) {
    ((bool *)g_kerb_slice_ptrs[s.id])[idx] = val;
}
static inline KerbStr kerb_slice_get_str_unchecked(KerbSlice s, int64_t idx) {
    return ((const KerbStr *)g_kerb_slice_ptrs[s.id])[idx];
}
static inline void kerb_slice_set_str_unchecked(KerbSlice s, int64_t idx, KerbStr val) {
    ((KerbStr *)g_kerb_slice_ptrs[s.id])[idx] = val;
}

/* Everyday stdlib, CLI args & self-hosting primitives (v1.4-v1.6). */
void kerb_init_args(int argc, char **argv);
int64_t kerb_arg_count(void);
KerbStr kerb_arg_at(int64_t i);
/* All returned selected strings are arena-owned copies, valid until exit. */
KerbStr kerb_str_concat(KerbStr a, KerbStr b);
KerbStr kerb_int_to_str(int64_t n);
/* env_get copies the variable value into the runtime string arena so later
 * setenv/unsetenv calls cannot invalidate a previously returned string. */
KerbToolResultStr kerb_env_get(KerbStr name);
int64_t kerb_str_byte_at(KerbStr s, int64_t i);
KerbStr kerb_str_slice(KerbStr s, int64_t start, int64_t end);
int64_t kerb_exec_cmd_status(KerbStr cmd);
/* exec_argv runs without a shell; returned strings use the runtime string arena. */
KerbToolResultStr kerb_exec_argv(KerbStr prog, KerbSlice args);
bool kerb_argv_allowed(KerbStr prog, KerbSlice args, KerbStr allowed_prog);
int64_t kerb_exec_argv_status(KerbStr prog, KerbSlice args, KerbStr out_path, KerbStr err_path);
int64_t kerb_fs_unlink(KerbStr path);
int64_t kerb_fs_mkdir(KerbStr path);
KerbStr kerb_fs_mkdtemp(KerbStr prefix);
int64_t kerb_fs_rmdir_tree(KerbStr path);
KerbStr kerb_fs_realpath(KerbStr path);
KerbStr kerb_fs_cwd(void);
bool kerb_fs_is_dir(KerbStr path);
bool kerb_fs_is_symlink(KerbStr path);
KerbToolResultStr kerb_fs_list_dir(KerbStr path);
int64_t kerb_fs_copy(KerbStr src, KerbStr dst);
int64_t kerb_fs_rename(KerbStr src, KerbStr dst);

/* Host sandbox policy (`--sandbox --policy <file.toml>`, v2.6.1): generated
 * main() installs this once before calling kerb_main(). When enabled,
 * kerb_path_safe and fs_read/fs_write/fs_append require the canonical path
 * to fall inside one of the policy roots; legacy exec_cmd/exec_cmd_status
 * are denied; kerb_argv_allowed and exec_argv enforce strict allowlisting
 * against cmds (exact prog, subcommand, flags, and path-arg containment). */
typedef struct {
    const char *prog;
    const char *const *subcommands;
    int64_t nsubcommands;
    const char *const *flags;
    int64_t nflags;
    bool allow_path_args;
} KerbPolicyCmd;

void kerb_set_sandbox_policy(const char *const *roots, int64_t nroots,
                             const KerbPolicyCmd *cmds, int64_t ncmds);
int64_t kerb_getpid(void);

#endif
