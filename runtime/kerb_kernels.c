#if !defined(_WIN32)
#define _POSIX_C_SOURCE 200809L
#define _DEFAULT_SOURCE 1
#endif
#include "kerb_kernels.h"
#include <ctype.h>
#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#if !defined(_WIN32_WINNT) || _WIN32_WINNT < 0x0600
#undef _WIN32_WINNT
#define _WIN32_WINNT 0x0600
#endif
#include <direct.h>
#include <errno.h>
#include <io.h>
#include <process.h>
#include <windows.h>
#ifndef PATH_MAX
#define PATH_MAX MAX_PATH
#endif
#define kerb_popen _popen
#define kerb_pclose _pclose
#else
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#define kerb_popen popen
#define kerb_pclose pclose
#endif
static void kerb_fatal(const char *msg) {
    fprintf(stderr, "kerb runtime fatal: %s\n", msg);
    abort();
}
/* Host sandbox policy state (v2.6.1 `--sandbox --policy <file.toml>`). */
static bool g_policy_enabled = false;
static const char *const *g_policy_roots = NULL;
static const KerbPolicyCmd *g_policy_cmds = NULL;
static int64_t g_policy_nroots = 0;
static int64_t g_policy_ncmds = 0;
void kerb_set_sandbox_policy(const char *const *roots, int64_t nroots,
                             const KerbPolicyCmd *cmds, int64_t ncmds) {
    g_policy_roots = roots;
    g_policy_cmds = cmds;
    g_policy_nroots = nroots > 0 ? nroots : 0;
    g_policy_ncmds = ncmds > 0 ? ncmds : 0;
    g_policy_enabled = true;
}
static KerbStr kerb_cstr(const char *s) {
    KerbStr ks;
    ks.data = s;
    ks.len = s != NULL ? (int64_t)strlen(s) : 0;
    return ks;
}
static bool kerb_path_safe_raw(KerbStr root, KerbStr target);
static bool kerb_policy_path_ok(KerbStr target) {
    if (!g_policy_enabled) return true;
    for (int64_t i = 0; i < g_policy_nroots; i++) {
        if (g_policy_roots != NULL && g_policy_roots[i] != NULL &&
            g_policy_roots[i][0] != '\0' &&
            kerb_path_safe_raw(kerb_cstr(g_policy_roots[i]), target)) {
            return true;
        }
    }
    return false;
}
static bool kerb_policy_cmd_ok(KerbStr cmd) {
    (void)cmd;
    /* Legacy shell commands are denied whenever host sandbox policy is active. */
    return !g_policy_enabled;
}
static bool kerb_str_in_list(KerbStr s, const char *const *list, int64_t n) {
    if (list == NULL || n <= 0) return false;
    for (int64_t i = 0; i < n; i++) {
        if (list[i] != NULL && (int64_t)strlen(list[i]) == s.len &&
            (s.len == 0 || memcmp(list[i], s.data, (size_t)s.len) == 0)) {
            return true;
        }
    }
    return false;
}
#if !defined(KERB_FORCE_SCALAR) && defined(__AVX2__) && defined(__FMA__)
#define KERB_SIMD_AVX2 1
#include <immintrin.h>
#elif !defined(KERB_FORCE_SCALAR) && defined(__ARM_NEON)
#define KERB_SIMD_NEON 1
#include <arm_neon.h>
#else
#define KERB_SIMD_SCALAR 1
#endif
#if defined(_OPENMP)
#include <omp.h>
#endif
#define KERB_MAX_WEIGHTS 64
#define KERB_MAX_TENSORS 1024
#define KERB_OMP_THRESHOLD 4096
typedef struct {
    bool in_use;
    const void *map;
    int64_t size;
    uint64_t generation;
#if defined(_WIN32)
    HANDLE file_handle;
    HANDLE map_handle;
#endif
} WeightsEntry;
typedef struct {
    bool in_use;
    float *data;
    int64_t rank;
    int64_t dims[4];
    int64_t weights_id; /* owning weights slot, or -1 for owned tensors */
    uint64_t weights_gen;
} TensorEntry;
static WeightsEntry kerb_weights_table[KERB_MAX_WEIGHTS];
static TensorEntry kerb_tensor_table[KERB_MAX_TENSORS];
static KerbStr kerb_str_literal(const char *text) {
    KerbStr result;
    result.data = text;
    result.len = (int64_t)strlen(text);
    return result;
}
static char *kerb_dup_cstr(KerbStr text) {
    char *copy;
    if (text.data == NULL || text.len < 0) {
        return NULL;
    }
    if (memchr(text.data, '\0', (size_t)text.len) != NULL) {
        return NULL;
    }
    copy = (char *)malloc((size_t)text.len + 1u);
    if (copy == NULL) {
        return NULL;
    }
    memcpy(copy, text.data, (size_t)text.len);
    copy[text.len] = '\0';
    return copy;
}
static char *kerb_dup_cstr_nonempty(KerbStr text) {
    return text.len <= 0 ? NULL : kerb_dup_cstr(text);
}
static KerbWeights kerb_weights_handle(int64_t id, int64_t size) {
    KerbWeights handle;
    handle.id = id;
    handle.size = size;
    return handle;
}
static KerbTensor kerb_tensor_handle(int64_t id, int64_t rank, const int64_t *dims) {
    KerbTensor handle;
    int64_t i;
    handle.id = id;
    handle.rank = rank;
    for (i = 0; i < 4; i++) {
        handle.dims[i] = (dims != NULL && i < rank) ? dims[i] : 0;
    }
    return handle;
}
static KerbTensor kerb_invalid_tensor_dims(int64_t rank, const int64_t *dims) {
    return kerb_tensor_handle(-1, rank, dims);
}
static KerbTensor kerb_invalid_tensor_2d(int64_t rows, int64_t cols) {
    int64_t d[2];
    d[0] = rows;
    d[1] = cols;
    return kerb_invalid_tensor_dims(2, d);
}
static WeightsEntry *kerb_weights_entry(KerbWeights handle) {
    if (handle.id < 0 || handle.id >= KERB_MAX_WEIGHTS) {
        return NULL;
    }
    if (!kerb_weights_table[handle.id].in_use) {
        return NULL;
    }
    return &kerb_weights_table[handle.id];
}
static TensorEntry *kerb_tensor_entry(KerbTensor handle) {
    TensorEntry *te;
    if (handle.id < 0 || handle.id >= KERB_MAX_TENSORS) {
        return NULL;
    }
    te = &kerb_tensor_table[handle.id];
    if (!te->in_use || te->data == NULL) {
        return NULL;
    }
    if (te->weights_id >= 0) {
        if (te->weights_id >= KERB_MAX_WEIGHTS) {
            return NULL;
        }
        if (!kerb_weights_table[te->weights_id].in_use ||
            kerb_weights_table[te->weights_id].generation != te->weights_gen ||
            kerb_weights_table[te->weights_id].map == NULL) {
            return NULL;
        }
    }
    return te;
}
static int64_t kerb_free_weights_slot(void) {
    int64_t i;
    for (i = 0; i < KERB_MAX_WEIGHTS; i++) {
        if (!kerb_weights_table[i].in_use) {
            return i;
        }
    }
    return -1;
}
static int kerb_range_ok(KerbWeights handle, int64_t offset, uint64_t bytes) {
    WeightsEntry *entry = kerb_weights_entry(handle);
    if (entry == NULL || offset < 0 || offset > entry->size) {
        return 0;
    }
    return bytes <= (uint64_t)(entry->size - offset);
}
static int kerb_element_count_dims(int64_t rank, const int64_t *dims, uint64_t *out) {
    uint64_t total = 1u;
    int64_t i;
    if (rank < 2 || rank > 4 || dims == NULL) {
        return 0;
    }
    for (i = 0; i < rank; i++) {
        if (dims[i] <= 0 || total > (uint64_t)-1 / (uint64_t)dims[i]) {
            return 0;
        }
        total *= (uint64_t)dims[i];
    }
    *out = total;
    return 1;
}
static KerbTensor kerb_new_tensor_dims(int64_t rank, const int64_t *dims, float **data_out) {
    uint64_t elements;
    int64_t i;
    *data_out = NULL;
    if (!kerb_element_count_dims(rank, dims, &elements) ||
        elements > (uint64_t)-1 / sizeof(float)) {
        return kerb_invalid_tensor_dims(rank, dims);
    }
    for (i = 0; i < KERB_MAX_TENSORS; i++) {
        if (!kerb_tensor_table[i].in_use) {
            float *data = (float *)malloc((size_t)elements * sizeof(float));
            int64_t k;
            if (data == NULL) {
                return kerb_invalid_tensor_dims(rank, dims);
            }
            kerb_tensor_table[i].in_use = true;
            kerb_tensor_table[i].data = data;
            kerb_tensor_table[i].rank = rank;
            kerb_tensor_table[i].weights_id = -1;
            kerb_tensor_table[i].weights_gen = 0;
            for (k = 0; k < 4; k++) {
                kerb_tensor_table[i].dims[k] = k < rank ? dims[k] : 0;
            }
            *data_out = data;
            return kerb_tensor_handle(i, rank, dims);
        }
    }
    return kerb_invalid_tensor_dims(rank, dims);
}
static KerbTensor kerb_view_tensor_dims(KerbWeights w, int64_t offset, int64_t rank, const int64_t *dims) {
    WeightsEntry *entry;
    uint64_t elements;
    int64_t i;
    if (!kerb_element_count_dims(rank, dims, &elements) ||
        elements > (uint64_t)-1 / 4u || !kerb_range_ok(w, offset, elements * 4u)) {
        return kerb_invalid_tensor_dims(rank, dims);
    }
    entry = kerb_weights_entry(w);
    if (entry == NULL || entry->map == NULL) {
        return kerb_invalid_tensor_dims(rank, dims);
    }
    const char *raw_ptr = (const char *)entry->map + offset;
    if (((uintptr_t)raw_ptr % offsetof(struct { char c; float f; }, f)) != 0) {
        kerb_fatal("unaligned f32 weight slice offset");
    }
    for (i = 0; i < KERB_MAX_TENSORS; i++) {
        if (!kerb_tensor_table[i].in_use) {
            int64_t k;
            kerb_tensor_table[i].in_use = true;
            kerb_tensor_table[i].data = (float *)raw_ptr;
            kerb_tensor_table[i].rank = rank;
            kerb_tensor_table[i].weights_id = w.id;
            kerb_tensor_table[i].weights_gen = entry->generation;
            for (k = 0; k < 4; k++) {
                kerb_tensor_table[i].dims[k] = k < rank ? dims[k] : 0;
            }
            return kerb_tensor_handle(i, rank, dims);
        }
    }
    return kerb_invalid_tensor_dims(rank, dims);
}
KerbToolResultWeights kerb_weights_open(KerbStr path) {
    KerbToolResultWeights result;
    char *path_c;
    int64_t slot;
    const void *map = NULL;
    int64_t file_size = 0;
    result.is_ok = false;
    result.value = kerb_weights_handle(-1, 0);
    if (!kerb_policy_path_ok(path)) {
        result.err = kerb_str_literal("sandbox policy: path outside allowlist");
        return result;
    }
    result.err = kerb_str_literal("weights_open: cannot open file");
    path_c = kerb_dup_cstr_nonempty(path);
    if (path_c == NULL) {
        return result;
    }
#if defined(_WIN32)
    HANDLE fh = CreateFileA(path_c, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    free(path_c);
    if (fh == INVALID_HANDLE_VALUE) {
        return result;
    }
    LARGE_INTEGER li;
    if (!GetFileSizeEx(fh, &li) || li.QuadPart < 0) {
        CloseHandle(fh);
        return result;
    }
    file_size = (int64_t)li.QuadPart;
    slot = kerb_free_weights_slot();
    if (slot < 0) {
        CloseHandle(fh);
        result.err = kerb_str_literal("weights_open: out of weight slots");
        return result;
    }
    HANDLE mh = NULL;
    if (file_size > 0) {
        mh = CreateFileMappingA(fh, NULL, PAGE_READONLY, 0, 0, NULL);
        if (mh == NULL) {
            CloseHandle(fh);
            result.err = kerb_str_literal("weights_open: cannot map file");
            return result;
        }
        map = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
        if (map == NULL) {
            CloseHandle(mh);
            CloseHandle(fh);
            result.err = kerb_str_literal("weights_open: cannot map file");
            return result;
        }
    }
    kerb_weights_table[slot].in_use = true;
    kerb_weights_table[slot].map = map;
    kerb_weights_table[slot].size = file_size;
    kerb_weights_table[slot].generation++;
    kerb_weights_table[slot].file_handle = fh;
    kerb_weights_table[slot].map_handle = mh;
#else
    int fd;
    struct stat st;
    fd = open(path_c, O_RDONLY);
    free(path_c);
    if (fd < 0 || fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        if (fd >= 0) {
            close(fd);
        }
        return result;
    }
    file_size = (int64_t)st.st_size;
    slot = kerb_free_weights_slot();
    if (slot < 0) {
        close(fd);
        result.err = kerb_str_literal("weights_open: out of weight slots");
        return result;
    }
    if (file_size > 0) {
        map = mmap(NULL, (size_t)file_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (map == MAP_FAILED) {
            close(fd);
            result.err = kerb_str_literal("weights_open: cannot map file");
            return result;
        }
    }
    close(fd);
    kerb_weights_table[slot].in_use = true;
    kerb_weights_table[slot].map = map;
    kerb_weights_table[slot].size = file_size;
    kerb_weights_table[slot].generation++;
#endif
    result.is_ok = true;
    result.value = kerb_weights_handle(slot, file_size);
    result.err.data = NULL;
    result.err.len = 0;
    return result;
}
void kerb_weights_close(KerbWeights handle) {
    WeightsEntry *entry = kerb_weights_entry(handle);
    if (entry == NULL) {
        return;
    }
    for (int64_t i = 0; i < KERB_MAX_TENSORS; i++)
        if (kerb_tensor_table[i].in_use && kerb_tensor_table[i].weights_id == handle.id) {
            kerb_tensor_table[i].data = NULL; kerb_tensor_table[i].in_use = false; kerb_tensor_table[i].weights_id = -1; kerb_tensor_table[i].weights_gen = 0;
        }
#if defined(_WIN32)
    if (entry->map != NULL) UnmapViewOfFile(entry->map);
    if (entry->map_handle != NULL) CloseHandle(entry->map_handle);
    if (entry->file_handle != NULL && entry->file_handle != INVALID_HANDLE_VALUE) CloseHandle(entry->file_handle);
    entry->file_handle = NULL;
    entry->map_handle = NULL;
#else
    if (entry->map != NULL && entry->size > 0) {
        (void)munmap((void *)entry->map, (size_t)entry->size);
    }
#endif
    entry->generation++;
    entry->map = NULL;
    entry->size = 0;
    entry->in_use = false;
}
KerbTensor kerb_weights_slice_f32(KerbWeights w, int64_t offset, int64_t rows, int64_t cols) {
    int64_t d[2];
    d[0] = rows;
    d[1] = cols;
    return kerb_view_tensor_dims(w, offset, 2, d);
}
KerbTensor kerb_weights_slice_f32_3d(KerbWeights w, int64_t offset, int64_t d0, int64_t d1, int64_t d2) {
    int64_t d[3];
    d[0] = d0;
    d[1] = d1;
    d[2] = d2;
    return kerb_view_tensor_dims(w, offset, 3, d);
}
KerbTensor kerb_weights_slice_f32_4d(KerbWeights w, int64_t offset, int64_t b, int64_t h, int64_t t, int64_t d) {
    int64_t dims[4];
    dims[0] = b;
    dims[1] = h;
    dims[2] = t;
    dims[3] = d;
    return kerb_view_tensor_dims(w, offset, 4, dims);
}
KerbTensor kerb_weights_dequant_q4(KerbWeights w, int64_t offset, int64_t rows, int64_t cols) {
    WeightsEntry *entry;
    uint64_t elements;
    uint64_t i;
    float *data = NULL;
    int64_t d[2];
    KerbTensor result;
    d[0] = rows;
    d[1] = cols;
    if (!kerb_element_count_dims(2, d, &elements) || elements % 2u != 0u) {
        return kerb_invalid_tensor_2d(rows, cols);
    }
    if (!kerb_range_ok(w, offset, elements / 2u)) {
        return kerb_invalid_tensor_2d(rows, cols);
    }
    entry = kerb_weights_entry(w);
    result = kerb_new_tensor_dims(2, d, &data);
    if (data == NULL) {
        return result;
    }
    for (i = 0; i < elements; i++) {
        unsigned char byte =
            ((const unsigned char *)entry->map)[offset + (int64_t)(i / 2u)];
        unsigned int nibble = (i % 2u == 0u) ? (byte & 0x0fu) : (byte >> 4);
        data[i] = (float)nibble;
    }
    return result;
}
KerbTensor kerb_tensor_create_f32(const float *data, int64_t rows, int64_t cols) {
    float *copy = NULL;
    int64_t d[2];
    KerbTensor result;
    uint64_t elements;
    d[0] = rows;
    d[1] = cols;
    if (data == NULL || !kerb_element_count_dims(2, d, &elements)) {
        return kerb_invalid_tensor_2d(rows, cols);
    }
    result = kerb_new_tensor_dims(2, d, &copy);
    if (copy == NULL) {
        return result;
    }
    memcpy(copy, data, (size_t)elements * sizeof(float));
    return result;
}
const float *kerb_tensor_data_f32(KerbTensor tensor) {
    TensorEntry *entry = kerb_tensor_entry(tensor);
    if (entry == NULL) {
        return NULL;
    }
    return entry->data;
}
static void kerb_matmul_row(const float *arow, const float *bmat, float *orow, int64_t K, int64_t N) {
    int64_t k;
    for (k = 0; k < K; k++) {
        int64_t j = 0;
        float aik = arow[k];
#if defined(KERB_SIMD_AVX2)
        __m256 av = _mm256_set1_ps(aik);
        for (; j + 8 <= N; j += 8) {
            __m256 bv = _mm256_loadu_ps(bmat + k * N + j);
            __m256 cv = _mm256_loadu_ps(orow + j);
            _mm256_storeu_ps(orow + j, _mm256_fmadd_ps(av, bv, cv));
        }
#elif defined(KERB_SIMD_NEON)
        float32x4_t av = vdupq_n_f32(aik);
        for (; j + 4 <= N; j += 4) {
            float32x4_t bv = vld1q_f32(bmat + k * N + j);
            float32x4_t cv = vld1q_f32(orow + j);
#if defined(__aarch64__)
            vst1q_f32(orow + j, vfmaq_f32(cv, av, bv));
#else
            vst1q_f32(orow + j, vmlaq_f32(cv, av, bv));
#endif
        }
#endif
        for (; j < N; j++) {
            orow[j] += aik * bmat[k * N + j];
        }
    }
}
KerbTensor kerb_matmul_f32(KerbTensor a, KerbTensor b) {
    TensorEntry *ea = kerb_tensor_entry(a);
    TensorEntry *eb = kerb_tensor_entry(b);
    float *out = NULL;
    int64_t d[2];
    KerbTensor result;
    int64_t i;
    int64_t M = a.dims[0], K = a.dims[1], N = b.dims[1];
    d[0] = M;
    d[1] = N;
    if (ea == NULL || eb == NULL || a.rank != 2 || b.rank != 2 || K != b.dims[0]) {
        return kerb_invalid_tensor_dims(2, d);
    }
    result = kerb_new_tensor_dims(2, d, &out);
    if (out == NULL) {
        return result;
    }
    memset(out, 0, (size_t)M * (size_t)N * sizeof(float));
#if defined(_OPENMP)
    uint64_t work = (uint64_t)M * (uint64_t)K * (uint64_t)N;
#pragma omp parallel for schedule(static) if (work >= KERB_OMP_THRESHOLD)
#endif
    for (i = 0; i < M; i++) {
        kerb_matmul_row(ea->data + i * K, eb->data, out + i * N, K, N);
    }
    return result;
}
KerbTensor kerb_matmul_batched_4d_f32(KerbTensor a, KerbTensor b) {
    TensorEntry *ea = kerb_tensor_entry(a);
    TensorEntry *eb = kerb_tensor_entry(b);
    float *out = NULL;
    int64_t d[4];
    KerbTensor result;
    int64_t B = a.dims[0], H = a.dims[1], M = a.dims[2], K = a.dims[3], N = b.dims[3];
    int64_t total_rows;
    int64_t idx;
    d[0] = B;
    d[1] = H;
    d[2] = M;
    d[3] = N;
    if (ea == NULL || eb == NULL || a.rank != 4 || b.rank != 4 ||
        B != b.dims[0] || H != b.dims[1] || K != b.dims[2]) {
        return kerb_invalid_tensor_dims(4, d);
    }
    result = kerb_new_tensor_dims(4, d, &out);
    if (out == NULL) {
        return result;
    }
    memset(out, 0, (size_t)B * (size_t)H * (size_t)M * (size_t)N * sizeof(float));
    total_rows = B * H * M;
#if defined(_OPENMP)
    uint64_t work = (uint64_t)total_rows * (uint64_t)K * (uint64_t)N;
#pragma omp parallel for schedule(static) if (work >= KERB_OMP_THRESHOLD)
#endif
    for (idx = 0; idx < total_rows; idx++) {
        int64_t bh = idx / M;
        int64_t i = idx % M;
        const float *pa = ea->data + (bh * M + i) * K;
        const float *pb = eb->data + bh * K * N;
        float *po = out + (bh * M + i) * N;
        kerb_matmul_row(pa, pb, po, K, N);
    }
    return result;
}
KerbTensor kerb_transpose_4d_last2_f32(KerbTensor x) {
    TensorEntry *ex = kerb_tensor_entry(x);
    float *out = NULL;
    int64_t d[4];
    KerbTensor result;
    int64_t B = x.dims[0], H = x.dims[1], T = x.dims[2], D = x.dims[3];
    int64_t bh_total;
    int64_t idx;
    d[0] = B;
    d[1] = H;
    d[2] = D;
    d[3] = T;
    if (ex == NULL || x.rank != 4) {
        return kerb_invalid_tensor_dims(4, d);
    }
    result = kerb_new_tensor_dims(4, d, &out);
    if (out == NULL) {
        return result;
    }
    bh_total = B * H * D;
#if defined(_OPENMP)
    uint64_t work = (uint64_t)bh_total * (uint64_t)T;
#pragma omp parallel for schedule(static) if (work >= KERB_OMP_THRESHOLD)
#endif
    for (idx = 0; idx < bh_total; idx++) {
        int64_t bh = idx / D;
        int64_t col = idx % D;
        int64_t t;
        const float *src = ex->data + bh * T * D + col;
        float *dst = out + idx * T;
        for (t = 0; t < T; t++) {
            dst[t] = src[t * D];
        }
    }
    return result;
}
KerbTensor kerb_scale_4d_f32(KerbTensor x, float factor) {
    TensorEntry *ex = kerb_tensor_entry(x);
    float *out = NULL;
    KerbTensor result;
    uint64_t elements = 0;
    int64_t n;
    int64_t i;
    if (ex == NULL || x.rank != 4) {
        return kerb_invalid_tensor_dims(4, x.dims);
    }
    result = kerb_new_tensor_dims(4, x.dims, &out);
    if (out == NULL) {
        return result;
    }
    (void)kerb_element_count_dims(4, x.dims, &elements);
    n = (int64_t)elements;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (elements >= KERB_OMP_THRESHOLD)
#endif
    for (i = 0; i < n; i++) {
        out[i] = ex->data[i] * factor;
    }
    return result;
}
KerbTensor kerb_tensor_add_f32(KerbTensor a, KerbTensor b) {
    TensorEntry *ea = kerb_tensor_entry(a);
    TensorEntry *eb = kerb_tensor_entry(b);
    float *out = NULL;
    KerbTensor result;
    uint64_t elements = 0;
    uint64_t i = 0;
    if (ea == NULL || eb == NULL || a.rank != 2 || b.rank != 2 ||
        a.dims[0] != b.dims[0] || a.dims[1] != b.dims[1]) {
        return kerb_invalid_tensor_dims(2, a.dims);
    }
    result = kerb_new_tensor_dims(2, a.dims, &out);
    if (out == NULL) {
        return result;
    }
    (void)kerb_element_count_dims(2, a.dims, &elements);
#if defined(KERB_SIMD_AVX2)
    for (; i + 8 <= elements; i += 8) {
        _mm256_storeu_ps(out + i, _mm256_add_ps(_mm256_loadu_ps(ea->data + i), _mm256_loadu_ps(eb->data + i)));
    }
#elif defined(KERB_SIMD_NEON)
    for (; i + 4 <= elements; i += 4) {
        vst1q_f32(out + i, vaddq_f32(vld1q_f32(ea->data + i), vld1q_f32(eb->data + i)));
    }
#endif
    for (; i < elements; i++) {
        out[i] = ea->data[i] + eb->data[i];
    }
    return result;
}
KerbTensor kerb_relu_f32(KerbTensor x) {
    TensorEntry *ex = kerb_tensor_entry(x);
    float *out = NULL;
    KerbTensor result;
    uint64_t elements = 0;
    uint64_t i = 0;
    if (ex == NULL || x.rank != 2) {
        return kerb_invalid_tensor_dims(2, x.dims);
    }
    result = kerb_new_tensor_dims(2, x.dims, &out);
    if (out == NULL) {
        return result;
    }
    (void)kerb_element_count_dims(2, x.dims, &elements);
#if defined(KERB_SIMD_AVX2)
    __m256 zv = _mm256_setzero_ps();
    for (; i + 8 <= elements; i += 8) {
        _mm256_storeu_ps(out + i, _mm256_max_ps(_mm256_loadu_ps(ex->data + i), zv));
    }
#elif defined(KERB_SIMD_NEON)
    float32x4_t zv = vdupq_n_f32(0.0f);
    for (; i + 4 <= elements; i += 4) {
        vst1q_f32(out + i, vmaxq_f32(vld1q_f32(ex->data + i), zv));
    }
#endif
    for (; i < elements; i++) {
        out[i] = ex->data[i] > 0.0f ? ex->data[i] : 0.0f;
    }
    return result;
}
static void kerb_softmax_row(const float *row, float *orow, int64_t cols) {
    float max, sum = 0.0f;
    int64_t j;
    if (cols <= 0) return;
    max = row[0];
    for (j = 1; j < cols; j++) if (row[j] > max || isnan(row[j])) max = row[j];
    if (!isfinite(max)) {
        /* All entries -inf or one +inf/NaN: avoid NaN propagation. */
        if (isinf(max) && max > 0.0f) {
            float count = 0.0f;
            for (j = 0; j < cols; j++) { orow[j] = (row[j] > 0.0f && isinf(row[j])) ? 1.0f : 0.0f; count += orow[j]; }
            for (j = 0; j < cols; j++) orow[j] = count > 0.0f ? orow[j] / count : 0.0f;
        } else if (isinf(max)) {
            float uniform = 1.0f / (float)cols;
            for (j = 0; j < cols; j++) orow[j] = uniform;
        } else {
            for (j = 0; j < cols; j++) orow[j] = 0.0f;
        }
        return;
    }
    for (j = 0; j < cols; j++) { orow[j] = expf(row[j] - max); sum += orow[j]; }
    if (!(sum > 0.0f) || !isfinite(sum)) {
        float uniform = 1.0f / (float)cols;
        for (j = 0; j < cols; j++) orow[j] = uniform;
        return;
    }
    for (j = 0; j < cols; j++) orow[j] /= sum;
}
KerbTensor kerb_softmax_f32(KerbTensor x) {
    TensorEntry *ex = kerb_tensor_entry(x);
    float *out = NULL;
    KerbTensor result;
    int64_t rows = x.dims[0], cols = x.dims[1];
    int64_t i;
    if (ex == NULL || x.rank != 2) {
        return kerb_invalid_tensor_dims(2, x.dims);
    }
    result = kerb_new_tensor_dims(2, x.dims, &out);
    if (out == NULL) {
        return result;
    }
    for (i = 0; i < rows; i++) {
        kerb_softmax_row(ex->data + i * cols, out + i * cols, cols);
    }
    return result;
}
KerbTensor kerb_softmax_4d_f32(KerbTensor x) {
    TensorEntry *ex = kerb_tensor_entry(x);
    float *out = NULL;
    KerbTensor result;
    int64_t nrows;
    int64_t cols = x.dims[3];
    int64_t i;
    if (ex == NULL || x.rank != 4) {
        return kerb_invalid_tensor_dims(4, x.dims);
    }
    result = kerb_new_tensor_dims(4, x.dims, &out);
    if (out == NULL) {
        return result;
    }
    nrows = x.dims[0] * x.dims[1] * x.dims[2];
#if defined(_OPENMP)
    uint64_t work = (uint64_t)nrows * (uint64_t)cols;
#pragma omp parallel for schedule(static) if (work >= KERB_OMP_THRESHOLD)
#endif
    for (i = 0; i < nrows; i++) {
        kerb_softmax_row(ex->data + i * cols, out + i * cols, cols);
    }
    return result;
}
int64_t kerb_tensor_print_f32(KerbTensor tensor) {
    TensorEntry *entry = kerb_tensor_entry(tensor);
    int64_t i;
    int64_t j;
    if (entry == NULL || tensor.rank != 2) {
        return 0;
    }
    for (i = 0; i < tensor.dims[0]; i++) {
        for (j = 0; j < tensor.dims[1]; j++) {
            printf("%.7g%s", (double)entry->data[i * tensor.dims[1] + j],
                   j + 1 < tensor.dims[1] ? " " : "\n");
        }
    }
    (void)fflush(stdout);
    return 0;
}
int64_t kerb_tensor_print_4d_f32(KerbTensor tensor) {
    TensorEntry *entry = kerb_tensor_entry(tensor);
    int64_t b, h, t, d;
    if (entry == NULL || tensor.rank != 4) {
        return 0;
    }
    for (b = 0; b < tensor.dims[0]; b++) {
        for (h = 0; h < tensor.dims[1]; h++) {
            int64_t base = ((b * tensor.dims[1] + h) * tensor.dims[2]) * tensor.dims[3];
            printf("[%lld, %lld]\n", (long long)b, (long long)h);
            for (t = 0; t < tensor.dims[2]; t++) {
                for (d = 0; d < tensor.dims[3]; d++) {
                    printf("%.7g%s", (double)entry->data[base + t * tensor.dims[3] + d],
                           d + 1 < tensor.dims[3] ? " " : "\n");
                }
            }
        }
    }
    (void)fflush(stdout);
    return 0;
}
static char *kerb_read_all(FILE *stream, int64_t *len_out) {
    size_t capacity = 4096;
    size_t len = 0;
    char *buffer = (char *)malloc(capacity);
    if (buffer == NULL) {
        return NULL;
    }
    for (;;) {
        size_t nread;
        if (len >= (size_t)INT64_MAX) { free(buffer); return NULL; }
        if (len >= capacity - 1u) {
            char *grown;
            if (capacity > SIZE_MAX / 2u || capacity > (size_t)INT64_MAX / 2u) { free(buffer); return NULL; }
            capacity *= 2u;
            grown = (char *)realloc(buffer, capacity);
            if (grown == NULL) { free(buffer); return NULL; }
            buffer = grown;
        }
        nread = fread(buffer + len, 1, capacity - len - 1u, stream);
        if (nread > (size_t)INT64_MAX - len) { free(buffer); return NULL; }
        len += nread;
        if (nread == 0) {
            break;
        }
    }
    if (len > (size_t)INT64_MAX) { free(buffer); return NULL; }
    buffer[len] = '\0';
    *len_out = (int64_t)len;
    return buffer;
}
static KerbStr kerb_intern_owned(char *buf, int64_t len);
KerbToolResultStr kerb_fs_read(KerbStr path) {
    KerbToolResultStr result;
    char *path_c;
    FILE *stream;
    int64_t len = 0;
    char *buffer;
    result.is_ok = false;
    result.value.data = NULL;
    result.value.len = 0;
    if (!kerb_policy_path_ok(path)) {
        result.err = kerb_str_literal("sandbox policy: path outside allowlist");
        return result;
    }
    result.err = kerb_str_literal("fs_read: cannot read file");
    path_c = kerb_dup_cstr_nonempty(path);
    if (path_c == NULL) {
        return result;
    }
    stream = fopen(path_c, "rb");
    free(path_c);
    if (stream == NULL) {
        return result;
    }
    buffer = kerb_read_all(stream, &len);
    fclose(stream);
    if (buffer == NULL) {
        return result;
    }
    result.is_ok = true;
    result.value = kerb_intern_owned(buffer, len);
    result.err.data = NULL;
    result.err.len = 0;
    return result;
}
static KerbToolResultBool kerb_fs_write_mode(KerbStr path, KerbStr content, const char *mode) {
    KerbToolResultBool result;
    char *path_c;
    FILE *stream;
    result.is_ok = false;
    result.value = false;
    if (!kerb_policy_path_ok(path)) {
        result.err = kerb_str_literal("sandbox policy: path outside allowlist");
        return result;
    }
    result.err = kerb_str_literal("fs_write: cannot write file");
    path_c = kerb_dup_cstr_nonempty(path);
    if (path_c == NULL || content.len < 0 || (content.len > 0 && content.data == NULL)) {
        free(path_c);
        return result;
    }
    stream = fopen(path_c, mode);
    free(path_c);
    if (stream == NULL) {
        return result;
    }
    if (content.len > 0 &&
        fwrite(content.data, 1, (size_t)content.len, stream) != (size_t)content.len) {
        fclose(stream);
        return result;
    }
    if (fclose(stream) != 0) {
        return result;
    }
    result.is_ok = true;
    result.value = true;
    result.err.data = NULL;
    result.err.len = 0;
    return result;
}
KerbToolResultBool kerb_fs_write(KerbStr path, KerbStr content) {
    return kerb_fs_write_mode(path, content, "wb");
}
KerbToolResultBool kerb_fs_append(KerbStr path, KerbStr content) {
    return kerb_fs_write_mode(path, content, "ab");
}
KerbToolResultStr kerb_exec_cmd(KerbStr cmd) {
    KerbToolResultStr result;
    char *cmd_c;
    FILE *stream;
    int64_t len = 0;
    char *buffer;
    int status;
    result.is_ok = false;
    result.value.data = NULL;
    result.value.len = 0;
    if (!kerb_policy_cmd_ok(cmd)) {
        result.err = kerb_str_literal("sandbox policy: command outside allowlist");
        return result;
    }
    result.err = kerb_str_literal("exec_cmd: command failed");
    cmd_c = kerb_dup_cstr_nonempty(cmd);
    if (cmd_c == NULL) {
        return result;
    }
    stream = kerb_popen(cmd_c, "r");
    free(cmd_c);
    if (stream == NULL) {
        return result;
    }
    buffer = kerb_read_all(stream, &len);
    status = kerb_pclose(stream);
    if (buffer == NULL || status != 0) {
        free(buffer);
        return result;
    }
    result.is_ok = true;
    result.value = kerb_intern_owned(buffer, len);
    result.err.data = NULL;
    result.err.len = 0;
    return result;
}
static int kerb_has_dotdot_segment(KerbStr text) {
    int64_t i = 0;
    while (i < text.len) {
        int64_t j = i;
        while (j < text.len && text.data[j] != '/'
#if defined(_WIN32)
               && text.data[j] != '\\'
#endif
        ) {
            j++;
        }
        if (j - i == 2 && text.data[i] == '.' && text.data[i + 1] == '.') {
            return 1;
        }
        i = j + 1;
    }
    return 0;
}
static void kerb_collapse_slashes(char *p) {
    char *dst = p;
    bool prev_slash = false;
    while (*p != '\0') {
        if (*p == '/') {
            if (!prev_slash) *dst++ = '/';
            prev_slash = true;
        } else {
            *dst++ = *p;
            prev_slash = false;
        }
        p++;
    }
    *dst = '\0';
}
static bool kerb_push_tail_seg(char *tail, size_t cap, size_t *tail_len, const char *seg) {
    size_t slen = strlen(seg);
    if (slen == 0 || strcmp(seg, ".") == 0) return true;
    if (strcmp(seg, "..") == 0 || slen + 1u + *tail_len >= cap) return false;
    memmove(tail + slen + (*tail_len > 0 ? 1u : 0u), tail, *tail_len + 1u);
    memcpy(tail, seg, slen);
    if (*tail_len > 0) tail[slen] = '/';
    *tail_len += slen + (*tail_len > 0 ? 1u : 0u);
    return true;
}
static bool kerb_join_resolved(const char *base, const char *tail, size_t tail_len, char out[PATH_MAX]) {
    size_t blen = strlen(base);
    if (tail_len == 0) {
        if (blen >= PATH_MAX) return false;
        memcpy(out, base, blen + 1u);
        return true;
    }
    bool need_sep = (blen == 0 || base[blen - 1] != '/');
    if (blen + (need_sep ? 1u : 0u) + tail_len >= PATH_MAX) return false;
    memcpy(out, base, blen);
    if (need_sep) out[blen++] = '/';
    memcpy(out + blen, tail, tail_len + 1u);
    return true;
}
#if defined(_WIN32)
static bool kerb_win32_final_path(const char *path, char out[PATH_MAX]) {
    HANDLE h = CreateFileA(path, 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           NULL, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, NULL);
    if (h == INVALID_HANDLE_VALUE) return false;
    char raw_final[PATH_MAX];
    DWORD n = GetFinalPathNameByHandleA(h, raw_final, (DWORD)sizeof(raw_final),
                                        FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
    CloseHandle(h);
    if (n == 0 || n >= (DWORD)sizeof(raw_final)) return false;
    const char *src = raw_final;
    bool is_unc = false;
    if (strncmp(raw_final, "\\\\?\\UNC\\", 8) == 0) { src = raw_final + 8; is_unc = true; }
    else if (strncmp(raw_final, "\\\\?\\", 4) == 0) { src = raw_final + 4; }
    size_t pos = 0, slen = strlen(src);
    if (is_unc) { out[pos++] = '/'; out[pos++] = '/'; }
    if (pos + slen >= PATH_MAX) return false;
    memcpy(out + pos, src, slen + 1u);
    for (char *p = out + pos; *p != '\0'; p++) { if (*p == '\\') *p = '/'; }
    kerb_collapse_slashes(out + (is_unc ? 1 : 0));
    size_t len = strlen(out);
    while (len > 3 && out[len - 1] == '/') out[--len] = '\0';
    return true;
}
static bool kerb_resolve_nearest(KerbStr raw, char out[PATH_MAX]) {
    char buf[PATH_MAX], base[PATH_MAX], tail[PATH_MAX];
    size_t tail_len = 0, blen;
    char *copy = kerb_dup_cstr(raw);
    if (copy == NULL || raw.len <= 0 || memchr(raw.data, '\0', (size_t)raw.len) != NULL ||
        _fullpath(buf, copy, PATH_MAX) == NULL) {
        free(copy);
        return false;
    }
    free(copy);
    for (char *p = buf; *p != '\0'; p++) { if (*p == '\\') *p = '/'; }
    bool is_unc = (buf[0] == '/' && buf[1] == '/');
    kerb_collapse_slashes(buf + (is_unc ? 1 : 0));
    blen = strlen(buf);
    while (blen > 3 && buf[blen - 1] == '/') buf[--blen] = '\0';
    tail[0] = '\0';
    for (;;) {
        if (kerb_win32_final_path(buf, base)) break;
        DWORD attrs = GetFileAttributesA(buf);
        if (attrs != INVALID_FILE_ATTRIBUTES && (attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0) return false;
        char *slash = strrchr(buf, '/');
        if (slash == NULL || (is_unc && slash <= buf + 1)) return false;
        if (!kerb_push_tail_seg(tail, sizeof(tail), &tail_len, slash + 1)) return false;
        if (slash == buf + 2 && buf[1] == ':') {
            buf[3] = '\0';
            if (!kerb_win32_final_path(buf, base)) return false;
            break;
        }
        *slash = '\0';
    }
    return kerb_join_resolved(base, tail, tail_len, out);
}
#else
static bool kerb_resolve_nearest(KerbStr raw, char out[PATH_MAX]) {
    char buf[PATH_MAX], base[PATH_MAX], tail[PATH_MAX];
    size_t tail_len = 0, blen;
    if (raw.data == NULL || raw.len <= 0 || memchr(raw.data, '\0', (size_t)raw.len) != NULL) return false;
    if (raw.data[0] == '/') {
        if ((size_t)raw.len >= sizeof(buf)) return false;
        memcpy(buf, raw.data, (size_t)raw.len);
        buf[raw.len] = '\0';
    } else {
        if (getcwd(buf, sizeof(buf)) == NULL) return false;
        blen = strlen(buf);
        if (blen + 1u + (size_t)raw.len >= sizeof(buf)) return false;
        if (blen == 0 || buf[blen - 1] != '/') buf[blen++] = '/';
        memcpy(buf + blen, raw.data, (size_t)raw.len);
        buf[blen + (size_t)raw.len] = '\0';
    }
    kerb_collapse_slashes(buf);
    tail[0] = '\0';
    for (;;) {
        if (realpath(buf, base) != NULL) break;
        struct stat lst;
        if (lstat(buf, &lst) == 0 && S_ISLNK(lst.st_mode)) return false;
        char *slash = strrchr(buf, '/');
        if (slash == NULL) return false;
        if (!kerb_push_tail_seg(tail, sizeof(tail), &tail_len, slash + 1)) return false;
        if (slash == buf) { buf[1] = '\0'; if (realpath(buf, base) == NULL) return false; break; }
        *slash = '\0';
    }
    return kerb_join_resolved(base, tail, tail_len, out);
}
#endif
static bool kerb_path_safe_raw(KerbStr root, KerbStr target) {
    char rbuf[PATH_MAX], tbuf[PATH_MAX];
    if (root.data == NULL || target.data == NULL || root.len <= 0 || target.len <= 0) return false;
    if (memchr(root.data, '\0', (size_t)root.len) != NULL ||
        memchr(target.data, '\0', (size_t)target.len) != NULL) return false;
    if (kerb_has_dotdot_segment(target)) return false;
    if (!kerb_resolve_nearest(root, rbuf) || !kerb_resolve_nearest(target, tbuf)) return false;
    size_t rlen = strlen(rbuf), tlen = strlen(tbuf);
#if defined(_WIN32)
    if (tlen < rlen) return false;
    for (size_t i = 0; i < rlen; i++) {
        if (tolower((unsigned char)tbuf[i]) != tolower((unsigned char)rbuf[i])) return false;
    }
    if (rlen == 3 && rbuf[1] == ':' && rbuf[2] == '/') return true;
    return tlen == rlen || tbuf[rlen] == '/';
#else
    if (rlen == 1 && rbuf[0] == '/') return tlen >= 1 && tbuf[0] == '/';
    if (tlen < rlen || memcmp(tbuf, rbuf, rlen) != 0) return false;
    return tlen == rlen || tbuf[rlen] == '/';
#endif
}
bool kerb_path_safe(KerbStr root, KerbStr target) {
    if (!kerb_path_safe_raw(root, target)) return false;
    if (g_policy_enabled && !kerb_policy_path_ok(target)) return false;
    return true;
}
static bool kerb_has_shell_meta(const char *data, int64_t len) {
    for (int64_t i = 0; i < len; i++) {
        char ch = data[i];
        if (ch == '&' || ch == '>' || ch == '<' || ch == '$' || ch == '`' ||
            ch == ';' || ch == '|' || ch == '\n' || ch == '\r' || ch == '(' || ch == ')' ||
            ch == '"' || ch == '\'' || ch == '\\') {
            return true;
        }
    }
    return false;
}
static bool kerb_tok_eq(const char *tok, size_t len, const char *lit) {
    size_t l = strlen(lit);
    return len == l && memcmp(tok, lit, l) == 0;
}
static bool kerb_tok_contains(const char *tok, size_t len, const char *needle) {
    size_t nlen = strlen(needle);
    if (nlen == 0 || len < nlen) return false;
    for (size_t i = 0; i + nlen <= len; i++) {
        if (memcmp(tok + i, needle, nlen) == 0) return true;
    }
    return false;
}
static bool kerb_match_sensitive_root(const char *p, size_t len) {
    static const char *const bad[] = {"/etc", "/root", "/proc", "/sys", "/dev", "/boot", "/bin", "/sbin", "/usr/bin", "/usr/sbin"};
    size_t i = 0;
    if (len == 0 || p[0] != '/') return false;
    while (i + 1 < len && p[i] == '/' && p[i + 1] == '/') i++;
    if (len - i == 1 && p[i] == '/') return true;
    for (size_t r = 0; r < sizeof(bad) / sizeof(bad[0]); r++) {
        size_t rl = strlen(bad[r]);
        if (len - i >= rl && memcmp(p + i, bad[r], rl) == 0 && (len - i == rl || p[i + rl] == '/')) return true;
    }
    return false;
}
static bool kerb_is_sensitive_abs_path(const char *tok, size_t len) {
    char rbuf[PATH_MAX];
    if (len == 0) return false;
    if (kerb_match_sensitive_root(tok, len)) return true;
    if (tok[0] == '/' || memchr(tok, '/', len) != NULL) {
        KerbStr ks = {tok, (int64_t)len};
        if (!kerb_resolve_nearest(ks, rbuf)) return true;
        if (kerb_match_sensitive_root(rbuf, strlen(rbuf))) return true;
    }
    return false;
}
static bool kerb_is_wrapper_prog(const char *tok, size_t len) {
    static const char *const bad[] = {
        "env", "xargs", "sh", "bash", "zsh", "dash", "fish", "csh", "ksh", "tcsh",
        "cmd", "cmd.exe", "powershell", "pwsh", "eval", "exec", "sudo", "su", "doas",
        "timeout", "nice", "nohup", "stdbuf", "chroot", "unshare", "nsenter", "busybox",
        "python", "python3", "perl", "ruby", "node", "lua", "php", "awk", "gawk", "mawk",
        "sed", "dd", "install", "tar", "cpio", "rsync", "curl", "wget", "nc", "ncat"
    };
    const char *base = tok;
    size_t blen = len;
    for (size_t i = 0; i < len; i++) if (tok[i] == '/' || tok[i] == '\\') { base = tok + i + 1; blen = len - i - 1; }
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++)
        if (blen == strlen(bad[i]) && memcmp(base, bad[i], blen) == 0) return true;
    return false;
}
static bool kerb_is_dangerous_tok(const char *tok, size_t len, bool check_sys_paths) {
    KerbStr ks = {tok, (int64_t)len};
    if (kerb_has_dotdot_segment(ks)) return true;
    if (len > 0 && tok[0] == '~') return true;
    if (kerb_tok_eq(tok, len, "-exec") || kerb_tok_eq(tok, len, "-execdir") ||
        kerb_tok_eq(tok, len, "-ok") || kerb_tok_eq(tok, len, "-okdir") ||
        kerb_tok_eq(tok, len, "-delete") || kerb_tok_eq(tok, len, "--delete") ||
        kerb_tok_eq(tok, len, "-fprint") || kerb_tok_eq(tok, len, "-fprint0") ||
        kerb_tok_eq(tok, len, "-fprintf") || kerb_tok_eq(tok, len, "-fls") ||
        kerb_tok_eq(tok, len, "-c") || kerb_tok_eq(tok, len, "--changed") ||
        kerb_tok_eq(tok, len, "-rf") || kerb_tok_eq(tok, len, "-fr") ||
        kerb_tok_eq(tok, len, "-r") || kerb_tok_eq(tok, len, "-R") ||
        kerb_tok_eq(tok, len, "--recursive") || kerb_tok_eq(tok, len, "--force") ||
        kerb_tok_eq(tok, len, "-f") || kerb_tok_eq(tok, len, "-P") ||
        kerb_tok_eq(tok, len, "-H") || kerb_tok_eq(tok, len, "-L")) return true;
    if (len > 1 && tok[0] == '-') {
        if (memchr(tok, '=', len) != NULL) return true;
        if (tok[1] != '-') for (size_t i = 1; i < len; i++) if (strchr("rRfce", tok[i]) != NULL) return true;
        if (kerb_tok_contains(tok, len, "config") || kerb_tok_contains(tok, len, "exec") ||
            kerb_tok_contains(tok, len, "pager") || kerb_tok_contains(tok, len, "upload-pack") ||
            kerb_tok_contains(tok, len, "receive-pack")) return true;
    }
    if (kerb_tok_contains(tok, len, "core.pager") || kerb_tok_contains(tok, len, "core.sshCommand") ||
        kerb_tok_contains(tok, len, "core.fsmonitor") || kerb_tok_contains(tok, len, "core.editor") ||
        kerb_tok_contains(tok, len, "core.hooksPath") || kerb_tok_contains(tok, len, "GIT_CONFIG") ||
        kerb_tok_contains(tok, len, "GIT_PAGER") || kerb_tok_contains(tok, len, "LD_PRELOAD") ||
        kerb_tok_contains(tok, len, "DYLD_")) return true;
    return check_sys_paths && kerb_is_sensitive_abs_path(tok, len);
}
/* Fail-closed predicate for legacy shell strings (no quoting/escaping). */
bool kerb_cmd_allowed(KerbStr prefix, KerbStr cmd) {
    char tok[4096];
    size_t tlen = 0;
    bool have_tok = false;
    int tok_index = 0;
    if (prefix.data == NULL || cmd.data == NULL || prefix.len <= 0 || cmd.len < prefix.len) return false;
    if (memchr(prefix.data, '\0', (size_t)prefix.len) != NULL || memchr(cmd.data, '\0', (size_t)cmd.len) != NULL) return false;
    if (memcmp(cmd.data, prefix.data, (size_t)prefix.len) != 0) return false;
    if (prefix.data[prefix.len - 1] != ' ' && cmd.len > prefix.len && cmd.data[prefix.len] != ' ') return false;
    if (kerb_has_shell_meta(cmd.data, cmd.len)) return false;
    for (int64_t i = 0; i <= cmd.len; i++) {
        char ch = i < cmd.len ? cmd.data[i] : ' ';
        if (ch == ' ' || ch == '\t') {
            if (have_tok) {
                tok[tlen] = '\0';
                if (tok_index == 0 && (kerb_is_wrapper_prog(tok, tlen) || kerb_is_dangerous_tok(tok, tlen, false))) return false;
                if (tok_index > 0 && kerb_is_dangerous_tok(tok, tlen, true)) return false;
                tok_index++; tlen = 0; have_tok = false;
            }
            continue;
        }
        if (tlen + 1 >= sizeof(tok)) return false;
        tok[tlen++] = ch; have_tok = true;
    }
    return tok_index > 0;
}
int64_t kerb_print(KerbStr msg) {
    if (msg.data != NULL && msg.len > 0) (void)fwrite(msg.data, 1, (size_t)msg.len, stdout);
    (void)fflush(stdout);
    return 0;
}
void kerb_loop_cutpoint(int64_t phase, int64_t loop_id, void **ptrs, int64_t count) {
    (void)phase; (void)loop_id; (void)ptrs; (void)count;
}
typedef struct { void *data; int64_t len; int64_t elem_size; } KerbSliceEntry;
static KerbSliceEntry g_slices[KERB_MAX_SLICES];
void *g_kerb_slice_ptrs[KERB_MAX_SLICES];
static int64_t g_slice_count = 0;
static KerbSlice kerb_slice_alloc_zeros(int64_t n, int64_t elem_size) {
    if (n < 0 || elem_size <= 0) kerb_fatal("invalid slice allocation size");
    if (g_slice_count >= KERB_MAX_SLICES) kerb_fatal("KERB_MAX_SLICES arena exhausted");
    if ((uint64_t)n > SIZE_MAX / (size_t)elem_size) kerb_fatal("slice allocation size overflow");
    size_t count = n > 0 ? (size_t)n : 1;
    void *buf = calloc(count, (size_t)elem_size);
    if (buf == NULL) kerb_fatal("slice allocation out of memory");
    int64_t id = g_slice_count++;
    g_slices[id].data = buf;
    g_slices[id].len = n;
    g_slices[id].elem_size = elem_size;
    g_kerb_slice_ptrs[id] = buf;
    KerbSlice ok = {id, n};
    return ok;
}
static bool kerb_slice_valid(KerbSlice s, int64_t idx, int64_t elem_size) {
    return s.id >= 0 && s.id < g_slice_count && idx >= 0 && idx < s.len &&
           idx < g_slices[s.id].len && g_slices[s.id].elem_size == elem_size &&
           g_slices[s.id].data != NULL;
}
static KerbSlice kerb_slice_clone_raw(KerbSlice s, int64_t elem_size) {
    if (s.id < 0 || s.id >= g_slice_count || g_slices[s.id].elem_size != elem_size ||
        s.len < 0 || s.len > g_slices[s.id].len || g_slices[s.id].data == NULL) {
        kerb_fatal("invalid slice handle in clone");
    }
    KerbSlice copy = kerb_slice_alloc_zeros(s.len, elem_size);
    if (s.len > 0) memcpy(g_slices[copy.id].data, g_slices[s.id].data, (size_t)s.len * (size_t)elem_size);
    return copy;
}
KerbSlice kerb_slice_zeros_int(int64_t n) { return kerb_slice_alloc_zeros(n, (int64_t)sizeof(int64_t)); }
KerbSlice kerb_slice_zeros_f32(int64_t n) { return kerb_slice_alloc_zeros(n, (int64_t)sizeof(float)); }
KerbSlice kerb_slice_zeros_bool(int64_t n) { return kerb_slice_alloc_zeros(n, (int64_t)sizeof(bool)); }
KerbSlice kerb_slice_clone_i64(KerbSlice s) { return kerb_slice_clone_raw(s, (int64_t)sizeof(int64_t)); }
KerbSlice kerb_slice_clone_f32(KerbSlice s) { return kerb_slice_clone_raw(s, (int64_t)sizeof(float)); }
KerbSlice kerb_slice_clone_bool(KerbSlice s) { return kerb_slice_clone_raw(s, (int64_t)sizeof(bool)); }
KerbSlice kerb_slice_clone_str(KerbSlice s) { return kerb_slice_clone_raw(s, (int64_t)sizeof(KerbStr)); }
int64_t kerb_slice_get_int(KerbSlice s, int64_t idx) {
    return kerb_slice_valid(s, idx, (int64_t)sizeof(int64_t)) ? ((const int64_t *)g_slices[s.id].data)[idx] : 0;
}
void kerb_slice_set_int(KerbSlice s, int64_t idx, int64_t val) {
    if (kerb_slice_valid(s, idx, (int64_t)sizeof(int64_t))) ((int64_t *)g_slices[s.id].data)[idx] = val;
}
float kerb_slice_get_f32(KerbSlice s, int64_t idx) {
    return kerb_slice_valid(s, idx, (int64_t)sizeof(float)) ? ((const float *)g_slices[s.id].data)[idx] : 0.0f;
}
void kerb_slice_set_f32(KerbSlice s, int64_t idx, float val) {
    if (kerb_slice_valid(s, idx, (int64_t)sizeof(float))) ((float *)g_slices[s.id].data)[idx] = val;
}
bool kerb_slice_get_bool(KerbSlice s, int64_t idx) {
    return kerb_slice_valid(s, idx, (int64_t)sizeof(bool)) ? ((const bool *)g_slices[s.id].data)[idx] : false;
}
void kerb_slice_set_bool(KerbSlice s, int64_t idx, bool val) {
    if (kerb_slice_valid(s, idx, (int64_t)sizeof(bool))) ((bool *)g_slices[s.id].data)[idx] = val;
}
KerbSlice kerb_slice_zeros_str(int64_t n) {
    KerbSlice s = kerb_slice_alloc_zeros(n, (int64_t)sizeof(KerbStr));
    if (n > 0) {
        KerbStr *dst = (KerbStr *)g_slices[s.id].data;
        KerbStr empty = kerb_str_literal("");
        for (int64_t i = 0; i < n; i++) dst[i] = empty;
    }
    return s;
}
KerbStr kerb_slice_get_str(KerbSlice s, int64_t idx) {
    if (kerb_slice_valid(s, idx, (int64_t)sizeof(KerbStr))) {
        KerbStr val = ((const KerbStr *)g_slices[s.id].data)[idx];
        if (val.data != NULL && val.len >= 0) return val;
    }
    return kerb_str_literal("");
}
void kerb_slice_set_str(KerbSlice s, int64_t idx, KerbStr val) {
    if (kerb_slice_valid(s, idx, (int64_t)sizeof(KerbStr))) ((KerbStr *)g_slices[s.id].data)[idx] = val;
}
static int g_argc = 0;
static char **g_argv = NULL;
void kerb_init_args(int argc, char **argv) { g_argc = argc > 0 ? argc : 0; g_argv = argv; }
int64_t kerb_arg_count(void) { return (int64_t)g_argc; }
KerbStr kerb_arg_at(int64_t i) {
    if (i >= 0 && i < (int64_t)g_argc && g_argv != NULL && g_argv[i] != NULL) {
        KerbStr s = {g_argv[i], (int64_t)strlen(g_argv[i])};
        return s;
    }
    return kerb_str_literal("");
}
#define KERB_MAX_STRINGS 4194304
static char *g_strings[KERB_MAX_STRINGS];
static int64_t g_string_count = 0;
static KerbStr kerb_intern_owned(char *buf, int64_t len) {
    if (buf == NULL) kerb_fatal("string allocation out of memory");
    if (g_string_count >= KERB_MAX_STRINGS) { free(buf); kerb_fatal("KERB_MAX_STRINGS arena exhausted"); }
    g_strings[g_string_count++] = buf;
    KerbStr s = {buf, len};
    return s;
}
KerbStr kerb_str_concat(KerbStr a, KerbStr b) {
    if (a.len < 0 || b.len < 0 || (uint64_t)a.len > (uint64_t)INT64_MAX - (uint64_t)b.len ||
        (uint64_t)a.len + (uint64_t)b.len > (uint64_t)(SIZE_MAX - 1u)) kerb_fatal("str_concat length overflow");
    if ((a.len > 0 && a.data == NULL) || (b.len > 0 && b.data == NULL)) kerb_fatal("str_concat null data");
    char *buf = (char *)malloc((size_t)(a.len + b.len) + 1);
    if (buf == NULL) kerb_fatal("str_concat out of memory");
    if (a.len > 0) memcpy(buf, a.data, (size_t)a.len);
    if (b.len > 0) memcpy(buf + a.len, b.data, (size_t)b.len);
    buf[a.len + b.len] = '\0';
    return kerb_intern_owned(buf, a.len + b.len);
}
KerbStr kerb_int_to_str(int64_t n) {
    char *buf = (char *)malloc(32);
    if (buf == NULL) kerb_fatal("int_to_str out of memory");
    int written = snprintf(buf, 32, "%lld", (long long)n);
    if (written <= 0 || written >= 32) { free(buf); kerb_fatal("int_to_str format failed"); }
    return kerb_intern_owned(buf, (int64_t)written);
}
KerbToolResultStr kerb_env_get(KerbStr name) {
    KerbToolResultStr result;
    if (g_policy_enabled) {
        result.is_ok = false;
        result.value.data = NULL;
        result.value.len = 0;
        result.err = kerb_str_literal("sandbox policy: env_get forbidden");
        return result;
    }
    char *name_c = kerb_dup_cstr_nonempty(name);
    const char *val = name_c != NULL ? getenv(name_c) : NULL;
    free(name_c);
    if (val != NULL) {
        int64_t vlen = (int64_t)strlen(val);
        char *copy = (char *)malloc((size_t)vlen + 1u);
        if (copy == NULL) { result.is_ok = false; result.value.data = NULL; result.value.len = 0; result.err = kerb_str_literal("env_get: out of memory"); return result; }
        memcpy(copy, val, (size_t)vlen + 1u);
        result.is_ok = true; result.value = kerb_intern_owned(copy, vlen);
        result.err.data = NULL; result.err.len = 0;
        return result;
    }
    result.is_ok = false;
    result.value.data = NULL;
    result.value.len = 0;
    result.err = kerb_str_literal("env_get: variable not set");
    return result;
}
int64_t kerb_str_byte_at(KerbStr s, int64_t i) {
    if (s.data != NULL && i >= 0 && i < s.len) {
        return (int64_t)(unsigned char)s.data[i];
    }
    return 0;
}
KerbStr kerb_str_slice(KerbStr s, int64_t start, int64_t end) {
    if (s.data == NULL || start < 0 || end < start || end > s.len) {
        return kerb_str_literal("");
    }
    KerbStr view;
    view.data = s.data + start;
    view.len = end - start;
    return view;
}
int64_t kerb_exec_cmd_status(KerbStr cmd) {
    char *cmd_c;
    if (!kerb_policy_cmd_ok(cmd)) return -1;
    cmd_c = kerb_dup_cstr_nonempty(cmd);
    int status;
    if (cmd_c == NULL) {
        return -1;
    }
    status = system(cmd_c);
    free(cmd_c);
    if (status == -1) {
        return -1;
    }
#if defined(_WIN32)
    return status >= 0 ? (int64_t)status : -1;
#else
    if (WIFEXITED(status)) {
        return (int64_t)WEXITSTATUS(status);
    }
    if (WIFSIGNALED(status)) {
        return (int64_t)(128 + WTERMSIG(status));
    }
    return -1;
#endif
}
static bool kerb_policy_argv_ok(KerbStr prog, KerbSlice args) {
    if (!g_policy_enabled) return true;
    if (prog.data == NULL || prog.len <= 0 || memchr(prog.data, '\0', (size_t)prog.len) != NULL) return false;
    for (int64_t pi = 0; pi < prog.len; pi++) if (prog.data[pi] == '/' || prog.data[pi] == '\\') return false;
    const KerbPolicyCmd *cmd = NULL;
    for (int64_t i = 0; i < g_policy_ncmds; i++) {
        if (g_policy_cmds != NULL && g_policy_cmds[i].prog != NULL &&
            (int64_t)strlen(g_policy_cmds[i].prog) == prog.len &&
            memcmp(g_policy_cmds[i].prog, prog.data, (size_t)prog.len) == 0) {
            cmd = &g_policy_cmds[i];
            break;
        }
    }
    if (cmd == NULL) return false;
    if (args.id < 0 || args.id >= g_slice_count || g_slices[args.id].elem_size != (int64_t)sizeof(KerbStr) ||
        args.len < 0 || args.len > g_slices[args.id].len || g_slices[args.id].data == NULL) {
        return false;
    }
    const KerbStr *items = (const KerbStr *)g_slices[args.id].data;
    bool seen_sub = false;
    for (int64_t i = 0; i < args.len; i++) {
        KerbStr a = items[i];
        if (a.len < 0 || (a.len > 0 && a.data == NULL)) return false;
        if (a.len > 0 && memchr(a.data, '\0', (size_t)a.len) != NULL) return false;
        if (a.len > 0 && kerb_has_shell_meta(a.data, a.len)) return false;
        if (a.len > 0 && a.data[0] == '-') {
            if (!kerb_str_in_list(a, cmd->flags, cmd->nflags)) return false;
        } else if (a.len > 0 && (a.data[0] == '\'' || a.data[0] == '"')) {
            return false;
        } else if (!seen_sub && cmd->nsubcommands > 0) {
            if (!kerb_str_in_list(a, cmd->subcommands, cmd->nsubcommands)) return false;
            seen_sub = true;
        } else {
            if (!cmd->allow_path_args || !kerb_policy_path_ok(a)) return false;
        }
    }
    if (cmd->nsubcommands > 0 && !seen_sub) return false;
    return true;
}
bool kerb_argv_allowed(KerbStr prog, KerbSlice args, KerbStr allowed_prog) {
    if (prog.data == NULL || allowed_prog.data == NULL || prog.len <= 0 || prog.len != allowed_prog.len) return false;
    if (memchr(prog.data, '\0', (size_t)prog.len) != NULL ||
        memcmp(prog.data, allowed_prog.data, (size_t)prog.len) != 0) return false;
    if (kerb_has_dotdot_segment(prog) || kerb_has_shell_meta(prog.data, prog.len)) return false;
    for (int64_t i = 0; i < prog.len; i++) {
        char ch = prog.data[i];
        if (ch == '/' || ch == '\\' || ch == ' ' || ch == '\t') return false;
    }
    if (args.id < 0 || args.id >= g_slice_count || g_slices[args.id].elem_size != (int64_t)sizeof(KerbStr) ||
        args.len < 0 || args.len > g_slices[args.id].len || g_slices[args.id].data == NULL) {
        return false;
    }
    if (g_policy_enabled) {
        return kerb_policy_argv_ok(prog, args);
    }
    const KerbStr *items = (const KerbStr *)g_slices[args.id].data;
    for (int64_t i = 0; i < args.len; i++) {
        KerbStr a = items[i];
        if (a.len < 0 || (a.len > 0 && a.data == NULL)) return false;
        if (a.len > 0 && memchr(a.data, '\0', (size_t)a.len) != NULL) return false;
        if (a.len > 0 && kerb_has_shell_meta(a.data, a.len)) return false;
        if (a.len > 0 && kerb_is_dangerous_tok(a.data, (size_t)a.len, true)) return false;
    }
    return true;
}
static void kerb_free_argv(char **argv, int64_t count) {
    if (argv == NULL) return;
    for (int64_t i = 0; i < count; i++) free(argv[i]);
    free(argv);
}
#if defined(_WIN32)
static char *kerb_win32_build_cmdline(char **argv, int64_t argc) {
    size_t cap = 1;
    for (int64_t i = 0; i < argc; i++) {
        size_t len = strlen(argv[i]);
        if (len > (SIZE_MAX - cap) / 2u - 4u) return NULL;
        cap += 2u * len + 4u;
    }
    char *cmd = (char *)malloc(cap);
    if (cmd == NULL) return NULL;
    size_t pos = 0;
    for (int64_t i = 0; i < argc; i++) {
        if (i > 0) cmd[pos++] = ' ';
        const char *s = argv[i];
        bool need_q = (*s == '\0');
        for (const char *q = s; *q != '\0'; q++) {
            if (*q == ' ' || *q == '\t' || *q == '"' || *q == '\n' || *q == '\v') { need_q = true; break; }
        }
        if (!need_q) { size_t len = strlen(s); memcpy(cmd + pos, s, len); pos += len; continue; }
        cmd[pos++] = '"';
        while (*s != '\0') {
            size_t bs = 0;
            while (*s == '\\') { bs++; s++; }
            if (*s == '\0') { while (bs--) { cmd[pos++] = '\\'; cmd[pos++] = '\\'; } break; }
            if (*s == '"') { while (bs--) { cmd[pos++] = '\\'; cmd[pos++] = '\\'; } cmd[pos++] = '\\'; cmd[pos++] = '"'; s++; }
            else { while (bs--) cmd[pos++] = '\\'; cmd[pos++] = *s++; }
        }
        cmd[pos++] = '"';
    }
    cmd[pos] = '\0';
    return cmd;
}
static char *kerb_win32_read_pipe(HANDLE hRead, int64_t *len_out) {
    size_t cap = 4096, blen = 0;
    char *buf = (char *)malloc(cap);
    if (buf == NULL) return NULL;
    for (;;) {
        char chunk[4096];
        DWORD nr = 0;
        if (!ReadFile(hRead, chunk, (DWORD)sizeof(chunk), &nr, NULL)) {
            if (GetLastError() == ERROR_BROKEN_PIPE) break;
            free(buf); return NULL;
        }
        if (nr == 0) break;
        if ((size_t)nr > SIZE_MAX - blen - 1u) { free(buf); return NULL; }
        if (blen + (size_t)nr + 1u > cap) {
            size_t ncap = cap;
            while (ncap < blen + (size_t)nr + 1u) {
                if (ncap > SIZE_MAX / 2u) { free(buf); return NULL; }
                ncap *= 2u;
            }
            char *nb = (char *)realloc(buf, ncap);
            if (nb == NULL) { free(buf); return NULL; }
            buf = nb; cap = ncap;
        }
        memcpy(buf + blen, chunk, (size_t)nr);
        blen += (size_t)nr;
    }
    buf[blen] = '\0';
    *len_out = (int64_t)blen;
    return buf;
}
#endif
static char **kerb_build_c_argv(KerbStr prog, KerbSlice args, int64_t *argc_out) {
    if (prog.data == NULL || prog.len <= 0 || memchr(prog.data, '\0', (size_t)prog.len) != NULL) return NULL;
    if (args.id < 0 || args.id >= g_slice_count || g_slices[args.id].elem_size != (int64_t)sizeof(KerbStr) ||
        args.len < 0 || args.len > g_slices[args.id].len || g_slices[args.id].data == NULL) return NULL;
    char **argv = (char **)calloc((size_t)args.len + 2u, sizeof(char *));
    if (argv == NULL) return NULL;
    argv[0] = kerb_dup_cstr_nonempty(prog);
    if (argv[0] == NULL) { free(argv); return NULL; }
    const KerbStr *items = (const KerbStr *)g_slices[args.id].data;
    for (int64_t i = 0; i < args.len; i++) {
        argv[i + 1] = kerb_dup_cstr(items[i]);
        if (argv[i + 1] == NULL) { kerb_free_argv(argv, i + 1); return NULL; }
    }
    argv[args.len + 1] = NULL;
    *argc_out = args.len + 1;
    return argv;
}
KerbToolResultStr kerb_exec_argv(KerbStr prog, KerbSlice args) {
    KerbToolResultStr result;
    int64_t argc = 0;
    result.is_ok = false;
    result.value = kerb_str_literal("");
    result.err = kerb_str_literal("exec_argv: command failed");
    if (!kerb_policy_argv_ok(prog, args)) {
        result.err = kerb_str_literal("sandbox policy: program outside allowlist");
        return result;
    }
    char **argv = kerb_build_c_argv(prog, args, &argc);
    if (argv == NULL) return result;
#if defined(_WIN32)
    char *cmdline = kerb_win32_build_cmdline(argv, argc);
    kerb_free_argv(argv, argc);
    if (cmdline == NULL) return result;
    SECURITY_ATTRIBUTES sa = { sizeof(SECURITY_ATTRIBUTES), NULL, TRUE };
    HANDLE hRead = NULL, hWrite = NULL;
    if (!CreatePipe(&hRead, &hWrite, &sa, 0) || !SetHandleInformation(hRead, HANDLE_FLAG_INHERIT, 0)) {
        if (hRead != NULL) CloseHandle(hRead);
        if (hWrite != NULL) CloseHandle(hWrite);
        free(cmdline); return result;
    }
    STARTUPINFOA si; PROCESS_INFORMATION pi;
    ZeroMemory(&si, sizeof(si)); ZeroMemory(&pi, sizeof(pi));
    si.cb = sizeof(si); si.dwFlags = STARTF_USESTDHANDLES;
    HANDLE hIn = GetStdHandle(STD_INPUT_HANDLE), hErr = GetStdHandle(STD_ERROR_HANDLE);
    si.hStdInput = (hIn != INVALID_HANDLE_VALUE) ? hIn : NULL;
    si.hStdOutput = hWrite;
    si.hStdError = (hErr != INVALID_HANDLE_VALUE) ? hErr : NULL;
    BOOL ok = CreateProcessA(NULL, cmdline, NULL, NULL, TRUE, 0, NULL, NULL, &si, &pi);
    free(cmdline); CloseHandle(hWrite);
    if (!ok) { CloseHandle(hRead); return result; }
    int64_t blen = 0;
    char *buffer = kerb_win32_read_pipe(hRead, &blen);
    CloseHandle(hRead);
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD exit_code = 1;
    BOOL got_code = GetExitCodeProcess(pi.hProcess, &exit_code);
    CloseHandle(pi.hThread); CloseHandle(pi.hProcess);
    if (buffer != NULL && got_code && exit_code == 0) {
        result.is_ok = true;
        result.value = kerb_intern_owned(buffer, blen);
        result.err = kerb_str_literal("");
    } else { free(buffer); }
    return result;
#else
    int fds[2];
    if (pipe(fds) != 0) { kerb_free_argv(argv, argc); return result; }
    pid_t pid = fork();
    if (pid < 0) { close(fds[0]); close(fds[1]); kerb_free_argv(argv, argc); return result; }
    if (pid == 0) {
        close(fds[0]); (void)dup2(fds[1], STDOUT_FILENO); close(fds[1]);
        execvp(argv[0], argv); _exit(127);
    }
    close(fds[1]); kerb_free_argv(argv, argc);
    FILE *stream = fdopen(fds[0], "r");
    int64_t len = 0;
    char *buffer = stream != NULL ? kerb_read_all(stream, &len) : NULL;
    if (stream != NULL) fclose(stream); else close(fds[0]);
    int status = -1;
    while (waitpid(pid, &status, 0) < 0) { if (errno != EINTR) break; }
    if (buffer != NULL && WIFEXITED(status) && WEXITSTATUS(status) == 0) {
        result.is_ok = true;
        result.value = kerb_intern_owned(buffer, len);
        result.err = kerb_str_literal("");
    } else { free(buffer); }
    return result;
#endif
}
int64_t kerb_exec_argv_status(KerbStr prog, KerbSlice args, KerbStr out_path, KerbStr err_path) {
    int64_t argc = 0;
    if (!kerb_policy_argv_ok(prog, args)) return -1;
    if (out_path.len > 0 && !kerb_policy_path_ok(out_path)) return -1;
    if (err_path.len > 0 && !kerb_policy_path_ok(err_path)) return -1;
    char **argv = kerb_build_c_argv(prog, args, &argc);
    if (argv == NULL) return -1;
    char *out_c = out_path.len > 0 ? kerb_dup_cstr_nonempty(out_path) : NULL;
    char *err_c = err_path.len > 0 ? kerb_dup_cstr_nonempty(err_path) : NULL;
    if ((out_path.len > 0 && out_c == NULL) || (err_path.len > 0 && err_c == NULL)) {
        free(out_c); free(err_c); kerb_free_argv(argv, argc); return -1;
    }
#if defined(_WIN32)
    char *cmdline = kerb_win32_build_cmdline(argv, argc);
    kerb_free_argv(argv, argc);
    if (cmdline == NULL) { free(out_c); free(err_c); return -1; }
    SECURITY_ATTRIBUTES sa = { sizeof(SECURITY_ATTRIBUTES), NULL, TRUE };
    HANDLE hOut = INVALID_HANDLE_VALUE, hErr = INVALID_HANDLE_VALUE;
    if (out_c != NULL) {
        hOut = CreateFileA(out_c, GENERIC_WRITE, FILE_SHARE_READ, &sa, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
        if (hOut == INVALID_HANDLE_VALUE) { free(out_c); free(err_c); free(cmdline); return -1; }
    }
    if (err_c != NULL) {
        if (out_c != NULL && strcmp(out_c, err_c) == 0) {
            hErr = hOut;
        } else {
            hErr = CreateFileA(err_c, GENERIC_WRITE, FILE_SHARE_READ, &sa, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
            if (hErr == INVALID_HANDLE_VALUE) { if (hOut != INVALID_HANDLE_VALUE) CloseHandle(hOut); free(out_c); free(err_c); free(cmdline); return -1; }
        }
    }
    free(out_c); free(err_c);
    STARTUPINFOA si; PROCESS_INFORMATION pi;
    ZeroMemory(&si, sizeof(si)); ZeroMemory(&pi, sizeof(pi));
    si.cb = sizeof(si); si.dwFlags = STARTF_USESTDHANDLES;
    HANDLE hIn = GetStdHandle(STD_INPUT_HANDLE), hStdOut = GetStdHandle(STD_OUTPUT_HANDLE), hStdErr = GetStdHandle(STD_ERROR_HANDLE);
    si.hStdInput = (hIn != INVALID_HANDLE_VALUE) ? hIn : NULL;
    si.hStdOutput = (hOut != INVALID_HANDLE_VALUE) ? hOut : ((hStdOut != INVALID_HANDLE_VALUE) ? hStdOut : NULL);
    si.hStdError = (hErr != INVALID_HANDLE_VALUE) ? hErr : ((hStdErr != INVALID_HANDLE_VALUE) ? hStdErr : NULL);
    BOOL ok = CreateProcessA(NULL, cmdline, NULL, NULL, TRUE, 0, NULL, NULL, &si, &pi);
    free(cmdline);
    if (hErr != INVALID_HANDLE_VALUE && hErr != hOut) CloseHandle(hErr);
    if (hOut != INVALID_HANDLE_VALUE) CloseHandle(hOut);
    if (!ok) return -1;
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD code = 1;
    BOOL got = GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hThread); CloseHandle(pi.hProcess);
    return got ? (int64_t)code : -1;
#else
    pid_t pid = fork();
    if (pid < 0) { free(out_c); free(err_c); kerb_free_argv(argv, argc); return -1; }
    if (pid == 0) {
        if (out_c != NULL) {
            int fd = open(out_c, O_WRONLY | O_CREAT | O_TRUNC, 0600);
            if (fd < 0) _exit(126);
            (void)dup2(fd, STDOUT_FILENO);
            if (err_c != NULL && strcmp(out_c, err_c) == 0) (void)dup2(fd, STDERR_FILENO);
            close(fd);
        }
        if (err_c != NULL && (out_c == NULL || strcmp(out_c, err_c) != 0)) {
            int efd = open(err_c, O_WRONLY | O_CREAT | O_TRUNC, 0600);
            if (efd < 0) _exit(126);
            (void)dup2(efd, STDERR_FILENO);
            close(efd);
        }
        execvp(argv[0], argv); _exit(127);
    }
    free(out_c); free(err_c); kerb_free_argv(argv, argc);
    int status = -1;
    while (waitpid(pid, &status, 0) < 0) { if (errno != EINTR) return -1; }
    return WIFEXITED(status) ? (int64_t)WEXITSTATUS(status) : -1;
#endif
}
static KerbStr kerb_intern_cstr_copy(const char *s) {
    size_t n = strlen(s);
    char *copy = (char *)malloc(n + 1u);
    if (copy == NULL) kerb_fatal("out of memory");
    memcpy(copy, s, n + 1u);
    return kerb_intern_owned(copy, (int64_t)n);
}
int64_t kerb_fs_unlink(KerbStr path) {
    if (!kerb_policy_path_ok(path)) return -1;
    char *p = kerb_dup_cstr_nonempty(path);
    if (p == NULL) return -1;
#if defined(_WIN32)
    int rc = _unlink(p);
#else
    int rc = unlink(p);
#endif
    int err = errno;
    free(p);
    return (rc == 0 || err == ENOENT) ? 0 : -1;
}
int64_t kerb_fs_mkdir(KerbStr path) {
    if (!kerb_policy_path_ok(path)) return -1;
    char *p = kerb_dup_cstr_nonempty(path);
    if (p == NULL) return -1;
    size_t len = strlen(p);
    for (size_t i = 1; i <= len; i++) {
        if (p[i] == '/' || p[i] == '\\' || p[i] == '\0') {
            char saved = p[i];
            if (p[i - 1] != '/' && p[i - 1] != '\\' && !(i == 2 && p[1] == ':')) {
                p[i] = '\0';
#if defined(_WIN32)
                if (_mkdir(p) != 0 && errno != EEXIST) { free(p); return -1; }
#else
                if (mkdir(p, 0755) != 0 && errno != EEXIST) { free(p); return -1; }
#endif
            }
            p[i] = saved;
        }
    }
    free(p);
    return 0;
}
KerbStr kerb_fs_mkdtemp(KerbStr prefix) {
    char pfx[64], tmpl[PATH_MAX];
    if (prefix.data == NULL || prefix.len <= 0 || prefix.len >= (int64_t)sizeof(pfx)) return kerb_str_literal("");
    for (int64_t i = 0; i < prefix.len; i++) {
        char ch = prefix.data[i];
        if (!(isalnum((unsigned char)ch) || ch == '_' || ch == '-')) return kerb_str_literal("");
        pfx[i] = ch;
    }
    pfx[prefix.len] = '\0';
#if defined(_WIN32)
    char base[PATH_MAX];
    DWORD bn = GetTempPathA((DWORD)sizeof(base), base);
    if (bn == 0 || bn >= (DWORD)sizeof(base)) return kerb_str_literal("");
    for (int attempt = 0; attempt < 64; attempt++) {
        int wr = snprintf(tmpl, sizeof(tmpl), "%s%s%lu_%d", base, pfx, (unsigned long)GetCurrentProcessId(), attempt);
        if (wr <= 0 || (size_t)wr >= sizeof(tmpl)) return kerb_str_literal("");
        if (!kerb_policy_path_ok(kerb_cstr(tmpl))) return kerb_str_literal("");
        if (_mkdir(tmpl) == 0) return kerb_intern_cstr_copy(tmpl);
    }
    return kerb_str_literal("");
#else
    const char *tmp = g_policy_enabled ? NULL : getenv("TMPDIR");
    if (tmp == NULL || tmp[0] != '/' || strstr(tmp, "..") != NULL) tmp = "/tmp";
    size_t tlen = strlen(tmp);
    while (tlen > 1 && tmp[tlen - 1] == '/') tlen--;
    int wr = snprintf(tmpl, sizeof(tmpl), "%.*s/%sXXXXXX", (int)tlen, tmp, pfx);
    if (wr <= 0 || (size_t)wr >= sizeof(tmpl)) return kerb_str_literal("");
    if (!kerb_policy_path_ok(kerb_cstr(tmpl))) return kerb_str_literal("");
    if (mkdtemp(tmpl) == NULL) return kerb_str_literal("");
    return kerb_intern_cstr_copy(tmpl);
#endif
}
static int kerb_rmdir_rec(const char *path) {
#if defined(_WIN32)
    DWORD attrs = GetFileAttributesA(path);
    if (attrs == INVALID_FILE_ATTRIBUTES) return 0;
    if ((attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0) {
        return ((attrs & FILE_ATTRIBUTE_DIRECTORY) != 0 ? RemoveDirectoryA(path) : DeleteFileA(path)) ? 0 : -1;
    }
    if ((attrs & FILE_ATTRIBUTE_DIRECTORY) == 0) return DeleteFileA(path) ? 0 : -1;
    char pat[PATH_MAX];
    if (snprintf(pat, sizeof(pat), "%s\\*", path) >= (int)sizeof(pat)) return -1;
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA(pat, &fd);
    if (h != INVALID_HANDLE_VALUE) {
        do {
            if (strcmp(fd.cFileName, ".") == 0 || strcmp(fd.cFileName, "..") == 0) continue;
            char child[PATH_MAX];
            if (snprintf(child, sizeof(child), "%s\\%s", path, fd.cFileName) >= (int)sizeof(child)) { FindClose(h); return -1; }
            if (kerb_rmdir_rec(child) != 0) { FindClose(h); return -1; }
        } while (FindNextFileA(h, &fd));
        FindClose(h);
    }
    return RemoveDirectoryA(path) ? 0 : -1;
#else
    struct stat st;
    if (lstat(path, &st) != 0) return errno == ENOENT ? 0 : -1;
    if (S_ISLNK(st.st_mode) || !S_ISDIR(st.st_mode)) return unlink(path) == 0 ? 0 : -1;
    DIR *d = opendir(path);
    if (d == NULL) return -1;
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
        char child[PATH_MAX];
        if (snprintf(child, sizeof(child), "%s/%s", path, de->d_name) >= (int)sizeof(child)) { closedir(d); return -1; }
        if (kerb_rmdir_rec(child) != 0) { closedir(d); return -1; }
    }
    closedir(d);
    return rmdir(path) == 0 ? 0 : -1;
#endif
}
int64_t kerb_fs_rmdir_tree(KerbStr path) {
    if (!kerb_policy_path_ok(path) || path.len <= 1 || kerb_has_dotdot_segment(path)) return -1;
    char *p = kerb_dup_cstr_nonempty(path);
    if (p == NULL) return -1;
    if (strcmp(p, "/") == 0 || strcmp(p, ".") == 0) { free(p); return -1; }
    int rc = kerb_rmdir_rec(p);
    free(p);
    return rc;
}
KerbStr kerb_fs_realpath(KerbStr path) {
    char rbuf[PATH_MAX];
    if (!kerb_policy_path_ok(path)) return kerb_str_literal("");
    char *p = kerb_dup_cstr_nonempty(path);
    if (p == NULL) return kerb_str_literal("");
#if !defined(_WIN32)
    if (realpath(p, rbuf) != NULL) { free(p); return kerb_intern_cstr_copy(rbuf); }
#endif
    free(p);
    if (!kerb_has_dotdot_segment(path) && kerb_resolve_nearest(path, rbuf)) {
        return kerb_intern_cstr_copy(rbuf);
    }
    return kerb_str_literal("");
}
KerbStr kerb_fs_cwd(void) {
    char buf[PATH_MAX];
    if (g_policy_enabled) return kerb_str_literal("");
#if defined(_WIN32)
    if (_getcwd(buf, (int)sizeof(buf)) == NULL) return kerb_str_literal("");
#else
    if (getcwd(buf, sizeof(buf)) == NULL) return kerb_str_literal("");
#endif
    return kerb_intern_cstr_copy(buf);
}
bool kerb_fs_is_dir(KerbStr path) {
    if (!kerb_policy_path_ok(path)) return false;
    char *p = kerb_dup_cstr_nonempty(path);
    if (p == NULL) return false;
#if defined(_WIN32)
    DWORD attrs = GetFileAttributesA(p);
    free(p);
    return attrs != INVALID_FILE_ATTRIBUTES && (attrs & FILE_ATTRIBUTE_DIRECTORY) != 0 && (attrs & FILE_ATTRIBUTE_REPARSE_POINT) == 0;
#else
    struct stat st;
    bool ok = (lstat(p, &st) == 0 && S_ISDIR(st.st_mode));
    free(p);
    return ok;
#endif
}
bool kerb_fs_is_symlink(KerbStr path) {
    if (!kerb_policy_path_ok(path)) return false;
    char *p = kerb_dup_cstr_nonempty(path);
    if (p == NULL) return false;
#if defined(_WIN32)
    DWORD attrs = GetFileAttributesA(p);
    free(p);
    return attrs != INVALID_FILE_ATTRIBUTES && (attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0;
#else
    struct stat st;
    bool ok = (lstat(p, &st) == 0 && S_ISLNK(st.st_mode));
    free(p);
    return ok;
#endif
}
KerbToolResultStr kerb_fs_list_dir(KerbStr path) {
    KerbToolResultStr res = {false, {NULL, 0}, {NULL, 0}};
    if (!kerb_policy_path_ok(path)) { res.err = kerb_str_literal("sandbox policy: path outside allowlist"); return res; }
    res.err = kerb_str_literal("fs_list_dir: cannot read directory");
    char *p = kerb_dup_cstr_nonempty(path);
    if (p == NULL) return res;
    size_t cap = 256, len = 0;
    char *buf = (char *)malloc(cap);
    if (buf == NULL) { free(p); return res; }
    buf[0] = '\0';
#if defined(_WIN32)
    char pat[PATH_MAX];
    if (snprintf(pat, sizeof(pat), "%s\\*", p) >= (int)sizeof(pat)) { free(p); free(buf); return res; }
    free(p);
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA(pat, &fd);
    if (h == INVALID_HANDLE_VALUE) { free(buf); return res; }
    do {
        const char *nm = fd.cFileName;
        if (strcmp(nm, ".") == 0 || strcmp(nm, "..") == 0) continue;
        size_t nl = strlen(nm);
        if (nl > SIZE_MAX - len - 2u) { FindClose(h); free(buf); return res; }
        if (len + nl + 2u > cap) {
            while (len + nl + 2u > cap) { if (cap > SIZE_MAX / 2u) { FindClose(h); free(buf); return res; } cap *= 2u; }
            char *nb = (char *)realloc(buf, cap);
            if (nb == NULL) { FindClose(h); free(buf); return res; }
            buf = nb;
        }
        memcpy(buf + len, nm, nl);
        len += nl;
        buf[len++] = '\n';
    } while (FindNextFileA(h, &fd));
    FindClose(h);
#else
    DIR *d = opendir(p);
    free(p);
    if (d == NULL) { free(buf); return res; }
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        const char *nm = de->d_name;
        if (strcmp(nm, ".") == 0 || strcmp(nm, "..") == 0) continue;
        size_t nl = strlen(nm);
        if (nl > SIZE_MAX - len - 2u) { closedir(d); free(buf); return res; }
        if (len + nl + 2u > cap) {
            while (len + nl + 2u > cap) { if (cap > SIZE_MAX / 2u) { closedir(d); free(buf); return res; } cap *= 2u; }
            char *nb = (char *)realloc(buf, cap);
            if (nb == NULL) { closedir(d); free(buf); return res; }
            buf = nb;
        }
        memcpy(buf + len, nm, nl);
        len += nl;
        buf[len++] = '\n';
    }
    closedir(d);
#endif
    buf[len] = '\0';
    res.is_ok = true;
    res.value = kerb_intern_owned(buf, (int64_t)len);
    res.err = kerb_str_literal("");
    return res;
}
int64_t kerb_fs_copy(KerbStr src, KerbStr dst) {
    if (!kerb_policy_path_ok(src) || !kerb_policy_path_ok(dst)) return -1;
    char *sc = kerb_dup_cstr_nonempty(src), *dc = kerb_dup_cstr_nonempty(dst);
    if (sc == NULL || dc == NULL) { free(sc); free(dc); return -1; }
    FILE *fi = fopen(sc, "rb"), *fo = fi != NULL ? fopen(dc, "wb") : NULL;
    if (fi == NULL || fo == NULL) { if (fi != NULL) fclose(fi); if (fo != NULL) fclose(fo); free(sc); free(dc); return -1; }
    char buf[8192];
    size_t nr;
    int rc = 0;
    while ((nr = fread(buf, 1, sizeof(buf), fi)) > 0) {
        if (fwrite(buf, 1, nr, fo) != nr) { rc = -1; break; }
    }
    if (ferror(fi)) rc = -1;
    fclose(fi);
    if (fclose(fo) != 0) rc = -1;
#if !defined(_WIN32)
    if (rc == 0) {
        struct stat st;
        if (stat(sc, &st) == 0) (void)chmod(dc, st.st_mode & 0777);
    }
#endif
    free(sc); free(dc);
    return rc;
}
int64_t kerb_fs_rename(KerbStr src, KerbStr dst) {
    if (!kerb_policy_path_ok(src) || !kerb_policy_path_ok(dst)) return -1;
    char *sc = kerb_dup_cstr_nonempty(src), *dc = kerb_dup_cstr_nonempty(dst);
    if (sc == NULL || dc == NULL) { free(sc); free(dc); return -1; }
#if defined(_WIN32)
    BOOL ok = MoveFileExA(sc, dc, MOVEFILE_REPLACE_EXISTING | MOVEFILE_COPY_ALLOWED);
    free(sc); free(dc);
    return ok ? 0 : -1;
#else
    if (rename(sc, dc) == 0) { free(sc); free(dc); return 0; }
    int err = errno;
    free(sc); free(dc);
    if (err == EXDEV) {
        if (kerb_fs_copy(src, dst) != 0) return -1;
        (void)kerb_fs_unlink(src);
        return 0;
    }
    return -1;
#endif
}
int64_t kerb_getpid(void) {
#if defined(_WIN32)
    return (int64_t)_getpid();
#else
    return (int64_t)getpid();
#endif
}
