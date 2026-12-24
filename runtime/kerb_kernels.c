#define _POSIX_C_SOURCE 200809L
#define _DEFAULT_SOURCE 1

#include "kerb_kernels.h"

#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

#define KERB_MAX_WEIGHTS 64
#define KERB_MAX_TENSORS 1024

typedef struct {
    bool in_use;
    const void *map;
    int64_t size;
} WeightsEntry;

typedef struct {
    bool in_use;
    float *data;
    int64_t rows;
    int64_t cols;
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
    copy = (char *)malloc((size_t)text.len + 1u);
    if (copy == NULL) {
        return NULL;
    }
    memcpy(copy, text.data, (size_t)text.len);
    copy[text.len] = '\0';
    return copy;
}

static KerbWeights kerb_weights_handle(int64_t id, int64_t size) {
    KerbWeights handle;
    handle.id = id;
    handle.size = size;
    return handle;
}

static KerbTensor kerb_tensor_handle(int64_t id, int64_t rows, int64_t cols) {
    KerbTensor handle;
    handle.id = id;
    handle.rows = rows;
    handle.cols = cols;
    return handle;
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
    if (handle.id < 0 || handle.id >= KERB_MAX_TENSORS) {
        return NULL;
    }
    if (!kerb_tensor_table[handle.id].in_use) {
        return NULL;
    }
    return &kerb_tensor_table[handle.id];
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

static int kerb_element_count(int64_t rows, int64_t cols, uint64_t *out) {
    if (rows <= 0 || cols <= 0) {
        return 0;
    }
    if ((uint64_t)rows > (uint64_t)-1 / (uint64_t)cols) {
        return 0;
    }
    *out = (uint64_t)rows * (uint64_t)cols;
    return 1;
}

static KerbTensor kerb_new_tensor(int64_t rows, int64_t cols, float **data_out) {
    uint64_t elements;
    int64_t i;
    *data_out = NULL;
    if (!kerb_element_count(rows, cols, &elements)) {
        return kerb_tensor_handle(-1, rows, cols);
    }
    if (elements > (uint64_t)-1 / sizeof(float)) {
        return kerb_tensor_handle(-1, rows, cols);
    }
    for (i = 0; i < KERB_MAX_TENSORS; i++) {
        if (!kerb_tensor_table[i].in_use) {
            float *data = (float *)malloc((size_t)elements * sizeof(float));
            if (data == NULL) {
                return kerb_tensor_handle(-1, rows, cols);
            }
            kerb_tensor_table[i].in_use = true;
            kerb_tensor_table[i].data = data;
            kerb_tensor_table[i].rows = rows;
            kerb_tensor_table[i].cols = cols;
            *data_out = data;
            return kerb_tensor_handle(i, rows, cols);
        }
    }
    return kerb_tensor_handle(-1, rows, cols);
}

static KerbTensor kerb_invalid_tensor(int64_t rows, int64_t cols) {
    return kerb_tensor_handle(-1, rows, cols);
}

KerbToolResultWeights kerb_weights_open(KerbStr path) {
    KerbToolResultWeights result;
    char *path_c = kerb_dup_cstr(path);
    int fd;
    int64_t slot;
    struct stat st;
    const void *map = NULL;
    result.is_ok = false;
    result.value = kerb_weights_handle(-1, 0);
    result.err = kerb_str_literal("weights_open: cannot open file");
    if (path_c == NULL) {
        return result;
    }
    fd = open(path_c, O_RDONLY);
    free(path_c);
    if (fd < 0 || fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        if (fd >= 0) {
            close(fd);
        }
        return result;
    }
    slot = kerb_free_weights_slot();
    if (slot < 0) {
        close(fd);
        result.err = kerb_str_literal("weights_open: out of weight slots");
        return result;
    }
    if (st.st_size > 0) {
        map = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (map == MAP_FAILED) {
            close(fd);
            result.err = kerb_str_literal("weights_open: cannot map file");
            return result;
        }
    }
    close(fd);
    kerb_weights_table[slot].in_use = true;
    kerb_weights_table[slot].map = map;
    kerb_weights_table[slot].size = (int64_t)st.st_size;
    result.is_ok = true;
    result.value = kerb_weights_handle(slot, (int64_t)st.st_size);
    result.err.data = NULL;
    result.err.len = 0;
    return result;
}

KerbTensor kerb_weights_slice_f32(KerbWeights w, int64_t offset, int64_t rows, int64_t cols) {
    WeightsEntry *entry;
    uint64_t elements;
    int64_t i;
    if (!kerb_element_count(rows, cols, &elements)) {
        return kerb_invalid_tensor(rows, cols);
    }
    if (elements > (uint64_t)-1 / 4u || !kerb_range_ok(w, offset, elements * 4u)) {
        return kerb_invalid_tensor(rows, cols);
    }
    entry = kerb_weights_entry(w);
    for (i = 0; i < KERB_MAX_TENSORS; i++) {
        if (!kerb_tensor_table[i].in_use) {
            kerb_tensor_table[i].in_use = true;
            kerb_tensor_table[i].data =
                (float *)((const char *)entry->map + offset);
            kerb_tensor_table[i].rows = rows;
            kerb_tensor_table[i].cols = cols;
            return kerb_tensor_handle(i, rows, cols);
        }
    }
    return kerb_invalid_tensor(rows, cols);
}

KerbTensor kerb_weights_dequant_q4(KerbWeights w, int64_t offset, int64_t rows, int64_t cols) {
    WeightsEntry *entry;
    uint64_t elements;
    uint64_t i;
    float *data = NULL;
    KerbTensor result;
    if (!kerb_element_count(rows, cols, &elements) || elements % 2u != 0u) {
        return kerb_invalid_tensor(rows, cols);
    }
    if (!kerb_range_ok(w, offset, elements / 2u)) {
        return kerb_invalid_tensor(rows, cols);
    }
    entry = kerb_weights_entry(w);
    result = kerb_new_tensor(rows, cols, &data);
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
    KerbTensor result;
    uint64_t elements;
    if (data == NULL || !kerb_element_count(rows, cols, &elements)) {
        return kerb_invalid_tensor(rows, cols);
    }
    result = kerb_new_tensor(rows, cols, &copy);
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

KerbTensor kerb_matmul_f32(KerbTensor a, KerbTensor b) {
    TensorEntry *ea = kerb_tensor_entry(a);
    TensorEntry *eb = kerb_tensor_entry(b);
    float *out = NULL;
    KerbTensor result;
    int64_t i;
    int64_t k;
    if (ea == NULL || eb == NULL || a.cols != b.rows) {
        return kerb_invalid_tensor(a.rows, b.cols);
    }
    result = kerb_new_tensor(a.rows, b.cols, &out);
    if (out == NULL) {
        return result;
    }
    memset(out, 0, (size_t)a.rows * (size_t)b.cols * sizeof(float));
#if defined(__AVX2__) && defined(__FMA__)
    for (i = 0; i < a.rows; i++) {
        for (k = 0; k < a.cols; k++) {
            __m256 av = _mm256_set1_ps(ea->data[i * a.cols + k]);
            int64_t j = 0;
            for (; j + 8 <= b.cols; j += 8) {
                __m256 bv = _mm256_loadu_ps(eb->data + k * b.cols + j);
                __m256 cv = _mm256_loadu_ps(out + i * b.cols + j);
                _mm256_storeu_ps(out + i * b.cols + j, _mm256_fmadd_ps(av, bv, cv));
            }
            for (; j < b.cols; j++) {
                out[i * b.cols + j] += ea->data[i * a.cols + k] * eb->data[k * b.cols + j];
            }
        }
    }
#else
    for (i = 0; i < a.rows; i++) {
        for (k = 0; k < a.cols; k++) {
            int64_t j;
            float aik = ea->data[i * a.cols + k];
            for (j = 0; j < b.cols; j++) {
                out[i * b.cols + j] += aik * eb->data[k * b.cols + j];
            }
        }
    }
#endif
    return result;
}

KerbTensor kerb_tensor_add_f32(KerbTensor a, KerbTensor b) {
    TensorEntry *ea = kerb_tensor_entry(a);
    TensorEntry *eb = kerb_tensor_entry(b);
    float *out = NULL;
    KerbTensor result;
    uint64_t elements = 0;
    uint64_t i;
    if (ea == NULL || eb == NULL || a.rows != b.rows || a.cols != b.cols) {
        return kerb_invalid_tensor(a.rows, a.cols);
    }
    result = kerb_new_tensor(a.rows, a.cols, &out);
    if (out == NULL) {
        return result;
    }
    (void)kerb_element_count(a.rows, a.cols, &elements);
    for (i = 0; i < elements; i++) {
        out[i] = ea->data[i] + eb->data[i];
    }
    return result;
}

KerbTensor kerb_relu_f32(KerbTensor x) {
    TensorEntry *ex = kerb_tensor_entry(x);
    float *out = NULL;
    KerbTensor result;
    uint64_t elements = 0;
    uint64_t i;
    if (ex == NULL) {
        return kerb_invalid_tensor(x.rows, x.cols);
    }
    result = kerb_new_tensor(x.rows, x.cols, &out);
    if (out == NULL) {
        return result;
    }
    (void)kerb_element_count(x.rows, x.cols, &elements);
    for (i = 0; i < elements; i++) {
        out[i] = ex->data[i] > 0.0f ? ex->data[i] : 0.0f;
    }
    return result;
}

KerbTensor kerb_softmax_f32(KerbTensor x) {
    TensorEntry *ex = kerb_tensor_entry(x);
    float *out = NULL;
    KerbTensor result;
    int64_t i;
    int64_t j;
    if (ex == NULL) {
        return kerb_invalid_tensor(x.rows, x.cols);
    }
    result = kerb_new_tensor(x.rows, x.cols, &out);
    if (out == NULL) {
        return result;
    }
    for (i = 0; i < x.rows; i++) {
        const float *row = ex->data + i * x.cols;
        float *orow = out + i * x.cols;
        float max = row[0];
        float sum = 0.0f;
        for (j = 1; j < x.cols; j++) {
            if (row[j] > max) {
                max = row[j];
            }
        }
        for (j = 0; j < x.cols; j++) {
            orow[j] = expf(row[j] - max);
            sum += orow[j];
        }
        for (j = 0; j < x.cols; j++) {
            orow[j] /= sum;
        }
    }
    return result;
}

int64_t kerb_tensor_print_f32(KerbTensor tensor) {
    TensorEntry *entry = kerb_tensor_entry(tensor);
    int64_t i;
    int64_t j;
    if (entry == NULL) {
        return 0;
    }
    for (i = 0; i < tensor.rows; i++) {
        for (j = 0; j < tensor.cols; j++) {
            printf("%.7g%s", (double)entry->data[i * tensor.cols + j],
                   j + 1 < tensor.cols ? " " : "\n");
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
        if (len + 1 >= capacity) {
            char *grown;
            capacity *= 2u;
            grown = (char *)realloc(buffer, capacity);
            if (grown == NULL) {
                free(buffer);
                return NULL;
            }
            buffer = grown;
        }
        nread = fread(buffer + len, 1, capacity - len - 1u, stream);
        len += nread;
        if (nread == 0) {
            break;
        }
    }
    buffer[len] = '\0';
    *len_out = (int64_t)len;
    return buffer;
}

KerbToolResultStr kerb_fs_read(KerbStr path) {
    KerbToolResultStr result;
    char *path_c = kerb_dup_cstr(path);
    FILE *stream;
    int64_t len = 0;
    char *buffer;
    result.is_ok = false;
    result.value.data = NULL;
    result.value.len = 0;
    result.err = kerb_str_literal("fs_read: cannot read file");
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
    result.value.data = buffer;
    result.value.len = len;
    result.err.data = NULL;
    result.err.len = 0;
    return result;
}

KerbToolResultBool kerb_fs_write(KerbStr path, KerbStr content) {
    KerbToolResultBool result;
    char *path_c = kerb_dup_cstr(path);
    FILE *stream;
    result.is_ok = false;
    result.value = false;
    result.err = kerb_str_literal("fs_write: cannot write file");
    if (path_c == NULL || content.len < 0 || (content.len > 0 && content.data == NULL)) {
        free(path_c);
        return result;
    }
    stream = fopen(path_c, "wb");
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

KerbToolResultStr kerb_exec_cmd(KerbStr cmd) {
    KerbToolResultStr result;
    char *cmd_c = kerb_dup_cstr(cmd);
    FILE *stream;
    int64_t len = 0;
    char *buffer;
    int status;
    result.is_ok = false;
    result.value.data = NULL;
    result.value.len = 0;
    result.err = kerb_str_literal("exec_cmd: command failed");
    if (cmd_c == NULL) {
        return result;
    }
    stream = popen(cmd_c, "r");
    free(cmd_c);
    if (stream == NULL) {
        return result;
    }
    buffer = kerb_read_all(stream, &len);
    status = pclose(stream);
    if (buffer == NULL || status != 0) {
        free(buffer);
        return result;
    }
    result.is_ok = true;
    result.value.data = buffer;
    result.value.len = len;
    result.err.data = NULL;
    result.err.len = 0;
    return result;
}

static int kerb_has_dotdot_segment(KerbStr text) {
    int64_t i = 0;
    while (i < text.len) {
        int64_t j = i;
        while (j < text.len && text.data[j] != '/') {
            j++;
        }
        if (j - i == 2 && text.data[i] == '.' && text.data[i + 1] == '.') {
            return 1;
        }
        i = j + 1;
    }
    return 0;
}

bool kerb_path_safe(KerbStr root, KerbStr target) {
    if (root.data == NULL || target.data == NULL || root.len <= 0 || target.len <= 0) {
        return false;
    }
    if (memchr(root.data, '\0', (size_t)root.len) != NULL ||
        memchr(target.data, '\0', (size_t)target.len) != NULL) {
        return false;
    }
    if (kerb_has_dotdot_segment(target)) {
        return false;
    }
    if (target.data[0] != '/') {
        return true;
    }
    if (target.len < root.len || memcmp(target.data, root.data, (size_t)root.len) != 0) {
        return false;
    }
    if (root.data[root.len - 1] == '/') {
        return true;
    }
    return target.len > root.len && target.data[root.len] == '/';
}

bool kerb_cmd_allowed(KerbStr prefix, KerbStr cmd) {
    int64_t i;
    if (prefix.data == NULL || cmd.data == NULL || prefix.len <= 0 ||
        cmd.len < prefix.len) {
        return false;
    }
    if (memcmp(cmd.data, prefix.data, (size_t)prefix.len) != 0) {
        return false;
    }
    for (i = 0; i < cmd.len; i++) {
        char ch = cmd.data[i];
        if (ch == ';' || ch == '|' || ch == '`' || ch == '\n') {
            return false;
        }
        if (ch == '&' && i + 1 < cmd.len && cmd.data[i + 1] == '&') {
            return false;
        }
        if (ch == '$' && i + 1 < cmd.len && cmd.data[i + 1] == '(') {
            return false;
        }
    }
    return true;
}

int64_t kerb_print(KerbStr msg) {
    if (msg.data != NULL && msg.len > 0) {
        (void)fwrite(msg.data, 1, (size_t)msg.len, stdout);
    }
    (void)fflush(stdout);
    return 0;
}

void kerb_loop_cutpoint(int64_t phase, int64_t loop_id, void **ptrs, int64_t count) {
    (void)phase;
    (void)loop_id;
    (void)ptrs;
    (void)count;
}

#define KERB_MAX_SLICES 1024

typedef struct {
    void *data;
    int64_t len;
    int64_t elem_size;
} KerbSliceEntry;

static KerbSliceEntry g_slices[KERB_MAX_SLICES];
static int64_t g_slice_count = 0;

static KerbSlice kerb_slice_alloc_zeros(int64_t n, int64_t elem_size) {
    KerbSlice bad = {-1, 0};
    if (n < 0 || elem_size <= 0 || g_slice_count >= KERB_MAX_SLICES) {
        return bad;
    }
    if ((uint64_t)n > SIZE_MAX / (size_t)elem_size) {
        return bad;
    }
    size_t count = n > 0 ? (size_t)n : 1;
    void *buf = calloc(count, (size_t)elem_size);
    if (buf == NULL) {
        return bad;
    }
    int64_t id = g_slice_count++;
    g_slices[id].data = buf;
    g_slices[id].len = n;
    g_slices[id].elem_size = elem_size;
    KerbSlice ok = {id, n};
    return ok;
}

static bool kerb_slice_valid(KerbSlice s, int64_t idx, int64_t elem_size) {
    return s.id >= 0 && s.id < g_slice_count && idx >= 0 && idx < s.len &&
           idx < g_slices[s.id].len && g_slices[s.id].elem_size == elem_size &&
           g_slices[s.id].data != NULL;
}

KerbSlice kerb_slice_zeros_int(int64_t n) {
    return kerb_slice_alloc_zeros(n, (int64_t)sizeof(int64_t));
}

KerbSlice kerb_slice_zeros_f32(int64_t n) {
    return kerb_slice_alloc_zeros(n, (int64_t)sizeof(float));
}

KerbSlice kerb_slice_zeros_bool(int64_t n) {
    return kerb_slice_alloc_zeros(n, (int64_t)sizeof(bool));
}

int64_t kerb_slice_get_int(KerbSlice s, int64_t idx) {
    return kerb_slice_valid(s, idx, (int64_t)sizeof(int64_t))
        ? ((const int64_t *)g_slices[s.id].data)[idx] : 0;
}

void kerb_slice_set_int(KerbSlice s, int64_t idx, int64_t val) {
    if (kerb_slice_valid(s, idx, (int64_t)sizeof(int64_t))) {
        ((int64_t *)g_slices[s.id].data)[idx] = val;
    }
}

float kerb_slice_get_f32(KerbSlice s, int64_t idx) {
    return kerb_slice_valid(s, idx, (int64_t)sizeof(float))
        ? ((const float *)g_slices[s.id].data)[idx] : 0.0f;
}

void kerb_slice_set_f32(KerbSlice s, int64_t idx, float val) {
    if (kerb_slice_valid(s, idx, (int64_t)sizeof(float))) {
        ((float *)g_slices[s.id].data)[idx] = val;
    }
}

bool kerb_slice_get_bool(KerbSlice s, int64_t idx) {
    return kerb_slice_valid(s, idx, (int64_t)sizeof(bool))
        ? ((const bool *)g_slices[s.id].data)[idx] : false;
}

void kerb_slice_set_bool(KerbSlice s, int64_t idx, bool val) {
    if (kerb_slice_valid(s, idx, (int64_t)sizeof(bool))) {
        ((bool *)g_slices[s.id].data)[idx] = val;
    }
}

static int g_argc = 0;
static char **g_argv = NULL;

void kerb_init_args(int argc, char **argv) {
    g_argc = argc > 0 ? argc : 0;
    g_argv = argv;
}

int64_t kerb_arg_count(void) {
    return (int64_t)g_argc;
}

KerbStr kerb_arg_at(int64_t i) {
    if (i >= 0 && i < (int64_t)g_argc && g_argv != NULL && g_argv[i] != NULL) {
        KerbStr s = {g_argv[i], (int64_t)strlen(g_argv[i])};
        return s;
    }
    return kerb_str_literal("");
}

#define KERB_MAX_STRINGS 4096
static char *g_strings[KERB_MAX_STRINGS];
static int64_t g_string_count = 0;

static KerbStr kerb_intern_owned(char *buf, int64_t len) {
    if (buf == NULL || g_string_count >= KERB_MAX_STRINGS) {
        free(buf);
        return kerb_str_literal("");
    }
    g_strings[g_string_count++] = buf;
    KerbStr s = {buf, len};
    return s;
}

KerbStr kerb_str_concat(KerbStr a, KerbStr b) {
    char *buf;
    if (a.len < 0 || b.len < 0 || (uint64_t)a.len > SIZE_MAX - (size_t)b.len - 1) {
        return kerb_str_literal("");
    }
    if ((a.len > 0 && a.data == NULL) || (b.len > 0 && b.data == NULL)) {
        return kerb_str_literal("");
    }
    buf = (char *)malloc((size_t)(a.len + b.len) + 1);
    if (buf == NULL) {
        return kerb_str_literal("");
    }
    if (a.len > 0) {
        memcpy(buf, a.data, (size_t)a.len);
    }
    if (b.len > 0) {
        memcpy(buf + a.len, b.data, (size_t)b.len);
    }
    buf[a.len + b.len] = '\0';
    return kerb_intern_owned(buf, a.len + b.len);
}

KerbStr kerb_int_to_str(int64_t n) {
    char *buf = (char *)malloc(32);
    int written;
    if (buf == NULL) {
        return kerb_str_literal("0");
    }
    written = snprintf(buf, 32, "%lld", (long long)n);
    if (written <= 0 || written >= 32) {
        free(buf);
        return kerb_str_literal("0");
    }
    return kerb_intern_owned(buf, (int64_t)written);
}

KerbToolResultStr kerb_env_get(KerbStr name) {
    KerbToolResultStr result;
    char *name_c = kerb_dup_cstr(name);
    const char *val = name_c != NULL ? getenv(name_c) : NULL;
    free(name_c);
    if (val != NULL) {
        result.is_ok = true;
        result.value.data = val;
        result.value.len = (int64_t)strlen(val);
        result.err.data = NULL;
        result.err.len = 0;
        return result;
    }
    result.is_ok = false;
    result.value.data = NULL;
    result.value.len = 0;
    result.err = kerb_str_literal("env_get: variable not set");
    return result;
}
