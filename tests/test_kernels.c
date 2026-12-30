#if !defined(_WIN32)
#define _POSIX_C_SOURCE 200809L
#define _DEFAULT_SOURCE 1
#endif

#include "kerb_kernels.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(_WIN32)
#include <windows.h>
#else
#include <sys/wait.h>
#include <unistd.h>
#endif

static int failures = 0;

#define CHECK(condition)                                                     \
    do {                                                                     \
        if (!(condition)) {                                                  \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #condition); \
            failures++;                                                      \
        }                                                                    \
    } while (0)

static int close_to(float actual, float expected) {
    return fabsf(actual - expected) < 1e-4f;
}

static KerbStr cstr(const char *text) {
    KerbStr result;
    result.data = text;
    result.len = (int64_t)strlen(text);
    return result;
}

static void remove_temp_file(const char *path) {
#if defined(_WIN32)
    DeleteFileA(path);
#else
    unlink(path);
#endif
}

static int make_and_write_temp_file(char *out_path, size_t out_cap, const char *tag,
                                    const void *data, size_t len) {
#if defined(_WIN32)
    char dir[MAX_PATH];
    DWORD dlen = GetTempPathA((DWORD)sizeof(dir), dir);
    FILE *fp;
    if (dlen == 0 || dlen >= sizeof(dir)) {
        return 0;
    }
    if (snprintf(out_path, out_cap, "%skerb_%s_%lu.tmp", dir, tag,
                 (unsigned long)GetCurrentProcessId()) < 0) {
        return 0;
    }
    fp = fopen(out_path, "wb");
    if (fp == NULL) {
        return 0;
    }
    if (len > 0 && fwrite(data, 1, len, fp) != len) {
        fclose(fp);
        DeleteFileA(out_path);
        return 0;
    }
    fclose(fp);
    return 1;
#else
    int fd;
    if (snprintf(out_path, out_cap, "/tmp/kerb_kernels_%s_XXXXXX", tag) < 0) {
        return 0;
    }
    fd = mkstemp(out_path);
    if (fd < 0) {
        return 0;
    }
    if (len > 0 && write(fd, data, len) != (ssize_t)len) {
        close(fd);
        unlink(out_path);
        return 0;
    }
    close(fd);
    return 1;
#endif
}

static void test_weights_close_uaf(void) {
    char path[512];
    float values[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    KerbToolResultWeights opened;
    KerbTensor slice;
    const float *data;

    CHECK(make_and_write_temp_file(path, sizeof(path), "uaf", values, sizeof(values)));
    opened = kerb_weights_open(cstr(path));
    CHECK(opened.is_ok);
    slice = kerb_weights_slice_f32(opened.value, 0, 2, 2);
    CHECK(slice.id >= 0 && slice.rank == 2);

    /* Close the backing weights; every stale view must fail closed. */
    kerb_weights_close(opened.value);

    /* Dereferencing a stale view must not SEGV and must report invalid. */
    data = kerb_tensor_data_f32(slice);
    CHECK(data == NULL);

    CHECK(kerb_relu_f32(slice).id == -1);
    CHECK(kerb_tensor_add_f32(slice, slice).id == -1);
    CHECK(kerb_matmul_f32(slice, slice).id == -1);
    CHECK(kerb_softmax_f32(slice).id == -1);
    CHECK(kerb_tensor_print_f32(slice) == 0);

    /* A fresh slice from a closed handle is also invalid. */
    CHECK(kerb_weights_slice_f32(opened.value, 0, 2, 2).id == -1);
    CHECK(kerb_weights_slice_f32_3d(opened.value, 0, 1, 2, 2).id == -1);
    CHECK(kerb_weights_slice_f32_4d(opened.value, 0, 1, 1, 2, 2).id == -1);

    /* Closing an already-closed/invalid handle must be safe (no-op). */
    kerb_weights_close(opened.value);
    {
        KerbWeights invalid = {-1, 0};
        kerb_weights_close(invalid);
    }
    remove_temp_file(path);
}

static void test_weights(void) {
    char path[512];
    float values[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    KerbToolResultWeights opened;
    KerbTensor slice;
    const float *data;
    char path2[512];
    unsigned char packed[2] = {0x21u, 0x43u};
    KerbToolResultWeights q4w;
    KerbTensor dequant;
    const float *qdata;
    KerbToolResultWeights missing;

    CHECK(make_and_write_temp_file(path, sizeof(path), "weights", values, sizeof(values)));
    opened = kerb_weights_open(cstr(path));
    CHECK(opened.is_ok);
    CHECK(opened.value.size == (int64_t)sizeof(values));
    slice = kerb_weights_slice_f32(opened.value, 0, 2, 2);
    CHECK(slice.id >= 0 && slice.rank == 2 && slice.dims[0] == 2 && slice.dims[1] == 2);
    data = kerb_tensor_data_f32(slice);
    CHECK(data != NULL);
    if (data != NULL) {
        CHECK(close_to(data[0], 1.0f) && close_to(data[1], 2.0f));
        CHECK(close_to(data[2], 3.0f) && close_to(data[3], 4.0f));
    }
    CHECK(kerb_weights_slice_f32(opened.value, 8, 2, 2).id == -1);
    CHECK(kerb_weights_slice_f32(opened.value, 0, 0, 2).id == -1);
    CHECK(kerb_weights_slice_f32(opened.value, -4, 2, 2).id == -1);
    kerb_weights_close(opened.value);
    CHECK(kerb_weights_slice_f32(opened.value, 0, 2, 2).id == -1);
    remove_temp_file(path);

    CHECK(make_and_write_temp_file(path2, sizeof(path2), "q4", packed, sizeof(packed)));
    q4w = kerb_weights_open(cstr(path2));
    CHECK(q4w.is_ok);
    dequant = kerb_weights_dequant_q4(q4w.value, 0, 2, 2);
    CHECK(dequant.id >= 0 && dequant.rank == 2 && dequant.dims[0] == 2 && dequant.dims[1] == 2);
    qdata = kerb_tensor_data_f32(dequant);
    CHECK(qdata != NULL);
    if (qdata != NULL) {
        /* Low nibble first: 0x21 -> 1, 2 and 0x43 -> 3, 4. */
        CHECK(close_to(qdata[0], 1.0f) && close_to(qdata[1], 2.0f));
        CHECK(close_to(qdata[2], 3.0f) && close_to(qdata[3], 4.0f));
    }
    CHECK(kerb_weights_dequant_q4(q4w.value, 0, 1, 3).id == -1);
    kerb_weights_close(q4w.value);
    remove_temp_file(path2);

    missing = kerb_weights_open(cstr("/tmp/kerb_kernels_no_such_file.bin"));
    CHECK(!missing.is_ok);
    CHECK(missing.err.len > 0);
}

static void test_tensor_math(void) {
    float a_values[6] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    float b_values[6] = {7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f};
    float expected[4] = {58.0f, 64.0f, 139.0f, 154.0f};
    KerbTensor a = kerb_tensor_create_f32(a_values, 2, 3);
    KerbTensor b = kerb_tensor_create_f32(b_values, 3, 2);
    KerbTensor product = kerb_matmul_f32(a, b);
    const float *pdata = kerb_tensor_data_f32(product);
    KerbTensor sum = kerb_tensor_add_f32(a, a);
    const float *sdata = kerb_tensor_data_f32(sum);
    float rel_values[4] = {-2.0f, 0.0f, 3.5f, -0.25f};
    KerbTensor rel_in = kerb_tensor_create_f32(rel_values, 2, 2);
    KerbTensor rel = kerb_relu_f32(rel_in);
    const float *rdata = kerb_tensor_data_f32(rel);
    float soft_values[4] = {1.0f, 1.0f, 0.0f, 0.0f};
    KerbTensor soft_in = kerb_tensor_create_f32(soft_values, 2, 2);
    KerbTensor soft = kerb_softmax_f32(soft_in);
    const float *odata = kerb_tensor_data_f32(soft);
    float wide_a[5] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
    float wide_b[5] = {5.0f, 4.0f, 3.0f, 2.0f, 1.0f};
    KerbTensor wide_product = kerb_matmul_f32(
        kerb_tensor_create_f32(wide_a, 1, 5), kerb_tensor_create_f32(wide_b, 5, 1));
    const float *wdata = kerb_tensor_data_f32(wide_product);

    CHECK(a.id >= 0 && b.id >= 0);
    CHECK(product.id >= 0 && product.rank == 2 && product.dims[0] == 2 && product.dims[1] == 2);
    CHECK(pdata != NULL);
    if (pdata != NULL) {
        int i;
        for (i = 0; i < 4; i++) {
            CHECK(close_to(pdata[i], expected[i]));
        }
    }
    CHECK(sdata != NULL);
    if (sdata != NULL) {
        CHECK(close_to(sdata[0], 2.0f) && close_to(sdata[5], 12.0f));
    }
    CHECK(kerb_matmul_f32(a, a).id == -1);
    CHECK(kerb_tensor_add_f32(a, b).id == -1);
    CHECK(rdata != NULL);
    if (rdata != NULL) {
        CHECK(close_to(rdata[0], 0.0f) && close_to(rdata[1], 0.0f));
        CHECK(close_to(rdata[2], 3.5f) && close_to(rdata[3], 0.0f));
    }
    CHECK(odata != NULL);
    if (odata != NULL) {
        CHECK(close_to(odata[0], 0.5f) && close_to(odata[1], 0.5f));
        CHECK(close_to(odata[2], 0.5f) && close_to(odata[3], 0.5f));
    }
    CHECK(wdata != NULL);
    if (wdata != NULL) {
        CHECK(close_to(wdata[0], 35.0f));
    }
    CHECK(kerb_tensor_print_f32(a) == 0);
    CHECK(kerb_tensor_print_f32(product) == 0);
    CHECK(kerb_tensor_create_f32(a_values, 0, 3).id == -1);
    CHECK(kerb_tensor_create_f32(NULL, 1, 1).id == -1);
    {
        KerbTensor invalid;
        invalid.id = -1;
        invalid.rank = 2;
        invalid.dims[0] = 1;
        invalid.dims[1] = 1;
        invalid.dims[2] = 0;
        invalid.dims[3] = 0;
        CHECK(kerb_tensor_data_f32(invalid) == NULL);
        CHECK(kerb_tensor_print_f32(invalid) == 0);
    }
}

static void test_tools(void) {
    char path[512];
    KerbToolResultBool written;
    KerbToolResultStr read_back;
    KerbToolResultStr missing;
    KerbToolResultStr executed;
    KerbToolResultStr failed_cmd;
    CHECK(make_and_write_temp_file(path, sizeof(path), "text", "", 0));
    written = kerb_fs_write(cstr(path), cstr("verified "));
    CHECK(written.is_ok && written.value);
    CHECK(kerb_fs_append(cstr(path), cstr("by kerb")).is_ok);
    read_back = kerb_fs_read(cstr(path));
    CHECK(read_back.is_ok);
    CHECK(read_back.value.len == 16);
    CHECK(read_back.value.data != NULL &&
          memcmp(read_back.value.data, "verified by kerb", 16) == 0);
    remove_temp_file(path);

    missing = kerb_fs_read(cstr("/tmp/kerb_kernels_no_such_file.txt"));
    CHECK(!missing.is_ok && missing.err.len > 0);

#if defined(_WIN32)
    executed = kerb_exec_cmd(cstr("cmd /c echo|set /p=hello"));
    failed_cmd = kerb_exec_cmd(cstr("cmd /c exit /b 1"));
#else
    executed = kerb_exec_cmd(cstr("printf hello"));
    failed_cmd = kerb_exec_cmd(cstr("false"));
#endif
    CHECK(executed.is_ok);
    CHECK(executed.value.len == 5);
    CHECK(executed.value.data != NULL &&
          memcmp(executed.value.data, "hello", 5) == 0);

    CHECK(!failed_cmd.is_ok && failed_cmd.err.len > 0);

    CHECK(kerb_print(cstr("kernel print\n")) == 0);
}

static void test_sandbox_predicates(void) {
    char with_nul[] = {'a', '\0', 'b'};
    KerbStr nul_path;
    nul_path.data = with_nul;
    nul_path.len = 3;

    CHECK(kerb_path_safe(cstr("workspace"), cstr("workspace/out.txt")));
    CHECK(!kerb_path_safe(cstr("workspace"), cstr("file.txt")));
#if defined(_WIN32)
    CHECK(!kerb_path_safe(cstr("C:/srv/ws"), cstr("C:/srv/ws2/out.txt")));
    CHECK(kerb_path_safe(cstr("C:/srv/ws"), cstr("c:/srv/ws/out.txt")));
    CHECK(!kerb_path_safe(cstr("workspace"), cstr("..\\escape.txt")));
#else
    CHECK(!kerb_path_safe(cstr("/app/sandbox"), cstr("escape.txt")));
    CHECK(kerb_path_safe(cstr("/srv/ws"), cstr("/srv/ws/out.txt")));
    CHECK(kerb_path_safe(cstr("/srv/ws/"), cstr("/srv/ws/out.txt")));
    CHECK(kerb_path_safe(cstr("/"), cstr("/etc/hosts")));
    CHECK(!kerb_path_safe(cstr("/srv/ws"), cstr("/srv/ws2/out.txt")));
    CHECK(!kerb_path_safe(cstr("/srv/ws"), cstr("/etc/passwd")));
#endif
    CHECK(!kerb_path_safe(cstr("workspace"), cstr("../escape.txt")));
    CHECK(!kerb_path_safe(cstr("workspace"), cstr("a/../../escape.txt")));
    CHECK(!kerb_path_safe(cstr("workspace"), cstr("..")));
    CHECK(!kerb_path_safe(cstr(""), cstr("file.txt")));
    CHECK(!kerb_path_safe(cstr("workspace"), cstr("")));
    CHECK(!kerb_path_safe(cstr("workspace"), nul_path));
    CHECK(!kerb_path_safe(nul_path, cstr("file.txt")));

    CHECK(kerb_cmd_allowed(cstr("printf "), cstr("printf hi")));
    CHECK(!kerb_cmd_allowed(cstr("printf "), cstr("printf 'hi'")));      /* fail closed on quotes */
    CHECK(!kerb_cmd_allowed(cstr("printf "), cstr("printf \"hi\"")));    /* fail closed on double quotes */
    CHECK(!kerb_cmd_allowed(cstr("printf "), cstr("printf a\\ b")));      /* fail closed on backslash */
    CHECK(kerb_cmd_allowed(cstr("ls"), cstr("ls -la")));
    CHECK(kerb_cmd_allowed(cstr("ls"), cstr("ls")));
    CHECK(!kerb_cmd_allowed(cstr("ls"), cstr("lsblk")));
    CHECK(!kerb_cmd_allowed(cstr(""), cstr("ls")));
    CHECK(!kerb_cmd_allowed(cstr("printf "), cstr("echo hi")));
    CHECK(!kerb_cmd_allowed(cstr("ls"), cstr("ls; rm -rf /")));
    CHECK(!kerb_cmd_allowed(cstr("ls"), cstr("ls && id")));
    CHECK(!kerb_cmd_allowed(cstr("ls"), cstr("ls & id")));
    CHECK(!kerb_cmd_allowed(cstr("ls"), cstr("ls > /tmp/x")));
    CHECK(!kerb_cmd_allowed(cstr("ls"), cstr("ls < /tmp/x")));
    CHECK(!kerb_cmd_allowed(cstr("ls"), cstr("ls || id")));
    CHECK(!kerb_cmd_allowed(cstr("ls"), cstr("ls | cat")));
    CHECK(!kerb_cmd_allowed(cstr("echo "), cstr("echo `id`")));
    CHECK(!kerb_cmd_allowed(cstr("echo "), cstr("echo $(id)")));
    CHECK(!kerb_cmd_allowed(cstr("echo "), cstr("echo $HOME")));
    CHECK(!kerb_cmd_allowed(cstr("printf "), cstr("printf x\nid")));
    CHECK(!kerb_cmd_allowed(cstr("printf "), cstr("printf x\rid")));
    CHECK(!kerb_cmd_allowed(cstr("echo "), cstr("echo (hi)")));
    CHECK(kerb_getpid() > 0);

    /* Finding 3 bypass cases: must all be rejected (fail closed). */
    CHECK(!kerb_cmd_allowed(cstr("rm "), cstr("rm -rfv /tmp/x")));       /* combined short-flag cluster */
    CHECK(!kerb_cmd_allowed(cstr("find "), cstr("find . -delete")));     /* destructive flag */
    CHECK(!kerb_cmd_allowed(cstr(""), cstr("env sh -c id")));            /* wrapper binary env */
    CHECK(!kerb_cmd_allowed(cstr("xargs "), cstr("xargs rm")));          /* wrapper binary xargs */
    CHECK(!kerb_cmd_allowed(cstr("bash "), cstr("bash -c id")));         /* wrapper binary bash */
    CHECK(!kerb_cmd_allowed(cstr("dash "), cstr("dash -c id")));         /* wrapper binary dash */
    CHECK(!kerb_cmd_allowed(cstr("zsh "), cstr("zsh -c id")));           /* wrapper binary zsh */
    CHECK(!kerb_cmd_allowed(cstr("git "), cstr("git -c=foo core.pager"))); /* =-attached dangerous flag */
    CHECK(!kerb_cmd_allowed(cstr("cat "), cstr("cat /etc/passwd")));     /* sensitive abs path */
    CHECK(!kerb_cmd_allowed(cstr("cat "), cstr("cat /./etc/passwd")));   /* normalized sensitive path */
    CHECK(!kerb_cmd_allowed(cstr("cat "), cstr("cat '/etc/shadow'")));   /* single-quoted sensitive abs path */
    CHECK(!kerb_cmd_allowed(cstr("cat "), cstr("cat \"/root/secret\"")));  /* double-quoted sensitive abs path */
    CHECK(!kerb_cmd_allowed(cstr("rm "), cstr("rm /etc\\/passwd")));     /* backslash-escaped sensitive path */
    CHECK(!kerb_cmd_allowed(cstr("sh "), cstr("sh -c 'id'")));           /* wrapper binary sh */

    /* Shell-less temp dir, mkdir, copy, rename, rmdir_tree primitives */
    KerbStr td = kerb_fs_mkdtemp(cstr("kerb_test_"));
    CHECK(td.len > 0 && kerb_fs_is_dir(td));
    CHECK(!kerb_fs_is_symlink(td));
    KerbStr sub = kerb_str_concat(td, cstr("/sub/nested"));
    CHECK(kerb_fs_mkdir(sub) == 0 && kerb_fs_is_dir(sub));
    KerbStr f1 = kerb_str_concat(sub, cstr("/a.txt"));
    KerbStr f2 = kerb_str_concat(sub, cstr("/b.txt"));
    CHECK(kerb_fs_write(f1, cstr("hello")).is_ok);
    CHECK(kerb_fs_copy(f1, f2) == 0);
    CHECK(kerb_fs_unlink(f1) == 0);
    CHECK(!kerb_fs_read(f1).is_ok);
    CHECK(kerb_fs_rename(f2, f1) == 0);
    CHECK(kerb_fs_read(f1).is_ok);
    CHECK(kerb_fs_rmdir_tree(td) == 0);
    CHECK(!kerb_fs_is_dir(td));
}

static void test_slices(void) {
    KerbSlice si = kerb_slice_zeros_int(4);
    CHECK(si.id >= 0);
    CHECK(si.len == 4);
    CHECK(kerb_slice_get_int(si, 0) == 0);
    kerb_slice_set_int(si, 2, 42);
    CHECK(kerb_slice_get_int(si, 2) == 42);
    CHECK(kerb_slice_get_int(si, -1) == 0);
    CHECK(kerb_slice_get_int(si, 4) == 0);

    KerbSlice sf = kerb_slice_zeros_f32(3);
    CHECK(sf.id >= 0 && sf.len == 3);
    CHECK(close_to(kerb_slice_get_f32(sf, 1), 0.0f));
    kerb_slice_set_f32(sf, 1, 2.5f);
    CHECK(close_to(kerb_slice_get_f32(sf, 1), 2.5f));

    KerbSlice sb = kerb_slice_zeros_bool(2);
    CHECK(sb.id >= 0 && sb.len == 2);
    CHECK(!kerb_slice_get_bool(sb, 0));
    kerb_slice_set_bool(sb, 0, true);
    CHECK(kerb_slice_get_bool(sb, 0));

    KerbSlice empty = kerb_slice_zeros_int(0);
    CHECK(empty.id >= 0 && empty.len == 0);
    KerbSlice ci = kerb_slice_clone_i64(si);
    CHECK(ci.id != si.id && ci.len == si.len && kerb_slice_get_int(ci, 2) == 42);
    kerb_slice_set_int(ci, 2, 99);
    CHECK(kerb_slice_get_int(si, 2) == 42 && kerb_slice_get_int(ci, 2) == 99);
    KerbSlice cf = kerb_slice_clone_f32(sf);
    kerb_slice_set_f32(cf, 1, 9.0f);
    CHECK(close_to(kerb_slice_get_f32(sf, 1), 2.5f) && close_to(kerb_slice_get_f32(cf, 1), 9.0f));
    KerbSlice cb = kerb_slice_clone_bool(sb);
    kerb_slice_set_bool(cb, 0, false);
    CHECK(kerb_slice_get_bool(sb, 0) && !kerb_slice_get_bool(cb, 0));
    KerbSlice ss = kerb_slice_zeros_str(2);
    kerb_slice_set_str(ss, 0, cstr("orig"));
    KerbSlice cs = kerb_slice_clone_str(ss);
    kerb_slice_set_str(cs, 0, cstr("copy"));
    CHECK(memcmp(kerb_slice_get_str(ss, 0).data, "orig", 4) == 0);
    CHECK(memcmp(kerb_slice_get_str(cs, 0).data, "copy", 4) == 0);
}

static void test_stdlib_v14(void) {
    char arg0[] = "prog";
    char arg1[] = "hello";
    char *argv[] = {arg0, arg1, NULL};
    KerbStr joined;
    KerbStr neg;
    KerbStr zero_s;
    KerbToolResultStr missing_env;
    KerbToolResultStr present_env;

    kerb_init_args(2, argv);
    CHECK(kerb_arg_count() == 2);
    CHECK(kerb_arg_at(0).len == 4 && memcmp(kerb_arg_at(0).data, "prog", 4) == 0);
    CHECK(kerb_arg_at(1).len == 5 && memcmp(kerb_arg_at(1).data, "hello", 5) == 0);
    CHECK(kerb_arg_at(2).len == 0);

    joined = kerb_str_concat(cstr("kerb-"), cstr("v1.4"));
    CHECK(joined.len == 9 && memcmp(joined.data, "kerb-v1.4", 9) == 0);

    neg = kerb_int_to_str(-42);
    CHECK(neg.len == 3 && memcmp(neg.data, "-42", 3) == 0);
    zero_s = kerb_int_to_str(0);
    CHECK(zero_s.len == 1 && memcmp(zero_s.data, "0", 1) == 0);

#if defined(_WIN32)
    _putenv_s("KERB_TEST_VAR", "ok_env");
#else
    setenv("KERB_TEST_VAR", "ok_env", 1);
#endif
    present_env = kerb_env_get(cstr("KERB_TEST_VAR"));
    CHECK(present_env.is_ok && present_env.value.len == 6 &&
          memcmp(present_env.value.data, "ok_env", 6) == 0);
#if defined(_WIN32)
    _putenv_s("KERB_TEST_VAR", "changed_value_longer_than_before");
    _putenv_s("KERB_TEST_VAR", "");
#else
    setenv("KERB_TEST_VAR", "changed_value_longer_than_before", 1);
    unsetenv("KERB_TEST_VAR");
#endif
    CHECK(present_env.value.len == 6 && memcmp(present_env.value.data, "ok_env", 6) == 0);
    missing_env = kerb_env_get(cstr("KERB_TEST_VAR"));
    CHECK(!missing_env.is_ok && missing_env.err.len > 0);
}

static void test_runtime_hardening_v264(void) {
    /* 1. Softmax non-finite (-inf, -inf) and (+inf, 1.0) stability (no NaN) */
    char wpath[512];
    float neg_infs[2];
    float pos_inf_mix[2];
    KerbToolResultWeights w1, w2;
    KerbTensor t1, s1, t2, s2;
    const float *d1;
    const float *d2;
    neg_infs[0] = -INFINITY;
    neg_infs[1] = -INFINITY;
    pos_inf_mix[0] = INFINITY;
    pos_inf_mix[1] = 1.0f;
    CHECK(make_and_write_temp_file(wpath, sizeof(wpath), "sm_ninf", neg_infs, sizeof(neg_infs)));
    w1 = kerb_weights_open(cstr(wpath));
    CHECK(w1.is_ok);
    t1 = kerb_weights_slice_f32(w1.value, 0, 1, 2);
    s1 = kerb_softmax_f32(t1);
    d1 = kerb_tensor_data_f32(s1);
    CHECK(d1 != NULL && isfinite(d1[0]) && isfinite(d1[1]));
    CHECK(close_to(d1[0], 0.5f) && close_to(d1[1], 0.5f));
    kerb_weights_close(w1.value);
    remove_temp_file(wpath);

    CHECK(make_and_write_temp_file(wpath, sizeof(wpath), "sm_pinf", pos_inf_mix, sizeof(pos_inf_mix)));
    w2 = kerb_weights_open(cstr(wpath));
    CHECK(w2.is_ok);
    t2 = kerb_weights_slice_f32(w2.value, 0, 1, 2);
    s2 = kerb_softmax_f32(t2);
    d2 = kerb_tensor_data_f32(s2);
    CHECK(d2 != NULL && isfinite(d2[0]) && isfinite(d2[1]));
    CHECK(close_to(d2[0], 1.0f) && close_to(d2[1], 0.0f));
    kerb_weights_close(w2.value);
    remove_temp_file(wpath);

    /* 2. Embedded NUL rejection even when sandbox policy is disabled */
    const char nul_s[] = "abc\0def";
    KerbStr nul_ks = {nul_s, 7};
    CHECK(!kerb_fs_read(nul_ks).is_ok);
    CHECK(!kerb_fs_write(nul_ks, cstr("x")).is_ok);
    CHECK(!kerb_fs_append(nul_ks, cstr("x")).is_ok);
    CHECK(!kerb_weights_open(nul_ks).is_ok);
    CHECK(!kerb_env_get(nul_ks).is_ok);
    CHECK(kerb_exec_cmd_status(nul_ks) == -1);
    CHECK(kerb_fs_unlink(nul_ks) == -1);
    CHECK(kerb_fs_mkdir(nul_ks) == -1);
    CHECK(!kerb_fs_list_dir(nul_ks).is_ok);
    CHECK(kerb_fs_realpath(nul_ks).len == 0);
    CHECK(!kerb_exec_argv(nul_ks, kerb_slice_zeros_str(0)).is_ok);

    /* 3. str_concat INT64_MAX + 1 length overflow fails closed cleanly */
#if !defined(_WIN32)
    fflush(NULL);
    pid_t pid = fork();
    CHECK(pid >= 0);
    if (pid == 0) {
        KerbStr a = {"a", INT64_MAX};
        KerbStr b = {"b", 1};
        (void)kerb_str_concat(a, b);
        _exit(0);
    }
    if (pid > 0) {
        int st = 0;
        CHECK(waitpid(pid, &st, 0) == pid);
        CHECK(WIFSIGNALED(st) || (WIFEXITED(st) && WEXITSTATUS(st) != 0));
    }

    /* 4. Policy mode: kerb_policy_argv_ok must reject '/' and '\\' in prog */
    fflush(NULL);
    pid_t pid2 = fork();
    CHECK(pid2 >= 0);
    if (pid2 == 0) {
        static const char *const roots[] = { "/tmp" };
        static const char *const subs[] = { "ok" };
        static const KerbPolicyCmd cmds[] = {
            { "echo", subs, 1, NULL, 0, false },
            { "/bin/echo", subs, 1, NULL, 0, false },
            { "bin\\echo", subs, 1, NULL, 0, false }
        };
        kerb_set_sandbox_policy(roots, 1, cmds, 3);
        KerbSlice args = kerb_slice_zeros_str(1);
        kerb_slice_set_str(args, 0, cstr("ok"));
        int bad1 = kerb_exec_argv(cstr("/bin/echo"), args).is_ok ? 1 : 0;
        int bad2 = kerb_exec_argv(cstr("bin\\echo"), args).is_ok ? 1 : 0;
        int bad3 = kerb_exec_argv(cstr("sub/echo"), args).is_ok ? 1 : 0;
        int bad4 = kerb_exec_argv_status(cstr("/bin/echo"), args, cstr(""), cstr("")) != -1 ? 1 : 0;
        _exit((bad1 || bad2 || bad3 || bad4) ? 1 : 0);
    }
    if (pid2 > 0) {
        int st2 = 0;
        CHECK(waitpid(pid2, &st2, 0) == pid2);
        CHECK(WIFEXITED(st2) && WEXITSTATUS(st2) == 0);
    }
#endif
}

static void test_tensor_4d_and_openmp(void) {
    char path[512];
    float wdata[32];
    KerbToolResultWeights w;
    KerbTensor t3, q, k, kt, scores, scaled, attn;
    const float *sdata;
    const float *adata;
    int i;
    for (i = 0; i < 32; i++) {
        wdata[i] = (float)(i + 1) * 0.25f;
    }
    CHECK(make_and_write_temp_file(path, sizeof(path), "4d", wdata, sizeof(wdata)));
    w = kerb_weights_open(cstr(path));
    CHECK(w.is_ok);
    t3 = kerb_weights_slice_f32_3d(w.value, 0, 2, 2, 4);
    CHECK(t3.id >= 0 && t3.rank == 3 && t3.dims[0] == 2 && t3.dims[1] == 2 && t3.dims[2] == 4);
    q = kerb_weights_slice_f32_4d(w.value, 0, 1, 2, 2, 2);
    k = kerb_weights_slice_f32_4d(w.value, 32, 1, 2, 2, 2);
    CHECK(q.id >= 0 && q.rank == 4 && q.dims[0] == 1 && q.dims[1] == 2 && q.dims[2] == 2 && q.dims[3] == 2);
    kt = kerb_transpose_4d_last2_f32(k);
    CHECK(kt.id >= 0 && kt.rank == 4 && kt.dims[2] == 2 && kt.dims[3] == 2);
    scores = kerb_matmul_batched_4d_f32(q, kt);
    CHECK(scores.id >= 0 && scores.rank == 4);
    scaled = kerb_scale_4d_f32(scores, 0.5f);
    CHECK(scaled.id >= 0 && scaled.rank == 4);
    sdata = kerb_tensor_data_f32(scaled);
    CHECK(sdata != NULL);
    attn = kerb_softmax_4d_f32(scaled);
    CHECK(attn.id >= 0 && attn.rank == 4);
    adata = kerb_tensor_data_f32(attn);
    CHECK(adata != NULL);
    if (adata != NULL) {
        CHECK(close_to(adata[0] + adata[1], 1.0f));
        CHECK(close_to(adata[6] + adata[7], 1.0f));
    }
    CHECK(kerb_tensor_print_4d_f32(attn) == 0);
    kerb_weights_close(w.value);
    remove_temp_file(path);
}

static void test_v16_primitives(void) {
    KerbStr sample = cstr("fn main 42");
    KerbStr sub;
    KerbSlice ss;
    KerbStr elem0;
    KerbStr elem1;

    CHECK(kerb_str_byte_at(sample, 0) == 'f');
    CHECK(kerb_str_byte_at(sample, 2) == ' ');
    CHECK(kerb_str_byte_at(sample, 9) == '2');
    CHECK(kerb_str_byte_at(sample, -1) == 0);
    CHECK(kerb_str_byte_at(sample, 100) == 0);

    sub = kerb_str_slice(sample, 3, 7);
    CHECK(sub.len == 4 && memcmp(sub.data, "main", 4) == 0);
    CHECK(kerb_str_slice(sample, 2, 2).len == 0);
    CHECK(kerb_str_slice(sample, -1, 2).len == 0);
    CHECK(kerb_str_slice(sample, 5, 2).len == 0);

    ss = kerb_slice_zeros_str(3);
    CHECK(ss.id >= 0 && ss.len == 3);
    elem0 = kerb_slice_get_str(ss, 0);
    CHECK(elem0.len == 0 && elem0.data != NULL);
    kerb_slice_set_str(ss, 1, sub);
    elem1 = kerb_slice_get_str(ss, 1);
    CHECK(elem1.len == 4 && memcmp(elem1.data, "main", 4) == 0);

#if defined(_WIN32)
    CHECK(kerb_exec_cmd_status(cstr("cmd /c exit 0")) == 0);
    CHECK(kerb_exec_cmd_status(cstr("cmd /c exit 7")) == 7);
#else
    CHECK(kerb_exec_cmd_status(cstr("true")) == 0);
    CHECK(kerb_exec_cmd_status(cstr("exit 7")) == 7);
#endif
}

int main(void) {
    test_weights_close_uaf();
    test_weights();
    test_tensor_math();
    test_tools();
    test_sandbox_predicates();
    test_slices();
    test_stdlib_v14();
    test_tensor_4d_and_openmp();
    test_v16_primitives();
    test_runtime_hardening_v264();
    if (failures != 0) {
        fprintf(stderr, "test_kernels: %d failure(s)\n", failures);
        return 1;
    }
    printf("test_kernels: all tests passed\n");
    return 0;
}
