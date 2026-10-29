/*
 * RKNN C API benchmark for the fused PatchCore models (outputs: m [1,n,1,1] and xproj [1,C,H,W], or m and s [1,1,H,W]).
 *
 * Usage: rknn_bench <model.rknn> <perf|std|zc> <input_size> [procs_per_core] [frames]
 *   perf : one run with per-layer performance collection (RKNN_FLAG_COLLECT_PERF_MASK), prints the table.
 *   std  : inputs_set + run + outputs_get(want_float) + CPU score, the same work the Python runtime does (without resize).
 *   zc   : zero-copy. Preallocated input/output memory (rknn_create_mem + rknn_set_io_mem), native INT8 NHWC outputs,
 *          the score is computed straight from the INT8 data with the output scale and zero point.
 * Optional env RAW=<file.rgb>:<W>:<H>  an original frame (raw RGB, W*H*3 bytes). Every frame is then resized (area average) to
 *   input_size x input_size before inference, like cv2.INTER_AREA in the Python benchmark. Without RAW a fixed pattern is used.
 * Batch models (built with rknn_batch_size N) are detected from the input dims; N frames are sent per call, FPS counts all frames.
 * Throughput: procs_per_core processes on each of NPU cores 0, 1, 2 (fork), started together, FPS = total frames / slowest process.
 * The input is a fixed pattern image (timing only). A checksum of the score is printed to compare std and zc.
 */
#define _GNU_SOURCE
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "rknn_api.h"

static double now_s(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static unsigned char *load_file(const char *path, uint32_t *size)
{
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "cannot open model: %s\n", path);
        return NULL;
    }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    unsigned char *buf = malloc(n);
    if (!buf || fread(buf, 1, n, f) != (size_t)n) {
        fprintf(stderr, "cannot read model: %s (%ld bytes)\n", path, n);
        fclose(f);
        free(buf);
        return NULL;
    }
    fclose(f);
    *size = (uint32_t)n;
    return buf;
}

#define CHECK(call, what)                                                           \
    do {                                                                            \
        int _r = (call);                                                            \
        if (_r < 0) {                                                               \
            fprintf(stderr, "%s failed: ret=%d (core %d)\n", what, _r, core);       \
            return -1;                                                              \
        }                                                                           \
    } while (0)


typedef struct { int n; int *i0, *cnt; float *w; int *off; } axis_map_t;

/* weights of the area average for one axis: dst pixel d covers [d*scale, (d+1)*scale) of the source */
static axis_map_t make_axis(int src, int dst)
{
    axis_map_t a;
    double scale = (double)src / dst;
    a.n = dst;
    a.i0 = malloc(dst * sizeof(int));
    a.cnt = malloc(dst * sizeof(int));
    a.off = malloc(dst * sizeof(int));
    int total = 0;
    for (int d = 0; d < dst; d++) {
        int s0 = (int)floor(d * scale), s1 = (int)ceil((d + 1) * scale);
        if (s1 > src) s1 = src;
        a.i0[d] = s0; a.cnt[d] = s1 - s0; a.off[d] = total; total += s1 - s0;
    }
    a.w = malloc(total * sizeof(float));
    for (int d = 0; d < dst; d++) {
        double lo = d * scale, hi = (d + 1) * scale, sum = 0;
        for (int k = 0; k < a.cnt[d]; k++) {
            double x0 = a.i0[d] + k, x1 = x0 + 1;
            double ov = (x1 < hi ? x1 : hi) - (x0 > lo ? x0 : lo);
            a.w[a.off[d] + k] = (float)(ov > 0 ? ov : 0);
            sum += ov > 0 ? ov : 0;
        }
        for (int k = 0; k < a.cnt[d]; k++) a.w[a.off[d] + k] /= (float)sum;
    }
    return a;
}

/* src: H x W x 3 uint8, dst: size x size x 3 uint8, tmp: H x size x 3 float */
static void area_resize(const unsigned char *src, int W, int H, unsigned char *dst, int size, const axis_map_t *ax, const axis_map_t *ay, float *tmp)
{
    for (int y = 0; y < H; y++) {
        const unsigned char *row = src + (size_t)y * W * 3;
        for (int x = 0; x < size; x++) {
            float r = 0, g = 0, b = 0;
            const float *w = ax->w + ax->off[x];
            const unsigned char *p = row + (size_t)ax->i0[x] * 3;
            for (int k = 0; k < ax->cnt[x]; k++, p += 3) { r += w[k] * p[0]; g += w[k] * p[1]; b += w[k] * p[2]; }
            float *t = tmp + ((size_t)y * size + x) * 3;
            t[0] = r; t[1] = g; t[2] = b;
        }
    }
    for (int y = 0; y < size; y++) {
        const float *w = ay->w + ay->off[y];
        for (int x = 0; x < size; x++) {
            float r = 0, g = 0, b = 0;
            for (int k = 0; k < ay->cnt[y]; k++) {
                const float *t = tmp + ((size_t)(ay->i0[y] + k) * size + x) * 3;
                r += w[k] * t[0]; g += w[k] * t[1]; b += w[k] * t[2];
            }
            unsigned char *d = dst + ((size_t)y * size + x) * 3;
            d[0] = (unsigned char)(r + 0.5f); d[1] = (unsigned char)(g + 0.5f); d[2] = (unsigned char)(b + 0.5f);
        }
    }
}

typedef struct {
    pthread_barrier_t bar;
} shared_t;

static void print_attr(const char *tag, const rknn_tensor_attr *a)
{
    printf("%s idx=%u name=%s dims=[", tag, a->index, a->name);
    for (uint32_t i = 0; i < a->n_dims; i++) printf("%u%s", a->dims[i], i + 1 < a->n_dims ? "," : "");
    printf("] fmt=%d type=%s qnt=%d zp=%d scale=%g n_elems=%u size=%u size_with_stride=%u w_stride=%u\n", a->fmt,
           get_type_string(a->type), a->qnt_type, a->zp, a->scale, a->n_elems, a->size, a->size_with_stride, a->w_stride);
}

/* which output is m (dims [1,n,1,1]) and which is the feature / sum of squares */
static int pick_outputs(const rknn_tensor_attr *oa, int *idx_m, int *idx_x)
{
    for (int i = 0; i < 2; i++) {
        /* the feature output has many channels and a spatial grid; m is [1,n,1,1] or the map [1,1,H,W] */
        int is_x = oa[i].n_dims == 4 && oa[i].dims[1] > 1 && oa[i].dims[2] > 1;
        if (is_x) *idx_x = i;
        else *idx_m = i;
    }
    return (*idx_m >= 0 && *idx_x >= 0 && *idx_m != *idx_x) ? 0 : -1;
}

static int worker(const char *model_path, int core, int mode, int size, int frames, int warm, shared_t *sh, double *elapsed,
                  double *checksum, long *frames_done)
{
    uint32_t msize = 0;
    unsigned char *model = load_file(model_path, &msize);
    if (!model) return -1;
    rknn_context ctx;
    uint32_t flag = (mode == 0) ? RKNN_FLAG_COLLECT_PERF_MASK : 0;
    const char *extra_flags = getenv("INIT_FLAGS");   /* e.g. 0x800 = RKNN_FLAG_ENABLE_SRAM */
    if (extra_flags) flag |= (uint32_t)strtoul(extra_flags, NULL, 0);
    CHECK(rknn_init(&ctx, model, msize, flag, NULL), "rknn_init");
    rknn_core_mask masks[3] = {RKNN_NPU_CORE_0, RKNN_NPU_CORE_1, RKNN_NPU_CORE_2};
    CHECK(rknn_set_core_mask(ctx, masks[core % 3]), "rknn_set_core_mask");

    rknn_input_output_num io;
    CHECK(rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io, sizeof(io)), "query IN_OUT_NUM");
    if (io.n_input != 1 || io.n_output != 2) {
        fprintf(stderr, "unexpected io count: inputs=%u outputs=%u\n", io.n_input, io.n_output);
        return -1;
    }
    rknn_tensor_attr ia, oa[2], na[2];
    memset(&ia, 0, sizeof(ia));
    ia.index = 0;
    CHECK(rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &ia, sizeof(ia)), "query INPUT_ATTR");
    for (int i = 0; i < 2; i++) {
        memset(&oa[i], 0, sizeof(oa[i]));
        oa[i].index = i;
        CHECK(rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &oa[i], sizeof(oa[i])), "query OUTPUT_ATTR");
        memset(&na[i], 0, sizeof(na[i]));
        na[i].index = i;
        CHECK(rknn_query(ctx, RKNN_QUERY_NATIVE_NHWC_OUTPUT_ATTR, &na[i], sizeof(na[i])), "query NATIVE_NHWC_OUTPUT_ATTR");
    }
    int idx_m = -1, idx_x = -1;
    if (pick_outputs(oa, &idx_m, &idx_x) != 0) {
        if (mode != 0) {
            fprintf(stderr, "cannot identify outputs m / feature\n");
            return -1;
        }
        idx_m = 0; idx_x = 1;   /* perf mode only needs one run, any model with two outputs (e.g. score + anomaly map) works */
    }
    if (core == 0) {
        rknn_mem_size msz;
        memset(&msz, 0, sizeof(msz));
        if (rknn_query(ctx, RKNN_QUERY_MEM_SIZE, &msz, sizeof(msz)) == 0)
            printf("mem_size weight=%u internal=%u dma_allocated=%llu sram_total=%u sram_free=%u\n", msz.total_weight_size, msz.total_internal_size,
                   (unsigned long long)msz.total_dma_allocated_size, msz.total_sram_size, msz.free_sram_size);
    }
    if (core == 0 && mode != 0) {
        print_attr("input ", &ia);
        for (int i = 0; i < 2; i++) print_attr("output", &oa[i]);
        for (int i = 0; i < 2; i++) print_attr("native", &na[i]);
    }

    const int B = (ia.n_dims == 4 && ia.dims[0] > 0) ? (int)ia.dims[0] : 1;      /* frames per call (rknn_batch_size models) */
    size_t img_bytes = (size_t)size * size * 3;
    unsigned char *img = malloc(img_bytes * B);
    for (size_t i = 0; i < img_bytes * B; i++) img[i] = (unsigned char)((i * 7 + (i >> 8) * 13) & 0xff);

    /* optional original frame (raw RGB) that is resized for every frame */
    unsigned char *raw = NULL;
    int raw_w = 0, raw_h = 0;
    axis_map_t ax_map = {0}, ay_map = {0};
    float *rs_tmp = NULL;
    const char *raw_env = getenv("RAW");
    if (raw_env) {
        char path[512];
        if (sscanf(raw_env, "%511[^:]:%d:%d", path, &raw_w, &raw_h) != 3 || raw_w <= 0 || raw_h <= 0) {
            fprintf(stderr, "RAW must be <file.rgb>:<W>:<H>, got '%s'\n", raw_env);
            return -1;
        }
        uint32_t rsz = 0;
        raw = load_file(path, &rsz);
        if (!raw || (size_t)rsz != (size_t)raw_w * raw_h * 3) {
            fprintf(stderr, "raw frame size mismatch: file bytes=%u expected=%zu (%dx%dx3)\n", rsz, (size_t)raw_w * raw_h * 3, raw_w, raw_h);
            return -1;
        }
        ax_map = make_axis(raw_w, size);
        ay_map = make_axis(raw_h, size);
        rs_tmp = malloc((size_t)raw_h * size * 3 * sizeof(float));
    }

    const uint32_t C = oa[idx_x].dims[1], H = oa[idx_x].dims[2], W = oa[idx_x].dims[3];
    const uint32_t P = H * W;                               /* patches per frame */
    const int sumsq_out = (C == 1);                         /* feature output is already sum of squares */
    const size_t m_per = oa[idx_m].n_elems / B;             /* floats of m per frame */
    float last_score = 0.f;

    /* ---- zero-copy buffers ---- */
    rknn_tensor_mem *imem = NULL, *omem[2] = {NULL, NULL};
    if (mode == 2) {
        if (na[0].type != RKNN_TENSOR_INT8 || na[1].type != RKNN_TENSOR_INT8) {
            fprintf(stderr, "zc mode needs INT8 native outputs, got %s / %s\n", get_type_string(na[0].type),
                    get_type_string(na[1].type));
            return -1;
        }
        ia.type = RKNN_TENSOR_UINT8;
        ia.fmt = RKNN_TENSOR_NHWC;
        imem = rknn_create_mem(ctx, ia.size_with_stride);
        if (!imem) { fprintf(stderr, "create_mem input failed (size %u)\n", ia.size_with_stride); return -1; }
        CHECK(rknn_set_io_mem(ctx, imem, &ia), "set_io_mem input");
        for (int i = 0; i < 2; i++) {
            omem[i] = rknn_create_mem(ctx, na[i].size_with_stride);
            if (!omem[i]) { fprintf(stderr, "create_mem output %d failed (size %u)\n", i, na[i].size_with_stride); return -1; }
            CHECK(rknn_set_io_mem(ctx, omem[i], &na[i]), "set_io_mem output");
        }
    }

    const int calls = frames / B, warm_calls = (warm + B - 1) / B;
    pthread_barrier_wait(&sh->bar);
    double t0 = 0;
    for (int it = 0; it < warm_calls + calls; it++) {
        if (it == warm_calls) t0 = now_s();
        /* new frames: resize the original (area) or keep the pattern */
        unsigned char *dst = (mode == 2) ? (unsigned char *)imem->virt_addr : img;
        uint32_t ws = ia.w_stride ? ia.w_stride : (uint32_t)size;
        if (mode == 2 && ws != (uint32_t)size) { fprintf(stderr, "zc with input stride is not supported (w_stride=%u)\n", ws); return -1; }
        if (raw) for (int b = 0; b < B; b++) area_resize(raw, raw_w, raw_h, dst + b * img_bytes, size, &ax_map, &ay_map, rs_tmp);
        else if (mode == 2) memcpy(dst, img, img_bytes * B);
        if (mode == 0 || mode == 1) {
            rknn_input in;
            memset(&in, 0, sizeof(in));
            in.index = 0;
            in.buf = img;
            in.size = (uint32_t)(img_bytes * B);
            in.type = RKNN_TENSOR_UINT8;
            in.fmt = RKNN_TENSOR_NHWC;
            in.pass_through = 0;
            CHECK(rknn_inputs_set(ctx, 1, &in), "rknn_inputs_set");
            CHECK(rknn_run(ctx, NULL), "rknn_run");
            if (mode == 0) {
                if (it == 0) {
                    rknn_perf_run pr;
                    rknn_perf_detail pd;
                    memset(&pd, 0, sizeof(pd));
                    CHECK(rknn_query(ctx, RKNN_QUERY_PERF_RUN, &pr, sizeof(pr)), "query PERF_RUN");
                    CHECK(rknn_query(ctx, RKNN_QUERY_PERF_DETAIL, &pd, sizeof(pd)), "query PERF_DETAIL");
                    printf("run_duration_us=%lld\n%s\n", (long long)pr.run_duration, pd.perf_data ? pd.perf_data : "(no perf data)");
                }
                continue;
            }
            rknn_output outs[2];
            memset(outs, 0, sizeof(outs));
            for (int i = 0; i < 2; i++) { outs[i].want_float = 1; outs[i].index = i; }
            CHECK(rknn_outputs_get(ctx, 2, outs, NULL), "rknn_outputs_get");
            for (int b = 0; b < B; b++) {
                const float *m = (const float *)outs[idx_m].buf + (size_t)b * m_per;
                const float *x = (const float *)outs[idx_x].buf + (size_t)b * C * P;
                float best = 0.f;
                for (uint32_t p = 0; p < P; p++) {
                    float sq;
                    if (sumsq_out) sq = x[p];
                    else {
                        sq = 0.f;
                        for (uint32_t c = 0; c < C; c++) { float v = x[(size_t)c * P + p]; sq += v * v; }
                    }
                    float d2 = sq - m[p];
                    float d = d2 > 0 ? sqrtf(d2) : 0.f;
                    if (d > best) best = d;
                }
                last_score = best;
                if (getenv("DEBUG_SCORES") && it == warm_calls && core == 0) printf("std b=%d score=%.4f\n", b, best);
            }
            rknn_outputs_release(ctx, 2, outs);
        } else {
            rknn_mem_sync(ctx, imem, RKNN_MEMORY_SYNC_TO_DEVICE);
            CHECK(rknn_run(ctx, NULL), "rknn_run");
            rknn_mem_sync(ctx, omem[0], RKNN_MEMORY_SYNC_FROM_DEVICE);
            rknn_mem_sync(ctx, omem[1], RKNN_MEMORY_SYNC_FROM_DEVICE);
            const rknn_tensor_attr *am = &na[idx_m], *ax = &na[idx_x];
            const size_t x_frame = ax->size_with_stride / B, m_frame = am->size_with_stride / B;   /* bytes per frame, INT8 */
            const uint32_t ws_x = ax->w_stride ? ax->w_stride : W;
            const uint32_t ws_m = am->w_stride ? am->w_stride : W;
            /* m is either a map [B,H,W,1] (ReduceMax models) or a vector [B,1,1,P] */
            const int m_is_map = (am->n_dims == 4 && am->dims[1] == H && am->dims[2] == W && am->dims[3] == 1);
            for (int b = 0; b < B; b++) {
                const int8_t *mq = (const int8_t *)omem[idx_m]->virt_addr + b * m_frame;
                const int8_t *xq = (const int8_t *)omem[idx_x]->virt_addr + b * x_frame;
                float best = 0.f;
                for (uint32_t p = 0; p < P; p++) {
                    uint32_t h = p / W, w = p % W;
                    const int8_t *px = xq + ((size_t)h * ws_x + w) * ax->dims[3];   /* NHWC: dims = [B,H,W,C] */
                    float sq;
                    if (sumsq_out) sq = ((float)px[0] - ax->zp) * ax->scale;
                    else {
                        int32_t acc = 0;
                        for (uint32_t c = 0; c < C; c++) { int32_t v = (int32_t)px[c] - ax->zp; acc += v * v; }
                        sq = (float)acc * ax->scale * ax->scale;
                    }
                    float mv = ((float)mq[m_is_map ? (size_t)h * ws_m + w : p] - am->zp) * am->scale;
                    float d2 = sq - mv;
                    float d = d2 > 0 ? sqrtf(d2) : 0.f;
                    if (d > best) best = d;
                }
                last_score = best;
                if (getenv("DEBUG_SCORES") && it == warm_calls && core == 0) printf("zc  b=%d score=%.4f\n", b, best);
            }
        }
    }
    *elapsed = now_s() - t0;
    *checksum = last_score;
    *frames_done = (long)calls * B;
    rknn_destroy(ctx);
    free(model);
    free(img);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc < 4) {
        fprintf(stderr, "usage: %s <model.rknn> <perf|std|zc> <input_size> [procs_per_core] [frames]\n", argv[0]);
        return 2;
    }
    setvbuf(stdout, NULL, _IONBF, 0);   /* workers end with _exit, buffered output would be lost */
    const char *model = argv[1];
    int mode = !strcmp(argv[2], "perf") ? 0 : !strcmp(argv[2], "std") ? 1 : !strcmp(argv[2], "zc") ? 2 : -1;
    if (mode < 0) { fprintf(stderr, "mode must be perf, std or zc: %s\n", argv[2]); return 2; }
    int size = atoi(argv[3]);
    int per_core = argc > 4 ? atoi(argv[4]) : 2;
    int frames = argc > 5 ? atoi(argv[5]) : 300;
    int warm = 30;
    int n_proc = (mode == 0) ? 1 : 3 * per_core;
    if (size <= 0 || per_core <= 0 || frames <= 0) { fprintf(stderr, "bad arguments\n"); return 2; }

    shared_t *sh = mmap(NULL, sizeof(*sh), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    pthread_barrierattr_t attr;
    pthread_barrierattr_init(&attr);
    pthread_barrierattr_setpshared(&attr, PTHREAD_PROCESS_SHARED);
    pthread_barrier_init(&sh->bar, &attr, n_proc);
    int fds[2];
    if (pipe(fds) != 0) { perror("pipe"); return 1; }

    for (int i = 0; i < n_proc; i++) {
        if (fork() == 0) {
            double el = 0, cs = 0;
            long fd = 0;
            int rc = worker(model, i % 3, mode, size, frames, warm, sh, &el, &cs, &fd);
            double rec[4] = {(double)rc, el, cs, (double)fd};
            if (write(fds[1], rec, sizeof(rec)) != (ssize_t)sizeof(rec)) _exit(3);
            _exit(rc == 0 ? 0 : 1);
        }
    }
    double slowest = 0, sum_cs = 0, total_frames = 0;
    int bad = 0;
    for (int i = 0; i < n_proc; i++) {
        double rec[4];
        if (read(fds[0], rec, sizeof(rec)) != (ssize_t)sizeof(rec)) { bad++; continue; }
        if (rec[0] != 0) { bad++; continue; }
        if (rec[1] > slowest) slowest = rec[1];
        sum_cs += rec[2];
        total_frames += rec[3];
    }
    while (wait(NULL) > 0) {}
    if (bad) { fprintf(stderr, "%d of %d workers failed\n", bad, n_proc); return 1; }
    if (mode != 0)
        printf("mode=%s procs=%d per_core=%d fps=%6.1f ms_per_frame_per_proc=%5.1f score_mean=%.4f\n", argv[2], n_proc, per_core,
               total_frames / slowest, 1000.0 * slowest * n_proc / total_frames, sum_cs / n_proc);
    return 0;
}
