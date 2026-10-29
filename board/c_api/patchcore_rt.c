/*
 * PatchCore pipeline in C for the RK3588 NPU: one process, 6 threads (2 per NPU core), weights shared with rknn_dup_context.
 *
 * Per frame: resize (Pillow BILINEAR algorithm) -> rknn_run -> channel maximum on the host (RAWMAX models, export/rewrite_raw_out.py)
 *            -> d2 = ||x||^2 - m -> sqrt -> image score -> anomaly map (nearest upsample + 33x33 Gaussian, sigma 4, reflect-101).
 *
 * Modes (see main):
 *   bench  <model> <frame.rgb> <W> <H> <size> [threads_per_core] [frames] [share|separate] [nopost]   throughput like board/bench_stream.py
 *   dump   <model> <frames.bin> <N> <size> <out_prefix>                                              m / xproj / score / map for accuracy evaluation
 *   resize <frame.rgb> <W> <H> <size> <out.rgb>                                                       Pillow-equivalent resize only
 * Models: outputs [t_0 .. t_n, xproj]; every t_i is a [1, C_i, G, G] float tensor whose channel maximum is taken here.
 * Post-processing options: env TOPK (image score = mean of the TOPK largest patch distances, default 1 = max), MAP_SIGMA (default 4).
 * CPU placement: the process is pinned to the big cores 4-7 (RK3588 Cortex-A76); PIN_CPUS="a-b,c" overrides it, PIN_CPUS=off disables it.
 * Build: gcc -O3 -Wall -o patchcore_rt patchcore_rt.c -I$HOME/RKNN/rknn-toolkit2/rknpu2/runtime/Linux/librknn_api/include -L/usr/lib -lrknnrt -lpthread -lm
 *        (rknn_api.h comes from the RKNN repository that board/setup_board.sh clones; it is not part of this repository)
 */
#define _GNU_SOURCE
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "rknn_api.h"

#define MAX_OUT 16
#define KMAX 65                 /* kernel size 8 * sigma + 1 as in scipy.ndimage.gaussian_filter (truncate 4); sigma <= 8 */
#define DEFAULT_SIGMA 4.0
#define TOPK_MAX 64
#define PREC 22                       /* Pillow: PRECISION_BITS for 8-bit images = 32 - 8 - 2 */

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

static unsigned char *load_file(const char *path, long *size)
{
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open: %s\n", path); return NULL; }
    fseek(f, 0, SEEK_END); *size = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *buf = malloc(*size ? *size : 1);
    if (!buf || fread(buf, 1, *size, f) != (size_t)*size) { fprintf(stderr, "cannot read: %s\n", path); fclose(f); free(buf); return NULL; }
    fclose(f);
    return buf;
}

static int write_file(const char *path, const void *data, size_t bytes)
{
    FILE *f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "cannot write: %s\n", path); return -1; }
    int ok = fwrite(data, 1, bytes, f) == bytes;
    fclose(f);
    return ok ? 0 : -1;
}

/* ---------------------------------------------------------------- resize: Pillow ImagingResample, BILINEAR, 8 bit, 3 channels */

typedef struct { int ksize; int *bounds; int *kk; } coef_t;

static double tri(double x) { x = x < 0 ? -x : x; return x < 1.0 ? 1.0 - x : 0.0; }

static int make_coef(int in_size, int out_size, coef_t *c)
{
    double scale = (double)in_size / out_size;
    double fscale = scale < 1.0 ? 1.0 : scale;
    double support = fscale;                           /* triangle filter support is 1.0 */
    int ksize = (int)ceil(support) * 2 + 1;
    double *k = calloc((size_t)out_size * ksize, sizeof(double));
    c->bounds = malloc(sizeof(int) * 2 * out_size);
    c->kk = malloc(sizeof(int) * (size_t)out_size * ksize);
    if (!k || !c->bounds || !c->kk) { free(k); return -1; }
    c->ksize = ksize;
    for (int xx = 0; xx < out_size; xx++) {
        double center = (xx + 0.5) * scale, ww = 0.0;
        int xmin = (int)(center - support + 0.5); if (xmin < 0) xmin = 0;
        int xmax = (int)(center + support + 0.5); if (xmax > in_size) xmax = in_size;
        xmax -= xmin;
        double *kr = &k[(size_t)xx * ksize];
        for (int x = 0; x < xmax; x++) { double w = tri((x + xmin - center + 0.5) / fscale); kr[x] = w; ww += w; }
        for (int x = 0; x < xmax; x++) if (ww != 0.0) kr[x] /= ww;
        c->bounds[2 * xx] = xmin; c->bounds[2 * xx + 1] = xmax;
        for (int x = 0; x < ksize; x++) {
            double v = kr[x];
            c->kk[(size_t)xx * ksize + x] = (int)(v < 0 ? -0.5 + v * (1 << PREC) : 0.5 + v * (1 << PREC));
        }
    }
    free(k);
    return 0;
}

static inline uint8_t clip8(int32_t v) { v >>= PREC; return (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v); }

typedef struct { coef_t ch, cv; int W, H, S; uint8_t *tmp; int32_t *acc; } resizer_t;

static int resizer_init(resizer_t *r, int W, int H, int S)
{
    r->W = W; r->H = H; r->S = S;
    if (make_coef(W, S, &r->ch) || make_coef(H, S, &r->cv)) return -1;
    r->tmp = malloc((size_t)H * S * 3);
    r->acc = malloc(sizeof(int32_t) * S * 3);
    return (r->tmp && r->acc) ? 0 : -1;
}

static void resizer_free(resizer_t *r) { free(r->ch.bounds); free(r->ch.kk); free(r->cv.bounds); free(r->cv.kk); free(r->tmp); free(r->acc); }

/* horizontal pass on every source row, then vertical pass (Pillow order); the intermediate result is rounded to 8 bit */
static void resize_rgb(resizer_t *r, const uint8_t *src, uint8_t *dst)
{
    const int W = r->W, H = r->H, S = r->S;
    for (int y = 0; y < H; y++) {
        const uint8_t *row = src + (size_t)y * W * 3;
        uint8_t *o = r->tmp + (size_t)y * S * 3;
        for (int x = 0; x < S; x++) {
            const int xmin = r->ch.bounds[2 * x], xmax = r->ch.bounds[2 * x + 1];
            const int *k = &r->ch.kk[(size_t)x * r->ch.ksize];
            int32_t s0 = 1 << (PREC - 1), s1 = s0, s2 = s0;
            const uint8_t *p = row + (size_t)xmin * 3;
            for (int i = 0; i < xmax; i++, p += 3) { s0 += p[0] * k[i]; s1 += p[1] * k[i]; s2 += p[2] * k[i]; }
            o[3 * x] = clip8(s0); o[3 * x + 1] = clip8(s1); o[3 * x + 2] = clip8(s2);
        }
    }
    const int n = S * 3;
    for (int y = 0; y < S; y++) {
        const int ymin = r->cv.bounds[2 * y], ymax = r->cv.bounds[2 * y + 1];
        const int *k = &r->cv.kk[(size_t)y * r->cv.ksize];
        for (int x = 0; x < n; x++) r->acc[x] = 1 << (PREC - 1);
        for (int i = 0; i < ymax; i++) {
            const uint8_t *s = r->tmp + (size_t)(i + ymin) * n;
            const int32_t kv = k[i];
            for (int x = 0; x < n; x++) r->acc[x] += s[x] * kv;
        }
        uint8_t *o = dst + (size_t)y * n;
        for (int x = 0; x < n; x++) o[x] = clip8(r->acc[x]);
    }
}

/* ---------------------------------------------------------------- post-processing */

typedef struct { int G, D, S, ks, topk; float kern[KMAX]; float *m, *d2, *s, *up, *tmp, *map; } post_t;

/* Env: MAP_SIGMA (default 4, at most 8) sets the Gaussian sigma of the anomaly map, TOPK (default 1, at most 64) sets the image score to the mean of
 * the TOPK largest patch distances. The defaults reproduce the original max score and sigma 4 exactly. */
static int post_init(post_t *p, int G, int D, int S)
{
    p->G = G; p->D = D; p->S = S;
    double sigma = DEFAULT_SIGMA;
    const char *e = getenv("MAP_SIGMA");
    if (e) { char *end; sigma = strtod(e, &end); if (end == e || sigma < 0.5 || sigma > 8.0) { fprintf(stderr, "MAP_SIGMA='%s' is not in [0.5, 8]\n", e); return -1; } }
    p->topk = 1;
    e = getenv("TOPK");
    if (e) { char *end; long k = strtol(e, &end, 10); if (end == e || k < 1 || k > TOPK_MAX || k > G * G) { fprintf(stderr, "TOPK='%s' is not in [1, %d]\n", e, TOPK_MAX); return -1; } p->topk = (int)k; }
    const int radius = (int)(4.0 * sigma + 0.5);
    p->ks = 2 * radius + 1;
    double sum = 0, kd[KMAX];
    for (int i = 0; i < p->ks; i++) { double x = i - radius; kd[i] = exp(-0.5 / (sigma * sigma) * x * x); sum += kd[i]; }
    for (int i = 0; i < p->ks; i++) p->kern[i] = (float)(kd[i] / sum);
    p->m = malloc(sizeof(float) * G * G); p->d2 = malloc(sizeof(float) * G * G); p->s = malloc(sizeof(float) * G * G);
    p->up = malloc(sizeof(float) * S * S); p->tmp = malloc(sizeof(float) * S * S); p->map = malloc(sizeof(float) * S * S);
    return (p->m && p->d2 && p->s && p->up && p->tmp && p->map) ? 0 : -1;
}

static void post_free(post_t *p) { free(p->m); free(p->d2); free(p->s); free(p->up); free(p->tmp); free(p->map); }

static inline int reflect101(int i, int n) { if (i < 0) i = -i; if (i >= n) i = 2 * n - 2 - i; return i; }

/* t: n_t tensors of [C_i, G*G]; x: [D, G*G]. Writes the image score and, when want_map, the anomaly map into p->map. */
static float post_run(post_t *p, float *const *t, const uint32_t *c_ch, int n_t, const float *x, int want_map)
{
    const int GG = p->G * p->G, S = p->S;
    for (int i = 0; i < GG; i++) p->m[i] = -INFINITY;
    for (int a = 0; a < n_t; a++)
        for (uint32_t c = 0; c < c_ch[a]; c++) {
            const float *row = t[a] + (size_t)c * GG;
            for (int i = 0; i < GG; i++) p->m[i] = fmaxf(p->m[i], row[i]);
        }
    for (int i = 0; i < GG; i++) p->d2[i] = 0.0f;
    for (int c = 0; c < p->D; c++) {
        const float *row = x + (size_t)c * GG;
        for (int i = 0; i < GG; i++) p->d2[i] += row[i] * row[i];
    }
    float score = 0.0f;
    if (p->topk == 1) {
        for (int i = 0; i < GG; i++) { float d = p->d2[i] - p->m[i]; p->s[i] = sqrtf(d > 0.0f ? d : 0.0f); if (p->s[i] > score) score = p->s[i]; }
    } else {                                             /* mean of the topk largest values, kept in a small sorted (descending) array */
        float top[TOPK_MAX]; int n = 0;
        for (int i = 0; i < GG; i++) {
            float d = p->d2[i] - p->m[i]; float v = sqrtf(d > 0.0f ? d : 0.0f); p->s[i] = v;
            if (n < p->topk || v > top[n - 1]) {
                int j = n < p->topk ? n++ : n - 1;
                while (j > 0 && top[j - 1] < v) { top[j] = top[j - 1]; j--; }
                top[j] = v;
            }
        }
        double a = 0.0;
        for (int j = 0; j < n; j++) a += top[j];
        score = (float)(a / n);
    }
    if (!want_map) return score;
    const int f = S / p->G;                              /* nearest upsample by an integer factor */
    for (int y = 0; y < S; y++) { const float *sr = p->s + (size_t)(y / f) * p->G; float *u = p->up + (size_t)y * S; for (int x = 0; x < S; x++) u[x] = sr[x / f]; }
    for (int y = 0; y < S; y++) {                        /* horizontal pass */
        const float *u = p->up + (size_t)y * S; float *o = p->tmp + (size_t)y * S;
        for (int x = 0; x < S; x++) {
            float a = 0.0f;
            for (int k = 0; k < p->ks; k++) a += p->kern[k] * u[reflect101(x + k - p->ks / 2, S)];
            o[x] = a;
        }
    }
    for (int y = 0; y < S; y++) {                        /* vertical pass */
        float *o = p->map + (size_t)y * S;
        for (int x = 0; x < S; x++) o[x] = 0.0f;
        for (int k = 0; k < p->ks; k++) {
            const float *tr = p->tmp + (size_t)reflect101(y + k - p->ks / 2, S) * S; const float kv = p->kern[k];
            for (int x = 0; x < S; x++) o[x] += kv * tr[x];
        }
    }
    return score;
}

/* ---------------------------------------------------------------- one NPU context */

typedef struct {
    rknn_context ctx;
    int n_out, G, D, n_t;
    uint32_t n_elems[MAX_OUT], ch[MAX_OUT];
    float *buf[MAX_OUT];
    rknn_output out[MAX_OUT];
    uint8_t *in;
    int S;
} runner_t;

static int runner_setup(runner_t *r, int S, int core)
{
    r->S = S;
    if (core >= 0 && rknn_set_core_mask(r->ctx, (rknn_core_mask)(1 << core)) < 0) { fprintf(stderr, "rknn_set_core_mask failed\n"); return -1; }
    rknn_input_output_num io;
    if (rknn_query(r->ctx, RKNN_QUERY_IN_OUT_NUM, &io, sizeof(io)) < 0 || io.n_output < 2 || io.n_output > MAX_OUT) { fprintf(stderr, "bad number of outputs\n"); return -1; }
    r->n_out = (int)io.n_output; r->n_t = r->n_out - 1;
    for (int i = 0; i < r->n_out; i++) {
        rknn_tensor_attr a; memset(&a, 0, sizeof(a)); a.index = i;
        if (rknn_query(r->ctx, RKNN_QUERY_OUTPUT_ATTR, &a, sizeof(a)) < 0 || a.n_dims != 4) { fprintf(stderr, "bad output attribute %d\n", i); return -1; }
        r->n_elems[i] = a.n_elems; r->ch[i] = a.dims[1];
        if (i == r->n_out - 1) { r->D = (int)a.dims[1]; r->G = (int)a.dims[2]; }
        r->buf[i] = malloc(sizeof(float) * a.n_elems);
        if (!r->buf[i]) return -1;
        memset(&r->out[i], 0, sizeof(rknn_output));
        r->out[i].want_float = 1; r->out[i].is_prealloc = 1; r->out[i].index = i; r->out[i].buf = r->buf[i]; r->out[i].size = sizeof(float) * a.n_elems;
    }
    r->in = malloc((size_t)S * S * 3);
    return r->in ? 0 : -1;
}

static int runner_infer(runner_t *r)
{
    rknn_input in; memset(&in, 0, sizeof(in));
    in.index = 0; in.type = RKNN_TENSOR_UINT8; in.fmt = RKNN_TENSOR_NHWC; in.size = (uint32_t)r->S * r->S * 3; in.buf = r->in;
    if (rknn_inputs_set(r->ctx, 1, &in) < 0) return -1;
    if (rknn_run(r->ctx, NULL) < 0) return -2;
    if (rknn_outputs_get(r->ctx, (uint32_t)r->n_out, r->out, NULL) < 0) return -3;
    return 0;
}

/* ---------------------------------------------------------------- bench mode: threads */

typedef struct {
    runner_t r; post_t p; resizer_t rs;
    const uint8_t *frame; int core, frames, warm, nopost, id;
    double sec; float last_score; int rc;
} worker_t;

static pthread_barrier_t gate;

static void *worker_main(void *arg)
{
    worker_t *w = (worker_t *)arg;
    w->rc = -1;
    pthread_barrier_wait(&gate);
    for (int i = -w->warm; i < w->frames; i++) {
        if (i == 0) w->sec = now();
        resize_rgb(&w->rs, w->frame, w->r.in);
        int e = runner_infer(&w->r);
        if (e) { fprintf(stderr, "thread %d: inference error %d\n", w->id, e); return NULL; }
        if (!w->nopost) w->last_score = post_run(&w->p, w->r.buf, w->r.ch, w->r.n_t, w->r.buf[w->r.n_out - 1], 1);
    }
    w->sec = now() - w->sec;
    w->rc = 0;
    return NULL;
}

static double max_temp_c(void)
{
    double m = 0; char path[96];
    for (int z = 0; z < 12; z++) {
        snprintf(path, sizeof(path), "/sys/class/thermal/thermal_zone%d/temp", z);
        FILE *f = fopen(path, "r"); if (!f) continue;
        long v = 0; if (fscanf(f, "%ld", &v) == 1 && v / 1000.0 > m) m = v / 1000.0;
        fclose(f);
    }
    return m;
}

static long rss_kb(void)
{
    FILE *f = fopen("/proc/self/status", "r"); char line[256]; long kb = -1;
    while (f && fgets(line, sizeof(line), f)) if (!strncmp(line, "VmRSS:", 6)) { kb = atol(line + 6); break; }
    if (f) fclose(f);
    return kb;
}

static int mode_bench(int argc, char **argv)
{
    if (argc < 7) { fprintf(stderr, "bench <model> <frame.rgb> <W> <H> <size> [threads_per_core=2] [frames=300] [share|separate] [nopost]\n"); return 2; }
    const char *model_path = argv[2], *frame_path = argv[3];
    const int W = atoi(argv[4]), H = atoi(argv[5]), S = atoi(argv[6]);
    const int per_core = argc > 7 ? atoi(argv[7]) : 2, frames = argc > 8 ? atoi(argv[8]) : 300;
    const int share = !(argc > 9 && !strcmp(argv[9], "separate")), nopost = argc > 10 && !strcmp(argv[10], "nopost");
    const int nthr = 3 * per_core;
    long msize = 0, fsize = 0;
    unsigned char *model = load_file(model_path, &msize), *frame = load_file(frame_path, &fsize);
    if (!model || !frame) return 1;
    if (fsize != (long)W * H * 3) { fprintf(stderr, "frame size %ld does not match %dx%dx3\n", fsize, W, H); return 1; }
    worker_t *ws = calloc(nthr, sizeof(worker_t));
    if (!ws) return 1;
    for (int i = 0; i < nthr; i++) {
        worker_t *w = &ws[i];
        w->id = i; w->core = i / per_core; w->frames = frames; w->warm = 30; w->nopost = nopost; w->frame = frame;
        int rc = (share && i > 0) ? rknn_dup_context(&ws[0].r.ctx, &w->r.ctx) : rknn_init(&w->r.ctx, model, (uint32_t)msize, 0, NULL);
        if (rc < 0) { fprintf(stderr, "context %d failed: %d\n", i, rc); return 1; }
        if (runner_setup(&w->r, S, w->core) || resizer_init(&w->rs, W, H, S) || post_init(&w->p, w->r.G, w->r.D, S)) return 1;
    }
    if (max_temp_c() > 85.0) { fprintf(stderr, "ABORT: %.1f C before start\n", max_temp_c()); return 1; }
    pthread_barrier_init(&gate, NULL, nthr);
    pthread_t th[64];
    for (int i = 0; i < nthr; i++) pthread_create(&th[i], NULL, worker_main, &ws[i]);
    for (int i = 0; i < nthr; i++) pthread_join(th[i], NULL);
    double slowest = 0; int bad = 0;
    for (int i = 0; i < nthr; i++) { bad += ws[i].rc != 0; if (ws[i].sec > slowest) slowest = ws[i].sec; }
    if (bad) { fprintf(stderr, "ERROR: %d threads failed\n", bad); return 1; }
    printf("procs=1 threads=%d per_core=%d weights=%s nopost=%d fps=%6.1f ms_per_frame_per_proc=%5.1f temp=%.1fC rss_mb=%.1f score=%.4f\n",
           nthr, per_core, share ? "shared" : "separate", nopost, (double)nthr * frames / slowest, 1000.0 * slowest / frames, max_temp_c(), rss_kb() / 1024.0,
           ws[0].last_score);
    for (int i = nthr - 1; i >= 0; i--) {                /* duplicated contexts first, the first context owns the weights */
        rknn_destroy(ws[i].r.ctx);
        for (int k = 0; k < ws[i].r.n_out; k++) free(ws[i].r.buf[k]);
        free(ws[i].r.in); resizer_free(&ws[i].rs); post_free(&ws[i].p);
    }
    free(ws); free(model); free(frame);
    return 0;
}

/* ---------------------------------------------------------------- dump mode: accuracy evaluation */

static int mode_dump(int argc, char **argv)
{
    if (argc < 7) { fprintf(stderr, "dump <model> <frames.bin> <N> <size> <out_prefix>\n"); return 2; }
    const int N = atoi(argv[4]), S = atoi(argv[5]);
    long msize = 0, fsize = 0;
    unsigned char *model = load_file(argv[2], &msize), *frames = load_file(argv[3], &fsize);
    if (!model || !frames) return 1;
    if (fsize != (long)N * S * S * 3) { fprintf(stderr, "frames.bin size %ld != %d x %d x %d x 3\n", fsize, N, S, S); return 1; }
    worker_t w; memset(&w, 0, sizeof(w));
    if (rknn_init(&w.r.ctx, model, (uint32_t)msize, 0, NULL) < 0) { fprintf(stderr, "rknn_init failed\n"); return 1; }
    if (runner_setup(&w.r, S, 0) || post_init(&w.p, w.r.G, w.r.D, S)) return 1;
    const int GG = w.r.G * w.r.G;
    float *mo = malloc(sizeof(float) * N * GG), *xo = malloc(sizeof(float) * (size_t)N * w.r.D * GG), *so = malloc(sizeof(float) * N);
    float *mapo = getenv("MAPS") ? malloc(sizeof(float) * (size_t)N * S * S) : NULL;
    if (!mo || !xo || !so) return 1;
    for (int i = 0; i < N; i++) {
        memcpy(w.r.in, frames + (size_t)i * S * S * 3, (size_t)S * S * 3);
        int e = runner_infer(&w.r);
        if (e) { fprintf(stderr, "frame %d: inference error %d\n", i, e); return 1; }
        so[i] = post_run(&w.p, w.r.buf, w.r.ch, w.r.n_t, w.r.buf[w.r.n_out - 1], mapo != NULL);
        memcpy(mo + (size_t)i * GG, w.p.m, sizeof(float) * GG);
        memcpy(xo + (size_t)i * w.r.D * GG, w.r.buf[w.r.n_out - 1], sizeof(float) * w.r.D * GG);
        if (mapo) memcpy(mapo + (size_t)i * S * S, w.p.map, sizeof(float) * S * S);
    }
    char path[512];
    snprintf(path, sizeof(path), "%s_m.bin", argv[6]); write_file(path, mo, sizeof(float) * N * GG);
    snprintf(path, sizeof(path), "%s_x.bin", argv[6]); write_file(path, xo, sizeof(float) * (size_t)N * w.r.D * GG);
    snprintf(path, sizeof(path), "%s_score.bin", argv[6]); write_file(path, so, sizeof(float) * N);
    if (mapo) { snprintf(path, sizeof(path), "%s_map.bin", argv[6]); write_file(path, mapo, sizeof(float) * (size_t)N * S * S); }
    printf("done: N=%d G=%d D=%d outputs=%d\n", N, w.r.G, w.r.D, w.r.n_out);
    rknn_destroy(w.r.ctx);
    for (int k = 0; k < w.r.n_out; k++) free(w.r.buf[k]);
    free(w.r.in); post_free(&w.p); free(mo); free(xo); free(so); free(mapo); free(model); free(frames);
    return 0;
}

static int mode_resize(int argc, char **argv)
{
    if (argc < 7) { fprintf(stderr, "resize <frame.rgb> <W> <H> <size> <out.rgb>\n"); return 2; }
    const int W = atoi(argv[3]), H = atoi(argv[4]), S = atoi(argv[5]);
    long fsize = 0; unsigned char *frame = load_file(argv[2], &fsize);
    if (!frame || fsize != (long)W * H * 3) { fprintf(stderr, "bad frame file\n"); return 1; }
    resizer_t r; uint8_t *out = malloc((size_t)S * S * 3);
    if (resizer_init(&r, W, H, S) || !out) return 1;
    resize_rgb(&r, frame, out);
    double t0 = now();
    for (int i = 0; i < 200; i++) resize_rgb(&r, frame, out);
    printf("resize %dx%d -> %d: %.2f ms per frame\n", W, H, S, (now() - t0) / 200 * 1000.0);
    int rc = write_file(argv[6], out, (size_t)S * S * 3);
    resizer_free(&r); free(out); free(frame);
    return rc;
}

/* Pin the process (and so its threads) to the big cores. Without it the scheduler moves worker threads to the little cores,
 * which cost up to 12% throughput in some runs (measured on bottle, pill, tile). A failure only logs a warning. */
static void pin_cpus(void)
{
    const char *spec = getenv("PIN_CPUS");
    if (!spec) spec = "4-7";
    if (!strcmp(spec, "off")) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    const char *p = spec;
    while (*p) {
        char *end;
        long a = strtol(p, &end, 10);
        if (end == p || a < 0 || a >= CPU_SETSIZE) { fprintf(stderr, "PIN_CPUS: cannot parse '%s'; not pinned\n", spec); return; }
        long b = a;
        if (*end == '-') { p = end + 1; b = strtol(p, &end, 10); if (end == p || b < a || b >= CPU_SETSIZE) { fprintf(stderr, "PIN_CPUS: bad range in '%s'; not pinned\n", spec); return; } }
        for (long c = a; c <= b; c++) CPU_SET((int)c, &set);
        p = end;
        if (*p == ',') p++;
        else if (*p) { fprintf(stderr, "PIN_CPUS: unexpected '%c' in '%s'; not pinned\n", *p, spec); return; }
    }
    if (sched_setaffinity(0, sizeof(set), &set) != 0)
        fprintf(stderr, "PIN_CPUS=%s: sched_setaffinity failed (%s); running unpinned\n", spec, strerror(errno));
}

int main(int argc, char **argv)
{
    if (argc < 2) { fprintf(stderr, "usage: %s bench|dump|resize ...\n", argv[0]); return 2; }
    pin_cpus();
    if (!strcmp(argv[1], "bench")) return mode_bench(argc, argv);
    if (!strcmp(argv[1], "dump")) return mode_dump(argc, argv);
    if (!strcmp(argv[1], "resize")) return mode_resize(argc, argv);
    fprintf(stderr, "unknown mode: %s\n", argv[1]);
    return 2;
}
