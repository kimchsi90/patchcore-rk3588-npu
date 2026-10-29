/*
 * Weight sharing test: 6 contexts (2 per NPU core) inside ONE process, one thread each.
 * Usage: rknn_dupbench <model.rknn> <dup|sep> <frames per thread>
 *   dup: context 0 is created with rknn_init, the others with rknn_dup_context (they share the weights)
 *   sep: every context is created with its own rknn_init (separate weight copies, as the 6 Python processes have today)
 * Each thread runs rknn_inputs_set / rknn_run / rknn_outputs_get (float outputs, like rknnlite) on a fixed 224x224 RGB frame.
 * Prints the memory the runtime reports per context (weights + internal), the process RSS and the FPS over all threads.
 */
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "rknn_api.h"

#define NCTX 6
#define CHECK(call, what) do { int r_ = (call); if (r_ < 0) { fprintf(stderr, "%s failed: %d\n", what, r_); return NULL; } } while (0)

typedef struct { rknn_context ctx; int core; int frames; double sec; int rc; } job_t;
static unsigned char frame[224 * 224 * 3];

static unsigned char *load_file(const char *path, long *size)
{
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open model: %s\n", path); return NULL; }
    fseek(f, 0, SEEK_END); *size = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *buf = malloc(*size);
    if (!buf || fread(buf, 1, *size, f) != (size_t)*size) { fprintf(stderr, "cannot read model: %s\n", path); fclose(f); free(buf); return NULL; }
    fclose(f);
    return buf;
}

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

static void *run(void *arg)
{
    job_t *j = (job_t *)arg;
    j->rc = -1;
    CHECK(rknn_set_core_mask(j->ctx, (rknn_core_mask)(1 << j->core)), "rknn_set_core_mask");
    rknn_input_output_num io;
    CHECK(rknn_query(j->ctx, RKNN_QUERY_IN_OUT_NUM, &io, sizeof(io)), "query io num");
    rknn_input in; memset(&in, 0, sizeof(in));
    in.index = 0; in.type = RKNN_TENSOR_UINT8; in.fmt = RKNN_TENSOR_NHWC; in.size = sizeof(frame); in.buf = frame;
    rknn_output out[16];
    if (io.n_output > 16) { fprintf(stderr, "too many outputs\n"); return NULL; }
    for (int i = -20; i < j->frames; i++) {
        if (i == 0) j->sec = now();
        CHECK(rknn_inputs_set(j->ctx, 1, &in), "rknn_inputs_set");
        CHECK(rknn_run(j->ctx, NULL), "rknn_run");
        memset(out, 0, sizeof(out));
        for (uint32_t k = 0; k < io.n_output; k++) out[k].want_float = 1;
        CHECK(rknn_outputs_get(j->ctx, io.n_output, out, NULL), "rknn_outputs_get");
        rknn_outputs_release(j->ctx, io.n_output, out);
    }
    j->sec = now() - j->sec;
    j->rc = 0;
    return NULL;
}

static long rss_kb(void)
{
    FILE *f = fopen("/proc/self/status", "r");
    char line[256]; long kb = -1;
    while (f && fgets(line, sizeof(line), f)) if (!strncmp(line, "VmRSS:", 6)) { kb = atol(line + 6); break; }
    if (f) fclose(f);
    return kb;
}

int main(int argc, char **argv)
{
    if (argc < 4) { fprintf(stderr, "usage: %s <model.rknn> <dup|sep> <frames>\n", argv[0]); return 2; }
    int dup = !strcmp(argv[2], "dup");
    int frames = atoi(argv[3]);
    long size = 0;
    unsigned char *model = load_file(argv[1], &size);
    if (!model) return 1;
    for (size_t i = 0; i < sizeof(frame); i++) frame[i] = (unsigned char)(i * 7);
    job_t jobs[NCTX];
    memset(jobs, 0, sizeof(jobs));
    for (int i = 0; i < NCTX; i++) {
        jobs[i].core = i / 2; jobs[i].frames = frames;
        int r = (dup && i > 0) ? rknn_dup_context(&jobs[0].ctx, &jobs[i].ctx) : rknn_init(&jobs[i].ctx, model, size, 0, NULL);
        if (r < 0) { fprintf(stderr, "context %d (%s) failed: %d\n", i, (dup && i > 0) ? "dup" : "init", r); return 1; }
    }
    long weight = 0, internal = 0;
    for (int i = 0; i < NCTX; i++) {
        rknn_mem_size ms; memset(&ms, 0, sizeof(ms));
        if (rknn_query(jobs[i].ctx, RKNN_QUERY_MEM_SIZE, &ms, sizeof(ms)) == 0) { weight += ms.total_weight_size; internal += ms.total_internal_size; }
    }
    pthread_t th[NCTX];
    double t0 = now();
    for (int i = 0; i < NCTX; i++) pthread_create(&th[i], NULL, run, &jobs[i]);
    for (int i = 0; i < NCTX; i++) pthread_join(th[i], NULL);
    double wall = now() - t0;
    int bad = 0; double slowest = 0;
    for (int i = 0; i < NCTX; i++) { bad += jobs[i].rc != 0; if (jobs[i].sec > slowest) slowest = jobs[i].sec; }
    printf("mode=%s contexts=%d weight_MB=%.1f internal_MB=%.1f rss_MB=%.1f fps=%.1f failed_threads=%d wall_s=%.1f\n", argv[2], NCTX,
           weight / 1048576.0, internal / 1048576.0, rss_kb() / 1024.0, bad ? 0.0 : (double)NCTX * frames / slowest, bad, wall);
    for (int i = NCTX - 1; i >= 0; i--) rknn_destroy(jobs[i].ctx);
    free(model);
    return bad ? 1 : 0;
}
