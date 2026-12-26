#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <omp.h>

#define M61 2305843009213693951ULL
#define K 8
#define HT_BITS 16
#define HT_SIZE (1 << HT_BITS)
#define HT_MASK (HT_SIZE - 1)
#define PHT_BITS 20
#define PHT_SIZE (1 << PHT_BITS)
#define PHT_MASK (PHT_SIZE - 1)
#define MAX_PAIRS 1200000

static inline uint64_t add61(uint64_t a, uint64_t b) {
    uint64_t s = a + b;
    if (s >= M61) s -= M61;
    return s;
}
static inline uint64_t sub61(uint64_t a, uint64_t b) {
    return (a >= b) ? (a - b) : (a + M61 - b);
}
static inline uint64_t neg61(uint64_t a) {
    return a ? (M61 - a) : 0;
}
static inline uint64_t mul61(uint64_t a, uint64_t b) {
    __uint128_t p = (__uint128_t)a * b;
    uint64_t lo = (uint64_t)(p & M61);
    uint64_t hi = (uint64_t)(p >> 61);
    return add61(lo, hi);
}
static uint64_t pow61(uint64_t a, uint64_t e) {
    uint64_t r = 1;
    while (e) {
        if (e & 1) r = mul61(r, a);
        a = mul61(a, a);
        e >>= 1;
    }
    return r;
}
static inline uint64_t inv61(uint64_t a) {
    return pow61(a, M61 - 2);
}

typedef struct {
    int op;   // 0=inp, 1=const, 2=add, 3=sub, 4=mul, 5=div, 6=neg
    int a, b;
    uint64_t v[K];
    uint64_t inv0;
} Node;

typedef struct {
    uint64_t val0;
    int a, b;
    int op;
    int next;
} PairEntry;

static int N;      // total nodes including virtual constants appended at [N_real .. N-1]
static int N_real; // real graph nodes
static Node *nodes;
static int *ht_head;
static int *ht_next;
static int *out_deg;
static int *adj_off;
static int *adj_dst;

static inline uint32_t hash64_ht(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    return (uint32_t)(x & HT_MASK);
}
static inline uint32_t hash64_pht(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    return (uint32_t)(x & PHT_MASK);
}

static void ht_build(void) {
    memset(ht_head, -1, HT_SIZE * sizeof(int));
    for (int i = 0; i < N; i++) {
        uint32_t h = hash64_ht(nodes[i].v[0]);
        ht_next[i] = ht_head[h];
        ht_head[h] = i;
    }
}

static void compute_descendants(int t, int *forb, int *q) {
    int qh = 0, qt = 0;
    forb[t] = 1;
    q[qt++] = t;
    while (qh < qt) {
        int u = q[qh++];
        for (int e = adj_off[u]; e < adj_off[u + 1]; e++) {
            int w = adj_dst[e];
            if (!forb[w]) { forb[w] = 1; q[qt++] = w; }
        }
    }
}

static int compute_excl_cone(int t, int *in_cone, int *cone_list, int *rem) {
    memcpy(rem, out_deg, N_real * sizeof(int));
    int cnt = 0;
    cone_list[cnt++] = t;
    in_cone[t] = 1;
    int qh = 0;
    while (qh < cnt) {
        int u = cone_list[qh++];
        if (nodes[u].op < 2) continue;
        int pa = nodes[u].a, pb = nodes[u].b;
        if (pa >= 0) {
            rem[pa]--;
            if (rem[pa] == 0 && nodes[pa].op >= 2 && !in_cone[pa]) {
                in_cone[pa] = 1;
                cone_list[cnt++] = pa;
            }
        }
        if (pb >= 0 && pb != pa) {
            rem[pb]--;
            if (rem[pb] == 0 && nodes[pb].op >= 2 && !in_cone[pb]) {
                in_cone[pb] = 1;
                cone_list[cnt++] = pb;
            }
        }
    }
    return cnt;
}

// Exact number of dead ops if t's definition is replaced by an expression using {a, b} (or {a, b, c})
// where none of them is a descendant of t, and some may be inside in_cone.
static int exact_dead_count(int t, const int *in_cone, int csz, int n_used, const int *used, int *kept, int *q) {
    int qh = 0, qt = 0;
    for (int i = 0; i < n_used; i++) {
        int u = used[i];
        if (u < N_real && in_cone[u] && !kept[u]) {
            kept[u] = 1;
            q[qt++] = u;
        }
    }
    while (qh < qt) {
        int u = q[qh++];
        if (nodes[u].op < 2) continue;
        int pa = nodes[u].a, pb = nodes[u].b;
        if (pa >= 0 && in_cone[pa] && !kept[pa]) { kept[pa] = 1; q[qt++] = pa; }
        if (pb >= 0 && in_cone[pb] && !kept[pb]) { kept[pb] = 1; q[qt++] = pb; }
    }
    int dead = csz - qt;
    for (int i = 0; i < qt; i++) kept[q[i]] = 0;
    return dead;
}

static inline uint64_t eval_op_k(int op, uint64_t va, uint64_t vb) {
    if (op == 2) return add61(va, vb);
    if (op == 3) return sub61(va, vb);
    if (op == 4) return mul61(va, vb);
    return vb ? mul61(va, inv61(vb)) : 0;
}

static int verify_op1(int t, int op, int a, int b) {
    for (int k = 1; k < K; k++) {
        uint64_t va = nodes[a].v[k], vb = nodes[b].v[k];
        if (op == 5 && vb == 0) return 0;
        if (eval_op_k(op, va, vb) != nodes[t].v[k]) return 0;
    }
    return 1;
}

static int verify_op2(int t, int op1, int a, int b, int op2, int c, int rev2) {
    for (int k = 0; k < K; k++) {
        uint64_t va = nodes[a].v[k], vb = nodes[b].v[k], vc = nodes[c].v[k];
        if (op1 == 5 && vb == 0) return 0;
        uint64_t m = eval_op_k(op1, va, vb);
        if (op2 == 5 && (rev2 ? m == 0 : vc == 0)) return 0;
        uint64_t r = rev2 ? eval_op_k(op2, vc, m) : eval_op_k(op2, m, vc);
        if (r != nodes[t].v[k]) return 0;
    }
    return 1;
}

static inline void pht_insert(int *pht_head, PairEntry *p_pool, int *p_cnt, uint64_t v0, int op, int a, int b) {
    if (*p_cnt >= MAX_PAIRS) return;
    uint32_t h = hash64_pht(v0);
    int idx = (*p_cnt)++;
    p_pool[idx].val0 = v0;
    p_pool[idx].op = op;
    p_pool[idx].a = a;
    p_pool[idx].b = b;
    p_pool[idx].next = pht_head[h];
    pht_head[h] = idx;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <graph.txt> <mode: op1|mitm> [W]\n", argv[0]);
        return 1;
    }
    int do_mitm = (strcmp(argv[2], "mitm") == 0);
    int W = (argc >= 4) ? atoi(argv[3]) : 300;
    omp_set_num_threads(3);

    FILE *f = fopen(argv[1], "r");
    if (!f) { perror("fopen"); return 1; }
    int ret_id;
    if (fscanf(f, "%d %d %d", &N_real, &N, &ret_id) != 3) return 1;
    nodes = (Node *)calloc(N, sizeof(Node));
    for (int i = 0; i < N; i++) {
        if (fscanf(f, "%d %d %d", &nodes[i].op, &nodes[i].a, &nodes[i].b) != 3) return 1;
        for (int k = 0; k < K; k++) {
            if (fscanf(f, "%llu", (unsigned long long *)&nodes[i].v[k]) != 1) return 1;
        }
        nodes[i].inv0 = nodes[i].v[0] ? inv61(nodes[i].v[0]) : 0;
    }
    fclose(f);

    out_deg = (int *)calloc(N_real, sizeof(int));
    for (int i = 0; i < N_real; i++) {
        if (nodes[i].op < 2) continue;
        if (nodes[i].a >= 0) out_deg[nodes[i].a]++;
        if (nodes[i].b >= 0 && nodes[i].b != nodes[i].a) out_deg[nodes[i].b]++;
    }
    adj_off = (int *)calloc(N_real + 1, sizeof(int));
    for (int i = 0; i < N_real; i++) adj_off[i + 1] = adj_off[i] + out_deg[i];
    adj_dst = (int *)malloc((adj_off[N_real] + 1) * sizeof(int));
    int *cur = (int *)calloc(N_real, sizeof(int));
    for (int i = 0; i < N_real; i++) {
        if (nodes[i].op < 2) continue;
        if (nodes[i].a >= 0) adj_dst[adj_off[nodes[i].a] + cur[nodes[i].a]++] = i;
        if (nodes[i].b >= 0 && nodes[i].b != nodes[i].a) adj_dst[adj_off[nodes[i].b] + cur[nodes[i].b]++] = i;
    }
    free(cur);
    out_deg[ret_id]++;

    ht_head = (int *)malloc(HT_SIZE * sizeof(int));
    ht_next = (int *)malloc(N * sizeof(int));
    ht_build();

    if (!do_mitm) {
        // Pass 1: Semantic CSE + Sign-Flip CSE (real nodes only)
        for (int t = 0; t < N_real; t++) {
            if (nodes[t].op < 2) continue;
            uint64_t vt0 = nodes[t].v[0];
            for (int j = ht_head[hash64_ht(vt0)]; j != -1; j = ht_next[j]) {
                if (j >= t || j >= N_real) continue;
                if (nodes[j].v[0] != vt0) continue;
                int ok = 1;
                for (int k = 1; k < K; k++) if (nodes[j].v[k] != nodes[t].v[k]) { ok = 0; break; }
                if (ok) { printf("EQ %d %d\n", t, j); goto next_cse; }
            }
            uint64_t nvt0 = neg61(vt0);
            for (int j = ht_head[hash64_ht(nvt0)]; j != -1; j = ht_next[j]) {
                if (j >= t || j >= N_real) continue;
                if (nodes[j].v[0] != nvt0) continue;
                int ok = 1;
                for (int k = 1; k < K; k++) if (nodes[j].v[k] != neg61(nodes[t].v[k])) { ok = 0; break; }
                if (ok) { printf("NEQ %d %d\n", t, j); goto next_cse; }
            }
            next_cse:;
        }

        // Pass 2: Global O(N^2) 1-op cone replacement (including virtual small rationals + allowing in-cone reuse!)
        #pragma omp parallel
        {
            int *forb = (int *)calloc(N, sizeof(int));
            int *in_cone = (int *)calloc(N_real, sizeof(int));
            int *cone_list = (int *)malloc(N_real * sizeof(int));
            int *rem = (int *)malloc(N_real * sizeof(int));
            int *kept = (int *)calloc(N_real, sizeof(int));
            int *qbuf = (int *)malloc(N_real * sizeof(int));

            #pragma omp for schedule(dynamic, 16)
            for (int t = 0; t < N_real; t++) {
                if (nodes[t].op < 2) continue;
                memset(in_cone, 0, N_real * sizeof(int));
                int csz = compute_excl_cone(t, in_cone, cone_list, rem);
                if (csz < 2) continue;

                memset(forb, 0, N * sizeof(int));
                compute_descendants(t, forb, qbuf);

                uint64_t vt0 = nodes[t].v[0];
                uint64_t ivt0 = nodes[t].inv0;
                int best_s = 0, best_op = -1, best_a = -1, best_b = -1;

                for (int a = 0; a < N; a++) {
                    if (forb[a]) continue;
                    uint64_t va0 = nodes[a].v[0];
                    uint64_t iva0 = nodes[a].inv0;

                    // 1. a + b == t
                    {
                        uint64_t want = sub61(vt0, va0);
                        for (int b = ht_head[hash64_ht(want)]; b != -1; b = ht_next[b]) {
                            if (b < a || forb[b] || nodes[b].v[0] != want) continue;
                            if (a >= N_real && b >= N_real) continue;
                            int used[2] = {a, b};
                            int sv = exact_dead_count(t, in_cone, csz, 2, used, kept, qbuf) - 1;
                            if (sv > best_s && verify_op1(t, 2, a, b)) {
                                best_s = sv; best_op = 2; best_a = a; best_b = b;
                            }
                        }
                    }
                    // 2. a - b == t
                    {
                        uint64_t want = sub61(va0, vt0);
                        for (int b = ht_head[hash64_ht(want)]; b != -1; b = ht_next[b]) {
                            if (forb[b] || nodes[b].v[0] != want) continue;
                            if (a >= N_real && b >= N_real) continue;
                            int used[2] = {a, b};
                            int sv = exact_dead_count(t, in_cone, csz, 2, used, kept, qbuf) - 1;
                            if (sv > best_s && verify_op1(t, 3, a, b)) {
                                best_s = sv; best_op = 3; best_a = a; best_b = b;
                            }
                        }
                    }
                    // 3. a * b == t
                    if (iva0) {
                        uint64_t want = mul61(vt0, iva0);
                        for (int b = ht_head[hash64_ht(want)]; b != -1; b = ht_next[b]) {
                            if (b < a || forb[b] || nodes[b].v[0] != want) continue;
                            if (a >= N_real && b >= N_real) continue;
                            int used[2] = {a, b};
                            int sv = exact_dead_count(t, in_cone, csz, 2, used, kept, qbuf) - 1;
                            if (sv > best_s && verify_op1(t, 4, a, b)) {
                                best_s = sv; best_op = 4; best_a = a; best_b = b;
                            }
                        }
                    }
                    // 4. a / b == t
                    if (ivt0) {
                        uint64_t want = mul61(va0, ivt0);
                        for (int b = ht_head[hash64_ht(want)]; b != -1; b = ht_next[b]) {
                            if (forb[b] || nodes[b].v[0] != want) continue;
                            if (a >= N_real && b >= N_real) continue;
                            int used[2] = {a, b};
                            int sv = exact_dead_count(t, in_cone, csz, 2, used, kept, qbuf) - 1;
                            if (sv > best_s && verify_op1(t, 5, a, b)) {
                                best_s = sv; best_op = 5; best_a = a; best_b = b;
                            }
                        }
                    }
                    if (best_s == csz - 1) break;
                }
                if (best_s >= 1) {
                    #pragma omp critical
                    printf("OP1 %d %d %d %d %d\n", best_s, t, best_op, best_a, best_b);
                }
            }
            free(forb); free(in_cone); free(cone_list); free(rem); free(kept); free(qbuf);
        }
    } else {
        // Pass 3: Wide-window + Cone-boundary 2-op MITM (3 OpenMP threads)
        #pragma omp parallel
        {
            int *forb = (int *)calloc(N, sizeof(int));
            int *in_cone = (int *)calloc(N_real, sizeof(int));
            int *cone_list = (int *)malloc(N_real * sizeof(int));
            int *rem = (int *)malloc(N_real * sizeof(int));
            int *kept = (int *)calloc(N_real, sizeof(int));
            int *qbuf = (int *)malloc(N_real * sizeof(int));
            int *in_win = (int *)calloc(N, sizeof(int));
            int *win = (int *)malloc(N * sizeof(int));
            int *pht_head = (int *)malloc(PHT_SIZE * sizeof(int));
            PairEntry *p_pool = (PairEntry *)malloc(MAX_PAIRS * sizeof(PairEntry));

            #pragma omp for schedule(dynamic, 4)
            for (int t = 0; t < N_real; t++) {
                if (nodes[t].op < 2) continue;
                memset(in_cone, 0, N_real * sizeof(int));
                int csz = compute_excl_cone(t, in_cone, cone_list, rem);
                if (csz < 3) continue;

                memset(forb, 0, N * sizeof(int));
                compute_descendants(t, forb, qbuf);

                // Build operand window:
                // 1) All cone-boundary inputs (even 2000 ops earlier!)
                // 2) Small constants (real + key virtual)
                // 3) Nearest W non-forbidden nodes before t
                int wcnt = 0;
                for (int ci = 0; ci < csz; ci++) {
                    int u = cone_list[ci];
                    if (nodes[u].op < 2) continue;
                    int ps[2] = {nodes[u].a, nodes[u].b};
                    for (int pi = 0; pi < 2; pi++) {
                        int p = ps[pi];
                        if (p >= 0 && !forb[p] && !in_win[p]) {
                            in_win[p] = 1; win[wcnt++] = p;
                        }
                    }
                }
                for (int i = 0; i < N_real && wcnt < 300; i++) {
                    if (!forb[i] && nodes[i].op == 1 && !in_win[i]) {
                        in_win[i] = 1; win[wcnt++] = i;
                    }
                }
                int start = (t - W > 0) ? (t - W) : 0;
                for (int i = t - 1; i >= start && wcnt < 360; i--) {
                    if (!forb[i] && !in_win[i]) {
                        in_win[i] = 1; win[wcnt++] = i;
                    }
                }
                for (int i = 0; i < wcnt; i++) in_win[win[i]] = 0;

                memset(pht_head, -1, PHT_SIZE * sizeof(int));
                int p_cnt = 0;
                for (int ii = 0; ii < wcnt && p_cnt < MAX_PAIRS - 10; ii++) {
                    int a = win[ii];
                    uint64_t va0 = nodes[a].v[0];
                    uint64_t iva0 = nodes[a].inv0;
                    for (int jj = ii; jj < wcnt && p_cnt < MAX_PAIRS - 10; jj++) {
                        int b = win[jj];
                        uint64_t vb0 = nodes[b].v[0];
                        pht_insert(pht_head, p_pool, &p_cnt, add61(va0, vb0), 2, a, b);
                        pht_insert(pht_head, p_pool, &p_cnt, mul61(va0, vb0), 4, a, b);
                        if (ii != jj) {
                            pht_insert(pht_head, p_pool, &p_cnt, sub61(va0, vb0), 3, a, b);
                            pht_insert(pht_head, p_pool, &p_cnt, sub61(vb0, va0), 3, b, a);
                            if (nodes[b].inv0) pht_insert(pht_head, p_pool, &p_cnt, mul61(va0, nodes[b].inv0), 5, a, b);
                            if (iva0) pht_insert(pht_head, p_pool, &p_cnt, mul61(vb0, iva0), 5, b, a);
                        }
                    }
                }

                uint64_t vt0 = nodes[t].v[0];
                uint64_t ivt0 = nodes[t].inv0;
                int best_s = 0, b_op1 = -1, b_a = -1, b_b = -1, b_op2 = -1, b_c = -1, b_rev = 0;
                for (int c = 0; c < N && best_s < csz - 2; c++) {
                    if (forb[c]) continue;
                    uint64_t vc0 = nodes[c].v[0];
                    uint64_t ivc0 = nodes[c].inv0;
                    uint64_t wants[6];
                    int ops2[6] = {2, 3, 3, 4, 5, 5};
                    int revs[6] = {0, 0, 1, 0, 0, 1};
                    int valid[6] = {1, 1, 1, ivc0 != 0, 1, ivt0 != 0};
                    wants[0] = sub61(vt0, vc0);
                    wants[1] = add61(vt0, vc0);
                    wants[2] = sub61(vc0, vt0);
                    wants[3] = ivc0 ? mul61(vt0, ivc0) : 0;
                    wants[4] = mul61(vt0, vc0);
                    wants[5] = ivt0 ? mul61(vc0, ivt0) : 0;
                    for (int q = 0; q < 6 && best_s < csz - 2; q++) {
                        if (!valid[q]) continue;
                        uint64_t w = wants[q];
                        for (int e = pht_head[hash64_pht(w)]; e != -1; e = p_pool[e].next) {
                            if (p_pool[e].val0 != w) continue;
                            int used[3] = {p_pool[e].a, p_pool[e].b, c};
                            int sv = exact_dead_count(t, in_cone, csz, 3, used, kept, qbuf) - 2;
                            if (sv > best_s && verify_op2(t, p_pool[e].op, p_pool[e].a, p_pool[e].b, ops2[q], c, revs[q])) {
                                best_s = sv; b_op1 = p_pool[e].op; b_a = p_pool[e].a; b_b = p_pool[e].b;
                                b_op2 = ops2[q]; b_c = c; b_rev = revs[q];
                            }
                        }
                    }
                }
                if (best_s >= 1) {
                    #pragma omp critical
                    printf("OP2 %d %d %d %d %d %d %d %d\n", best_s, t, b_op1, b_a, b_b, b_op2, b_c, b_rev);
                }
            }
            free(forb); free(in_cone); free(cone_list); free(rem); free(kept); free(qbuf);
            free(in_win); free(win); free(pht_head); free(p_pool);
        }
    }
    return 0;
}
