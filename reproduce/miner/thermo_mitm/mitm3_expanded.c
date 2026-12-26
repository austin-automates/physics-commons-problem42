#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <inttypes.h>
#include <omp.h>

#define P_MOD ((1ULL << 61) - 1ULL)
#define K_PTS 8
#define MAX_NODES 4096
#define BIT_WORDS ((MAX_NODES + 63) / 64)

#define OP_INPUT 0
#define OP_ADD   1
#define OP_SUB   2
#define OP_MUL   3
#define OP_DIV   4
#define OP_NEG   5
#define OP_CONST 6

#define OP1_ADD  0
#define OP1_SUB  1
#define OP1_RSUB 2
#define OP1_MUL  3
#define OP1_DIV  4
#define OP1_RDIV 5
#define OP1_KX   6

#define OP3_ADD  0 // u1 + u2
#define OP3_SUB  1 // u1 - u2
#define OP3_MUL  2 // u1 * u2
#define OP3_DIV  3 // u1 / u2
#define OP3_RDIV 4 // u2 / u1

static const int64_t K_NUM[13] = {-1, 2, -2, 1, -1, 3, -3, 1, -1, 4, -4, 1, -1};
static const int64_t K_DEN[13] = { 1, 1,  1, 2,  2, 1,  1, 3,  3, 1,  1, 4,  4};
static const int N_K = 13;
static uint64_t K_MOD[13];

static inline uint64_t add_mod(uint64_t a, uint64_t b) {
    uint64_t s = a + b;
    if (s >= P_MOD) s -= P_MOD;
    return s;
}
static inline uint64_t sub_mod(uint64_t a, uint64_t b) {
    return (a >= b) ? (a - b) : (a + P_MOD - b);
}
static inline uint64_t mul_mod(uint64_t a, uint64_t b) {
    __uint128_t t = (__uint128_t)a * (__uint128_t)b;
    uint64_t r = (uint64_t)(t & P_MOD) + (uint64_t)(t >> 61);
    if (r >= P_MOD) r -= P_MOD;
    if (r >= P_MOD) r -= P_MOD;
    return r;
}
static uint64_t pow_mod(uint64_t base, uint64_t exp) {
    uint64_t res = 1;
    while (exp) {
        if (exp & 1) res = mul_mod(res, base);
        base = mul_mod(base, base);
        exp >>= 1;
    }
    return res;
}
static inline uint64_t inv_mod(uint64_t a) {
    return a ? pow_mod(a, P_MOD - 2) : 0;
}

static uint32_t HT_BITS = 23;
static uint32_t HT_SIZE = (1U << 23);
static uint32_t HT_MASK = (1U << 23) - 1U;

static inline uint32_t hash61(uint64_t v0) {
    uint64_t h = v0 * 0x9e3779b97f4a7c15ULL;
    h ^= (h >> 30);
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= (h >> 27);
    return (uint32_t)(h & HT_MASK);
}

typedef struct {
    int op, a, b, is_live, refcount, cone_size;
} Node;

static int N_nodes = 0, ret_node = -1, total_live_ops = 0;
static Node nodes[MAX_NODES];
static uint64_t V[MAX_NODES][K_PTS];
static uint64_t V_INV[MAX_NODES][K_PTS];
static int cons_head[MAX_NODES], cons_next[MAX_NODES * 2], cons_to[MAX_NODES * 2], cons_cnt = 0;
static uint64_t desc_bits[MAX_NODES][BIT_WORDS];
static int bit_words_used = 0;

static inline int is_desc(int v, int u) {
    return (desc_bits[v][u >> 6] >> (u & 63)) & 1ULL;
}

static void compute_vis_for(int v, uint8_t *vis) {
    int q[MAX_NODES];
    memset(vis, 0, (size_t)N_nodes);
    if (v == ret_node) return;
    int qh = 0, qt = 0;
    vis[ret_node] = 1; q[qt++] = ret_node;
    while (qh < qt) {
        int u = q[qh++];
        if (nodes[u].op >= OP_ADD && nodes[u].op <= OP_NEG) {
            int a = nodes[u].a, b = nodes[u].b;
            if (a >= 0 && a != v && !vis[a]) { vis[a] = 1; q[qt++] = a; }
            if (b >= 0 && b != v && !vis[b]) { vis[b] = 1; q[qt++] = b; }
        }
    }
}

static int exact_killed(int v, const uint8_t *vis, const int *opset, int nops) {
    uint8_t rev[MAX_NODES];
    int q[MAX_NODES];
    memset(rev, 0, (size_t)N_nodes);
    int qh = 0, qt = 0;
    for (int i = 0; i < nops; i++) {
        int u = opset[i];
        if (u >= 0 && !vis[u] && !rev[u]) { rev[u] = 1; q[qt++] = u; }
    }
    int revived_ops = 0;
    while (qh < qt) {
        int u = q[qh++];
        if (nodes[u].op >= OP_ADD && nodes[u].op <= OP_NEG) {
            revived_ops++;
            int a = nodes[u].a, b = nodes[u].b;
            if (a >= 0 && !vis[a] && !rev[a]) { rev[a] = 1; q[qt++] = a; }
            if (b >= 0 && !vis[b] && !rev[b]) { rev[b] = 1; q[qt++] = b; }
        }
    }
    return nodes[v].cone_size - revived_ops;
}

static void build_topology(void) {
    int q[MAX_NODES];
    for (int i = 0; i < N_nodes; i++) {
        nodes[i].is_live = 0; nodes[i].refcount = 0; nodes[i].cone_size = 0; cons_head[i] = -1;
    }
    cons_cnt = 0;
    int qh = 0, qt = 0;
    nodes[ret_node].is_live = 1; q[qt++] = ret_node;
    while (qh < qt) {
        int u = q[qh++];
        if (nodes[u].op >= OP_ADD && nodes[u].op <= OP_NEG) {
            int a = nodes[u].a, b = nodes[u].b;
            if (a >= 0) {
                nodes[a].refcount++;
                cons_to[cons_cnt] = u; cons_next[cons_cnt] = cons_head[a]; cons_head[a] = cons_cnt++;
                if (!nodes[a].is_live) { nodes[a].is_live = 1; q[qt++] = a; }
            }
            if (b >= 0) {
                nodes[b].refcount++;
                cons_to[cons_cnt] = u; cons_next[cons_cnt] = cons_head[b]; cons_head[b] = cons_cnt++;
                if (!nodes[b].is_live) { nodes[b].is_live = 1; q[qt++] = b; }
            }
        }
    }
    bit_words_used = (N_nodes + 63) / 64;
    for (int i = 0; i < N_nodes; i++) memset(desc_bits[i], 0, (size_t)bit_words_used * sizeof(uint64_t));
    for (int i = N_nodes - 1; i >= 0; i--) {
        if (!nodes[i].is_live) continue;
        desc_bits[i][i >> 6] |= (1ULL << (i & 63));
        for (int e = cons_head[i]; e != -1; e = cons_next[e]) {
            int c = cons_to[e];
            if (!nodes[c].is_live) continue;
            for (int w = 0; w < bit_words_used; w++) desc_bits[i][w] |= desc_bits[c][w];
        }
    }
    total_live_ops = 0;
    for (int i = 0; i < N_nodes; i++) if (nodes[i].is_live && nodes[i].op >= OP_ADD && nodes[i].op <= OP_NEG) total_live_ops++;
    uint8_t vis[MAX_NODES];
    for (int v = 0; v < N_nodes; v++) {
        if (!nodes[v].is_live || nodes[v].op < OP_ADD || nodes[v].op > OP_NEG) continue;
        compute_vis_for(v, vis);
        int vis_ops = 0;
        for (int i = 0; i < N_nodes; i++) if (vis[i] && nodes[i].op >= OP_ADD && nodes[i].op <= OP_NEG) vis_ops++;
        nodes[v].cone_size = total_live_ops - vis_ops;
    }
}

typedef struct {
    uint64_t val0;
    uint32_t pack;
} Entry;

static inline uint32_t pack_e(int op1, int x, int y) {
    return ((uint32_t)op1 << 28) | ((uint32_t)x << 14) | (uint32_t)y;
}
static inline uint64_t eval_op1(int op1, int x, int y, int k) {
    switch (op1) {
        case OP1_ADD:  return add_mod(V[x][k], V[y][k]);
        case OP1_SUB:  return sub_mod(V[x][k], V[y][k]);
        case OP1_RSUB: return sub_mod(V[y][k], V[x][k]);
        case OP1_MUL:  return mul_mod(V[x][k], V[y][k]);
        case OP1_DIV:  return mul_mod(V[x][k], V_INV[y][k]);
        case OP1_RDIV: return mul_mod(V[y][k], V_INV[x][k]);
        case OP1_KX:   return mul_mod(K_MOD[y], V[x][k]);
        default:       return 0;
    }
}
static inline uint64_t eval_op3(int op3, uint64_t a, uint64_t b) {
    switch (op3) {
        case OP3_ADD:  return add_mod(a, b);
        case OP3_SUB:  return sub_mod(a, b);
        case OP3_MUL:  return mul_mod(a, b);
        case OP3_DIV:  return mul_mod(a, inv_mod(b));
        case OP3_RDIV: return mul_mod(b, inv_mod(a));
        default:       return 0;
    }
}

static uint32_t *bucket_start = NULL;
static Entry *entries = NULL;
static uint64_t *inv_val0 = NULL;
static size_t n_entries = 0;

typedef struct {
    int t, op1, x, y, op2, z, w, op3, killed, net_save, cone_t;
} Hit3;
#define MAX_HITS 10000
static Hit3 hits[MAX_HITS];
static int hit_cnt = 0;

static const char *OP1_STR[] = {"add", "sub", "rsub", "mul", "div", "rdiv", "kx"};
static const char *OP3_STR[] = {"add", "sub", "mul", "div", "rdiv"};

static void batch_invert_entries(void) {
    inv_val0 = (uint64_t *)malloc(n_entries * sizeof(uint64_t));
    if (!inv_val0) { fprintf(stderr, "OOM inv_val0\n"); exit(2); }
    // Chunked Montgomery batch inversion (parallelizable across chunks)
    const size_t CHUNK = 65536;
    size_t n_chunks = (n_entries + CHUNK - 1) / CHUNK;
    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t ci = 0; ci < n_chunks; ci++) {
        size_t s = ci * CHUNK;
        size_t e = s + CHUNK;
        if (e > n_entries) e = n_entries;
        size_t len = e - s;
        uint64_t *pref = (uint64_t *)malloc(len * sizeof(uint64_t));
        uint64_t acc = 1;
        for (size_t i = 0; i < len; i++) {
            uint64_t v = entries[s + i].val0;
            if (v != 0) acc = mul_mod(acc, v);
            pref[i] = acc;
        }
        uint64_t inv_acc = inv_mod(acc);
        for (size_t i = len; i-- > 0; ) {
            uint64_t v = entries[s + i].val0;
            if (v == 0) {
                inv_val0[s + i] = 0;
            } else {
                uint64_t prev = (i > 0) ? pref[i - 1] : 1;
                inv_val0[s + i] = mul_mod(inv_acc, prev);
                inv_acc = mul_mod(inv_acc, v);
            }
        }
        free(pref);
    }
}

static inline void check_match(int t, const uint8_t *vis, uint64_t vt1, int op3,
                               size_t e1, int op2, int z, int w, int *found_t) {
    uint32_t pk1 = entries[e1].pack;
    int op1 = (int)(pk1 >> 28);
    int x = (int)((pk1 >> 14) & 0x3FFFU);
    int y = (int)(pk1 & 0x3FFFU);
    if (is_desc(t, x)) return;
    if (op1 != OP1_KX && is_desc(t, y)) return;

    uint64_t v1_1 = eval_op1(op1, x, y, 1);
    uint64_t v2_1 = eval_op1(op2, z, w, 1);
    if (op3 == OP3_DIV && v2_1 == 0) return;
    if (op3 == OP3_RDIV && v1_1 == 0) return;
    // Fast check pt 1 without inv_mod for DIV/RDIV!
    if (op3 == OP3_ADD) { if (add_mod(v1_1, v2_1) != vt1) return; }
    else if (op3 == OP3_SUB) { if (sub_mod(v1_1, v2_1) != vt1) return; }
    else if (op3 == OP3_MUL) { if (mul_mod(v1_1, v2_1) != vt1) return; }
    else if (op3 == OP3_DIV) { if (mul_mod(vt1, v2_1) != v1_1) return; }
    else if (op3 == OP3_RDIV) { if (mul_mod(vt1, v1_1) != v2_1) return; }

    for (int k = 2; k < K_PTS; k++) {
        uint64_t a = eval_op1(op1, x, y, k);
        uint64_t b = eval_op1(op2, z, w, k);
        uint64_t vtk = V[t][k];
        if (op3 == OP3_ADD) { if (add_mod(a, b) != vtk) return; }
        else if (op3 == OP3_SUB) { if (sub_mod(a, b) != vtk) return; }
        else if (op3 == OP3_MUL) { if (mul_mod(a, b) != vtk) return; }
        else if (op3 == OP3_DIV) { if (b == 0 || mul_mod(vtk, b) != a) return; }
        else if (op3 == OP3_RDIV) { if (a == 0 || mul_mod(vtk, a) != b) return; }
    }

    int opset[4], nops = 0;
    opset[nops++] = x; if (op1 != OP1_KX) opset[nops++] = y;
    opset[nops++] = z; if (op2 != OP1_KX) opset[nops++] = w;
    int killed = exact_killed(t, vis, opset, nops);
    int net = killed - 3;
    if (net > 0) {
        (*found_t)++;
        #pragma omp critical
        if (hit_cnt < MAX_HITS) {
            hits[hit_cnt++] = (Hit3){t, op1, x, y, op2, z, w, op3, killed, net, nodes[t].cone_size};
        }
    }
}

int main(int argc, char **argv) {
    // Args: [basis_mode] [min_cone] [with_div]
    // basis_mode: 0 = in + ref>=2, 1 = in + ref>=2 + up to 1200 total, 2 = ALL live non-const
    int basis_mode = (argc > 1) ? atoi(argv[1]) : 0;
    int min_cone   = (argc > 2) ? atoi(argv[2]) : 4;
    int with_div   = (argc > 3) ? atoi(argv[3]) : 1;

    if (scanf("%d %d", &N_nodes, &ret_node) != 2) return 1;
    for (int i = 0; i < N_nodes; i++) {
        if (scanf("%d %d %d", &nodes[i].op, &nodes[i].a, &nodes[i].b) != 3) return 1;
        for (int k = 0; k < K_PTS; k++) {
            if (scanf("%" SCNu64, &V[i][k]) != 1) return 1;
            V_INV[i][k] = inv_mod(V[i][k]);
        }
    }
    for (int i = 0; i < N_K; i++) {
        uint64_t num = (K_NUM[i] >= 0) ? (uint64_t)K_NUM[i] : (P_MOD - (uint64_t)(-K_NUM[i]));
        K_MOD[i] = mul_mod(num, inv_mod((uint64_t)K_DEN[i]));
    }

    double t0 = omp_get_wtime();
    build_topology();

    int basis[MAX_NODES], M_basis = 0;
    int targets[MAX_NODES], n_targets = 0;
    for (int i = 0; i < N_nodes; i++) {
        if (!nodes[i].is_live || nodes[i].op == OP_CONST) continue;
        if (basis_mode == 2) {
            basis[M_basis++] = i;
        } else if (nodes[i].op == OP_INPUT || nodes[i].refcount >= 2) {
            basis[M_basis++] = i;
        }
        if (nodes[i].op >= OP_ADD && nodes[i].op <= OP_NEG && nodes[i].cone_size >= min_cone) {
            targets[n_targets++] = i;
        }
    }
    if (basis_mode == 1 && M_basis < 1200) {
        // Add ref==1 nodes with cone_size >= 2 (prioritize smaller node idx / higher cone)
        for (int i = 0; i < N_nodes && M_basis < 1200; i++) {
            if (!nodes[i].is_live || nodes[i].op == OP_CONST || nodes[i].op == OP_INPUT) continue;
            if (nodes[i].refcount == 1 && nodes[i].cone_size >= 2) {
                basis[M_basis++] = i;
            }
        }
    }

    // Choose HT_BITS based on expected entries
    size_t est = (size_t)M_basis * (size_t)(M_basis - 1) / 2 * (with_div ? 6 : 4) + (size_t)M_basis * (N_K + 1);
    if (est > 6000000) HT_BITS = 24;
    else if (est > 2000000) HT_BITS = 23;
    else HT_BITS = 22;
    HT_SIZE = 1U << HT_BITS;
    HT_MASK = HT_SIZE - 1U;

    fprintf(stderr, "MITM3_EXP mode=%d min_cone=%d with_div=%d basis=%d targets=%d est=%zu HT_BITS=%u\n",
            basis_mode, min_cone, with_div, M_basis, n_targets, est, HT_BITS);

    bucket_start = (uint32_t *)calloc((size_t)(HT_SIZE + 1), sizeof(uint32_t));
    uint32_t *bucket_cur = (uint32_t *)malloc((size_t)HT_SIZE * sizeof(uint32_t));
    if (!bucket_start || !bucket_cur) { fprintf(stderr, "OOM buckets\n"); return 2; }

    size_t total = 0;
    for (int i = 0; i < M_basis; i++) {
        int x = basis[i]; uint64_t vx0 = V[x][0], ix0 = V_INV[x][0];
        bucket_start[hash61(mul_mod(vx0, vx0)) + 1]++; total++;
        for (int ki = 0; ki < N_K; ki++) { bucket_start[hash61(mul_mod(K_MOD[ki], vx0)) + 1]++; total++; }
        for (int j = i + 1; j < M_basis; j++) {
            int y = basis[j]; uint64_t vy0 = V[y][0];
            bucket_start[hash61(add_mod(vx0, vy0)) + 1]++;
            bucket_start[hash61(sub_mod(vx0, vy0)) + 1]++;
            bucket_start[hash61(sub_mod(vy0, vx0)) + 1]++;
            bucket_start[hash61(mul_mod(vx0, vy0)) + 1]++;
            total += 4;
            if (with_div) {
                uint64_t iy0 = V_INV[y][0];
                if (vy0 != 0) { bucket_start[hash61(mul_mod(vx0, iy0)) + 1]++; total++; }
                if (vx0 != 0) { bucket_start[hash61(mul_mod(vy0, ix0)) + 1]++; total++; }
            }
        }
    }
    for (uint32_t h = 0; h < HT_SIZE; h++) bucket_start[h + 1] += bucket_start[h];
    entries = (Entry *)malloc(total * sizeof(Entry));
    if (!entries) { fprintf(stderr, "OOM entries (%zu)\n", total); return 2; }
    n_entries = total;
    memcpy(bucket_cur, bucket_start, (size_t)HT_SIZE * sizeof(uint32_t));

    for (int i = 0; i < M_basis; i++) {
        int x = basis[i]; uint64_t vx0 = V[x][0], ix0 = V_INV[x][0];
        {
            uint64_t v0 = mul_mod(vx0, vx0);
            entries[bucket_cur[hash61(v0)]++] = (Entry){v0, pack_e(OP1_MUL, x, x)};
        }
        for (int ki = 0; ki < N_K; ki++) {
            uint64_t v0 = mul_mod(K_MOD[ki], vx0);
            entries[bucket_cur[hash61(v0)]++] = (Entry){v0, pack_e(OP1_KX, x, ki)};
        }
        for (int j = i + 1; j < M_basis; j++) {
            int y = basis[j]; uint64_t vy0 = V[y][0];
            uint64_t a0 = add_mod(vx0, vy0);
            entries[bucket_cur[hash61(a0)]++] = (Entry){a0, pack_e(OP1_ADD, x, y)};
            uint64_t s0 = sub_mod(vx0, vy0);
            entries[bucket_cur[hash61(s0)]++] = (Entry){s0, pack_e(OP1_SUB, x, y)};
            uint64_t r0 = sub_mod(vy0, vx0);
            entries[bucket_cur[hash61(r0)]++] = (Entry){r0, pack_e(OP1_RSUB, x, y)};
            uint64_t m0 = mul_mod(vx0, vy0);
            entries[bucket_cur[hash61(m0)]++] = (Entry){m0, pack_e(OP1_MUL, x, y)};
            if (with_div) {
                uint64_t iy0 = V_INV[y][0];
                if (vy0 != 0) {
                    uint64_t d0 = mul_mod(vx0, iy0);
                    entries[bucket_cur[hash61(d0)]++] = (Entry){d0, pack_e(OP1_DIV, x, y)};
                }
                if (vx0 != 0) {
                    uint64_t rd0 = mul_mod(vy0, ix0);
                    entries[bucket_cur[hash61(rd0)]++] = (Entry){rd0, pack_e(OP1_RDIV, x, y)};
                }
            }
        }
    }
    free(bucket_cur);
    double tb = omp_get_wtime();
    batch_invert_entries();
    double ti_done = omp_get_wtime();
    fprintf(stderr, "MITM3_EXP built %zu entries in %.2fs, batch-inverted in %.2fs\n",
            n_entries, tb - t0, ti_done - tb);

    #pragma omp parallel for schedule(dynamic, 1)
    for (int ti = 0; ti < n_targets; ti++) {
        int t = targets[ti];
        uint8_t vis[MAX_NODES];
        compute_vis_for(t, vis);
        uint64_t vt0 = V[t][0], vt1 = V[t][1], ivt0 = V_INV[t][0];
        int found_t = 0;

        for (size_t e2 = 0; e2 < n_entries && found_t < 4; e2++) {
            uint32_t pk2 = entries[e2].pack;
            int op2 = (int)(pk2 >> 28);
            int z = (int)((pk2 >> 14) & 0x3FFFU);
            int w = (int)(pk2 & 0x3FFFU);
            if (is_desc(t, z)) continue;
            if (op2 != OP1_KX && is_desc(t, w)) continue;

            uint64_t u2_0 = entries[e2].val0;
            uint64_t iu2_0 = inv_val0[e2];

            // Case 1: u1 + u2 = t -> u1 = t - u2 (e1 <= e2)
            {
                uint64_t q0 = sub_mod(vt0, u2_0);
                uint32_t h = hash61(q0);
                for (uint32_t e1 = bucket_start[h]; e1 < bucket_start[h + 1]; e1++) {
                    if (e1 > e2) break;
                    if (entries[e1].val0 != q0) continue;
                    check_match(t, vis, vt1, OP3_ADD, e1, op2, z, w, &found_t);
                }
            }
            // Case 2: u1 - u2 = t -> u1 = t + u2
            {
                uint64_t q0 = add_mod(vt0, u2_0);
                uint32_t h = hash61(q0);
                for (uint32_t e1 = bucket_start[h]; e1 < bucket_start[h + 1]; e1++) {
                    if (entries[e1].val0 != q0) continue;
                    check_match(t, vis, vt1, OP3_SUB, e1, op2, z, w, &found_t);
                }
            }
            if (u2_0 != 0) {
                // Case 3: u1 * u2 = t -> u1 = t * inv(u2) (e1 <= e2)
                {
                    uint64_t q0 = mul_mod(vt0, iu2_0);
                    uint32_t h = hash61(q0);
                    for (uint32_t e1 = bucket_start[h]; e1 < bucket_start[h + 1]; e1++) {
                        if (e1 > e2) break;
                        if (entries[e1].val0 != q0) continue;
                        check_match(t, vis, vt1, OP3_MUL, e1, op2, z, w, &found_t);
                    }
                }
                // Case 4: u1 / u2 = t -> u1 = t * u2
                {
                    uint64_t q0 = mul_mod(vt0, u2_0);
                    uint32_t h = hash61(q0);
                    for (uint32_t e1 = bucket_start[h]; e1 < bucket_start[h + 1]; e1++) {
                        if (entries[e1].val0 != q0) continue;
                        check_match(t, vis, vt1, OP3_DIV, e1, op2, z, w, &found_t);
                    }
                }
                // Case 5: u2 / u1 = t -> u1 = u2 * inv(t)
                if (vt0 != 0) {
                    uint64_t q0 = mul_mod(u2_0, ivt0);
                    uint32_t h = hash61(q0);
                    for (uint32_t e1 = bucket_start[h]; e1 < bucket_start[h + 1]; e1++) {
                        if (entries[e1].val0 != q0) continue;
                        check_match(t, vis, vt1, OP3_RDIV, e1, op2, z, w, &found_t);
                    }
                }
            }
        }
    }

    double t1 = omp_get_wtime();
    printf("MITM3_EXP_STATS mode=%d min_cone=%d with_div=%d basis=%d entries=%zu targets=%d elapsed=%.2f hits=%d\n",
           basis_mode, min_cone, with_div, M_basis, n_entries, n_targets, t1 - t0, hit_cnt);
    for (int i = 0; i < hit_cnt; i++) {
        Hit3 *h = &hits[i];
        printf("HIT3 %d %s %d %d %s %d %d %s %d %d %d\n",
               h->t, OP1_STR[h->op1], h->x, h->y, OP1_STR[h->op2], h->z, h->w, OP3_STR[h->op3],
               h->killed, h->net_save, h->cone_t);
    }
    return 0;
}
