/* CODIX 1.1.0 — Context and Distance Models.
 * CM, TCM and DM1/DM2/DM3, adaptive mixing and range coding.
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#define _FILE_OFFSET_BITS 64
#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <ctype.h>
#include <strings.h>
#include <fcntl.h>
#include <sys/file.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define CMDIS_VERSION_MAJOR 1
#define CMDIS_VERSION_MINOR 1
#define CMDIS_VERSION_PATCH 0

#define CMDIS_MAGIC "CD01"
#define CMDIS_DEFAULT_HS2 0u
#define CMDIS_MAX_HS2 512u
/* Neural mixing modes and learning-rate schedules. */
enum { NN_LEGACY=0, NN_SOFTMAX=1, NN_RESIDUAL=2, NN_BAYES=3 };
enum { LR_CONSTANT=0, LR_EXPONENTIAL=1, LR_ADAPTIVE=2 };
static const char *lr_mode_name(unsigned x){static const char *v[]={"constant","exponential","adaptive"};return x<3?v[x]:"invalid";}
enum { NN_FULL=0, NN_COMPACT=1 };
static const char *nn_mode_name(unsigned x){ static const char *v[]={"legacy","softmax","residual","bayes"}; return x<4?v[x]:"invalid"; }
static const char *nn_features_name(unsigned x){ return x==NN_COMPACT?"compact":"full"; }
#define CMDIS_HASH_CACHE_MB_DEFAULT 2048u
#define CMDIS_HASH_CACHE_WAYS_DEFAULT 4u
#define CMDIS_ALPHABET 256u
#define CMDIS_MAX_CM 32u
#define CMDIS_MAX_TCM 32u
#define CMDIS_MAX_DM 16u
#define CMDIS_MAX_ORDER 64u
#define CMDIS_PROB_SCALE 32768u
#define CMDIS_NN_SCALE 65535u
#define CMDIS_RANGE_TOP (1u << 24)
#define CMDIS_HASH_INITIAL_SLOTS 1024u
#define CMDIS_MAX_ARRAY_MEMORY_MB 2048u
#define CMDIS_DEFAULT_LEVEL 6u
#define CMDIS_MAX_LEVEL 9u
#define CMDIS_DEFAULT_LR 0.03
#define CMDIS_DEFAULT_HS 40u
#define CMDIS_DEFAULT_RAM_BUDGET_MB 2048.0
#define CMDIS_DEFAULT_TIME_WEIGHT 0.10
#define CMDIS_DEFAULT_SAMPLE_BYTES (2u * 1024u * 1024u)
#define CMDIS_DEFAULT_OPT_MAX_MODELS 6u
#define CMDIS_DEFAULT_OPT_EFFORT 1u
#define CMDIS_MAX_OPT_EFFORT 9u
#define CMDIS_MAX_OPT_MODELS 16u
#define CMDIS_IO_BUFSIZE (1u << 20)

/* Context-counter limits. Direct array tables use 16-bit counters; hash
   tables use 8-bit counters. When the incremented counter reaches its maximum,
   all counters of that context are divided by two. */
#define CMDIS_DENSE_MAX_COUNT  UINT16_MAX
#define CMDIS_SPARSE_MAX_COUNT UINT8_MAX

#define UNUSED(x) ((void)(x))

/* ------------------------------------------------------------------------- */
/* Utilities */

static void die(const char *msg) {
    fprintf(stderr, "CODIX: %s\n", msg);
    exit(EXIT_FAILURE);
}

static void die_errno(const char *what) {
    fprintf(stderr, "CODIX: %s: %s\n", what, strerror(errno));
    exit(EXIT_FAILURE);
}

static void *xcalloc(size_t n, size_t s) {
    if (n && s > SIZE_MAX / n) die("allocation overflow");
    void *p = calloc(n, s);
    if (!p) die_errno("calloc");
    return p;
}

static void *xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) die_errno("malloc");
    return p;
}

static void *xrealloc(void *p, size_t n) {
    void *q = realloc(p, n ? n : 1);
    if (!q) die_errno("realloc");
    return q;
}

static uint64_t pow_u64_capped(uint64_t base, uint32_t exp, uint64_t cap) {
    uint64_t r = 1;
    while (exp--) {
        if (r > cap / base) return cap;
        r *= base;
    }
    return r;
}

static uint64_t mix64(uint64_t x) {
    x ^= x >> 30;
    x *= UINT64_C(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x *= UINT64_C(0x94d049bb133111eb);
    x ^= x >> 31;
    return x;
}

/* Fast power approximation for adaptive weights.  Weight values affect
   compression efficiency, not losslessness; encoder/decoder perform exactly
   the same deterministic approximation. */
static inline double fast_power(double a, double b) {
    if (a <= 0.0) return 0.0;
    uint64_t u;
    memcpy(&u, &a, sizeof u);
    uint32_t hi = (uint32_t)(u >> 32);
    int64_t nh = (int64_t)(b * ((double)hi - 1072632447.0) + 1072632447.0);
    if (nh < 0) nh = 0;
    if (nh > UINT32_MAX) nh = UINT32_MAX;
    u = (uint64_t)(uint32_t)nh << 32;
    double out;
    memcpy(&out, &u, sizeof out);
    return out;
}

static uint64_t hash_bytes_context(const uint8_t *data, uint64_t pos, uint32_t order) {
    uint64_t h = UINT64_C(1469598103934665603) ^ ((uint64_t)order * UINT64_C(0x9e3779b97f4a7c15));
    uint32_t pad = (pos < order) ? (uint32_t)(order - pos) : 0u;
    for (uint32_t i = 0; i < pad; ++i) {
        h ^= 0u;
        h *= UINT64_C(1099511628211);
    }
    uint64_t start = (pos < order) ? 0u : pos - order;
    for (uint64_t i = start; i < pos; ++i) {
        h ^= data[i];
        h *= UINT64_C(1099511628211);
    }
    return mix64(h);
}

static uint64_t fnv1a64(const uint8_t *p, uint64_t n) {
    uint64_t h = UINT64_C(1469598103934665603);
    for (uint64_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= UINT64_C(1099511628211);
    }
    return h;
}

static int file_exists(const char *p) {
    return access(p, F_OK) == 0;
}

static int same_file(const char *a,const char *b) {
    struct stat x,y;
    if(!a||!b)return 0;
    if(!strcmp(a,b))return 1;
    return stat(a,&x)==0 && stat(b,&y)==0 && x.st_dev==y.st_dev && x.st_ino==y.st_ino;
}

static uint64_t file_size_fd(int fd) {
    struct stat st;
    if (fstat(fd, &st) != 0) die_errno("fstat");
    if (st.st_size < 0) die("negative file size");
    return (uint64_t)st.st_size;
}

static double monotonic_seconds(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) die_errno("clock_gettime");
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static double peak_rss_mb(void) {
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) != 0) return 0.0;
#if defined(__APPLE__)
    return (double)ru.ru_maxrss / (1024.0 * 1024.0);
#else
    return (double)ru.ru_maxrss / 1024.0;
#endif
}

static double cpu_seconds_self(void) {
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) != 0) return 0.0;
    double u = (double)ru.ru_utime.tv_sec + (double)ru.ru_utime.tv_usec * 1e-6;
    double s = (double)ru.ru_stime.tv_sec + (double)ru.ru_stime.tv_usec * 1e-6;
    return u + s;
}

static double process_vms_mb(void) {
#if defined(__linux__)
    FILE *f = fopen("/proc/self/statm", "r");
    if (f) {
        unsigned long long pages = 0;
        if (fscanf(f, "%llu", &pages) == 1) {
            fclose(f);
            long ps = sysconf(_SC_PAGESIZE);
            if (ps > 0) return (double)pages * (double)ps / (1024.0 * 1024.0);
        } else fclose(f);
    }
#endif
    return peak_rss_mb();
}

/* Lightweight terminal progress. The hot loop performs only one integer
   comparison per symbol; rendering happens at most 100 times per file. */
typedef struct {
    uint64_t total;
    uint64_t next_at;
    unsigned next_pct;
    const char *label;
    int enabled;
} Progress;

static uint64_t progress_threshold(uint64_t total, unsigned pct) {
    /* ceil(total * pct / 100) without overflowing uint64_t. */
    uint64_t q = total / 100u;
    uint64_t r = total % 100u;
    return q * pct + (r * pct + 99u) / 100u;
}

static void progress_draw(const Progress *p, unsigned pct) {
    enum { WIDTH = 40 };
    char bar[WIDTH + 1];
    unsigned filled = (pct * WIDTH) / 100u;
    for (unsigned i = 0; i < WIDTH; ++i)
        bar[i] = (i < filled) ? '=' : ' ';
    if (pct < 100u && filled < WIDTH) bar[filled] = '>';
    bar[WIDTH] = '\0';
    fprintf(stderr, "\r%-13s [%s] %3u%%", p->label, bar, pct);
    fflush(stderr);
}

static void progress_init(Progress *p, const char *label, uint64_t total) {
    p->total = total;
    p->label = label;
    p->enabled = isatty(STDERR_FILENO);
    p->next_pct = 1u;
    p->next_at = total ? progress_threshold(total, 1u) : 0u;
    if (p->enabled) progress_draw(p, 0u);
}

static inline void progress_update(Progress *p, uint64_t done) {
    if (!p->enabled || p->next_pct > 100u || done < p->next_at) return;

    unsigned pct = p->next_pct;
    while (pct < 100u && done >= progress_threshold(p->total, pct + 1u))
        ++pct;
    progress_draw(p, pct);

    p->next_pct = pct + 1u;
    p->next_at = (p->next_pct <= 100u)
        ? progress_threshold(p->total, p->next_pct)
        : UINT64_MAX;
}

static void progress_finish(Progress *p) {
    if (!p->enabled) return;
    if (p->next_pct <= 100u) progress_draw(p, 100u);
    fputc('\n', stderr);
}

/* ------------------------------------------------------------------------- */
/* Little-endian portable header I/O */

static void put_u8(FILE *f, uint8_t v) {
    if (fputc(v, f) == EOF) die_errno("write header");
}
static void put_u16(FILE *f, uint16_t v) {
    put_u8(f, (uint8_t)v); put_u8(f, (uint8_t)(v >> 8));
}
static void put_u32(FILE *f, uint32_t v) {
    for (unsigned i = 0; i < 4; ++i) put_u8(f, (uint8_t)(v >> (8u * i)));
}
static void put_u64(FILE *f, uint64_t v) {
    for (unsigned i = 0; i < 8; ++i) put_u8(f, (uint8_t)(v >> (8u * i)));
}
static uint8_t get_u8(FILE *f) {
    int c = fgetc(f); if (c == EOF) die("truncated CODIX header"); return (uint8_t)c;
}
static uint16_t get_u16(FILE *f) {
    uint16_t v = 0; for (unsigned i = 0; i < 2; ++i) v |= (uint16_t)get_u8(f) << (8u * i); return v;
}
static uint32_t get_u32(FILE *f) {
    uint32_t v = 0; for (unsigned i = 0; i < 4; ++i) v |= (uint32_t)get_u8(f) << (8u * i); return v;
}
static uint64_t get_u64(FILE *f) {
    uint64_t v = 0; for (unsigned i = 0; i < 8; ++i) v |= (uint64_t)get_u8(f) << (8u * i); return v;
}
static void put_f64(FILE *f, double d) {
    uint64_t u; memcpy(&u, &d, sizeof u); put_u64(f, u);
}
static double get_f64(FILE *f) {
    uint64_t u = get_u64(f); double d; memcpy(&d, &u, sizeof d); return d;
}

/* ------------------------------------------------------------------------- */
/* Fast byte range coder (LZMA-style normalization) */

typedef struct {
    FILE *f;
    uint64_t low;
    uint32_t range;
    uint8_t cache;
    uint64_t cache_size;
} RangeEnc;

typedef struct {
    FILE *f;
    uint32_t code;
    uint32_t range;
} RangeDec;

static inline void rc_shift_low(RangeEnc *r) {
    uint32_t low32 = (uint32_t)r->low;
    uint32_t high = (uint32_t)(r->low >> 32);
    if (low32 < 0xFF000000u || high != 0) {
        uint8_t temp = r->cache;
        do {
            if (fputc((uint8_t)(temp + high), r->f) == EOF) die_errno("range write");
            temp = 0xFFu;
        } while (--r->cache_size != 0);
        r->cache = (uint8_t)(low32 >> 24);
    }
    r->cache_size++;
    r->low = (uint64_t)(low32 << 8);
}

static void rc_enc_init(RangeEnc *r, FILE *f) {
    memset(r, 0, sizeof *r);
    r->f = f;
    r->range = 0xFFFFFFFFu;
    r->cache_size = 1;
}

static inline void rc_encode(RangeEnc *r, uint32_t cum, uint32_t freq, uint32_t total) {
    if (!freq || !total || cum + freq > total) die("invalid range frequencies");
    r->range /= total;
    r->low += (uint64_t)cum * r->range;
    r->range *= freq;
    while (r->range < CMDIS_RANGE_TOP) {
        r->range <<= 8;
        rc_shift_low(r);
    }
}

static void rc_enc_finish(RangeEnc *r) {
    for (unsigned i = 0; i < 5; ++i) rc_shift_low(r);
}

static inline uint8_t rc_get_byte(FILE *f) {
    int c = fgetc(f);
    return c == EOF ? 0u : (uint8_t)c;
}

static void rc_dec_init(RangeDec *r, FILE *f) {
    r->f = f;
    r->code = 0;
    r->range = 0xFFFFFFFFu;
    for (unsigned i = 0; i < 5; ++i) r->code = (r->code << 8) | rc_get_byte(f);
}

static inline uint32_t rc_get_count(RangeDec *r, uint32_t total) {
    r->range /= total;
    uint32_t c = r->code / r->range;
    return c < total ? c : total - 1;
}

static inline void rc_decode(RangeDec *r, uint32_t cum, uint32_t freq) {
    r->code -= cum * r->range;
    r->range *= freq;
    while (r->range < CMDIS_RANGE_TOP) {
        r->code = (r->code << 8) | rc_get_byte(r->f);
        r->range <<= 8;
    }
}

/* ------------------------------------------------------------------------- */
/* Probability model */

typedef struct {
    uint32_t f[CMDIS_ALPHABET];
    uint32_t total;
} PModel;

static void pm_uniform(PModel *p, uint32_t nsym) {
    if (nsym < 1 || nsym > CMDIS_ALPHABET) die("invalid alphabet cardinality");
    p->total = 0;
    uint32_t q = CMDIS_PROB_SCALE / nsym;
    if (q == 0) q = 1;
    for (unsigned s = 0; s < nsym; ++s) {
        p->f[s] = q;
        p->total += q;
    }
    for (unsigned s = nsym; s < CMDIS_ALPHABET; ++s) p->f[s] = 0;
}

static int pm_best_unique(const PModel *p, int unseen, uint32_t nsym) {
    if (unseen) return -2;
    uint32_t max = p->f[0];
    int best = 0, ties = 1;
    for (unsigned s = 1; s < nsym; ++s) {
        if (p->f[s] > max) { max = p->f[s]; best = (int)s; ties = 1; }
        else if (p->f[s] == max) { ++ties; }
    }
    return ties == 1 ? best : -1;
}

static inline uint8_t pm_decode_symbol(RangeDec *rd, const PModel *p, uint32_t nsym) {
    uint32_t count = rc_get_count(rd, p->total);
    uint32_t cum = 0;
    for (unsigned s = 0; s < nsym; ++s) {
        uint32_t next = cum + p->f[s];
        if (count < next) {
            rc_decode(rd, cum, p->f[s]);
            return (uint8_t)s;
        }
        cum = next;
    }
    die("range decoder symbol search failed");
    return 0;
}

static inline void pm_encode_symbol(RangeEnc *re, const PModel *p, uint8_t sym) {
    uint32_t cum = 0;
    for (unsigned s = 0; s < sym; ++s) cum += p->f[s];
    rc_encode(re, cum, p->f[sym], p->total);
}

/* ------------------------------------------------------------------------- */
/* Context model storage */
/* The budget is per codec invocation, shared by all hash-backed models.
   Only dynamically allocated hash tables, their successor pools,
   pools, and DM sparse histograms are charged. Dense tables are excluded. */
typedef struct {
    uint64_t limit, used, peak;
    uint64_t evictions, node_reclaims, histogram_replacements;
    uint32_t ways;
    int enabled;
} HashBudget;
static int hb_reserve(HashBudget *b, uint64_t bytes) {
    if (!b || !b->enabled) return 1;
    if (bytes > b->limit || b->used > b->limit - bytes) return 0;
    b->used += bytes;
    if (b->peak < b->used) b->peak = b->used;
    return 1;
}
static void hb_release(HashBudget *b, uint64_t bytes) {
    if (!b || !b->enabled) return;
    if (bytes > b->used) die("hash cache accounting underflow");
    b->used -= bytes;
}
static uint32_t hc_base(uint64_t key, uint32_t slots, uint32_t ways) {
    return ((uint32_t)key & (slots / ways - 1u)) * ways;
}
static uint32_t hc_victim(uint64_t key, uint32_t ways) {
    return (uint32_t)(mix64(key ^ UINT64_C(0x44bf5b2a7decc930)) & (ways - 1u));
}

typedef struct {
    uint64_t tag;
    uint64_t total;
    uint32_t head;          /* successor-node index + 1; zero means empty */
    uint8_t used;
} SparseEntry;

typedef struct {
    uint32_t next;          /* successor-node index + 1 */
    uint8_t cnt;
    uint8_t sym;
} SuccNode;

typedef struct {
    uint32_t nsym;
    uint32_t order;
    uint32_t den;
    double gamma;
    uint32_t edits;
    uint32_t eden;
    double egamma;
    uint8_t inverted;          /* context orientation mode: 0=regular, 1=both, 2=inverted-only */

    int dense;
    uint64_t dense_contexts;
    uint16_t *dense_counts;
    uint64_t *dense_totals;

    uint32_t table_slots;
    uint32_t table_used;
    SparseEntry *table;
    SuccNode *nodes;
    uint32_t node_cap;
    uint32_t node_used;
    uint32_t free_head;     /* recycled successor nodes, index+1 */
    uint32_t evict_cursor;  /* emergency victim for node-pool exhaustion */
    HashBudget *budget;
    uint8_t cache_mode;
} CModel;

typedef struct {
    int active;
    uint32_t fail_count;
    uint8_t *history;
    uint8_t *mask;
    uint32_t ring;
} TolerantState;

static uint64_t tolerant_hash(const TolerantState *t, uint32_t order) {
    uint64_t h = UINT64_C(1469598103934665603) ^ ((uint64_t)order * UINT64_C(0x9e3779b97f4a7c15));
    for (uint32_t i = 0; i < order; ++i) {
        uint8_t b = t->history[(t->ring + i) % order];
        h ^= b;
        h *= UINT64_C(1099511628211);
    }
    return mix64(h);
}

static uint64_t dense_ctx_index(const uint8_t *data, uint64_t pos, uint32_t order, uint32_t nsym) {
    uint64_t idx = 0;
    uint32_t pad = pos < order ? (uint32_t)(order - pos) : 0u;
    for (uint32_t i = 0; i < pad; ++i) idx *= nsym;
    uint64_t begin = pos < order ? 0u : pos - order;
    for (uint64_t i = begin; i < pos; ++i)
        idx = idx * nsym + data[i];
    return idx;
}

static uint64_t cm_table_bytes(uint32_t slots) { return (uint64_t)slots * sizeof(SparseEntry); }
static uint64_t cm_nodes_bytes(uint32_t cap) { return (uint64_t)cap * sizeof(SuccNode); }
static void sparse_release_nodes(CModel *m, SparseEntry *e) {
    uint32_t ni = e->head;
    while (ni) {
        SuccNode *n = &m->nodes[ni - 1u];
        uint32_t next = n->next;
        n->next = m->free_head;
        m->free_head = ni;
        ni = next;
    }
    e->head = 0; e->total = 0;
}
static void sparse_init_table(CModel *m) {
    m->table_slots = CMDIS_HASH_INITIAL_SLOTS;
    m->node_cap = 4096u;
    if (!hb_reserve(m->budget, cm_table_bytes(m->table_slots))) die("hash-cache-mb too small for initial hash tables");
    m->table = xcalloc(m->table_slots, sizeof(SparseEntry));
    if (!hb_reserve(m->budget, cm_nodes_bytes(m->node_cap))) die("hash-cache-mb too small for initial successor pools");
    m->nodes = xcalloc(m->node_cap, sizeof(SuccNode));
}
static void sparse_rehash_cache(CModel *m, uint32_t new_slots) {
    SparseEntry *old = m->table;
    uint32_t old_slots = m->table_slots, ways = m->budget->ways;
    SparseEntry *nt = xcalloc(new_slots, sizeof(*nt));
    for (uint32_t i=0;i<old_slots;++i) if(old[i].used) {
        uint32_t j=hc_base(old[i].tag,new_slots,ways), w=0;
        while(w<ways && nt[j+w].used) ++w;
        if(w==ways) die("hash-cache rehash lost a context");
        nt[j+w]=old[i];
    }
    m->table=nt; m->table_slots=new_slots;
    free(old);
    hb_release(m->budget,cm_table_bytes(old_slots));
}
static SparseEntry *sparse_lookup_cache(CModel *m, uint64_t key, int create) {
    uint32_t ways=m->budget->ways;
    /* Keep cache sizes powers of two, with 4-way sets by default. */
    if(create && (uint64_t)(m->table_used + 1u)*10u >= (uint64_t)m->table_slots*7u &&
       m->table_slots <= (1u<<29) &&
       hb_reserve(m->budget, cm_table_bytes(m->table_slots*2u)))
        sparse_rehash_cache(m,m->table_slots*2u);
    uint32_t base=hc_base(key,m->table_slots,ways);
    SparseEntry *empty=NULL;
    for(uint32_t w=0;w<ways;++w){
        SparseEntry *e=&m->table[base+w];
        if(e->used && e->tag==key) return e;
        if(!e->used && !empty) empty=e;
    }
    if(!create) return NULL;
    SparseEntry *e=empty?empty:&m->table[base+hc_victim(key,ways)];
    if(e->used) {++m->budget->evictions;sparse_release_nodes(m,e);}
    else ++m->table_used;
    e->used=1; e->tag=key; e->head=0; e->total=0;
    return e;
}
static void sparse_emergency_reclaim(CModel *m, SparseEntry *keep) {
    uint32_t mask=m->table_slots-1u;
    for(uint32_t i=0;i<m->table_slots;++i) {
        SparseEntry *e=&m->table[m->evict_cursor++ & mask];
        if(e != keep && e->used && e->head) {++m->budget->node_reclaims;sparse_release_nodes(m,e);return;}
    }
    /* One context owns the entire node pool. Recycle its least frequent
       successor, which avoids any unbounded allocations or broken links. */
    if(keep && keep->head) {
        ++m->budget->node_reclaims;
        uint32_t best=keep->head, bestprev=0, prev=0;
        for(uint32_t ni=keep->head;ni;ni=m->nodes[ni-1].next){
            if(m->nodes[ni-1].cnt<m->nodes[best-1].cnt){best=ni;bestprev=prev;}
            prev=ni;
        }
        if(bestprev) m->nodes[bestprev-1].next=m->nodes[best-1].next;
        else keep->head=m->nodes[best-1].next;
        keep->total-=m->nodes[best-1].cnt;
        m->nodes[best-1].next=m->free_head;
        m->free_head=best;
    }
}

static void sparse_rehash(CModel *m, uint32_t new_slots) {
    SparseEntry *old = m->table;
    uint32_t old_slots = m->table_slots;
    m->table = xcalloc(new_slots, sizeof(SparseEntry));
    m->table_slots = new_slots;
    m->table_used = 0;
    uint32_t mask = new_slots - 1u;
    for (uint32_t i = 0; i < old_slots; ++i) {
        if (!old[i].used) continue;
        uint32_t base = (uint32_t)old[i].tag & mask;
        for (uint32_t p = 0;; ++p) {
            SparseEntry *e = &m->table[(base + p) & mask];
            if (!e->used) {
                *e = old[i];
                m->table_used++;
                break;
            }
        }
    }
    free(old);
}

static SparseEntry *sparse_lookup(CModel *m, uint64_t key, int create) {
    if(m->cache_mode) return sparse_lookup_cache(m,key,create);
    if (create && (uint64_t)(m->table_used + 1u) * 10u >= (uint64_t)m->table_slots * 7u) {
        if (m->table_slots > (1u << 30)) die("context hash table too large");
        sparse_rehash(m, m->table_slots << 1);
    }
    uint32_t mask = m->table_slots - 1u;
    uint32_t base = (uint32_t)key & mask;
    for (uint32_t p = 0; p < m->table_slots; ++p) {
        SparseEntry *e = &m->table[(base + p) & mask];
        if (e->used) {
            if (e->tag == key) return e;
            continue;
        }
        if (!create) return NULL;
        e->used = 1;
        e->tag = key;
        m->table_used++;
        return e;
    }
    die("context hash table insertion failed");
    return NULL;
}

static inline void sparse_halve_context(CModel *m, SparseEntry *e) {
    uint64_t total = 0;
    for (uint32_t ni = e->head; ni; ni = m->nodes[ni - 1].next) {
        SuccNode *n = &m->nodes[ni - 1];
        n->cnt >>= 1;
        total += n->cnt;
    }
    e->total = total;
}

static void sparse_increment(CModel *m, SparseEntry *e, uint8_t sym) {
    if (!e) return;
    for (uint32_t ni = e->head; ni; ni = m->nodes[ni - 1].next) {
        SuccNode *n = &m->nodes[ni - 1];
        if (n->sym == sym) {
            ++n->cnt;
            ++e->total;
            if (n->cnt == CMDIS_SPARSE_MAX_COUNT)
                sparse_halve_context(m, e);
            return;
        }
    }
    if(!m->free_head && m->node_used==m->node_cap && m->cache_mode) {
        uint32_t nc=m->node_cap<=UINT32_MAX/2u ? m->node_cap*2u : 0u;
        uint64_t delta=nc ? cm_nodes_bytes(nc-m->node_cap) : 0u;
        if(nc && hb_reserve(m->budget,delta)) {
            m->nodes=xrealloc(m->nodes,(size_t)nc*sizeof(SuccNode));
            memset(m->nodes+m->node_cap,0,(size_t)(nc-m->node_cap)*sizeof(SuccNode));
            m->node_cap=nc;
        } else sparse_emergency_reclaim(m,e);
    }
    if (m->node_used==m->node_cap && !m->free_head) {
        uint32_t new_cap=m->node_cap ? m->node_cap<<1 : 4096u;
        if(new_cap<m->node_cap || m->cache_mode) die("context successor pool too large");
        m->nodes=xrealloc(m->nodes,(size_t)new_cap*sizeof(SuccNode));
        memset(m->nodes+m->node_cap,0,(size_t)(new_cap-m->node_cap)*sizeof(SuccNode));
        m->node_cap=new_cap;
    }
    uint32_t ni;
    if(m->free_head){ni=m->free_head;m->free_head=m->nodes[ni-1].next;}
    else ni=++m->node_used;
    SuccNode *n=&m->nodes[ni-1u];
    n->cnt=1; n->sym=sym; n->next=e->head;
    e->head=ni; ++e->total;
}

static void cm_init(CModel *m, uint32_t nsym) {
    m->nsym = nsym;
    const uint64_t limit_bytes = (uint64_t)CMDIS_MAX_ARRAY_MEMORY_MB << 20;
    const uint64_t max_contexts = limit_bytes / ((uint64_t)nsym * sizeof(uint16_t));
    uint64_t contexts = pow_u64_capped(nsym, m->order, max_contexts + 1u);

    if (contexts <= max_contexts) {
        m->dense = 1;
        m->dense_contexts = contexts;
        m->dense_counts = xcalloc((size_t)contexts * nsym, sizeof(uint16_t));
        m->dense_totals = xcalloc((size_t)contexts, sizeof(uint64_t));
    } else {
        m->dense = 0;
        sparse_init_table(m);
    }
}

static void cm_free(CModel *m) {
    if(m->cache_mode) {
        hb_release(m->budget,cm_table_bytes(m->table_slots));
        hb_release(m->budget,cm_nodes_bytes(m->node_cap));
    }
    free(m->dense_counts);
    free(m->dense_totals);
    free(m->table);
    free(m->nodes);
    memset(m, 0, sizeof *m);
}

static void cm_make_pm_key(CModel *m, uint64_t dense_idx, uint64_t key, PModel *p, int *unseen) {
    double raw_total;
    if (m->dense) {
        uint64_t total = m->dense_totals[dense_idx];
        *unseen = (total == 0);
        raw_total = (double)m->nsym + (double)m->den * total;
        p->total = 0;
        uint16_t *c = &m->dense_counts[(size_t)dense_idx * m->nsym];
        for (unsigned s = 0; s < m->nsym; ++s) {
            long double raw = 1.0L + (double)m->den * c[s];
            uint32_t q = 1u + (uint32_t)((raw / raw_total) * (CMDIS_PROB_SCALE - m->nsym));
            p->f[s] = q;
            p->total += q;
        }
    } else {
        SparseEntry *e = sparse_lookup(m, key, 0);
        uint64_t total = e ? e->total : 0;
        *unseen = (total == 0);
        raw_total = (double)m->nsym + (double)m->den * total;
        uint32_t base = 1u + (uint32_t)((1.0 / raw_total) * (CMDIS_PROB_SCALE - m->nsym));
        if (base < 1u) base = 1u;
        p->total = base * m->nsym;
        for (unsigned s = 0; s < m->nsym; ++s) p->f[s] = base;
        if (e) {
            for (uint32_t ni = e->head; ni; ni = m->nodes[ni - 1].next) {
                SuccNode *n = &m->nodes[ni - 1];
                unsigned s = n->sym;
                long double raw = 1.0L + (double)m->den * n->cnt;
                uint32_t q = 1u + (uint32_t)((raw / raw_total) * (CMDIS_PROB_SCALE - m->nsym));
                p->total += q - p->f[s];
                p->f[s] = q;
            }
        }
    }
}

static void cm_make_pm_regular(CModel *m, const uint8_t *data, uint64_t pos, PModel *p, int *unseen) {
    if (m->dense) {
        cm_make_pm_key(m, dense_ctx_index(data, pos, m->order, m->nsym), 0, p, unseen);
    } else {
        cm_make_pm_key(m, 0, hash_bytes_context(data, pos, m->order), p, unseen);
    }
}

static void cm_make_pm_tolerant(CModel *m, TolerantState *t, PModel *p, int *unseen) {
    if (m->order == 0) {
        cm_make_pm_key(m, 0, 0, p, unseen);
    } else if (m->dense) {
        uint64_t idx = 0;
        for (uint32_t j = 0; j < m->order; ++j)
            idx = idx * m->nsym + t->history[(t->ring + j) % m->order];
        cm_make_pm_key(m, idx, 0, p, unseen);
    } else {
        cm_make_pm_key(m, 0, tolerant_hash(t, m->order), p, unseen);
    }
}

static void cm_raw_probs_key(CModel *m, uint64_t dense_idx, uint64_t key, float *out) {
    if (m->dense) {
        uint64_t total = m->dense_totals[dense_idx];
        double inv = 1.0 / ((double)m->nsym + (double)total);
        uint16_t *c = &m->dense_counts[(size_t)dense_idx * m->nsym];
        for (uint32_t sym = 0; sym < m->nsym; ++sym)
            out[sym] = (float)((1.0 + (double)c[sym]) * inv);
    } else {
        SparseEntry *e = sparse_lookup(m, key, 0);
        uint64_t total = e ? e->total : 0;
        double inv = 1.0 / ((double)m->nsym + (double)total);
        float base = (float)inv;
        for (uint32_t sym = 0; sym < m->nsym; ++sym) out[sym] = base;
        if (e) {
            for (uint32_t ni = e->head; ni; ni = m->nodes[ni - 1].next) {
                SuccNode *n = &m->nodes[ni - 1];
                out[n->sym] = (float)((1.0 + (double)n->cnt) * inv);
            }
        }
    }
}

static void cm_raw_probs_regular(CModel *m, const uint8_t *data, uint64_t pos, float *out) {
    if (m->dense)
        cm_raw_probs_key(m, dense_ctx_index(data, pos, m->order, m->nsym), 0, out);
    else
        cm_raw_probs_key(m, 0, hash_bytes_context(data, pos, m->order), out);
}

static void cm_raw_probs_tolerant(CModel *m, TolerantState *t, float *out) {
    if (m->order == 0) {
        cm_raw_probs_key(m, 0, 0, out);
    } else if (m->dense) {
        uint64_t idx = 0;
        for (uint32_t j = 0; j < m->order; ++j)
            idx = idx * m->nsym + t->history[(t->ring + j) % m->order];
        cm_raw_probs_key(m, idx, 0, out);
    } else {
        cm_raw_probs_key(m, 0, tolerant_hash(t, m->order), out);
    }
}

static inline void dense_halve_context(CModel *m, uint64_t idx) {
    uint16_t *c = &m->dense_counts[(size_t)idx * m->nsym];
    uint64_t total = 0;
    for (unsigned s = 0; s < m->nsym; ++s) {
        c[s] >>= 1;
        total += c[s];
    }
    m->dense_totals[idx] = total;
}

static uint64_t hash_inverted_context(const uint8_t *data, uint64_t pos, uint32_t order,
                                      const uint8_t *comp) {
    uint64_t h = UINT64_C(1469598103934665603) ^ ((uint64_t)order * UINT64_C(0x9e3779b97f4a7c15));
    for (uint32_t j = 0; j < order; ++j) {
        h ^= comp[data[pos - 1u - j]];
        h *= UINT64_C(1099511628211);
    }
    return mix64(h);
}

static void cm_increment_key(CModel *m, uint64_t dense_idx, uint64_t key, uint8_t sym) {
    if (m->dense) {
        uint16_t *c = &m->dense_counts[(size_t)dense_idx * m->nsym];
        ++c[sym];
        ++m->dense_totals[dense_idx];
        if (c[sym] == CMDIS_DENSE_MAX_COUNT) dense_halve_context(m, dense_idx);
    } else {
        SparseEntry *e = sparse_lookup(m, key, 1);
        sparse_increment(m, e, sym);
    }
}

static void cm_update_regular(CModel *m, const uint8_t *data, uint64_t pos, uint8_t sym,
                              const uint8_t *comp) {
    /* Mode 0 learns regular transitions only; mode 1 learns both regular and
       reverse-complement transitions; mode 2 learns reverse-complement only. */
    if (m->inverted != 2u) {
        if (m->dense)
            cm_increment_key(m, dense_ctx_index(data, pos, m->order, m->nsym), 0, sym);
        else
            cm_increment_key(m, 0, hash_bytes_context(data, pos, m->order), sym);
    }

    /* Learn the reverse-complement transition from already observed symbols.
       If C=data[pos-order..pos-1], the inverted transition is
       RC(C) -> complement(data[pos-order-1]).  No future/current symbol is
       consulted, so encoder and decoder remain causal and identical. */
    if (m->inverted != 0u && m->order && pos > m->order) {
        uint8_t isym = comp[data[pos - m->order - 1u]];
        if (m->dense) {
            uint64_t idx = 0;
            for (uint32_t j = 0; j < m->order; ++j)
                idx = idx * m->nsym + comp[data[pos - 1u - j]];
            cm_increment_key(m, idx, 0, isym);
        } else {
            uint64_t key = hash_inverted_context(data, pos, m->order, comp);
            cm_increment_key(m, 0, key, isym);
        }
    }
}

static void cm_update_tolerant_storage_legacy(CModel *m, TolerantState *t, uint8_t sym) {
    if (m->order == 0) {
        if (m->dense) {
            uint16_t *c = &m->dense_counts[0];
            ++c[sym];
            ++m->dense_totals[0];
            if (c[sym] == CMDIS_DENSE_MAX_COUNT) dense_halve_context(m, 0);
        } else {
            SparseEntry *e = sparse_lookup(m, 0, 1);
            sparse_increment(m, e, sym);
        }
        return;
    }

    if (m->dense) {
        uint64_t idx = 0;
        for (uint32_t j = 0; j < m->order; ++j)
            idx = idx * m->nsym + t->history[(t->ring + j) % m->order];
        uint16_t *c = &m->dense_counts[(size_t)idx * m->nsym];
        ++c[sym];
        ++m->dense_totals[idx];
        if (c[sym] == CMDIS_DENSE_MAX_COUNT) dense_halve_context(m, idx);
    } else {
        uint64_t key = tolerant_hash(t, m->order);
        SparseEntry *e = sparse_lookup(m, key, 1);
        sparse_increment(m, e, sym);
    }
}

static void tol_init(TolerantState *t, uint32_t order) {
    memset(t, 0, sizeof *t);
    uint32_t n = order ? order : 1;
    t->history = xcalloc(n, 1);
    t->mask = xcalloc(n, 1);
}

static void tol_free(TolerantState *t) {
    free(t->history); free(t->mask); memset(t, 0, sizeof *t);
}

static void tol_push_mask(TolerantState *t, uint32_t order, uint8_t fail) {
    if (!order) return;
    uint8_t old = t->mask[t->ring];
    if (old) t->fail_count--;
    t->mask[t->ring] = fail;
    if (fail) t->fail_count++;
}

static void tol_update(CModel *m, TolerantState *t, const PModel *pm, int unseen, uint8_t actual) {
    int best = pm_best_unique(pm, unseen, m->nsym);
    uint8_t corrected = actual;

    if (best == -2) {
        /* unseen context: treat as a hit while tolerant mode is active */
        if (t->active) tol_push_mask(t, m->order, 0);
    } else if (best == -1) {
        /* ambiguous best: Fail(T) while active */
        if (t->active) {
            if (t->fail_count <= m->edits) tol_push_mask(t, m->order, 1);
            else t->active = 0;
        }
    } else if (!t->active) {
        t->active = 1;
        t->fail_count = 0;
        if (m->order) memset(t->mask, 0, m->order);
    } else if ((uint8_t)best == actual) {
        tol_push_mask(t, m->order, 0);
    } else {
        /* On a unique misprediction, write the predicted symbol into the
           tolerant sequence, even when the failure turns the model off. */
        if (t->fail_count <= m->edits) tol_push_mask(t, m->order, 1);
        else t->active = 0;
        corrected = (uint8_t)best;
    }

    if (m->order) {
        t->history[t->ring] = corrected;
        t->ring = (t->ring + 1) % m->order;
    }
}

/* ------------------------------------------------------------------------- */
/* Distance-recurrence models DM1/DM2/DM3.

   DMq tracks recurrence distances of words of length q (q=1,2,3). At a given
   position, each possible next symbol completes one candidate q-gram; the
   recurrence statistics of that candidate are converted into a probability
   for the next symbol. Each DM keeps the same three internal specialists:
     1) last-distance recurrence,
     2) EWMA recurrence with adaptive absolute-deviation scale,
     3) discrete recurrence hazard from a distance histogram.

   DM1 uses compact dense per-symbol arrays and Fenwick histograms. DM2/DM3 use
   sparse q-gram states so K^2/K^3 storage is never allocated eagerly. */

#define CMDIS_DM_COMPONENTS 3u
#define CMDIS_DM_LAST 0u
#define CMDIS_DM_EWMA 1u
#define CMDIS_DM_HAZARD 2u

typedef struct {
    uint64_t dist;
    uint64_t count;
} DMHistPair;

typedef struct {
    uint64_t key;
    uint64_t last_pos;
    uint64_t observations;
    double mean_distance;
    double dev_distance;
    uint64_t last_distance;
    uint32_t hist_n;
    uint32_t hist_cap;
    DMHistPair *hist;
    uint8_t used;
} DMGramState;

typedef struct {
    uint32_t nsym;
    uint32_t order;          /* 1=symbol, 2=dinucleotide, 3=trinucleotide */
    uint32_t max_distance;
    double alpha;
    double mix_gamma;
    double gamma;

    /* DM1 dense state. */
    uint64_t *last_pos;
    uint64_t *last_distance;
    double *mean_distance;
    double *dev_distance;
    uint64_t *observations;
    uint64_t *fenwick;

    /* DM2/DM3 sparse q-gram state. */
    DMGramState *gram_tab;
    uint32_t gram_cap;
    uint32_t gram_size;
    HashBudget *budget;
    uint8_t cache_mode;
    uint8_t legacy_dm;
    uint8_t specialist_mask; /* 1=last, 2=EWMA, 4=hazard */
    double mix_weight[CMDIS_DM_COMPONENTS];
    double *component_probs; /* CMDIS_DM_COMPONENTS * nsym */
} DistanceClass;

static uint64_t dm_hash_bytes(uint32_t cap){return (uint64_t)cap*sizeof(DMGramState);}
static void dm_release_gram(DistanceClass *d,DMGramState *g){
    if(g->hist){hb_release(d->budget,(uint64_t)g->hist_cap*sizeof(DMHistPair));free(g->hist);}
    memset(g,0,sizeof(*g));
}
static void dm_rehash_cache(DistanceClass *d,uint32_t new_cap) {
    DMGramState *old=d->gram_tab;
    uint32_t oldcap=d->gram_cap,ways=d->budget->ways;
    DMGramState *nt=xcalloc(new_cap,sizeof(*nt));
    for(uint32_t i=0;i<oldcap;++i)if(old[i].used){
        uint32_t base=hc_base(mix64(old[i].key),new_cap,ways),w=0;
        while(w<ways && nt[base+w].used)++w;
        if(w==ways)die("DM cache rehash collision overflow");
        nt[base+w]=old[i];
    }
    free(old);hb_release(d->budget,dm_hash_bytes(oldcap));
    d->gram_tab=nt;d->gram_cap=new_cap;
}
static DMGramState *dm_gram_get_cache(DistanceClass *d,uint64_t key,int create) {
    uint32_t ways=d->budget->ways;
    if(create && (uint64_t)(d->gram_size+1u)*10u>=(uint64_t)d->gram_cap*7u &&
       d->gram_cap<=(1u<<29) && hb_reserve(d->budget,dm_hash_bytes(d->gram_cap*2u)))
        dm_rehash_cache(d,d->gram_cap*2u);
    uint32_t base=hc_base(mix64(key),d->gram_cap,ways);
    DMGramState *empty=NULL;
    for(uint32_t w=0;w<ways;++w){
        DMGramState *g=&d->gram_tab[base+w];
        if(g->used && g->key==key)return g;
        if(!g->used && !empty)empty=g;
    }
    if(!create)return NULL;
    DMGramState *g=empty?empty:&d->gram_tab[base+hc_victim(key,ways)];
    if(g->used){++d->budget->evictions;dm_release_gram(d,g);}
    else ++d->gram_size;
    g->used=1;g->key=key;g->last_pos=UINT64_MAX;
    return g;
}
static void dm_gram_rehash(DistanceClass *d, uint32_t new_cap) {
    DMGramState *old = d->gram_tab;
    uint32_t old_cap = d->gram_cap;
    DMGramState *nt = xcalloc(new_cap, sizeof(*nt));
    for (uint32_t i = 0; i < old_cap; ++i) if (old[i].used) {
        uint32_t j = (uint32_t)(mix64(old[i].key) & (new_cap - 1u));
        while (nt[j].used) j = (j + 1u) & (new_cap - 1u);
        nt[j] = old[i];
    }
    free(old);
    d->gram_tab = nt;
    d->gram_cap = new_cap;
}

static DMGramState *dm_gram_get(DistanceClass *d, uint64_t key, int create) {
    if(d->cache_mode) return dm_gram_get_cache(d,key,create);
    if (!d->gram_cap) {
        if (!create) return NULL;
        d->gram_cap = CMDIS_HASH_INITIAL_SLOTS;
        if(!hb_reserve(d->budget,dm_hash_bytes(d->gram_cap)))die("hash-cache-mb too small for DM hash table");
        d->gram_tab = xcalloc(d->gram_cap, sizeof(*d->gram_tab));
    }
    if (create && (uint64_t)(d->gram_size + 1u) * 10u >= (uint64_t)d->gram_cap * 7u) {
        if (d->gram_cap > UINT32_MAX / 2u) die("DM sparse table too large");
        dm_gram_rehash(d, d->gram_cap * 2u);
    }
    uint32_t j = (uint32_t)(mix64(key) & (d->gram_cap - 1u));
    for (;;) {
        DMGramState *g = &d->gram_tab[j];
        if (!g->used) {
            if (!create) return NULL;
            memset(g, 0, sizeof(*g));
            g->used = 1;
            g->key = key;
            g->last_pos = UINT64_MAX;
            d->gram_size++;
            return g;
        }
        if (g->key == key) return g;
        j = (j + 1u) & (d->gram_cap - 1u);
    }
}

static void dm_sparse_hist_add(DistanceClass *d, DMGramState *g, uint64_t dist) {
    for (uint32_t i = 0; i < g->hist_n; ++i) {
        if (g->hist[i].dist == dist) {
            if (g->hist[i].count != (d->legacy_dm ? UINT32_MAX : UINT64_MAX)) g->hist[i].count++;
            return;
        }
    }
    if (g->hist_n == g->hist_cap) {
        uint32_t nc = g->hist_cap ? g->hist_cap * 2u : 4u;
        if (nc < g->hist_cap || nc > UINT32_MAX / sizeof(DMHistPair))
            die("DM distance histogram too large");
        uint64_t delta=(uint64_t)(nc-g->hist_cap)*sizeof(*g->hist);
        if(d->cache_mode && !hb_reserve(d->budget,delta)) {
            /* At a full budget, an unseen context has no bin to recycle. */
            if(g->hist_n==0) return;
            /* Deterministic bounded histogram: replace least frequent bin. */
            uint32_t victim=0;
            for(uint32_t j=1;j<g->hist_n;++j)
                if(g->hist[j].count<g->hist[victim].count)victim=j;
            ++d->budget->histogram_replacements;
            g->hist[victim].dist=dist;g->hist[victim].count=1u;
            return;
        }
        g->hist = xrealloc(g->hist, (size_t)nc * sizeof(*g->hist));
        g->hist_cap = nc;
    }
    g->hist[g->hist_n].dist = d->legacy_dm ? (uint16_t)dist : dist;
    g->hist[g->hist_n].count = 1u;
    g->hist_n++;
}

static void dm_sparse_hist_query(const DMGramState *g, uint64_t age,
                                 uint64_t *hits, uint64_t *before) {
    uint64_t h = 0, b = 0;
    for (uint32_t i = 0; i < g->hist_n; ++i) {
        uint64_t dist = g->hist[i].dist;
        uint64_t cnt = g->hist[i].count;
        if (dist < age) b += cnt;
        else if (dist == age) h += cnt;
    }
    *hits = h;
    *before = b;
}

static double dm_initial_weight(const DistanceClass *d, uint32_t j) {
    unsigned mask = d->specialist_mask;
    unsigned count = (mask & 1u) + ((mask >> 1) & 1u) + ((mask >> 2) & 1u);
    return (mask & (1u << j)) ? 1.0 / count : 0.0;
}

static void dm_init(DistanceClass *d, uint32_t nsym) {
    if (!d->specialist_mask) d->specialist_mask = 7u;
    d->nsym = nsym;
    if (!d->order) d->order = 1u;
    if (d->order < 1u || d->order > 3u) die("invalid DM order");
    if (!d->max_distance) d->max_distance = 256u;
    if (!(d->alpha > 0.0 && d->alpha <= 1.0)) die("invalid DM EWMA alpha");
    if (!(d->mix_gamma >= 0.0 && d->mix_gamma < 1.0)) die("invalid DM internal gamma");
    if (!(d->gamma >= 0.0 && d->gamma < 1.0)) die("invalid DM gamma");

    if (d->order == 1u) {
        d->last_pos = xmalloc((size_t)nsym * sizeof(uint64_t));
        d->last_distance = xcalloc(nsym, sizeof(uint64_t));
        d->mean_distance = xcalloc(nsym, sizeof(double));
        d->dev_distance = xcalloc(nsym, sizeof(double));
        d->observations = xcalloc(nsym, sizeof(uint64_t));
        size_t stride = (size_t)d->max_distance + 1u;
        if ((size_t)nsym > SIZE_MAX / stride / sizeof(uint64_t)) die("DM histogram too large");
        d->fenwick = xcalloc((size_t)nsym * stride, sizeof(uint64_t));
        for (uint32_t s = 0; s < nsym; ++s) d->last_pos[s] = UINT64_MAX;
    } else {
        d->gram_cap = CMDIS_HASH_INITIAL_SLOTS;
        if(!hb_reserve(d->budget,dm_hash_bytes(d->gram_cap)))die("hash-cache-mb too small for DM hash table");
        d->gram_tab = xcalloc(d->gram_cap, sizeof(*d->gram_tab));
    }
    d->component_probs = xcalloc((size_t)CMDIS_DM_COMPONENTS * nsym, sizeof(double));
    for (uint32_t j = 0; j < CMDIS_DM_COMPONENTS; ++j)
        d->mix_weight[j] = dm_initial_weight(d, j);
}

static void dm_free(DistanceClass *d) {
    free(d->last_pos);
    free(d->last_distance);
    free(d->mean_distance);
    free(d->dev_distance);
    free(d->observations);
    free(d->fenwick);
    if (d->gram_tab) {
        for (uint32_t i = 0; i < d->gram_cap; ++i)
            if (d->gram_tab[i].used) {
                if(d->cache_mode)hb_release(d->budget,(uint64_t)d->gram_tab[i].hist_cap*sizeof(DMHistPair));
                free(d->gram_tab[i].hist);
            }
    }
    if(d->cache_mode){
        if(d->gram_tab) hb_release(d->budget,dm_hash_bytes(d->gram_cap));
        /* Per-gram histogram allocations accounted separately. */
        /* Their capacity is subtracted in the freeing loop below. */
    }
    free(d->gram_tab);
    free(d->component_probs);
    d->last_pos = NULL; d->last_distance = NULL; d->mean_distance = NULL;
    d->dev_distance = NULL; d->observations = NULL; d->fenwick = NULL;
    d->gram_tab = NULL; d->gram_cap = d->gram_size = 0;
    d->component_probs = NULL;
}

static inline uint64_t *dm_fenwick_row(DistanceClass *d, uint32_t sym) {
    return d->fenwick + (size_t)sym * ((size_t)d->max_distance + 1u);
}

static inline const uint64_t *dm_fenwick_crow(const DistanceClass *d, uint32_t sym) {
    return d->fenwick + (size_t)sym * ((size_t)d->max_distance + 1u);
}

static void dm_fenwick_add(DistanceClass *d, uint32_t sym, uint32_t dist) {
    if (!dist || dist > d->max_distance) return;
    uint64_t *row = dm_fenwick_row(d, sym);
    for (uint32_t i = dist; i <= d->max_distance; i += i & (~i + 1u)) row[i]++;
}

static uint64_t dm_fenwick_sum(const DistanceClass *d, uint32_t sym, uint32_t dist) {
    if (dist > d->max_distance) dist = d->max_distance;
    const uint64_t *row = dm_fenwick_crow(d, sym);
    uint64_t sum = 0;
    for (uint32_t i = dist; i; i &= i - 1u) sum += row[i];
    return sum;
}

static uint64_t dm_candidate_key(const DistanceClass *d, const uint8_t *data,
                                 uint64_t pos, uint8_t sym) {
    uint64_t key = 0;
    uint32_t need = d->order - 1u;
    if (pos < need) return UINT64_MAX;
    uint64_t start = pos - need;
    for (uint64_t i = start; i < pos; ++i) key = key * d->nsym + data[i];
    return key * d->nsym + sym;
}

static void dm_normalize_component(DistanceClass *d, uint32_t comp, const double *score) {
    const uint32_t K = d->nsym;
    double *out = &d->component_probs[(size_t)comp * K];
    double sum = 0.0;
    for (uint32_t s = 0; s < K; ++s) {
        double v = score[s];
        if (!(v > 0.0) || !isfinite(v)) v = 0.0;
        out[s] = v;
        sum += v;
    }
    if (sum <= 0.0) {
        double q = 1.0 / K;
        for (uint32_t s = 0; s < K; ++s) out[s] = q;
        return;
    }
    const double floor_mass = 1e-4;
    const double inv = 1.0 / sum;
    const double u = 1.0 / K;
    for (uint32_t s = 0; s < K; ++s)
        out[s] = (1.0 - floor_mass) * (out[s] * inv) + floor_mass * u;
}

static void dm_prepare(DistanceClass *d, const uint8_t *data, uint64_t pos, PModel *pm) {
    const uint32_t K = d->nsym;
    if (K == 1u) {
        d->component_probs[0] = d->component_probs[1] = d->component_probs[2] = 1.0;
        pm_uniform(pm, 1);
        return;
    }

    double last_score[K], ewma_score[K], hazard_score[K];
    for (uint32_t s = 0; s < K; ++s) last_score[s] = ewma_score[s] = hazard_score[s] = 0.0;

    for (uint32_t sym = 0; sym < K; ++sym) {
        uint64_t last_pos = UINT64_MAX, nobs = 0;
        uint64_t last_dist = 0;
        double mean = 0.0, dev = 0.0;
        uint64_t hits = 0, before = 0;

        if (d->order == 1u) {
            last_pos = d->last_pos[sym];
            last_dist = d->last_distance[sym];
            mean = d->mean_distance[sym]; dev = d->dev_distance[sym];
            nobs = d->observations[sym];
        } else {
            uint64_t key = dm_candidate_key(d, data, pos, (uint8_t)sym);
            if (key == UINT64_MAX) continue;
            DMGramState *g = dm_gram_get(d, key, 0);
            if (!g) continue;
            last_pos = g->last_pos; last_dist = g->last_distance;
            mean = g->mean_distance; dev = g->dev_distance; nobs = g->observations;
        }
        if (last_pos == UINT64_MAX || pos <= last_pos) continue;
        uint64_t age64 = pos - last_pos;
        double age = (double)age64;

        if ((d->specialist_mask & 1u) && last_dist != 0u) last_score[sym] = 1.0 / (1.0 + fabs(age - (double)last_dist));
        if ((d->specialist_mask & 2u) && nobs != 0u && mean > 0.0) {
            double scale = dev < 1.0 ? 1.0 : dev;
            ewma_score[sym] = 1.0 / (1.0 + fabs(age - mean) / scale);
        }
        if ((d->specialist_mask & 4u) && nobs != 0u && age64 <= d->max_distance) {
            uint32_t agei = (uint32_t)age64;
            if (d->order == 1u) {
                before = dm_fenwick_sum(d, sym, agei - 1u);
                uint64_t upto = dm_fenwick_sum(d, sym, agei);
                hits = upto - before;
            } else {
                uint64_t key = dm_candidate_key(d, data, pos, (uint8_t)sym);
                DMGramState *g = dm_gram_get(d, key, 0);
                dm_sparse_hist_query(g, agei, &hits, &before);
            }
            uint64_t tail = nobs >= before ? nobs - before : 0u;
            if (tail != 0u) hazard_score[sym] = ((double)hits + 0.5) / ((double)tail + 1.0);
        }
    }

    if (d->specialist_mask & 1u) dm_normalize_component(d, CMDIS_DM_LAST, last_score);
    if (d->specialist_mask & 2u) dm_normalize_component(d, CMDIS_DM_EWMA, ewma_score);
    if (d->specialist_mask & 4u) dm_normalize_component(d, CMDIS_DM_HAZARD, hazard_score);

    double wsum = 0.0;
    for (uint32_t j = 0; j < CMDIS_DM_COMPONENTS; ++j) wsum += d->mix_weight[j];
    if (!(wsum > 0.0)) wsum = 1.0;
    pm->total = 0;
    for (uint32_t sym = 0; sym < K; ++sym) {
        double pr = 0.0;
        for (uint32_t j = 0; j < CMDIS_DM_COMPONENTS; ++j)
            pr += d->mix_weight[j] * d->component_probs[(size_t)j * K + sym];
        pr /= wsum;
        if (pr < 0.0) pr = 0.0;
        uint32_t q = 1u + (uint32_t)(pr * (CMDIS_PROB_SCALE - K));
        pm->f[sym] = q; pm->total += q;
    }
}

static void dm_update_stats_dense(DistanceClass *d, uint64_t pos, uint8_t sym) {
    uint64_t prev = d->last_pos[sym];
    if (prev != UINT64_MAX && pos > prev) {
        uint64_t gap64 = pos - prev; double gap = (double)gap64;
        if (gap64 <= d->max_distance) dm_fenwick_add(d, sym, (uint32_t)gap64);
        uint64_t oldn = d->observations[sym]; d->observations[sym] = oldn + 1u;
        d->last_distance[sym] = d->legacy_dm && gap64 > UINT32_MAX ? UINT32_MAX : gap64;
        if (oldn == 0u) { d->mean_distance[sym] = gap; d->dev_distance[sym] = 1.0; }
        else {
            double oldmean = d->mean_distance[sym]; double err = fabs(gap - oldmean);
            d->mean_distance[sym] = (1.0 - d->alpha) * oldmean + d->alpha * gap;
            d->dev_distance[sym] = (1.0 - d->alpha) * d->dev_distance[sym] + d->alpha * err;
            if (d->dev_distance[sym] < 0.5) d->dev_distance[sym] = 0.5;
        }
    }
    d->last_pos[sym] = pos;
}

static void dm_update_stats_sparse(DistanceClass *d, const uint8_t *data,
                                   uint64_t pos, uint8_t sym) {
    uint64_t key = dm_candidate_key(d, data, pos, sym);
    if (key == UINT64_MAX) return;
    DMGramState *g = dm_gram_get(d, key, 1);
    uint64_t prev = g->last_pos;
    if (prev != UINT64_MAX && pos > prev) {
        uint64_t gap64 = pos - prev; double gap = (double)gap64;
        if (gap64 <= d->max_distance) dm_sparse_hist_add(d, g, gap64);
        uint64_t oldn = g->observations; g->observations = oldn + 1u;
        g->last_distance = d->legacy_dm && gap64 > UINT32_MAX ? UINT32_MAX : gap64;
        if (oldn == 0u) { g->mean_distance = gap; g->dev_distance = 1.0; }
        else {
            double oldmean = g->mean_distance; double err = fabs(gap - oldmean);
            g->mean_distance = (1.0 - d->alpha) * oldmean + d->alpha * gap;
            g->dev_distance = (1.0 - d->alpha) * g->dev_distance + d->alpha * err;
            if (g->dev_distance < 0.5) g->dev_distance = 0.5;
        }
    }
    g->last_pos = pos;
}

static void dm_update(DistanceClass *d, const uint8_t *data, uint64_t pos, uint8_t sym) {
    const uint32_t K = d->nsym;
    double wsum = 0.0;
    for (uint32_t j = 0; j < CMDIS_DM_COMPONENTS; ++j) {
        if (!(d->specialist_mask & (1u << j))) continue;
        double ps = d->component_probs[(size_t)j * K + sym];
        if (ps < 1e-300) ps = 1e-300;
        double w = d->mix_weight[j] < 1e-300 ? 1e-300 : d->mix_weight[j];
        d->mix_weight[j] = fast_power(w, d->mix_gamma) * ps;
        wsum += d->mix_weight[j];
    }
    if (wsum > 0.0) {
        double inv = 1.0 / wsum;
        for (uint32_t j = 0; j < CMDIS_DM_COMPONENTS; ++j) d->mix_weight[j] *= inv;
    } else {
        for (uint32_t j = 0; j < CMDIS_DM_COMPONENTS; ++j) d->mix_weight[j] = dm_initial_weight(d, j);
    }
    if (d->order == 1u) dm_update_stats_dense(d, pos, sym);
    else dm_update_stats_sparse(d, data, pos, sym);
}

/* ------------------------------------------------------------------------- */
/* Adaptive outer mixing */

typedef struct {
    uint32_t n;
    double *w;
    double *gamma;
} Mixer;

static void mixer_init(Mixer *m, uint32_t n) {
    m->n = n;
    m->w = xcalloc(n, sizeof(double));
    m->gamma = xcalloc(n, sizeof(double));
    double w = n ? 1.0 / n : 1.0;
    for (uint32_t i = 0; i < n; ++i) { m->w[i] = w; m->gamma[i] = 0.90; }
}
static void mixer_free(Mixer *m) { free(m->w); free(m->gamma); memset(m,0,sizeof *m); }

static void mixer_make(Mixer *mx, PModel *mods, PModel *out, uint32_t nsym) {
    double p[nsym];
    for (unsigned s = 0; s < nsym; ++s) p[s] = 0.0;
    double wsum = 0.0;
    for (uint32_t i = 0; i < mx->n; ++i) {
        wsum += mx->w[i];
        double inv = 1.0 / mods[i].total;
        for (unsigned s = 0; s < nsym; ++s)
            p[s] += mx->w[i] * mods[i].f[s] * inv;
    }
    if (wsum <= 0.0) { pm_uniform(out, nsym); return; }
    out->total = 0;
    for (unsigned s = 0; s < nsym; ++s) {
        uint32_t q = 1u + (uint32_t)(((p[s] / wsum)) * (CMDIS_PROB_SCALE - nsym));
        out->f[s] = q;
        out->total += q;
    }
}

static void mixer_update(Mixer *mx, PModel *mods, uint8_t sym) {
    double sum = 0.0;
    for (uint32_t i = 0; i < mx->n; ++i) {
        double ps = (double)mods[i].f[sym] / mods[i].total;
        double w = mx->w[i] < 1e-300 ? 1e-300 : mx->w[i];
        mx->w[i] = fast_power(w, mx->gamma[i]) * ps;
        sum += mx->w[i];
    }
    if (sum <= 0.0) {
        double w = 1.0 / mx->n;
        for (uint32_t i = 0; i < mx->n; ++i) mx->w[i] = w;
    } else {
        double inv = 1.0 / sum;
        for (uint32_t i = 0; i < mx->n; ++i) mx->w[i] *= inv;
    }
}

/* ------------------------------------------------------------------------- */
/* Online neural mixer: model probabilities + per-model diagnostics +
   recent-symbol statistics. */

typedef struct {
    uint64_t xs, hs, hs2, ys;
    uint8_t mode;
    float *x, *h, *h2, *y, *wxh, *whh2, *why, *d1, *d2, *d3;
} CMDISAnn;

static inline float cmdis_fasterlog2(float x) {
    union { float f; uint32_t i; } vx = { x };
    float y = (float)vx.i;
    y *= 1.1920928955078125e-7f;
    return y - 126.94269504f;
}

static inline float cmdis_sig(float x) {
    if (x < -45.0f) x = -45.0f;
    return (float)(1.0 / (1.0 + fast_power(2.0, 1.442695040f * (-x))));
}

static inline double cmdis_drand48(uint64_t *state) {
    const uint64_t mask = (UINT64_C(1) << 48) - 1u;
    *state = (UINT64_C(0x5DEECE66D) * (*state) + UINT64_C(0xB)) & mask;
    return (double)(*state) / 281474976710656.0;
}

static CMDISAnn *cmdis_ann_init(uint64_t xs, uint64_t hs, uint64_t hs2, uint64_t ys, uint8_t mode) {
    CMDISAnn *a = xcalloc(1, sizeof *a);
    a->xs=xs; a->hs=hs; a->hs2=hs2; a->ys=ys; a->mode=mode;
    a->x=xcalloc(xs,sizeof(float)); a->h=xcalloc(hs,sizeof(float)); a->y=xcalloc(ys,sizeof(float));
    a->wxh=xcalloc((size_t)xs*hs,sizeof(float));
    a->why=xcalloc((size_t)((hs2?hs2:hs)+1)*ys,sizeof(float));
    a->d1=xcalloc(ys,sizeof(float)); a->d2=xcalloc(hs,sizeof(float));
    if(hs2){
        a->h2=xcalloc(hs2,sizeof(float)); a->d3=xcalloc(hs2,sizeof(float));
        a->whh2=xcalloc((size_t)(hs+1)*hs2,sizeof(float));
    }
    float s1=sqrtf(6.0f/(float)(xs+hs));
    float s2=sqrtf(6.0f/(float)(ys+(hs2?hs2:hs)+1));
    uint64_t rng=UINT64_C(0x1234abcd330e);
    for(uint64_t i=0;i<xs*hs;++i) { float r=((float)cmdis_drand48(&rng)*2.0f)-1.0f; a->wxh[i]=r*s1; }
    if(hs2){
        float smid=sqrtf(6.0f/(float)(hs+hs2+1));
        for(uint64_t i=0;i<(hs+1)*hs2;++i){ float r=((float)cmdis_drand48(&rng)*2.0f)-1.0f; a->whh2[i]=r*smid; }
    }
    for(uint64_t i=0;i<((hs2?hs2:hs)+1)*ys;++i) { float r=((float)cmdis_drand48(&rng)*2.0f)-1.0f; a->why[i]=r*s2; }
    if (mode==NN_RESIDUAL || mode==NN_BAYES) memset(a->why,0,(size_t)((hs2?hs2:hs)+1)*ys*sizeof(float)); /* exact zero correction at initialization */
    return a;
}

/* Two-hidden-layer network; the one-layer path below remains byte-for-byte unchanged. */
static void cmdis_ann_apply_deep(CMDISAnn *a, const PModel *base) {
    uint64_t i,j;
    const float *w=a->wxh;
    for(i=0;i<a->xs;++i){
        float xi=a->x[i];
        for(j=0;j<a->hs;++j)a->h[j]+=(*w++)*xi;
    }
    w=a->whh2;
    for(i=0;i<a->hs;++i){
        float hi=cmdis_sig(a->h[i]);a->h[i]=hi;
        for(j=0;j<a->hs2;++j)a->h2[j]+=(*w++)*hi;
    }
    for(j=0;j<a->hs2;++j)a->h2[j]=cmdis_sig(a->h2[j]+(*w++));
    w=a->why;
    for(i=0;i<a->hs2;++i){
        float hi=a->h2[i];
        for(j=0;j<a->ys;++j)a->y[j]+=(*w++)*hi;
    }
    if(a->mode==NN_LEGACY){
        for(j=0;j<a->ys;++j)a->y[j]=cmdis_sig(a->y[j]+(*w++));
        return;
    }
    float maxlog=-INFINITY;
    for(j=0;j<a->ys;++j){
        double logit=(double)a->y[j]+(double)(*w++);
        if(a->mode==NN_RESIDUAL || a->mode==NN_BAYES)
            logit+=log((double)base->f[j]/(double)base->total);
        a->y[j]=(float)logit;
        if(a->y[j]>maxlog)maxlog=a->y[j];
    }
    double sum=0.0;
    for(j=0;j<a->ys;++j){a->y[j]=expf(a->y[j]-maxlog);sum+=a->y[j];}
    for(j=0;j<a->ys;++j)a->y[j]=(float)((double)a->y[j]/sum);
}

/* Online SGD; backpropagate using the PRE-update weights at both hidden layers. */
static void cmdis_ann_train_deep(CMDISAnn *a, float *t, float lr) {
    uint64_t i,j;
    for(j=0;j<a->ys;++j){
        float y=a->y[j];
        a->d1[j]=(a->mode==NN_LEGACY)?y*(1-y)*(t[j]-y):t[j]-y;
    }
    float *w=a->why;
    for(i=0;i<a->hs2;++i){
        float acc=0.0f,hi=a->h2[i];
        for(j=0;j<a->ys;++j){acc+=(*w)*a->d1[j];*w+++=lr*hi*a->d1[j];}
        a->d3[i]=acc*hi*(1-hi);
    }
    for(j=0;j<a->ys;++j)*w+++=lr*a->d1[j]; /* output biases */
    w=a->whh2;
    for(i=0;i<a->hs;++i){
        float acc=0.0f,hi=a->h[i];
        for(j=0;j<a->hs2;++j){acc+=(*w)*a->d3[j];*w+++=lr*hi*a->d3[j];}
        a->d2[i]=acc*hi*(1-hi);
    }
    for(j=0;j<a->hs2;++j)*w+++=lr*a->d3[j]; /* second hidden biases */
    w=a->wxh;
    for(i=0;i<a->xs;++i){
        float xi=a->x[i];
        for(j=0;j<a->hs;++j)*w+++=lr*xi*a->d2[j];
    }
    memset(a->h,0,(size_t)a->hs*sizeof(float));
    memset(a->h2,0,(size_t)a->hs2*sizeof(float));
    memset(a->y,0,(size_t)a->ys*sizeof(float));
}

static void cmdis_ann_apply(CMDISAnn *a, const PModel *base) {
    if(a->hs2){cmdis_ann_apply_deep(a,base);return;}
    uint64_t i,j; float *w1=a->wxh;
    for(i=0;i<a->xs;++i) {
        float xi=a->x[i];
        for(j=0;j<a->hs;++j) a->h[j]+=(*w1++)*xi;
    }
    float *w2=a->why;
    for(i=0;i<a->hs;++i) {
        float hi=cmdis_sig(a->h[i]); a->h[i]=hi;
        if(a->ys==4) {
            a->y[0]+=(*w2++)*hi; a->y[1]+=(*w2++)*hi; a->y[2]+=(*w2++)*hi; a->y[3]+=(*w2++)*hi;
        } else for(j=0;j<a->ys;++j) a->y[j]+=(*w2++)*hi;
    }
    if (a->mode==NN_LEGACY) {
        if(a->ys==4) {
            a->y[0]=cmdis_sig(a->y[0]+(*w2++)); a->y[1]=cmdis_sig(a->y[1]+(*w2++));
            a->y[2]=cmdis_sig(a->y[2]+(*w2++)); a->y[3]=cmdis_sig(a->y[3]+(*w2++));
        } else for(i=0;i<a->ys;++i) a->y[i]=cmdis_sig(a->y[i]+(*w2++));
        return;
    }
    /* Stable categorical softmax. Residual modes use the baseline as a prior. */
    float maxlog=-INFINITY;
    for(i=0;i<a->ys;++i){
        double logit=(double)a->y[i]+(double)(*w2++);
        if(a->mode==NN_RESIDUAL || a->mode==NN_BAYES)
            logit+=log((double)base->f[i]/(double)base->total);
        a->y[i]=(float)logit;
        if(a->y[i]>maxlog)maxlog=a->y[i];
    }
    double sum=0.0;
    for(i=0;i<a->ys;++i){ a->y[i]=expf(a->y[i]-maxlog); sum+=a->y[i]; }
    for(i=0;i<a->ys;++i) a->y[i]=(float)((double)a->y[i]/sum);
}

static void cmdis_ann_train(CMDISAnn *a, float *t, float lr) {
    if(a->hs2){cmdis_ann_train_deep(a,t,lr);return;}
    uint64_t i,j; float *d1=a->d1,*d2=a->d2,*y=a->y,*h=a->h;
    if(a->mode!=NN_LEGACY) {
        for(i=0;i<a->ys;++i) d1[i]=t[i]-y[i]; /* log-loss gradient for softmax */
    } else if(a->ys==4) {
        d1[0]=y[0]*(1-y[0])*(t[0]-y[0]); d1[1]=y[1]*(1-y[1])*(t[1]-y[1]);
        d1[2]=y[2]*(1-y[2])*(t[2]-y[2]); d1[3]=y[3]*(1-y[3])*(t[3]-y[3]);
    } else for(i=0;i<a->ys;++i) d1[i]=y[i]*(1-y[i])*(t[i]-y[i]);
    float *w2=a->why;
    for(i=0;i<a->hs;++i) {
        float acc=0.0f, hi=h[i];
        if(a->ys==4) {
            acc+=w2[0]*d1[0]; w2[0]+=lr*hi*d1[0]; acc+=w2[1]*d1[1]; w2[1]+=lr*hi*d1[1];
            acc+=w2[2]*d1[2]; w2[2]+=lr*hi*d1[2]; acc+=w2[3]*d1[3]; w2[3]+=lr*hi*d1[3]; w2+=4;
        } else {
            for(j=0;j<a->ys;++j) { acc+=(*w2)*d1[j]; *w2++ += lr*hi*d1[j]; }
        }
        d2[i]=acc*hi*(1-hi); h[i]=0.0f;
    }
    if(a->ys==4) {
        w2[0]+=lr*d1[0]; w2[1]+=lr*d1[1]; w2[2]+=lr*d1[2]; w2[3]+=lr*d1[3];
        y[0]=y[1]=y[2]=y[3]=0.0f;
    } else for(i=0;i<a->ys;++i) { *w2++ += lr*d1[i]; y[i]=0.0f; }
    float *w1=a->wxh;
    for(i=0;i<a->xs;++i) {
        float xi=a->x[i];
        for(j=0;j<a->hs;++j) *w1++ += lr*xi*d2[j];
    }
}

static void cmdis_ann_free(CMDISAnn *a) {
    if(!a) return;
    free(a->wxh); free(a->whh2); free(a->why); free(a->x); free(a->h); free(a->h2); free(a->y); free(a->d1); free(a->d2); free(a->d3); free(a);
}

typedef struct {
    uint32_t nmodels, nsymbols;
    uint8_t mode, features;
    double log_odds; /* Bayesian posterior log weight for baseline versus neural */
    CMDISAnn *ann;
    float *hit,*best,*bits,nnbits;
    uint8_t *symlog; uint32_t symlog_pos;
    uint32_t *sf1,*sf2,*sf3;
    float *tdata; int last_target;
    int *ignorant,*hitmask;
    float smean,lmean;
    uint8_t symlogs1,symlogs2,symlogs3;
} NeuralMix;

static inline int nm_feq(float a,float b){ return fabsf(a-b)<1e-7f; }
static inline float nm_stretch(float p){ const float eps=1e-6f; if(p<eps)p=eps; else if(p>1-eps)p=1-eps; return cmdis_fasterlog2(p/(1-p)); }

static void nm_init(NeuralMix *m,uint32_t nmodels,uint32_t nsym,uint32_t hs,uint32_t hs2,uint8_t mode,uint8_t features){
    memset(m,0,sizeof *m); m->nmodels=nmodels; m->nsymbols=nsym; m->mode=mode; m->features=features;
    uint64_t xs=features==NN_COMPACT?(uint64_t)nmodels*8u+(uint64_t)4u*nsym+2u:
                (uint64_t)nmodels*(nsym+3u)+(uint64_t)3u*nsym+2u;
    m->ann=cmdis_ann_init(xs,hs,hs2,nsym,mode); m->ann->x[xs-1]=1.0f;
    m->symlogs1=8; m->symlogs2=16; m->symlogs3=64;
    m->symlog=xcalloc(m->symlogs3,1); m->sf1=xcalloc(nsym,sizeof(uint32_t)); m->sf2=xcalloc(nsym,sizeof(uint32_t)); m->sf3=xcalloc(nsym,sizeof(uint32_t));
    m->sf1[0]=m->symlogs1; m->sf2[0]=m->symlogs2-m->symlogs1; m->sf3[0]=m->symlogs3;
    m->hit=xcalloc(nmodels,sizeof(float)); m->best=xcalloc(nmodels,sizeof(float)); m->bits=xcalloc(nmodels,sizeof(float));
    m->tdata=xcalloc(nsym,sizeof(float)); m->last_target=-1; m->ignorant=xcalloc(nmodels,sizeof(int)); m->hitmask=xcalloc(nmodels,sizeof(int));
    float mean=1.0f/nsym; m->smean=nm_stretch(mean); m->lmean=cmdis_fasterlog2(mean);
}

static const float *nm_apply(NeuralMix *m,const float *probs,const PModel *base){
    uint32_t i,j,k=0,K=m->nsymbols;
    for(i=0;i<m->nmodels;++i){
        const float *pr=&probs[(size_t)i*K];
        if(m->features==NN_FULL){
            for(j=0;j<K;++j) m->ann->x[k++]=nm_stretch(pr[j])-m->smean;
            m->ann->x[k++]=m->hit[i]; m->ann->x[k++]=m->best[i]; m->ann->x[k++]=m->bits[i];
        } else {
            uint32_t imax=0;float maxp=-1.0f,second=0.0f;
            double h=0.0,tot=0.0;
            for(j=0;j<K;++j){ float v=pr[j];tot+=v; if(v>maxp){second=maxp;maxp=v;imax=j;}else if(v>second)second=v; if(v>0.0f)h-=(double)v*log2((double)v); }
            m->ann->x[k++]=(float)imax/(float)K;
            m->ann->x[k++]=maxp;
            m->ann->x[k++]=maxp-second;
            m->ann->x[k++]=(float)(h/log2((double)(K>1?K:2)));
            m->ann->x[k++]=m->hit[i];m->ann->x[k++]=m->best[i];m->ann->x[k++]=m->bits[i];
            m->ann->x[k++]=(float)(tot-1.0);
        }
    }
    m->ann->x[k++]=m->nnbits;
    if(m->features==NN_COMPACT) for(j=0;j<K;++j) m->ann->x[k++]=nm_stretch(probs[((size_t)m->nmodels-1u)*K+j])-m->smean;
    for(i=0;i<K;++i){
        m->ann->x[k++]=(((float)m->sf1[i]/m->symlogs1)-0.5f)*2.0f;
        m->ann->x[k++]=(((float)m->sf2[i]/(m->symlogs2-m->symlogs1))-0.5f)*2.0f;
        m->ann->x[k++]=(((float)m->sf3[i]/m->symlogs3)-0.5f)*2.0f;
    }
    cmdis_ann_apply(m->ann,base); return m->ann->y;
}

static void nm_update(NeuralMix *m,const float *probs,uint8_t sym,float lr,const PModel *nn){
    const float alpha=0.5f, nalpha=0.5f; uint32_t i,j,K=m->nsymbols;
    float nnb=(m->mode==NN_LEGACY)? -cmdis_fasterlog2(m->ann->y[sym])+m->lmean :
              (float)(-log2((double)nn->f[sym]/nn->total)) + m->lmean;
    m->nnbits=0.15f*nnb+0.85f*m->nnbits;
    uint32_t pos=m->symlog_pos,n3=m->symlogs3;
    uint8_t old63=m->symlog[pos], old15=m->symlog[(pos+n3-m->symlogs2+1)%n3], old7=m->symlog[(pos+n3-m->symlogs1+1)%n3];
    m->sf3[old63]--; m->sf3[sym]++; m->sf1[old7]--; m->sf1[sym]++; m->sf2[old15]--; m->sf2[old7]++;
    m->symlog[pos]=sym; m->symlog_pos=(pos+1)%n3;
    float bestp=probs[sym];
    for(i=0;i<m->nmodels;++i){
        const float *pr=&probs[(size_t)i*K]; float ps=pr[sym],p0=pr[0]; if(bestp<ps)bestp=ps;
        m->ignorant[i]=1; m->hitmask[i]=(ps>=p0);
        for(j=1;j<K;++j){ m->ignorant[i]=m->ignorant[i]&&nm_feq(p0,pr[j]); m->hitmask[i]=m->hitmask[i]&&(ps>=pr[j]); }
    }
    for(i=0;i<m->nmodels;++i){
        const float *pr=&probs[(size_t)i*K]; float ps=pr[sym],safe=ps<1e-6f?1e-6f:ps;
        float t=-cmdis_fasterlog2(safe)+m->lmean; m->bits[i]=alpha*t+nalpha*m->bits[i];
        if(!m->ignorant[i]){
            m->best[i]+=nm_feq(bestp,ps)?0.1f:-0.1f; if(m->best[i]>1)m->best[i]=1; if(m->best[i]<-1)m->best[i]=-1;
            m->hit[i]+=m->hitmask[i]?0.1f:-0.1f; if(m->hit[i]>1)m->hit[i]=1; if(m->hit[i]<-1)m->hit[i]=-1;
        }
    }
    if(m->last_target>=0) m->tdata[m->last_target]=0.0f;
    m->tdata[sym]=1.0f;
    m->last_target=sym;
    cmdis_ann_train(m->ann,m->tdata,lr);
}

static void nm_free(NeuralMix *m){
    cmdis_ann_free(m->ann); free(m->hit); free(m->best); free(m->bits); free(m->symlog); free(m->sf1); free(m->sf2); free(m->sf3); free(m->tdata); free(m->ignorant); free(m->hitmask); memset(m,0,sizeof *m);
}

static void nn_output_pm(const float *y,PModel *out,uint32_t nsym){
    out->total=0; for(uint32_t s=0;s<nsym;++s){ out->f[s]=1u+(uint32_t)(y[s]*CMDIS_NN_SCALE); out->total+=out->f[s]; }
}
/* Bayesian sequential combination, no forgetting: negligible ideal overhead over
   either expert, subject to integer-frequency quantization and arithmetic coding. */
static double nm_bayes_weight(const NeuralMix *m){
    if(m->log_odds>45.0)return 1.0;
    if(m->log_odds< -45.0)return 0.0;
    return 1.0/(1.0+exp(-m->log_odds));
}
static void nm_bayes_make(const NeuralMix *m,const PModel *base,const PModel *nn,PModel *out,uint32_t K){
    double w=nm_bayes_weight(m);
    out->total=0;
    for(uint32_t s=0;s<K;++s){
        double probability=w*(double)base->f[s]/base->total+(1.0-w)*(double)nn->f[s]/nn->total;
        out->f[s]=1u+(uint32_t)(probability*(CMDIS_PROB_SCALE-K));
        out->total+=out->f[s];
    }
}
static void nm_bayes_update(NeuralMix *m,const PModel *base,const PModel *nn,uint8_t sym){
    m->log_odds+=log((double)base->f[sym]/base->total)-log((double)nn->f[sym]/nn->total);
}

/* ------------------------------------------------------------------------- */

/* Analysis mode.

   --analysis --segment K:T identifies contiguous regions where an analysis row assigns
   the observed symbol an instantaneous ideal code length below T bits/symbol
   for at least K consecutive symbols. CM and TCM instances are shown individually;
   multiple DM instances of the same order
   are combined with the current adaptive outer-mixer weights inside their row.  Analysis is
   diagnostic only and never changes model state or the encoded stream. */

enum { CMDIS_AF_CM, CMDIS_AF_TCM, CMDIS_AF_DM1, CMDIS_AF_DM2, CMDIS_AF_DM3, CMDIS_AF_ALL, CMDIS_AF_COUNT };

#define CMDIS_ANALYSIS_MAX_ROWS 128u
#define CMDIS_ANALYSIS_WIDTH 100u

typedef struct {
    uint64_t start;
    uint64_t end;             /* inclusive */
    double sum_bits;
    double min_bits;
} AnalysisRegion;

typedef struct {
    AnalysisRegion *regions;
    size_t nregions;
    size_t cap;
    uint64_t run_start;
    uint64_t run_len;
    double run_sum;
    double run_min;
    uint64_t covered;
    double covered_sum;
    int present;
} AnalysisTrack;

typedef struct {
    int enabled;
    int segment;
    int color;
    int min_lr;
    uint64_t min_len;
    double threshold;
    double probability_cutoff;
    uint32_t nsub;
    uint32_t nrows;
    uint32_t all_row;
    uint8_t *subrow;
    uint8_t row_family[CMDIS_ANALYSIS_MAX_ROWS];
    uint16_t row_number[CMDIS_ANALYSIS_MAX_ROWS];
    uint64_t total_symbols;
    uint64_t coordinate_offset;
    int zoom_enabled;
    uint64_t zoom_start;       /* original-file coordinate, inclusive */
    uint64_t zoom_end;         /* original-file coordinate, exclusive */
    double heat_sum[CMDIS_ANALYSIS_MAX_ROWS][CMDIS_ANALYSIS_WIDTH];
    uint64_t heat_count[CMDIS_ANALYSIS_MAX_ROWS][CMDIS_ANALYSIS_WIDTH];
    double zoom_heat_sum[CMDIS_ANALYSIS_MAX_ROWS][CMDIS_ANALYSIS_WIDTH];
    uint64_t zoom_heat_count[CMDIS_ANALYSIS_MAX_ROWS][CMDIS_ANALYSIS_WIDTH];
    AnalysisTrack track[CMDIS_ANALYSIS_MAX_ROWS];
    FILE *profile_out;
    uint64_t profile_window, profile_start, profile_count;
    double profile_sum[CMDIS_ANALYSIS_MAX_ROWS];
    uint64_t profile_valid[CMDIS_ANALYSIS_MAX_ROWS];
} AnalysisState;

/* ------------------------------------------------------------------------- */
/* Parameters / CLI */

typedef struct {
    CModel cm[CMDIS_MAX_CM];
    uint32_t ncm;
    CModel tcm[CMDIS_MAX_TCM];
    uint32_t ntcm;

    DistanceClass dm[CMDIS_MAX_DM];
    uint32_t ndm;

    uint32_t level;
    int verbose;
    int decompress;
    int force;
    int info;
    int estimate;
    int estimate_machine;
    int optimize;
    const char *inteligent_file;
    const char *reference_arg; /* ordered comma-separated external reference files */
    uint64_t reference_size, reference_hash;
    int reference_stream, relative_only;
    int inteligent_choice; /* 0=first checksum match, 1=best, 2=balanced */
    double opt_eval_timeout;  /* seconds per candidate on search samples */
    double opt_final_timeout; /* seconds per candidate on full input */
    uint32_t optimize_families; /* 0 means default all until parsed */
    int optimize_filter_set;
    uint32_t threads;
    uint32_t optimize_effort;
    double ram_budget_mb;
    double opt_worker_ram_mb; /* per-estimator RSS monitor limit, MiB; 0=off */
    uint32_t hash_cache_mb;
    uint32_t hash_cache_ways;
    HashBudget hash_budget;
    uint8_t legacy_hash;
    uint8_t legacy_dm;
    uint8_t dm_specialists; /* zero is legacy/default all */

    double time_weight;
    uint64_t sample_bytes;
    uint64_t nn_report_bytes; /* diagnostics only, never stored in stream */
    int analysis;
    const char *profile_path;
    uint64_t profile_window;
    int segment;
    int min_lr;
    uint64_t analysis_min;
    double analysis_threshold;
    int zoom_enabled;
    uint64_t zoom_start;
    uint64_t zoom_end;         /* exclusive, original-file coordinates */
    int range_enabled;
    uint64_t range_start;
    uint64_t range_end;       /* exclusive */
    int custom_models;
    uint8_t nn_mode, nn_features;
    uint8_t lr_mode; /* default constant, dynamic modes get new stream IDs */
    double lr_end;
    uint64_t lr_decay_bases; /* exponential e-folding scale; also adaptive baseline */
    double lr;
    uint32_t hs, hs2;
    uint16_t alphabet_size;
    uint8_t alphabet[CMDIS_ALPHABET];
    uint16_t byte_to_sym[CMDIS_ALPHABET];
    uint8_t complement_sym[CMDIS_ALPHABET];
    int complement_ready;
    const char *input;
    const char *output;
    uint64_t original_size;
    uint64_t checksum;

    int legacy_shared_tcm;      /* AR06..AR12 decoder compatibility (AR is our general compression framework) */
    int legacy_tcm_corrected_training; /* AR13 decoder compatibility */
} Params;

/* Deterministic causal learning-rate controller. Only previously decoded
   symbols can alter the next learning rate. Changing the schedule changes
   arithmetic coding probabilities, so dynamic streams use new identifiers. */
typedef struct {
    uint64_t updates;
    double fast_error, slow_error;
    float current;
    int initialized;
} LRSchedule;

static void lr_schedule_init(LRSchedule *s, const Params *p) {
    memset(s,0,sizeof(*s));
    s->current=(float)p->lr;
}

static void lr_schedule_observe(LRSchedule *s,const Params *p,const PModel *pm,uint8_t sym) {
    if(p->lr_mode==LR_CONSTANT)return;
    /* Prediction error of the actual symbol: bounded, causal, cheap. */
    const double error=1.0-(double)pm->f[sym]/(double)pm->total;
    if(!s->initialized){s->fast_error=s->slow_error=error;s->initialized=1;}
    else {
        s->fast_error+=(error-s->fast_error)/8192.0;
        s->slow_error+=(error-s->slow_error)/262144.0;
    }
    ++s->updates;
    /* Refresh every 1024 symbols to avoid expensive exp() per base. */
    if((s->updates&1023u)!=0u)return;
    double fraction=exp(-(double)s->updates/(double)p->lr_decay_bases);
    if(p->lr_mode==LR_ADAPTIVE){
        /* Surprising regions increase LR, stable regions allow decay. */
        double surprise=4.0*(s->fast_error-s->slow_error)/(0.1+s->slow_error);
        if(surprise<0.0)surprise=0.0;
        if(surprise>1.0)surprise=1.0;
        if(surprise>fraction)fraction=surprise;
    }
    s->current=(float)(p->lr_end+(p->lr-p->lr_end)*fraction);
}

static void clear_models(Params *p) { p->ncm=p->ntcm=p->ndm=0; }

static void add_cm(Params *p, uint32_t order, uint32_t den, double gamma) {
    if (p->ncm >= CMDIS_MAX_CM) die("too many context models");
    if (order > CMDIS_MAX_ORDER) die("context order too large");
    if (!den) die("CM denominator must be >= 1");
    if (!(gamma >= 0.0 && gamma < 1.0)) die("CM gamma must be in [0,1)");
    CModel *m = &p->cm[p->ncm++];
    memset(m,0,sizeof *m);
    m->order=order; m->den=den; m->gamma=gamma;
}

static void add_tcm(Params *p, uint32_t order, uint32_t den, double gamma, uint32_t edits) {
    if (p->ntcm >= CMDIS_MAX_TCM) die("too many tolerant context models");
    if (order > CMDIS_MAX_ORDER) die("TCM context order too large");
    if (!den) die("TCM denominator must be >= 1");
    if (!edits || edits > CMDIS_MAX_ORDER) die("TCM tolerated substitutions must be 1..64");
    if (!(gamma >= 0.0 && gamma < 1.0)) die("TCM gamma must be in [0,1)");
    CModel *m = &p->tcm[p->ntcm++];
    memset(m,0,sizeof *m);
    m->order=order; m->den=den; m->gamma=gamma; m->edits=edits;
}

static void add_dm(Params *p, uint32_t order, uint32_t max_distance, double alpha,
                   double mix_gamma, double gamma) {
    if (p->ndm >= CMDIS_MAX_DM) die("too many distance models");
    if (order < 1u || order > 3u) die("DM order must be 1..3");
    if (!max_distance || max_distance > 65536u) die("DM max distance must be 1..65536");
    if (!(alpha > 0.0 && alpha <= 1.0)) die("DM EWMA alpha must be in (0,1]");
    if (!(mix_gamma >= 0.0 && mix_gamma < 1.0)) die("DM internal gamma must be in [0,1)");
    if (!(gamma >= 0.0 && gamma < 1.0)) die("DM gamma must be in [0,1)");
    DistanceClass *d = &p->dm[p->ndm++];
    memset(d, 0, sizeof *d);
    d->order = order;
    d->max_distance = max_distance;
    d->alpha = alpha;
    d->mix_gamma = mix_gamma;
    d->gamma = gamma;
}

static void set_level(Params *p, uint32_t level) {
    clear_models(p);
    p->level = level;
    switch (level) {
        case 1:
            add_cm(p, 1, 4, 0.90);
            add_cm(p, 4, 8, 0.93);
            break;
        case 2:
            add_cm(p, 1, 4, 0.90);
            add_cm(p, 4, 12, 0.93);
            add_cm(p, 8, 32, 0.96);
            break;
        case 3:
            add_cm(p, 1, 4, 0.90);
            add_cm(p, 4, 12, 0.93);
            add_tcm(p, 4, 12, 0.90, 1);
            add_cm(p, 8, 32, 0.96);
            add_tcm(p, 8, 32, 0.92, 2);
            break;
        case 4: /* Level 3 context baseline plus all distance orders. */
            add_cm(p, 1, 4, 0.90);
            add_cm(p, 4, 12, 0.93);
            add_tcm(p, 4, 12, 0.90, 1);
            add_cm(p, 8, 32, 0.96);
            add_tcm(p, 8, 32, 0.92, 2);

            add_dm(p, 1, 256, 0.10, 0.95, 0.90);
            add_dm(p, 2, 256, 0.10, 0.95, 0.90);
            add_dm(p, 3, 256, 0.10, 0.95, 0.90);
            break;
        case 5:
            add_cm(p, 1, 8, 0.92);
            add_cm(p, 4, 24, 0.95);
            add_tcm(p, 4, 24, 0.92, 1);
            add_cm(p, 8, 64, 0.97);
            add_tcm(p, 8, 64, 0.94, 2);
            add_cm(p, 12, 128, 0.98);
            add_tcm(p, 12, 128, 0.95, 3);

            break;

        /* Level 6 is intentionally a diagnostic/analysis suite: one
           representative of every analysis family, including DM1/DM2/DM3.
           Use -lr 0 with --analysis when a non-neural ALL row is desired. */
        case 6: {

            add_cm(p, 13, 32, 0.96);
            add_tcm(p, 13, 32, 0.92, 2);

            add_dm(p, 1, 256, 0.10, 0.95, 0.90);
            add_dm(p, 2, 256, 0.10, 0.95, 0.90);
            add_dm(p, 3, 256, 0.10, 0.95, 0.90);

            break;
        }

        /* Level 7: broad high-compression preset. */
        case 7: {

            add_cm(p, 1, 8, 0.92);
            add_cm(p, 4, 24, 0.95);
            add_cm(p, 8, 64, 0.97);
            add_cm(p, 12, 128, 0.98);
            add_tcm(p, 4, 24, 0.92, 1);
            add_tcm(p, 8, 64, 0.94, 2);
            add_tcm(p, 12, 128, 0.95, 3);

            add_dm(p, 1, 512, 0.10, 0.95, 0.90);
            add_dm(p, 2, 512, 0.10, 0.95, 0.90);

            add_dm(p, 3, 256, 0.10, 0.95, 0.90);
            break;
        }

        /* Level 8: deeper contexts and multiple structural predictors. */
        case 8: {

            add_cm(p, 1, 8, 0.92);
            add_cm(p, 4, 24, 0.95);
            add_cm(p, 8, 64, 0.97);
            add_cm(p, 12, 128, 0.98);
            add_cm(p, 16, 256, 0.985);
            add_tcm(p, 4, 24, 0.92, 1);
            add_tcm(p, 8, 64, 0.94, 2);
            add_tcm(p, 12, 128, 0.95, 3);
            add_tcm(p, 16, 256, 0.96, 3);

            add_dm(p, 1, 1024, 0.10, 0.95, 0.90);
            add_dm(p, 2, 512, 0.10, 0.95, 0.90);
            add_dm(p, 3, 256, 0.10, 0.95, 0.90);

            break;
        }

        /* Level 9: maximum built-in preset; intentionally expensive. */
        case 9: {

            add_cm(p, 1, 8, 0.92);
            add_cm(p, 4, 24, 0.95);
            add_cm(p, 8, 64, 0.97);
            add_cm(p, 12, 128, 0.98);
            add_cm(p, 16, 256, 0.985);
            add_cm(p, 20, 256, 0.99);
            add_tcm(p, 4, 24, 0.92, 1);
            add_tcm(p, 8, 64, 0.94, 2);
            add_tcm(p, 12, 128, 0.95, 3);
            add_tcm(p, 16, 256, 0.96, 3);
            add_tcm(p, 20, 256, 0.97, 4);

            add_dm(p, 1, 2048, 0.10, 0.96, 0.92);
            add_dm(p, 2, 1024, 0.10, 0.96, 0.92);
            add_dm(p, 3, 512, 0.10, 0.96, 0.92);

            break;
        }
        default: die("compression level must be 1..9");
    }
}

static const char *level_description(uint32_t level) {
    switch (level) {
        case 3: return "context-only baseline";
        case 4: return "level 3 + DM1/DM2/DM3";
        case 5: return "deeper context-only baseline";
        case 6: return "analysis suite (one representative per family)";
        case 7: return "broad high-compression";
        case 8: return "deep structural";
        case 9: return "maximum built-in (expensive)";
        default: return NULL;
    }
}

static void print_levels(void) {
    for (uint32_t level = 1; level <= CMDIS_MAX_LEVEL; ++level) {
        Params q;
        memset(&q, 0, sizeof q);
        set_level(&q, level);
        const char *desc = level_description(level);
        printf("LEVEL %u%s%s\n", level, desc ? " - " : "", desc ? desc : "");
        printf("  -lr %.3f -hs %u -hs2 0 --nn-mode softmax --nn-features full\n", CMDIS_DEFAULT_LR, CMDIS_DEFAULT_HS);
        for (uint32_t i = 0; i < q.ncm; ++i) {
            const CModel *m = &q.cm[i];
            printf("  -cm %u:%u:%.3f:%u\n", m->order, m->den, m->gamma, m->inverted);
        }
        for (uint32_t i = 0; i < q.ntcm; ++i) {
            const CModel *m = &q.tcm[i];
            printf("  -tcm %u:%u:%.3f:%u:%u\n", m->order, m->den, m->gamma, m->edits, m->inverted);
        }

        for (uint32_t i = 0; i < q.ndm; ++i) {
            const DistanceClass *m = &q.dm[i];
            printf("  -dm%u %u:%.3f:%.3f:%.3f\n",
                   m->order, m->max_distance, m->alpha, m->mix_gamma, m->gamma);
        }

        putchar('\n');
    }
}

static void print_help(void) {
    char *help_text=NULL; size_t help_len=0;
    FILE *help_out=open_memstream(&help_text,&help_len);
    if(!help_out) die_errno("open_memstream");
    fprintf(help_out,
        "\nCODIX v%d.%d.%d - Context and Distance Models\n\n"
        "SYNOPSIS\n"
        "  CODIX [options] -i INPUT [-o OUTPUT]\n"
        "  CODIX -d -i INPUT.cd [-o OUTPUT]\n\n"
        "GENERAL OPTIONS\n"
        "  -h, --help                 show this help\n"
        "  -L, --show-levels          show the parameters of levels 1..9\n"
        "  -v, --verbose              verbose model/statistics output\n"
        "  --models-info              explain every model family in plain text\n"
        "  -d, --decompress           decompress\n"
        "  -f, --force                overwrite output\n"
        "  -I, --info                 write final per-symbol bit rate to OUTPUT.info\n"
        "  --estimate                 estimate ideal bpb/time/peak RAM; no .cd output\n"
        "  --optimize                 auto-select models/parameters using sampled racing\n"
        "  --inteligent FILE          reuse CRC32-based best/balanced configurations\n"
        "  --reference FILE[,FILE..]  train on external file(s) before input (alias -ref)\n"
        "  --relative-only            freeze ALL adaptive updates on input (requires -ref)\n"
        "  --best                     select first matching best in --inteligent FILE\n"
        "  --balanced                 select first matching balanced in --inteligent FILE\n",
        CMDIS_VERSION_MAJOR, CMDIS_VERSION_MINOR, CMDIS_VERSION_PATCH);

    fprintf(help_out,
        "  --optimize-threads N       parallel optimizer evaluations (default: auto, max 4)\n"
        "  --optimize-only LIST       search only these families (comma-separated)\n"
        "  --optimize-exclude LIST    omit these families from optimization\n"
        "  --optimize-effort N        effort 1..%u (default %u); 9 = exhaustive deep search\n"
        "  --optimize-ram-budget MB   balanced-search RAM penalty threshold (default %.0f MB)\n"
        "  --optimize-worker-ram-mb N kill individual estimators exceeding N MiB RSS (Linux)\n"
        "  --optimize-time-weight X   runtime penalty weight (default %.2f)\n"
        "  --optimize-sample-bytes N  largest distributed sample size (default %u)\n"
        "  --optimize-eval-timeout S  maximum wall seconds per sample evaluation (default 120)\n"
        "  --optimize-final-timeout S maximum wall seconds per full-file evaluation (default 900)\n"
        "  --hash-cache-mb MB         global cap for hashed tables/pools (default 2048 MiB)\n"
        "  --hash-cache-ways N        set associativity 1,2,4,8 (default 4) [arrays ignored].\n"
        "  -A, --analysis             show an 8-level ASCII bit-rate heatmap\n"
        "  --segment K:T              additionally list regions of >=K symbols with <T bpb\n"
        "  --dm-specialists MASK      recurrence specialist mask: last=1, EWMA=2, hazard=4, all=7\n"
        "  --profile FILE             export per-model mean information (TSV; implies --analysis)\n"
        "  --profile-window N         non-overlapping window size (default 1000; 1=per symbol)\n"
        "  --min-LR                   min(L->R,R->L), supports -ref/--relative-only\n"
        "  --zoom START:END           add a zoomed analysis heatmap for [START,END)\n"
        "  -i, --input FILE           input file\n"
        "  -o, --output FILE          output file\n"
        "  --range START:END          compress only [START,END) from INPUT\n"
        "  --part START:END           alias for --range\n"
        "  -l, --level N              preset 1..9 (default %u)\n"
        "  -lr, --learning-rate X     neural mixer initial/constant rate (default %.2f)\n"
        "  --lr-mode M                constant|exponential|adaptive (default constant)\n"
        "  --lr-end X                 minimum learning rate for dynamic modes (default 0.005)\n"
        "  --lr-decay-bases N         exponential e-folding bases (default 50000000)\n"
        "  -hs, --hidden-size N       first neural hidden layer (default %u)\n"
        "  -hs2, --hidden-size2 N     second hidden layer 0..512 (default 0=disabled)\n"
        "  --nn-mode M                legacy|softmax|residual|bayes (default softmax)\n"
        "  --nn-features F            full|compact (default full; new NN modes only)\n"
        "  --nn-report N              estimation: cumulative baseline/NN/final bpb each N bytes\n\n",
        CMDIS_MAX_OPT_EFFORT, CMDIS_DEFAULT_OPT_EFFORT,
        CMDIS_DEFAULT_RAM_BUDGET_MB, CMDIS_DEFAULT_TIME_WEIGHT, CMDIS_DEFAULT_SAMPLE_BYTES,
        CMDIS_DEFAULT_LEVEL, CMDIS_DEFAULT_LR, CMDIS_DEFAULT_HS);
    fprintf(help_out,
        "ANALYSIS\n"
        "  --analysis plots per-model ASCII bit-rate heatmaps without segmentation.\n"
        "  --segment K:T additionally finds contiguous regions where every\n"
        "  symbol costs <T ideal bits for at least K symbols.\n"
        "  CM/TCM are shown individually;\n"
        "  repeated DM models of the same order are combined within their row.\n"
        "  ALL shows the final global\n"
        "  distribution actually used by the range coder (after NN if active).\n"
        "  Results and a colored ASCII timeline are printed to stderr;\n"
        "  finishes with estimated ideal bits (ALL) and bits per byte.\n"
        "  These estimates exclude stream headers and range-coder overhead;\n"
        "  compression is unchanged.\n"
        "  --min-LR runs two independent passes and analyzes the per-position\n"
        "  minimum bit-rate between left-to-right and right-to-left.\n"
        "  With --reference, each pass independently trains on the original\n"
        "  reference bytes in its own direction (forward or reversed), then\n"
        "  analyzes the input without including reference bits in the result.\n"
        "  --relative-only freezes learned parameters during BOTH target passes.\n"
        "  It is analysis-only and does not create a compressed stream.\n"
        "  --zoom START:END adds a second 100-column heatmap immediately after\n"
        "  the normal map, using original-file 0-based half-open coordinates.\n"
        "  Example: --analysis --segment 100:1.0 --zoom 10000:20000\n\n"
        "ESTIMATION / OPTIMIZATION\n"
        "  --estimate runs the configured models without range coding and reports\n"
        "  ideal bpb, wall time and isolated peak RSS. --optimize builds distributed\n"
        "  samples, races a broad model library with successive halving, performs\n"
        "  greedy/beam subset selection plus local parameter mutations, and tunes\n"
        "  the neural mixer only after the model subset is chosen. The optimizer\n"
        "  reports both best-compression and balanced solutions plus a Pareto front.\n"
        "  RAM is unpenalized up to --ram-budget; time uses --time-weight.\n"
        "  --optimize-only cm,tcm,dm1,dm2,dm3 selects families.\n"
        "  --optimize-only dm selects all distance models.\n\n"
        "MODEL OPTIONS (first model option replaces preset)\n"
        "  -cm C:D:G[:I]       order, denominator, gamma, orientation (0/1/2)\n"
        "  -tcm C:D:G:S[:I]    order, denominator, gamma, substitutions, orientation\n"
        "  -dm1 D:A:M:G        maximum distance, EWMA alpha, internal gamma, outer gamma\n"
        "  -dm2 D:A:M:G        same for dinucleotides\n"
        "  -dm3 D:A:M:G        same for trinucleotides\n"
        "  -dm is an alias for -dm1. D=1..65536; A in (0,1]; M,G in [0,1).\n"
        "  Example: -cm 4:12:0.93 -dm1 256:0.10:0.95:0.90\n");
    fclose(help_out); fputs(help_text,stdout); free(help_text);
}

static void start_custom(Params *p) {
    if (!p->custom_models) { clear_models(p); p->custom_models=1; }
}

static void parse_cm(Params *p, const char *s) {
    unsigned C,D,I=0; double G; char tail;
    int n=sscanf(s, "%u:%u:%lf:%u%c", &C,&D,&G,&I,&tail);
    if (n != 3 && n != 4) die("invalid -cm; expected C:D:G[:I]");
    if (I > 2u) die("CM mode I must be 0 (regular), 1 (regular+inverted), or 2 (inverted-only)");
    if (C == 0u && I == 2u) die("CM inverted-only mode requires context order C > 0");
    start_custom(p); add_cm(p,C,D,G); p->cm[p->ncm-1].inverted=(uint8_t)I;
}

static void parse_tcm(Params *p, const char *s) {
    unsigned C,D,S,I=0; double G; char tail;
    int n=sscanf(s, "%u:%u:%lf:%u:%u%c", &C,&D,&G,&S,&I,&tail);
    if (n != 4 && n != 5) die("invalid -tcm; expected C:D:G:S[:I]");
    if (I > 2u) die("TCM mode I must be 0 (regular), 1 (regular+inverted), or 2 (inverted-only)");
    if (C == 0u && I == 2u) die("TCM inverted-only mode requires context order C > 0");
    start_custom(p); add_tcm(p,C,D,G,S); p->tcm[p->ntcm-1].inverted=(uint8_t)I;
}

static void parse_dm(Params *p, const char *s, uint32_t order) {
    unsigned D; double A,M,G;
    char tail;
    if (sscanf(s, "%u:%lf:%lf:%lf%c", &D,&A,&M,&G,&tail) != 4)
        die("invalid distance model; expected D:A:M:G");
    start_custom(p); add_dm(p,order,D,A,M,G);
}

/* Independent optimizer family filter. DM1/DM2/DM3 are selectable separately. */
#define CMDIS_OPT_FAMILY_COUNT 5u
#define CMDIS_OPT_ALL_FAMILIES 31u
static const char *const cmdis_opt_family_names[]={"cm","tcm","dm1","dm2","dm3"};
static uint32_t parse_opt_family_list(const char *list) {
    uint32_t mask=0;
    if (!list || !*list) die("empty optimizer model list");
    char *copy=strdup(list); if (!copy) die_errno("strdup");
    char *save=NULL;
    for(char *tok=strtok_r(copy,",",&save);tok;tok=strtok_r(NULL,",",&save)) {
        while (*tok==' ' || *tok=='\t') ++tok;
        size_t n=strlen(tok); while(n && (tok[n-1]==' '||tok[n-1]=='\t')) tok[--n]=0;
        int found=0;
        if (!strcasecmp(tok,"all")) {mask=CMDIS_OPT_ALL_FAMILIES;found=1;}
        else if (!strcasecmp(tok,"dm")) {mask|=(7u<<2);found=1;}
        else for (unsigned i=0;i<CMDIS_OPT_FAMILY_COUNT;++i) if(!strcasecmp(tok,cmdis_opt_family_names[i])) {
            mask|=1u<<i;found=1;break;
        }
        if(!found) { fprintf(stderr,"CODIX: unknown optimizer model family: %s\n",tok);free(copy);exit(EXIT_FAILURE); }
    }
    free(copy);
    if(!mask) die("optimizer model list cannot be empty");
    return mask;
}
static void print_models_info(void) { puts("CM: finite-context models.\nTCM: substitution-tolerant context models.\nDM1/DM2/DM3: recurrence distances of words of length 1, 2 and 3."); }
static void parse_segment(Params *p, const char *s) {
    uint64_t k = 0;
    double t = 0.0;
    char tail;
    if (sscanf(s, "%" SCNu64 ":%lf%c", &k, &t, &tail) != 2)
        die("invalid --segment; expected K:T");
    if (k == 0u) die("analysis minimum length K must be >= 1");
    if (!(t >= 0.0) || !isfinite(t)) die("analysis threshold T must be finite and >= 0");
    p->segment = 1;
    p->analysis_min = k;
    p->analysis_threshold = t;
}

static void parse_range(Params *p, const char *s) {
    uint64_t start = 0, end = 0;
    char tail;
    if (sscanf(s, "%" SCNu64 ":%" SCNu64 "%c", &start, &end, &tail) != 2)
        die("invalid --range; expected START:END");
    if (end <= start) die("range END must be greater than START");
    p->range_enabled = 1;
    p->range_start = start;
    p->range_end = end;
}

static void parse_zoom(Params *p, const char *s) {
    uint64_t start = 0, end = 0;
    char tail;
    if (sscanf(s, "%" SCNu64 ":%" SCNu64 "%c", &start, &end, &tail) != 2)
        die("invalid --zoom; expected START:END");
    if (end <= start) die("zoom END must be greater than START");
    p->zoom_enabled = 1;
    p->zoom_start = start;
    p->zoom_end = end;
}

static char *default_out_compress(const char *in) {
    size_t n=strlen(in); char *o=xmalloc(n+4); memcpy(o,in,n); memcpy(o+n,".cd",4); return o;
}
static char *info_out_name(const char *out) {
    size_t n=strlen(out); char *o=xmalloc(n+6); memcpy(o,out,n); memcpy(o+n,".info",6); return o;
}
static char *default_out_decompress(const char *in) {
    size_t n=strlen(in);
    if (n>3 && strcmp(in+n-3,".cd")==0) { char *o=xmalloc(n-2); memcpy(o,in,n-3); o[n-3]=0; return o; }
    char *o=xmalloc(n+5); memcpy(o,in,n); memcpy(o+n,".out",5); return o;
}

static void parse_args(Params *p, int argc, char **argv) {
    memset(p,0,sizeof *p);
    p->profile_window=1000u;
    p->lr_end=0.005; p->lr_decay_bases=50000000u; p->lr_mode=LR_CONSTANT;
    p->lr=CMDIS_DEFAULT_LR; p->hs=CMDIS_DEFAULT_HS; p->hs2=CMDIS_DEFAULT_HS2; p->nn_mode=NN_SOFTMAX; p->nn_features=NN_FULL;
    p->ram_budget_mb = CMDIS_DEFAULT_RAM_BUDGET_MB;
    p->hash_cache_mb=CMDIS_HASH_CACHE_MB_DEFAULT;
    p->hash_cache_ways=CMDIS_HASH_CACHE_WAYS_DEFAULT;
    p->time_weight = CMDIS_DEFAULT_TIME_WEIGHT;
    p->sample_bytes = CMDIS_DEFAULT_SAMPLE_BYTES;
    p->opt_eval_timeout = 120.0;
    p->opt_final_timeout = 900.0;
    p->optimize_effort = CMDIS_DEFAULT_OPT_EFFORT;
    {
        long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
        if (ncpu < 1) ncpu = 1;
        if (ncpu > 4) ncpu = 4;
        p->threads = (uint32_t)ncpu;
    }
    set_level(p,CMDIS_DEFAULT_LEVEL);
    for (int i=1;i<argc;++i) {
        const char *a=argv[i];
        if (!strcmp(a,"-h")||!strcmp(a,"--help")) { print_help(); exit(0); }
        else if (!strcmp(a,"-L")||!strcmp(a,"--show-levels")||!strcmp(a,"--levels")) { print_levels(); exit(0); }
        else if (!strcmp(a,"--models-info")) {print_models_info();exit(0);}
        else if (!strcmp(a,"-v")||!strcmp(a,"--verbose")) p->verbose=1;
        else if (!strcmp(a,"-d")||!strcmp(a,"--decompress")) p->decompress=1;
        else if (!strcmp(a,"-f")||!strcmp(a,"--force")) p->force=1;
        else if (!strcmp(a,"-I")||!strcmp(a,"--info")) p->info=1;
        else if (!strcmp(a,"--estimate")) p->estimate=1;
        else if (!strcmp(a,"--estimate-machine")) { p->estimate=1; p->estimate_machine=1; }
        else if (!strcmp(a,"--optimize")) p->optimize=1;
        else if (!strcmp(a,"-ref") || !strcmp(a,"--reference")) {if(++i>=argc)die("missing --reference FILE[,FILE..]");p->reference_arg=argv[i];}
        else if (!strncmp(a,"--reference=",12))p->reference_arg=a+12;
        else if (!strncmp(a,"-ref=",5))p->reference_arg=a+5;
        else if (!strcmp(a,"--relative-only"))p->relative_only=1;
        else if (!strcmp(a,"--best")) {if(p->inteligent_choice==2)die("--best and --balanced are mutually exclusive");p->inteligent_choice=1;}
        else if (!strcmp(a,"--balanced")) {if(p->inteligent_choice==1)die("--best and --balanced are mutually exclusive");p->inteligent_choice=2;}
        else if (!strcmp(a,"--inteligent")) {if(++i>=argc)die("missing --inteligent FILE");p->inteligent_file=argv[i];}
        else if (!strncmp(a,"--inteligent=",12)) p->inteligent_file=a+12;
        else if (!strcmp(a,"--optimize-only") || !strncmp(a,"--optimize-only=",16)) {
            const char *v;
            if(!strcmp(a,"--optimize-only")) {if(++i>=argc) die("missing --optimize-only LIST");v=argv[i];}
            else v=a+16;
            uint32_t mask=parse_opt_family_list(v);
            p->optimize_families=(p->optimize_filter_set?p->optimize_families:CMDIS_OPT_ALL_FAMILIES)&mask;
            p->optimize_filter_set=1;
        }
        else if (!strcmp(a,"--optimize-exclude") || !strncmp(a,"--optimize-exclude=",19)) {
            const char *v;
            if(!strcmp(a,"--optimize-exclude")) {if(++i>=argc) die("missing --optimize-exclude LIST");v=argv[i];}
            else v=a+19;
            uint32_t mask=parse_opt_family_list(v);
            p->optimize_families=(p->optimize_filter_set?p->optimize_families:CMDIS_OPT_ALL_FAMILIES)&~mask;
            p->optimize_filter_set=1;
        }
        else if (!strcmp(a,"--optimize-threads")) {
            if (++i>=argc) die("missing --optimize-threads N");
            unsigned long v = strtoul(argv[i],0,10);
            if (!v || v > 256u) die("--threads must be 1..256");
            p->threads=(uint32_t)v;
        }
        else if (!strcmp(a,"--optimize-effort")) {
            if (++i>=argc) die("missing --optimize-effort N");
            unsigned long v = strtoul(argv[i],0,10);
            if (!v || v > CMDIS_MAX_OPT_EFFORT) die("--optimize-effort must be 1..9");
            p->optimize_effort=(uint32_t)v;
        }
        else if (!strcmp(a,"--hash-cache-mb") || !strncmp(a,"--hash-cache-mb=",16)) {
            const char *v;
            if(!strcmp(a,"--hash-cache-mb")){if(++i>=argc)die("missing --hash-cache-mb MB");v=argv[i];}
            else v=a+16;
            char *end=NULL; unsigned long long mb=strtoull(v,&end,10);
            if(!v[0]||*end||mb<1||mb>1048576u)die("--hash-cache-mb must be 1..1048576 MiB");
            p->hash_cache_mb=(uint32_t)mb;
        }
        else if (!strcmp(a,"--hash-cache-ways") || !strncmp(a,"--hash-cache-ways=",18)) {
            const char *v;
            if(!strcmp(a,"--hash-cache-ways")){if(++i>=argc)die("missing --hash-cache-ways N");v=argv[i];}
            else v=a+18;
            if(!strcmp(v,"1"))p->hash_cache_ways=1;
            else if(!strcmp(v,"2"))p->hash_cache_ways=2;
            else if(!strcmp(v,"4"))p->hash_cache_ways=4;
            else if(!strcmp(v,"8"))p->hash_cache_ways=8;
            else die("--hash-cache-ways must be 1, 2, 4, or 8");
        }
        else if (!strcmp(a,"--optimize-worker-ram-mb")) {
            if (++i>=argc) die("missing --optimize-worker-ram-mb MiB");
            char *end=NULL; p->opt_worker_ram_mb=strtod(argv[i],&end);
            if(end==argv[i]||*end||!isfinite(p->opt_worker_ram_mb)||p->opt_worker_ram_mb<=0.0)
                die("--optimize-worker-ram-mb must be finite and positive");
        }
        else if (!strcmp(a,"--optimize-ram-budget")) {
            if (++i>=argc) die("missing --optimize-ram-budget MB");
            p->ram_budget_mb=strtod(argv[i],0);
            if (!(p->ram_budget_mb > 0.0) || !isfinite(p->ram_budget_mb)) die("--ram-budget must be finite and > 0");
        }
        else if (!strcmp(a,"--optimize-time-weight")) {
            if (++i>=argc) die("missing --optimize-time-weight X");
            p->time_weight=strtod(argv[i],0);
            if (p->time_weight < 0.0 || !isfinite(p->time_weight)) die("--time-weight must be finite and >= 0");
        }
        else if (!strcmp(a,"--optimize-eval-timeout")) {
            if(++i>=argc)die("missing --optimize-eval-timeout S");
            char *end; p->opt_eval_timeout=strtod(argv[i],&end);
            if(end==argv[i]||*end||!isfinite(p->opt_eval_timeout)||p->opt_eval_timeout<=0)die("--optimize-eval-timeout must be finite and positive");
        }
        else if (!strcmp(a,"--optimize-final-timeout")) {
            if(++i>=argc)die("missing --optimize-final-timeout S");
            char *end; p->opt_final_timeout=strtod(argv[i],&end);
            if(end==argv[i]||*end||!isfinite(p->opt_final_timeout)||p->opt_final_timeout<=0)die("--optimize-final-timeout must be finite and positive");
        }
        else if (!strcmp(a,"--optimize-sample-bytes")) {
            if (++i>=argc) die("missing --optimize-sample-bytes N");
            p->sample_bytes=strtoull(argv[i],0,10);
            if (p->sample_bytes < 2048u) die("--sample-bytes must be >= 2048");
        }
        else if (!strcmp(a,"--dm-specialists")) {
            if(++i>=argc)die("missing --dm-specialists MASK");
            char *end=NULL;errno=0;unsigned long m=strtoul(argv[i],&end,10);
            if(errno||end==argv[i]||*end||m<1||m>7)die("--dm-specialists requires 1..7");
            p->dm_specialists=(uint8_t)m;
        }
        else if (!strcmp(a,"-A")||!strcmp(a,"--analysis")) p->analysis=1;
        else if (!strcmp(a,"--profile")) {if(++i>=argc)die("missing --profile FILE");p->profile_path=argv[i];p->analysis=1;}
        else if (!strcmp(a,"--profile-window")) {
            if(++i>=argc)die("missing --profile-window N");
            char *end=NULL;errno=0;unsigned long long n=strtoull(argv[i],&end,10);
            if(errno||end==argv[i]||*end||!n||argv[i][0]=='-')die("invalid profile window");
            p->profile_window=(uint64_t)n;
        }
        else if (!strcmp(a,"--segment")) {if(++i>=argc) die("missing --segment K:T");parse_segment(p,argv[i]);}
        else if (!strncmp(a,"--segment=",10)) parse_segment(p,a+10);
        else if (!strcmp(a,"--min-LR")||!strcmp(a,"--min-lr")) p->min_lr=1;
        else if (!strcmp(a,"--range")||!strcmp(a,"--part")) { if(++i>=argc) die("missing --range START:END"); parse_range(p,argv[i]); }
        else if (!strncmp(a,"--range=",8)) parse_range(p,a+8);
        else if (!strncmp(a,"--part=",7)) parse_range(p,a+7);
        else if (!strcmp(a,"--zoom")) { if(++i>=argc) die("missing --zoom START:END"); parse_zoom(p,argv[i]); }
        else if (!strncmp(a,"--zoom=",7)) parse_zoom(p,a+7);
        else if (!strcmp(a,"-i")||!strcmp(a,"--input")) { if(++i>=argc) die("missing input"); p->input=argv[i]; }
        else if (!strcmp(a,"-o")||!strcmp(a,"--output")) { if(++i>=argc) die("missing output"); p->output=argv[i]; }
        else if (!strcmp(a,"-l")||!strcmp(a,"--level")) { if(++i>=argc) die("missing level"); if(!p->custom_models) set_level(p,(uint32_t)strtoul(argv[i],0,10)); }
        else if (!strcmp(a,"-lr")||!strcmp(a,"--learning-rate")) { if(++i>=argc) die("missing learning rate"); p->lr=strtod(argv[i],0); if(p->lr<0.0) die("learning rate must be >= 0"); }
        else if (!strcmp(a,"--lr-mode")) {
            if(++i>=argc)die("missing --lr-mode constant|exponential|adaptive");
            if(!strcmp(argv[i],"constant"))p->lr_mode=LR_CONSTANT;
            else if(!strcmp(argv[i],"exponential"))p->lr_mode=LR_EXPONENTIAL;
            else if(!strcmp(argv[i],"adaptive"))p->lr_mode=LR_ADAPTIVE;
            else die("invalid --lr-mode");
        }
        else if (!strcmp(a,"--lr-end")) {
            if(++i>=argc)die("missing --lr-end X");
            char *end=NULL;p->lr_end=strtod(argv[i],&end);
            if(end==argv[i]||*end||!isfinite(p->lr_end)||p->lr_end<=0.0)
                die("--lr-end must be finite and > 0");
        }
        else if (!strcmp(a,"--lr-decay-bases")) {
            if(++i>=argc)die("missing --lr-decay-bases N");
            char *end=NULL;errno=0;unsigned long long n=strtoull(argv[i],&end,10);
            if(errno||end==argv[i]||*end||!n)die("--lr-decay-bases must be positive integer");
            p->lr_decay_bases=(uint64_t)n;
        }
        else if (!strcmp(a,"--nn-mode")) {
            if(++i>=argc)die("missing --nn-mode legacy|softmax|residual|bayes");
            const char *v=argv[i];
            if(!strcmp(v,"legacy"))p->nn_mode=NN_LEGACY;
            else if(!strcmp(v,"softmax"))p->nn_mode=NN_SOFTMAX;
            else if(!strcmp(v,"residual"))p->nn_mode=NN_RESIDUAL;
            else if(!strcmp(v,"bayes"))p->nn_mode=NN_BAYES;
            else die("invalid --nn-mode");
        }
        else if (!strcmp(a,"--nn-report")) {
            if(++i>=argc)die("missing --nn-report N");
            char *end=NULL;errno=0;
            unsigned long long n=strtoull(argv[i],&end,10);
            if(errno||!end||*end||n==0)die("--nn-report requires a positive byte interval");
            p->nn_report_bytes=(uint64_t)n;
        }
        else if (!strcmp(a,"--nn-features")) {
            if(++i>=argc)die("missing --nn-features full|compact");
            if(!strcmp(argv[i],"full"))p->nn_features=NN_FULL;
            else if(!strcmp(argv[i],"compact"))p->nn_features=NN_COMPACT;
            else die("invalid --nn-features");
        }
        else if (!strcmp(a,"-hs")||!strcmp(a,"--hidden-size")) { if(++i>=argc) die("missing hidden size"); p->hs=(uint32_t)strtoul(argv[i],0,10); if(!p->hs) die("hidden size must be >= 1"); }
        else if (!strcmp(a,"-hs2")||!strcmp(a,"--hidden-size2")) {
            if(++i>=argc)die("missing second hidden size");
            char *end=NULL;errno=0;unsigned long n=strtoul(argv[i],&end,10);
            if(errno||!end||*end||n>CMDIS_MAX_HS2)die("second hidden size must be 0..512");
            p->hs2=(uint32_t)n;
        }
        else if (!strcmp(a,"-cm")||!strcmp(a,"--context-model")) { if(++i>=argc) die("missing -cm value"); parse_cm(p,argv[i]); }
        else if (!strcmp(a,"-tcm")||!strcmp(a,"--tolerant-context-model")) { if(++i>=argc) die("missing -tcm value"); parse_tcm(p,argv[i]); }

        else if (!strcmp(a,"-dm")||!strcmp(a,"-dm1")||!strcmp(a,"--distance-model")||!strcmp(a,"--distance-model1")) { if(++i>=argc) die("missing -dm1 value"); parse_dm(p,argv[i],1u); }
        else if (!strcmp(a,"-dm2")||!strcmp(a,"--distance-model2")) { if(++i>=argc) die("missing -dm2 value"); parse_dm(p,argv[i],2u); }
        else if (!strcmp(a,"-dm3")||!strcmp(a,"--distance-model3")) { if(++i>=argc) die("missing -dm3 value"); parse_dm(p,argv[i],3u); }

        else if (a[0]=='-') { fprintf(stderr,"CODIX: unknown option: %s\n",a); exit(1); }
        else if (!p->input) p->input=a;
        else die("multiple input files are not supported");
    }
    if(p->dm_specialists && (p->decompress || p->optimize || p->inteligent_file))
        die("--dm-specialists is for explicit compression/estimation; the decoder reads it from the archive");
    if(p->dm_specialists && !p->ndm)die("--dm-specialists requires at least one distance model");
    if(p->relative_only && !p->reference_arg)die("--relative-only requires --reference/-ref");
    if(p->reference_arg && (!*p->reference_arg || strchr(p->reference_arg,'\t') || strchr(p->reference_arg,'\n')))die("invalid --reference list");
    if(p->decompress && p->inteligent_file) die("--inteligent is only used for compression or optimization");
    if(!isfinite(p->lr)||p->lr<0.0)die("learning rate must be finite and >= 0");
    if(p->lr_mode!=LR_CONSTANT && (!(p->lr>0.0) || !(p->lr_end>0.0) || p->lr_end>p->lr || !p->lr_decay_bases))
        die("dynamic LR requires 0 < --lr-end <= -lr and --lr-decay-bases > 0");
    if(p->nn_mode==NN_LEGACY && p->nn_features!=NN_FULL)die("compact features require softmax, residual, or bayes NN mode");
    if(p->inteligent_choice && !p->inteligent_file) die("--best/--balanced require --inteligent FILE");
    if(p->inteligent_file && (p->range_enabled || p->analysis || p->estimate)) die("--inteligent requires full-file compression or --optimize");
    if (p->segment && !p->analysis) die("--segment requires --analysis");
    if(p->optimize_filter_set && !p->optimize) die("--optimize-only/--optimize-exclude require --optimize");
    if(p->optimize_filter_set && !p->optimize_families) die("optimizer selection excludes all model families");
    if(!p->optimize_filter_set) p->optimize_families=CMDIS_OPT_ALL_FAMILIES;
    if (!p->input) die("no input file; use -i FILE");
    if (p->estimate && p->optimize) die("--estimate and --optimize are mutually exclusive");
    if (p->decompress && (p->estimate || p->optimize)) die("--estimate/--optimize are compression-side modes only");
    if ((p->estimate || p->optimize) && p->info) die("--info cannot be combined with --estimate/--optimize");
    if ((p->estimate || p->optimize) && (p->analysis || p->min_lr || p->zoom_enabled))
        die("--analysis/--min-LR/--zoom cannot be combined with --estimate/--optimize");
    if (p->optimize && p->range_enabled) die("--optimize does not accept --range; it builds distributed samples internally");
    if (p->decompress && p->info) die("--info is available only during compression");
    if (p->decompress && p->analysis) die("--analysis is available only during compression");
    if (p->decompress && p->min_lr) die("--min-LR is available only during analysis/compression mode");
    if (p->decompress && p->zoom_enabled) die("--zoom is available only during compression");
    if (p->zoom_enabled && !p->analysis) die("--zoom requires --analysis");
    if (p->min_lr && !p->analysis) die("--min-LR requires --analysis");
    if (p->min_lr && p->info) die("--info cannot be combined with --min-LR");
    if (p->decompress && p->range_enabled) die("--range/--part is available only during compression");
    if (!p->decompress && !p->optimize && p->ncm+p->ntcm+p->ndm==0) die("at least one model is required");
}

/* Persistent per-input CRC32 configuration cache. This is independent of the
   CMDIS stream checksum, which remains the legacy FNV-1a for compatibility. */
static uint32_t cmdis_crc32_file(const char *path) {
    FILE *f=fopen(path,"rb"); if(!f)die_errno("open CRC32 input");
    uint32_t crc=UINT32_MAX; unsigned char buf[65536]; size_t n;
    while((n=fread(buf,1,sizeof buf,f))!=0) for(size_t i=0;i<n;++i) {
        crc ^= buf[i];
        for(unsigned j=0;j<8;++j) crc=(crc>>1) ^ (0xEDB88320u & (0u-(crc&1u)));
    }
    if(ferror(f))die_errno("read CRC32 input");
    fclose(f);
    return ~crc;
}
/* On-disk cache formats (tab separated):
     legacy: CRC32 bpb params
     current: CRC32 bpb params best|balanced
   Duplicate checksums are legal. Lookups ALWAYS take the FIRST matching row
   of the requested variant (or the first CRC match without a selector).
   A legacy three-column row is interpreted as 'best'. Unknown variants are
   retained unmodified; unqualified lookup can select them as the first row. */
static int cmdis_cache_parse_line(char *line,const char *key,double *bpb,
                               char **params,const char **kind,const char **refhash,const char **mode){
    char *a=strchr(line,'\t');
    if(!a || (size_t)(a-line)!=8u || strncmp(line,key,8))return 0;
    *a++=0;
    char *b=strchr(a,'\t');if(!b)return 0;
    *b++=0;
    char *end=NULL;double v=strtod(a,&end);
    if(end==a||*end||!isfinite(v)||v<0)return 0;
    b[strcspn(b,"\r\n")]=0;
    char *c=strchr(b,'\t');
    if(c)*c++=0;
    if(!*b)return 0;
    *kind="best";*refhash="no-ref";*mode="adaptive";
    if(c){
        char *d=strchr(c,'\t');if(d)*d++=0;
        if(!*c)return 0;
        *kind=c;
        if(d){
            char *e=strchr(d,'\t');if(e)*e++=0;
            if(!*d)return 0;
            *refhash=d;
            if(e){
                if(strcmp(e,"adaptive")&&strcmp(e,"relative-only"))return 0;
                *mode=e;
            }
        }
    }
    *bpb=v;*params=b;
    return 1;
}
static char *cmdis_cache_lookup(const char *path,uint32_t crc,int choice,const char *refhash,
                             const char *mode,double *bpb,int *mismatch){
    FILE *f=fopen(path,"r");if(!f){if(errno==ENOENT)return NULL;die_errno("open intelligent cache");}
    char *line=NULL,*found=NULL,*fallback=NULL;size_t cap=0;ssize_t n;char key[16];
    snprintf(key,sizeof key,"%08"PRIX32,crc);
    *mismatch=0;
    while((n=getline(&line,&cap,f))>=0){
        double v;char *params;const char *kind,*rh,*rowmode;
        if(!cmdis_cache_parse_line(line,key,&v,&params,&kind,&rh,&rowmode))continue;
        if((choice==1&&strcmp(kind,"best"))||(choice==2&&strcmp(kind,"balanced")))continue;
        if(!strcmp(refhash,rh)&&!strcmp(mode,rowmode)){
            found=strdup(params);if(!found)die_errno("strdup cache parameters");
            *bpb=v;break;
        }
        if(!fallback){fallback=strdup(params);if(!fallback)die_errno("strdup cache parameters");*bpb=v;}
    }
    free(line);fclose(f);
    if(!found&&fallback){found=fallback;fallback=NULL;*mismatch=1;}
    free(fallback);return found;
}
/* Preserve distinct (input CRC32, reference hash, best/balanced) rows.
   Five-column records coexist with historic 3/4-column no-ref entries. */
static int cmdis_cache_update(const char *path,uint32_t crc,double bpb,
                           const char *params,const char *variant,const char *refhash,const char *mode){
    if(!path||!isfinite(bpb)||!params||!*params||
       (strcmp(variant,"best")&&strcmp(variant,"balanced")))return 0;
    size_t plen=strlen(path);char *lock=xmalloc(plen+6);sprintf(lock,"%s.lock",path);
    int lfd=open(lock,O_CREAT|O_RDWR,0666);free(lock);if(lfd<0)die_errno("open intelligent cache lock");
    if(flock(lfd,LOCK_EX))die_errno("lock intelligent cache");
    char *tmp=xmalloc(plen+16);sprintf(tmp,"%s.tmpXXXXXX",path);
    int tfd=mkstemp(tmp);if(tfd<0)die_errno("create intelligent cache temp");
    FILE *dst=fdopen(tfd,"w");if(!dst)die_errno("fdopen cache temp");
    FILE *src=fopen(path,"r");char *line=NULL;size_t cap=0;
    int updated=0;char key[16];snprintf(key,sizeof key,"%08"PRIX32,crc);
    if(src){while(getline(&line,&cap,src)>=0){
        char *copy=strdup(line);if(!copy)die_errno("strdup cache row");
        double old=0;char *old_params=NULL;const char *old_kind=NULL,*old_ref=NULL,*old_mode=NULL;
        int match=cmdis_cache_parse_line(copy,key,&old,&old_params,&old_kind,&old_ref,&old_mode)&&
                  !strcmp(old_kind,variant)&&!strcmp(old_ref,refhash)&&!strcmp(old_mode,mode);
        if(!updated&&match){
            fprintf(dst,"%08"PRIX32"\t%.12f\t%s\t%s\t%s\t%s\n",crc,bpb,params,variant,refhash,mode);
            updated=1;
        }else fputs(line,dst);
        free(copy);
    }fclose(src);}else if(errno!=ENOENT)die_errno("read existing intelligent cache");
    free(line);
    if(!updated)fprintf(dst,"%08"PRIX32"\t%.12f\t%s\t%s\t%s\t%s\n",crc,bpb,params,variant,refhash,mode);
    if(fflush(dst)!=0||fsync(tfd)!=0)die_errno("flush intelligent cache");
    if(fclose(dst)!=0)die_errno("close intelligent cache");
    if(rename(tmp,path)!=0)die_errno("rename intelligent cache");
    free(tmp);flock(lfd,LOCK_UN);close(lfd);
    return 1;
}
/* Reuse only the saved model flags, never executable, input, output or force flags.
   In particular this keeps a saved optimization command from executing arbitrary
   switches or overriding the user's selected output. */
static void cmdis_cache_apply(Params *p,const char *params){
    char *copy=strdup(params);if(!copy)die_errno("strdup cache params");
    char *args[1024];int n=1;args[0]=(char *)"CMDIS";
    char *save=NULL,*tok=strtok_r(copy," \t",&save);
    while(tok){
        if(n>=1015)die("too many cached model arguments");
        if(strcmp(tok,"-lr") && strcmp(tok,"-hs") && strcmp(tok,"-hs2") &&
           strcmp(tok,"--nn-mode") && strcmp(tok,"--nn-features") &&
           strcmp(tok,"--lr-mode") && strcmp(tok,"--lr-end") && strcmp(tok,"--lr-decay-bases") && strcmp(tok,"-cm") &&
           strcmp(tok,"-tcm") &&
           strcmp(tok,"-dm1") && strcmp(tok,"-dm2") && strcmp(tok,"-dm3") &&
           strcmp(tok,"--hash-cache-mb") && strcmp(tok,"--hash-cache-ways"))die("unsafe option in intelligent cache");
        args[n++]=tok;tok=strtok_r(NULL," \t",&save);
        if(!tok)die("incomplete intelligent cache model option");
        args[n++]=tok;tok=strtok_r(NULL," \t",&save);
    }
    if(n==1)die("empty intelligent cache parameters");
    const char *input=p->input,*output=p->output,*cache=p->inteligent_file;
    const char *reference_arg=p->reference_arg;
    int relative_only=p->relative_only;
    int force=p->force,verbose=p->verbose;
    args[n++]=(char *)"-i";args[n++]=(char *)input;
    Params replacement;parse_args(&replacement,n,args);
    replacement.output=output;replacement.inteligent_file=cache;
    replacement.reference_arg=reference_arg;replacement.relative_only=relative_only;
    replacement.force=force;replacement.verbose=verbose;
    *p=replacement;
    free(copy);
}

/* ------------------------------------------------------------------------- */
/* Model initialization */

static uint32_t total_submodels(const Params *p) {
    uint32_t n=p->ncm + p->ntcm + p->ndm;
    if (p->legacy_shared_tcm)
        for(uint32_t i=0;i<p->ncm;++i) if(p->cm[i].edits) ++n;
    return n;
}

static const char *analysis_family_color(unsigned family){static const char *const colors[]={"\033[36m","\033[96m","\033[33m","\033[93m","\033[95m","\033[1;37m"};return family<CMDIS_AF_COUNT?colors[family]:"";}
static void analysis_row_name(const AnalysisState *a, unsigned row, char *buf, size_t n) {
    unsigned family = a->row_family[row];
    unsigned number = a->row_number[row];
    switch (family) {
        case CMDIS_AF_CM:  snprintf(buf, n, "CM%u", number); break;
        case CMDIS_AF_TCM: snprintf(buf, n, "TCM%u", number); break;

        case CMDIS_AF_DM1: snprintf(buf, n, "DM1"); break;
        case CMDIS_AF_DM2: snprintf(buf, n, "DM2"); break;
        case CMDIS_AF_DM3: snprintf(buf, n, "DM3"); break;

        case CMDIS_AF_ALL: snprintf(buf, n, "ALL"); break;
        default: snprintf(buf, n, "?"); break;
    }
}

static unsigned analysis_add_row(AnalysisState *a, unsigned family, unsigned number) {
    if (a->nrows >= CMDIS_ANALYSIS_MAX_ROWS) die("too many analysis rows");
    unsigned row = a->nrows++;
    a->row_family[row] = (uint8_t)family;
    a->row_number[row] = (uint16_t)number;
    a->track[row].present = 1;
    a->track[row].run_min = HUGE_VAL;
    return row;
}

static void analysis_track_close(AnalysisState *a, unsigned c, uint64_t end_exclusive) {
    AnalysisTrack *t = &a->track[c];
    if (t->run_len >= a->min_len) {
        if (t->nregions == t->cap) {
            size_t nc = t->cap ? t->cap * 2u : 16u;
            if (nc < t->cap || nc > SIZE_MAX / sizeof(AnalysisRegion))
                die("analysis region list too large");
            t->regions = xrealloc(t->regions, nc * sizeof(AnalysisRegion));
            t->cap = nc;
        }
        AnalysisRegion *r = &t->regions[t->nregions++];
        r->start = t->run_start;
        r->end = end_exclusive - 1u;
        r->sum_bits = t->run_sum;
        r->min_bits = t->run_min;
        t->covered += t->run_len;
        t->covered_sum += t->run_sum;
    }
    t->run_len = 0;
    t->run_sum = 0.0;
    t->run_min = HUGE_VAL;
}

static void analysis_init(AnalysisState *a, const Params *p, uint32_t nsub) {
    memset(a, 0, sizeof *a);
    if (!p->analysis) return;
    a->enabled = 1;
    a->segment = p->segment;
    a->color = isatty(STDERR_FILENO) && getenv("NO_COLOR") == NULL;
    a->min_lr = p->min_lr;
    a->min_len = p->analysis_min;
    a->threshold = p->analysis_threshold;
    a->probability_cutoff = exp2(-p->analysis_threshold);
    a->nsub = nsub;
    a->total_symbols = p->original_size;
    a->coordinate_offset = p->range_enabled ? p->range_start : 0u;
    a->zoom_enabled = p->zoom_enabled;
    a->zoom_start = p->zoom_start;
    a->zoom_end = p->zoom_end;
    a->subrow = xmalloc(nsub ? nsub : 1u);

    unsigned cm_base = a->nrows;
    for (uint32_t i = 0; i < p->ncm; ++i) analysis_add_row(a, CMDIS_AF_CM, i + 1u);

    uint32_t legacy_tcm_count = 0u;
    if (p->legacy_shared_tcm)
        for (uint32_t i = 0; i < p->ncm; ++i) if (p->cm[i].edits) legacy_tcm_count++;
    unsigned tcm_base = a->nrows;
    for (uint32_t i = 0; i < legacy_tcm_count + p->ntcm; ++i)
        analysis_add_row(a, CMDIS_AF_TCM, i + 1u);

    unsigned dm_row[4] = { UINT_MAX, UINT_MAX, UINT_MAX, UINT_MAX };
    for (uint32_t i = 0; i < p->ndm; ++i) {
        uint32_t o = p->dm[i].order;
        if (dm_row[o] == UINT_MAX)
            dm_row[o] = analysis_add_row(a,
                o == 1u ? CMDIS_AF_DM1 : (o == 2u ? CMDIS_AF_DM2 : CMDIS_AF_DM3), 0u);
    }

    a->all_row = analysis_add_row(a, CMDIS_AF_ALL, 0u);

    uint32_t k = 0u, legacy_tcm_idx = 0u;
    for (uint32_t i = 0; i < p->ncm; ++i) {
        a->subrow[k++] = (uint8_t)(cm_base + i);
        if (p->legacy_shared_tcm && p->cm[i].edits)
            a->subrow[k++] = (uint8_t)(tcm_base + legacy_tcm_idx++);
    }
    for (uint32_t i = 0; i < p->ntcm; ++i)
        a->subrow[k++] = (uint8_t)(tcm_base + legacy_tcm_count + i);
    for (uint32_t i = 0; i < p->ndm; ++i)
        a->subrow[k++] = (uint8_t)dm_row[p->dm[i].order];
    if (k != nsub) die("internal analysis submodel mapping mismatch");
    if(p->profile_path){
        if(same_file(p->profile_path,p->input)||same_file(p->profile_path,p->output))
            die("profile must be different from input and archive");
        if(!p->force && file_exists(p->profile_path))die("profile exists; use -f to overwrite");
        a->profile_out=fopen(p->profile_path,p->force?"w":"wx");
        if(!a->profile_out)die_errno("open profile");
        setvbuf(a->profile_out,NULL,_IOFBF,CMDIS_IO_BUFSIZE);
        a->profile_window=p->profile_window;
        if(fprintf(a->profile_out,"start\tend")<0)die_errno("write profile");
        for(unsigned r=0;r<a->nrows;++r){char name[24];analysis_row_name(a,r,name,sizeof name);if(fprintf(a->profile_out,"\t%s",name)<0)die_errno("write profile");}
        if(fputc('\n',a->profile_out)==EOF)die_errno("write profile");
    }
}

static void analysis_compute_bits(const AnalysisState *a, const PModel *mods,
                                  const Mixer *mx, const PModel *mixed,
                                  uint8_t sym, float out[CMDIS_ANALYSIS_MAX_ROWS]) {
    for (unsigned r = 0; r < a->nrows; ++r) out[r] = NAN;
    double num[CMDIS_ANALYSIS_MAX_ROWS] = {0};
    double den[CMDIS_ANALYSIS_MAX_ROWS] = {0};
    for (uint32_t i = 0; i < a->nsub; ++i) {
        unsigned r = a->subrow[i];
        double w = mx->w[i];
        if (!(w > 0.0)) w = 1e-300;
        double pr = (double)mods[i].f[sym] / (double)mods[i].total;
        num[r] += w * pr;
        den[r] += w;
    }
    for (unsigned r = 0; r < a->nrows; ++r) {
        if (r == a->all_row || den[r] <= 0.0) continue;
        double pr = num[r] / den[r];
        if (pr < 1e-300) pr = 1e-300;
        out[r] = (float)(-log2(pr));
    }
    if (mixed && mixed->total && mixed->f[sym]) {
        double pr = (double)mixed->f[sym] / (double)mixed->total;
        if (pr < 1e-300) pr = 1e-300;
        out[a->all_row] = (float)(-log2(pr));
    }
}

static void profile_flush(AnalysisState *a) {
    if(!a->profile_out||!a->profile_count)return;
    uint64_t start=a->coordinate_offset+a->profile_start;
    if(fprintf(a->profile_out,"%"PRIu64"\t%"PRIu64,start,start+a->profile_count)<0)die_errno("write profile");
    for(unsigned r=0;r<a->nrows;++r){
        if(a->profile_valid[r]){if(fprintf(a->profile_out,"\t%.9g",a->profile_sum[r]/(double)a->profile_valid[r])<0)die_errno("write profile");}
        else if(fputs("\tNA",a->profile_out)==EOF)die_errno("write profile");
    }
    if(fputc('\n',a->profile_out)==EOF)die_errno("write profile");
    memset(a->profile_sum,0,sizeof a->profile_sum);memset(a->profile_valid,0,sizeof a->profile_valid);a->profile_count=0;
}

static void analysis_observe_bits(AnalysisState *a, const float in[CMDIS_ANALYSIS_MAX_ROWS], uint64_t pos) {
    if (!a->enabled) return;
    if(a->profile_out){
        if(!a->profile_count)a->profile_start=pos;
        ++a->profile_count;
        for(unsigned r=0;r<a->nrows;++r)if(isfinite(in[r])){a->profile_sum[r]+=in[r];++a->profile_valid[r];}
        if(a->profile_count==a->profile_window)profile_flush(a);
    }
    for (unsigned c = 0; c < a->nrows; ++c) {
        AnalysisTrack *t = &a->track[c];
        if (!t->present || !isfinite(in[c])) continue;
        double bits = in[c];
        if (a->total_symbols) {
            unsigned col = (unsigned)(((long double)pos * (long double)CMDIS_ANALYSIS_WIDTH) / (long double)a->total_symbols);
            if (col >= CMDIS_ANALYSIS_WIDTH) col = CMDIS_ANALYSIS_WIDTH - 1u;
            a->heat_sum[c][col] += bits;
            a->heat_count[c][col]++;
        }
        if (a->zoom_enabled) {
            uint64_t absolute_pos = a->coordinate_offset + pos;
            if (absolute_pos >= a->zoom_start && absolute_pos < a->zoom_end) {
                uint64_t span = a->zoom_end - a->zoom_start;
                unsigned zcol = (unsigned)(((long double)(absolute_pos - a->zoom_start) * (long double)CMDIS_ANALYSIS_WIDTH) /
                                           (long double)span);
                if (zcol >= CMDIS_ANALYSIS_WIDTH) zcol = CMDIS_ANALYSIS_WIDTH - 1u;
                a->zoom_heat_sum[c][zcol] += bits;
                a->zoom_heat_count[c][zcol]++;
            }
        }
        if (!a->segment) continue;
        if (bits < a->threshold) {
            if (t->run_len == 0u) {
                t->run_start = pos; t->run_sum = 0.0; t->run_min = bits;
            }
            t->run_len++; t->run_sum += bits;
            if (bits < t->run_min) t->run_min = bits;
        } else if (t->run_len) analysis_track_close(a, c, pos);
    }
}

static inline void analysis_observe(AnalysisState *a, const PModel *mods,
                                    const Mixer *mx, const PModel *mixed,
                                    uint8_t sym, uint64_t pos) {
    if (!a->enabled) return;
    float bits[CMDIS_ANALYSIS_MAX_ROWS];
    analysis_compute_bits(a, mods, mx, mixed, sym, bits);
    analysis_observe_bits(a, bits, pos);
}

static const char *analysis_heat_color(unsigned bin) {
    /* Hot (low bit-rate) -> cold (near log2(K)). ANSI 256-colour palette. */
    static const char *const colors[8] = {
        "\033[38;5;196m", /* red */
        "\033[38;5;202m", /* red-orange */
        "\033[38;5;208m", /* orange */
        "\033[38;5;220m", /* yellow */
        "\033[38;5;190m", /* yellow-green */
        "\033[38;5;51m",  /* cyan */
        "\033[38;5;33m",  /* blue */
        "\033[38;5;21m"   /* deep blue */
    };
    return bin < 8u ? colors[bin] : "";
}

static unsigned analysis_heat_bin(double bits, double max_bits) {
    if (!(max_bits > 0.0)) return 0u;
    if (!(bits > 0.0)) return 0u;
    if (bits >= max_bits) return 7u;
    double step = max_bits / 8.0;
    unsigned b = (unsigned)(bits / step);
    return b < 8u ? b : 7u;
}

static void analysis_print_heat_separator(void) {
    fputs("     ", stderr);
    for (unsigned i = 0; i < CMDIS_ANALYSIS_WIDTH + 2u; ++i) fputc('-', stderr);
    fputc('\n', stderr);
}

static void analysis_print_heat_scale_row(const AnalysisState *a, double step,
                                          double max_bits, unsigned first_bin) {
    fputs("            ", stderr);
    for (unsigned j = 0; j < 4u; ++j) {
        unsigned b = first_bin + j;
        double lo = step * b;
        double hi = (b == 7u) ? max_bits : step * (b + 1u);
        char tail[64];
        snprintf(tail, sizeof tail, "=[%.3g,%.3g]", lo, hi);
        if (a->color) fprintf(stderr, "%s%u\033[0m%s", analysis_heat_color(b), b, tail);
        else fprintf(stderr, "%u%s", b, tail);
        if (j + 1u < 4u) fputs("   ", stderr);
    }
    fputc('\n', stderr);
}

static void analysis_print_heatmap_block(const AnalysisState *a,
                                         const double sums[CMDIS_ANALYSIS_MAX_ROWS][CMDIS_ANALYSIS_WIDTH],
                                         const uint64_t counts[CMDIS_ANALYSIS_MAX_ROWS][CMDIS_ANALYSIS_WIDTH],
                                         uint64_t start_pos, uint64_t end_exclusive,
                                         uint32_t alphabet_size, const char *title) {
    enum { WIDTH = CMDIS_ANALYSIS_WIDTH };
    double max_bits = alphabet_size > 1u ? log2((double)alphabet_size) : 0.0;

    fprintf(stderr, "\n%s (%u columns; positions %" PRIu64 " .. %" PRIu64 ")\n",
            title, (unsigned)WIDTH, start_pos, end_exclusive ? end_exclusive - 1u : start_pos);

    {
        char ruler[WIDTH + 1u];
        memset(ruler, ' ', WIDTH);
        ruler[WIDTH] = '\0';
        struct { unsigned pos; const char *label; } marks[] = {
            { 0u, "0%" },
            { WIDTH / 4u - 1u, "25%" },
            { WIDTH / 2u - 1u, "50%" },
            { (3u * WIDTH) / 4u - 1u, "75%" },
            { WIDTH - 4u, "100%" }
        };
        for (unsigned m = 0; m < sizeof marks / sizeof marks[0]; ++m) {
            size_t n = strlen(marks[m].label);
            if (marks[m].pos + n <= WIDTH) memcpy(ruler + marks[m].pos, marks[m].label, n);
        }
        fprintf(stderr, "      %s\n", ruler);
    }

    for (unsigned c = 0; c < a->nrows; ++c) {
        const AnalysisTrack *t = &a->track[c];
        if (!t->present) continue;
        if (c == a->all_row) analysis_print_heat_separator();
        char name[16]; analysis_row_name(a, c, name, sizeof name);
        fprintf(stderr, "%-5s|", name);
        for (unsigned x = 0; x < WIDTH; ++x) {
            if (counts[c][x] == 0u) {
                fputc('.', stderr);
                continue;
            }
            double bits = sums[c][x] / (double)counts[c][x];
            unsigned bin = analysis_heat_bin(bits, max_bits);
            if (a->color) fprintf(stderr, "%s%u\033[0m", analysis_heat_color(bin), bin);
            else fputc((int)('0' + bin), stderr);
        }
        fprintf(stderr, "|\n");
    }
}

static void analysis_print_timeline(const AnalysisState *a, uint64_t total,
                                    uint32_t alphabet_size) {
    double max_bits = alphabet_size > 1u ? log2((double)alphabet_size) : 0.0;
    double step = max_bits / 8.0;
    uint64_t normal_start = a->coordinate_offset;
    uint64_t normal_end = a->coordinate_offset + total;

    analysis_print_heatmap_block(a, a->heat_sum, a->heat_count,
                                 normal_start, normal_end,
                                 alphabet_size, a->min_lr ? "Min-LR bit-rate heatmap" : "Bit-rate heatmap");

    if (a->zoom_enabled) {
        analysis_print_heatmap_block(a, a->zoom_heat_sum, a->zoom_heat_count,
                                     a->zoom_start, a->zoom_end,
                                     alphabet_size, a->min_lr ? "Min-LR zoom bit-rate heatmap" : "Zoom bit-rate heatmap");
    }

    fprintf(stderr, "\nHeat scale: H=log2(K)=%.6g bits/symbol, H/8=%.6g\n",
            max_bits, step);
    if (!(max_bits > 0.0)) {
        if (a->color) fprintf(stderr, "            %s0\033[0m = deterministic alphabet (K=1)\n",
                              analysis_heat_color(0));
        else fprintf(stderr, "            0 = deterministic alphabet (K=1)\n");
    } else {
        analysis_print_heat_scale_row(a, step, max_bits, 0u);
        analysis_print_heat_scale_row(a, step, max_bits, 4u);
        fprintf(stderr, "            hot/red -> cold/blue; values >= H are clipped to bin 7\n");
    }
}

static void analysis_finish_and_print(AnalysisState *a, uint64_t total, uint32_t alphabet_size) {
    if (!a->enabled) return;
    if(a->segment) for (unsigned c = 0; c < a->nrows; ++c)
        if (a->track[c].run_len) analysis_track_close(a, c, total);

    if(a->segment)
        fprintf(stderr, "\nAnalysis + segmentation: minimum=%" PRIu64 " symbols, threshold < %.6g bits/symbol\n", a->min_len, a->threshold);
    else fprintf(stderr,"\nAnalysis: ASCII bit-rate heatmap (segmentation disabled)\n");
    fprintf(stderr, "CM/TCM rows are individual models; DM instances of the same order are adaptive-weighted within their row.\n");
    fprintf(stderr, "ALL = final probability distribution used by the range coder/mixer (after NN when enabled).\n");
    if (a->min_lr) fprintf(stderr, "Min-LR = per-position minimum of independent L->R and R->L bit rates.\n");

    if(a->segment) for (unsigned c = 0; c < a->nrows; ++c) {
        AnalysisTrack *t = &a->track[c];
        if (!t->present) continue;
        if (c == a->all_row) fprintf(stderr, "      ------------------------------\n");
        char name[16]; analysis_row_name(a, c, name, sizeof name);
        const char *col = a->color ? analysis_family_color(a->row_family[c]) : "";
        const char *rst = a->color ? "\033[0m" : "";
        double coverage = total ? 100.0 * (double)t->covered / (double)total : 0.0;
        if (t->nregions == 0u) {
            fprintf(stderr, "%s%-5s%s regions=0 coverage=0.000%%\n", col, name, rst);
            continue;
        }
        double class_avg = t->covered ? t->covered_sum / (double)t->covered : 0.0;
        fprintf(stderr, "%s%-5s%s regions=%zu coverage=%.3f%% good_avg=%.4f b/s\n",
                col, name, rst, t->nregions, coverage, class_avg);
        for (size_t i = 0; i < t->nregions; ++i) {
            const AnalysisRegion *r = &t->regions[i];
            uint64_t len = r->end - r->start + 1u;
            fprintf(stderr,
                    "      #%zu [%-12" PRIu64 " .. %-12" PRIu64 "] len=%-10" PRIu64
                    " avg=%.4f best=%.4f b/s\n",
                    i + 1u, r->start + a->coordinate_offset,
                    r->end + a->coordinate_offset, len,
                    r->sum_bits / (double)len, r->min_bits);
        }
    }
    analysis_print_timeline(a, total, alphabet_size);

    /* Report the ideal code length of the final ALL distribution over the
       complete analyzed interval (not only zoomed columns or segments).
       The existing heatmap sums already contain -log2 P(actual byte) for
       every analyzed position, so no extra work is required in the hot loop. */
    long double estimated_bits = 0.0L;
    for (unsigned col = 0; col < CMDIS_ANALYSIS_WIDTH; ++col)
        estimated_bits += (long double)a->heat_sum[a->all_row][col];
    long double estimated_bpb = total ? estimated_bits / (long double)total : 0.0L;
    fprintf(stderr, "\nEstimated bits (ALL): %.6Lf\n"
                    "Estimated bits per byte (ALL): %.9Lf bpb\n",
            estimated_bits, estimated_bpb);
    if (a->min_lr)
        fprintf(stderr, "(Min-LR: per-position bidirectional minimum, not a single-pass coding estimate.)\n");
    fprintf(stderr, "\n");

    profile_flush(a);
    if(a->profile_out && fclose(a->profile_out)!=0)die_errno("close profile");
    for (unsigned c = 0; c < a->nrows; ++c) free(a->track[c].regions);
    free(a->subrow);
    memset(a, 0, sizeof *a);
}

static void init_all_models(Params *p, TolerantState **tout, Mixer *mx, PModel **modsout) {
    p->hash_budget.limit=(uint64_t)p->hash_cache_mb<<20;
    p->hash_budget.used=p->hash_budget.peak=0;
    p->hash_budget.evictions=p->hash_budget.node_reclaims=p->hash_budget.histogram_replacements=0;
    p->hash_budget.ways=p->hash_cache_ways;
    p->hash_budget.enabled=!p->legacy_hash;
    HashBudget *b=p->hash_budget.enabled?&p->hash_budget:NULL;
    for(uint32_t i=0;i<p->ncm;++i) {p->cm[i].budget=b;p->cm[i].cache_mode=b!=NULL;}
    for(uint32_t i=0;i<p->ntcm;++i) {p->tcm[i].budget=b;p->tcm[i].cache_mode=b!=NULL;}
    
    for(uint32_t i=0;i<p->ndm;++i) {p->dm[i].budget=b;p->dm[i].cache_mode=b!=NULL;p->dm[i].legacy_dm=p->legacy_dm;p->dm[i].specialist_mask=p->dm_specialists?p->dm_specialists:7u;}

    for(uint32_t i=0;i<p->ncm;++i) cm_init(&p->cm[i], p->alphabet_size);
    for(uint32_t i=0;i<p->ntcm;++i) cm_init(&p->tcm[i], p->alphabet_size);

    for(uint32_t i=0;i<p->ndm;++i) dm_init(&p->dm[i], p->alphabet_size);

    TolerantState *ts=xcalloc((size_t)p->ncm + p->ntcm, sizeof(TolerantState));
    if (p->legacy_shared_tcm)
        for(uint32_t i=0;i<p->ncm;++i) if(p->cm[i].edits) tol_init(&ts[i],p->cm[i].order);
    for(uint32_t i=0;i<p->ntcm;++i) tol_init(&ts[p->ncm+i],p->tcm[i].order);

    uint32_t n=total_submodels(p);
    PModel *mods=xcalloc(n,sizeof(PModel));
    mixer_init(mx,n);
    uint32_t k=0;
    for(uint32_t i=0;i<p->ncm;++i) {
        mx->gamma[k++]=p->cm[i].gamma;
        if(p->legacy_shared_tcm && p->cm[i].edits) mx->gamma[k++]=p->cm[i].egamma;
    }
    for(uint32_t i=0;i<p->ntcm;++i) mx->gamma[k++]=p->tcm[i].gamma;

    for(uint32_t i=0;i<p->ndm;++i) mx->gamma[k++]=p->dm[i].gamma;

    if(k != n) die("internal model-count mismatch");
    *tout=ts; *modsout=mods;
}

static void free_all_models(Params *p, TolerantState *ts, Mixer *mx, PModel *mods) {
    if(p->verbose && p->hash_budget.enabled)
        fprintf(stderr,"Hash cache: limit=%u MiB peak=%.3f MiB evictions=%"PRIu64
                       " node_reclaims=%"PRIu64" histogram_replacements=%"PRIu64" ways=%u\n",
                p->hash_cache_mb,(double)p->hash_budget.peak/1048576.0,
                p->hash_budget.evictions,p->hash_budget.node_reclaims,
                p->hash_budget.histogram_replacements,p->hash_cache_ways);
    for(uint32_t i=0;i<p->ncm;++i) {
        if(p->legacy_shared_tcm && p->cm[i].edits) tol_free(&ts[i]);
        cm_free(&p->cm[i]);
    }
    for(uint32_t i=0;i<p->ntcm;++i) { tol_free(&ts[p->ncm+i]); cm_free(&p->tcm[i]); }

    for(uint32_t i=0;i<p->ndm;++i) dm_free(&p->dm[i]);

    free(ts); mixer_free(mx); free(mods);
}

/* ------------------------------------------------------------------------- */
/* Header */

static void alphabet_rebuild_inverse(Params *p);
static void prepare_inverted_complements(Params *p);

static void write_header(FILE *f,const Params *p) {
    char magic[4]={'C','D','0','1'};
    if(p->dm_specialists && p->dm_specialists!=7u){magic[2]='1';magic[3]=(char)('0'+p->dm_specialists);}
    if(fwrite(magic,1,4,f)!=4) die_errno("write header");
    put_u64(f,p->original_size); put_u64(f,p->checksum);
    put_u16(f,p->alphabet_size);
    for(uint32_t s=0;s<p->alphabet_size;++s)put_u8(f,p->alphabet[s]);
    put_f64(f,p->lr); put_u32(f,p->hs); put_u32(f,p->hs2);
    put_u8(f,p->nn_mode); put_u8(f,p->nn_features); put_u8(f,p->lr_mode);
    if(p->lr_mode!=LR_CONSTANT){put_f64(f,p->lr_end); put_u64(f,p->lr_decay_bases);}
    put_u16(f,p->ncm); put_u16(f,p->ntcm); put_u16(f,p->ndm);
    for(uint32_t i=0;i<p->ncm;++i){const CModel*m=&p->cm[i];put_u16(f,m->order);put_u32(f,m->den);put_f64(f,m->gamma);put_u8(f,m->inverted);}
    for(uint32_t i=0;i<p->ntcm;++i){const CModel*m=&p->tcm[i];put_u16(f,m->order);put_u32(f,m->den);put_f64(f,m->gamma);put_u16(f,m->edits);put_u8(f,m->inverted);}
    for(uint32_t i=0;i<p->ndm;++i){const DistanceClass*d=&p->dm[i];put_u8(f,d->order);put_u32(f,d->max_distance);put_f64(f,d->alpha);put_f64(f,d->mix_gamma);put_f64(f,d->gamma);}
    put_u32(f,p->hash_cache_mb); put_u8(f,p->hash_cache_ways);
    put_u8(f,p->reference_arg!=NULL);
    if(p->reference_arg){put_u64(f,p->reference_size);put_u64(f,p->reference_hash);put_u8(f,p->relative_only);}
}
static void read_header(FILE *f,Params *p) {
    char magic[4];if(fread(magic,1,4,f)!=4)die("truncated CODIX archive");
    if(!memcmp(magic,CMDIS_MAGIC,4))p->dm_specialists=7u;
    else if(magic[0]=='C'&&magic[1]=='D'&&magic[2]=='1'&&magic[3]>='1'&&magic[3]<='6')p->dm_specialists=(uint8_t)(magic[3]-'0');
    else die("not a supported CODIX archive");
    p->original_size=get_u64(f);p->checksum=get_u64(f);
    p->alphabet_size=get_u16(f);if(!p->alphabet_size||p->alphabet_size>CMDIS_ALPHABET)die("invalid alphabet");
    uint8_t seen[256]={0};for(uint32_t s=0;s<p->alphabet_size;++s){uint8_t b=get_u8(f);if(seen[b]++)die("duplicate alphabet symbol");p->alphabet[s]=b;}
    alphabet_rebuild_inverse(p);
    p->lr=get_f64(f);p->hs=get_u32(f);p->hs2=get_u32(f);p->nn_mode=get_u8(f);p->nn_features=get_u8(f);p->lr_mode=get_u8(f);if(p->lr_mode!=LR_CONSTANT){p->lr_end=get_f64(f);p->lr_decay_bases=get_u64(f);}
    if(!isfinite(p->lr)||p->lr<0||!p->hs||p->hs2>CMDIS_MAX_HS2||p->nn_mode>NN_BAYES||p->nn_features>NN_COMPACT||p->lr_mode>LR_ADAPTIVE||(p->nn_mode==NN_LEGACY&&p->nn_features!=NN_FULL))die("invalid mixer parameters");
    if(p->lr_mode!=LR_CONSTANT&&(!(p->lr>0)||!isfinite(p->lr_end)||!(p->lr_end>0)||p->lr_end>p->lr||!p->lr_decay_bases))die("invalid learning-rate schedule");
    uint32_t nc=get_u16(f),nt=get_u16(f),nd=get_u16(f);clear_models(p);
    if(nc>CMDIS_MAX_CM||nt>CMDIS_MAX_TCM||nd>CMDIS_MAX_DM||!(nc+nt+nd))die("invalid model counts");
    for(uint32_t i=0;i<nc;++i){uint32_t c=get_u16(f),d=get_u32(f);double g=get_f64(f);uint8_t ir=get_u8(f);if(ir>2||(c==0&&ir==2))die("invalid CM orientation");add_cm(p,c,d,g);p->cm[i].inverted=ir;}
    for(uint32_t i=0;i<nt;++i){uint32_t c=get_u16(f),d=get_u32(f);double g=get_f64(f);uint32_t e=get_u16(f);uint8_t ir=get_u8(f);if(ir>2||(c==0&&ir==2))die("invalid TCM orientation");add_tcm(p,c,d,g,e);p->tcm[i].inverted=ir;}
    for(uint32_t i=0;i<nd;++i){uint32_t o=get_u8(f),d=get_u32(f);double a=get_f64(f),m=get_f64(f),g=get_f64(f);add_dm(p,o,d,a,m,g);}
    p->hash_cache_mb=get_u32(f);p->hash_cache_ways=get_u8(f);if(!p->hash_cache_mb||p->hash_cache_mb>1048576u||(p->hash_cache_ways!=1&&p->hash_cache_ways!=2&&p->hash_cache_ways!=4&&p->hash_cache_ways!=8))die("invalid hash cache");
    p->reference_stream=get_u8(f);if(p->reference_stream>1)die("invalid reference flag");
    if(p->reference_stream){p->reference_size=get_u64(f);p->reference_hash=get_u64(f);p->relative_only=get_u8(f);if(p->relative_only>1||!p->reference_arg)die("reference archive requires -ref");}else if(p->reference_arg)die("archive has no external reference");
    prepare_inverted_complements(p);
}
/* ------------------------------------------------------------------------- */
/* Core encode/decode model step */

static void build_models(Params *p, TolerantState *ts, PModel *mods,
                         const uint8_t *data, uint64_t pos, int *unseen_flags) {
    uint32_t k=0;
    for(uint32_t i=0;i<p->ncm;++i) {
        cm_make_pm_regular(&p->cm[i],data,pos,&mods[k],&unseen_flags[k]);
        k++;
        if(p->legacy_shared_tcm && p->cm[i].edits) {
            cm_make_pm_tolerant(&p->cm[i],&ts[i],&mods[k],&unseen_flags[k]);
            k++;
        }
    }
    for(uint32_t i=0;i<p->ntcm;++i) {
        cm_make_pm_tolerant(&p->tcm[i],&ts[p->ncm+i],&mods[k],&unseen_flags[k]);
        k++;
    }

    for(uint32_t i=0;i<p->ndm;++i) {
        dm_prepare(&p->dm[i],data,pos,&mods[k]);
        unseen_flags[k]=0;
        k++;
    }

}

static void update_models(Params *p, TolerantState *ts, PModel *mods,
                          const int *unseen_flags, const uint8_t *data,
                          uint64_t pos, uint8_t sym, Mixer *mx) {
    if (!(p->ncm == 0 && p->ntcm == 0 && p->ndm == 1)) mixer_update(mx,mods,sym);
    uint32_t k=0;
    for(uint32_t i=0;i<p->ncm;++i) {
        PModel *reg=&mods[k++]; UNUSED(reg);
        PModel *tolpm=NULL; int tol_unseen=0;
        if(p->legacy_shared_tcm && p->cm[i].edits) { tolpm=&mods[k]; tol_unseen=unseen_flags[k]; k++; }
        cm_update_regular(&p->cm[i],data,pos,sym,p->complement_sym);
        if(p->legacy_shared_tcm && p->cm[i].edits) tol_update(&p->cm[i],&ts[i],tolpm,tol_unseen,sym);
    }
    for(uint32_t i=0;i<p->ntcm;++i) {
        PModel *tolpm=&mods[k];
        int tol_unseen=unseen_flags[k++];
        TolerantState *t=&ts[p->ncm+i];
        /* New TCM semantics (AR14): independent storage learns actual-context
           statistics, while the tolerant/corrected sequence is used only to
           query that storage.  AR13 is decoded with its historical behavior,
           which also trained the independent table on the tolerant context. */
        if (p->legacy_tcm_corrected_training)
            cm_update_tolerant_storage_legacy(&p->tcm[i],t,sym);
        else
            cm_update_regular(&p->tcm[i],data,pos,sym,p->complement_sym);
        tol_update(&p->tcm[i],t,tolpm,tol_unseen,sym);
    }

    for(uint32_t i=0;i<p->ndm;++i) dm_update(&p->dm[i],data,pos,sym);

}

/* With --relative-only, context histories are still advanced from decoded
   symbols, but reference-trained statistical tables and mixer/NN weights
   remain fixed. In particular, tolerant histories are
   transient prediction state, not updates to learned counter tables. */
static void advance_frozen_models(Params *p,TolerantState *ts,PModel *mods,
                                   const int *unseen,uint8_t sym){
    uint32_t k=0;
    for(uint32_t i=0;i<p->ncm;++i){
        ++k;
        if(p->legacy_shared_tcm && p->cm[i].edits){
            tol_update(&p->cm[i],&ts[i],&mods[k],unseen[k],sym);
            ++k;
        }
    }
    for(uint32_t i=0;i<p->ntcm;++i){
        tol_update(&p->tcm[i],&ts[p->ncm+i],&mods[k],unseen[k],sym);
        ++k;
    }
    
}

static void outer_probs(const Mixer *mx, const PModel *mods, float *out, uint32_t nsym) {
    for(uint32_t s=0;s<nsym;++s) out[s]=0.0f;
    double wsum=0.0;
    for(uint32_t i=0;i<mx->n;++i){
        wsum+=mx->w[i]; double inv=1.0/mods[i].total;
        for(uint32_t s=0;s<nsym;++s) out[s]+=(float)(mx->w[i]*(double)mods[i].f[s]*inv);
    }
    if(wsum<=0.0){ float q=1.0f/nsym; for(uint32_t s=0;s<nsym;++s) out[s]=q; }
    else if(fabs(wsum-1.0)>1e-12){ float inv=(float)(1.0/wsum); for(uint32_t s=0;s<nsym;++s) out[s]*=inv; }
}

static void build_neural_probs(Params *p,TolerantState *ts,const PModel *mods,const Mixer *mx,
                               const uint8_t *data,uint64_t pos,float *probs){
    uint32_t K=p->alphabet_size,k=0;
    if(p->nn_mode!=NN_LEGACY){
        uint32_t n=total_submodels(p);
        for(uint32_t i=0;i<n;++i){
            float *dst=&probs[(size_t)i*K]; double inv=1.0/(double)mods[i].total;
            for(uint32_t s=0;s<K;++s)dst[s]=(float)((double)mods[i].f[s]*inv);
        }
        outer_probs(mx,mods,&probs[(size_t)n*K],K);
        return;
    }
    for(uint32_t i=0;i<p->ncm;++i){
        cm_raw_probs_regular(&p->cm[i],data,pos,&probs[(size_t)k*K]); k++;
        if(p->legacy_shared_tcm && p->cm[i].edits){ cm_raw_probs_tolerant(&p->cm[i],&ts[i],&probs[(size_t)k*K]); k++; }
    }
    for(uint32_t i=0;i<p->ntcm;++i){
        cm_raw_probs_tolerant(&p->tcm[i],&ts[p->ncm+i],&probs[(size_t)k*K]); k++;
    }

    for(uint32_t i=0;i<p->ndm;++i){
        float *dst=&probs[(size_t)k*K]; double inv=1.0/mods[k].total;
        for(uint32_t s=0;s<K;++s) dst[s]=(float)(mods[k].f[s]*inv);
        k++;
    }

    outer_probs(mx,mods,&probs[(size_t)k*K],K);
}

static void nn_predict(NeuralMix *nm, const float *probs,const PModel *base,PModel *raw,PModel *out,uint32_t K){
    nn_output_pm(nm_apply(nm,probs,base),raw,K);
    if(nm->mode==NN_BAYES)nm_bayes_make(nm,base,raw,out,K);
    else *out=*raw;
}
static void nn_feedback(NeuralMix *nm,const float *probs,const PModel *base,const PModel *raw,uint8_t sym,float lr){
    if(nm->mode==NN_BAYES) nm_bayes_update(nm,base,raw,sym);
    nm_update(nm,probs,sym,lr,raw);
}

/* Detect the effective byte alphabet and remap the private input image to
   compact symbols 0..K-1. This keeps the codec general (K<=256) while making
   probability models behave like their true alphabet cardinality. */
static void alphabet_detect_and_remap(Params *p, uint8_t *data, uint64_t n) {
    uint8_t seen[CMDIS_ALPHABET] = {0};
    uint8_t enc[CMDIS_ALPHABET];
    memset(enc, 0, sizeof enc);
    for (uint32_t b = 0; b < CMDIS_ALPHABET; ++b) p->byte_to_sym[b] = UINT16_MAX;
    for (uint64_t i = 0; i < n; ++i) seen[data[i]] = 1;
    p->alphabet_size = 0;
    for (uint32_t b = 0; b < CMDIS_ALPHABET; ++b) {
        if (seen[b]) {
            enc[b] = (uint8_t)p->alphabet_size;
            p->alphabet[p->alphabet_size] = (uint8_t)b;
            p->byte_to_sym[b] = p->alphabet_size;
            p->alphabet_size++;
        }
    }
    if (p->alphabet_size == 0) {
        p->alphabet_size = 1;
        p->alphabet[0] = 0;
        p->byte_to_sym[0] = 0;
        enc[0] = 0;
    }
    for (uint64_t i = 0; i < n; ++i) data[i] = enc[data[i]];
}

static void alphabet_rebuild_inverse(Params *p) {
    for (uint32_t b = 0; b < CMDIS_ALPHABET; ++b) p->byte_to_sym[b] = UINT16_MAX;
    for (uint32_t s = 0; s < p->alphabet_size; ++s) p->byte_to_sym[p->alphabet[s]] = (uint16_t)s;
}

static int any_inverted_models(const Params *p) {
    for (uint32_t i=0;i<p->ncm;++i) if(p->cm[i].inverted) return 1;
    for (uint32_t i=0;i<p->ntcm;++i) if(p->tcm[i].inverted) return 1;
    
    return 0;
}

static int dna_complement_byte(uint8_t b, uint8_t *out) {
    int lower = (b >= 'a' && b <= 'z');
    uint8_t u = lower ? (uint8_t)(b - 'a' + 'A') : b, c;
    switch (u) {
        case 'A': c='T'; break; case 'T': c='A'; break;
        case 'C': c='G'; break; case 'G': c='C'; break;
        case 'R': c='Y'; break; case 'Y': c='R'; break;
        case 'M': c='K'; break; case 'K': c='M'; break;
        case 'S': c='S'; break; case 'W': c='W'; break;
        case 'B': c='V'; break; case 'V': c='B'; break;
        case 'D': c='H'; break; case 'H': c='D'; break;
        case 'N': c='N'; break;
        default: *out=b; return 1;
    }
    *out = lower ? (uint8_t)(c - 'A' + 'a') : c;
    return 1;
}

static void prepare_inverted_complements(Params *p) {
    p->complement_ready = 0;
    if (!any_inverted_models(p)) return;
    for (uint32_t s=0;s<p->alphabet_size;++s) {
        uint8_t cb;
        if (!dna_complement_byte(p->alphabet[s], &cb)) cb=p->alphabet[s];
        p->complement_sym[s]=(p->byte_to_sym[cb] == UINT16_MAX) ? (uint8_t)s : (uint8_t)p->byte_to_sym[cb];
    }
    p->complement_ready = 1;
}

static void alphabet_unmap(const Params *p, uint8_t *data, uint64_t n) {
    for (uint64_t i = 0; i < n; ++i) {
        uint8_t s = data[i];
        if (s >= p->alphabet_size) die("decoded symbol outside alphabet");
        data[i] = p->alphabet[s];
    }
}

/* Reference bytes are external to the archive. Concatenation order and file
   boundaries are bound by this ordered FNV-1a-64 fingerprint. It is a fast
   integrity check, not a cryptographic authentication mechanism. */
typedef struct {uint8_t *bytes;uint64_t len,hash;} ReferenceData;
static ReferenceData reference_read(const char *list,int retain_bytes) {
    ReferenceData r={0};
    if(!list)return r;
    r.hash=UINT64_C(1469598103934665603);
    char *names=strdup(list);if(!names)die_errno("strdup reference list");
    char *begin=names;
    uint8_t *scratch=retain_bytes?NULL:xmalloc(CMDIS_IO_BUFSIZE);
    for(char *cur=names;;++cur){
        if(*cur && *cur!=',')continue;
        int last=*cur==0;
        *cur=0;
        if(!*begin)die("empty reference filename");
        int fd=open(begin,O_RDONLY);if(fd<0){fprintf(stderr,"CODIX: cannot open reference '%s'\n",begin);die_errno("open reference");}
        uint64_t n=file_size_fd(fd);
        if(n>SIZE_MAX-r.len-1u)die("references too large for address space");
        if(retain_bytes)r.bytes=xrealloc(r.bytes,(size_t)(r.len+n?r.len+n:1));
        /* Length prefixes distinguish (A,B) from (AB). */
        for(unsigned j=0;j<8;++j){r.hash ^= (uint8_t)(n>>(8*j));r.hash *= UINT64_C(1099511628211);}
        uint64_t off=0;
        while(off<n){size_t want=(size_t)((n-off)>CMDIS_IO_BUFSIZE?CMDIS_IO_BUFSIZE:n-off);
            uint8_t *dst=retain_bytes?r.bytes+r.len+off:scratch;
            ssize_t got=read(fd,dst,want);
            if(got<0){if(errno==EINTR)continue;die_errno("read reference");}
            if(!got)die("reference truncated while reading");
            for(ssize_t i=0;i<got;++i){r.hash^=dst[i];r.hash*=UINT64_C(1099511628211);}
            off+=(uint64_t)got;
        }
        close(fd);r.len+=n;
        if(last)break;
        begin=cur+1;
    }
    free(scratch);free(names);
    return r;
}
static ReferenceData reference_load(const char *list){return reference_read(list,1);}
static uint64_t reference_fingerprint(const char *list){
    if(!list)return 0;
    return reference_read(list,0).hash;
}
static uint8_t *reference_merge_input(Params *p,ReferenceData *r,
                                      const uint8_t *input,uint64_t n){
    if(!p->reference_arg)return (uint8_t *)input;
    *r=reference_load(p->reference_arg);
    if(n>SIZE_MAX-r->len)die("reference and input exceed address space");
    uint8_t *joined=xmalloc((size_t)(r->len+n));
    if(r->len)memcpy(joined,r->bytes,(size_t)r->len);
    if(n)memcpy(joined+r->len,input,(size_t)n);
    p->reference_size=r->len;p->reference_hash=r->hash;
    if(p->verbose)fprintf(stderr,"Reference: training=%"PRIu64" bytes hash=%016"PRIX64" mode=%s\n",
                           r->len,r->hash,p->relative_only?"relative-only":"adaptive");
    return joined;
}
static void reference_check_and_map(Params *p,uint8_t *data,ReferenceData *r){
    if(!p->reference_stream)return;
    if(r->len!=p->reference_size||r->hash!=p->reference_hash)
        die("reference hash/size mismatch: archive requires the exact ordered reference files");
    for(uint64_t i=0;i<r->len;++i){
        uint16_t v=p->byte_to_sym[r->bytes[i]];
        if(v==UINT16_MAX)die("reference symbol absent from archive alphabet");
        data[i]=(uint8_t)v;
    }
}

/* Train exactly the same models and neural mixer on external reference bytes,
   without feeding anything to the range coder or analysis. The same sequence
   of operations is replayed by the decoder. */
static void reference_train(Params *p,TolerantState *ts,Mixer *mx,PModel *mods,
                            NeuralMix *nm,float *nnprobs,int use_nn,LRSchedule *lr_schedule,
                            const uint8_t *data,uint64_t length,int *unseen){
    if(!length)return;
    uint32_t nsub=total_submodels(p);
    int single=(p->ncm==0 && p->ntcm==0 && p->ndm==1);
    PModel mixed,base,raw;
    Progress progress;progress_init(&progress,"Training ref",length);
    for(uint64_t pos=0;pos<length;++pos){
        memset(unseen,0,(size_t)nsub*sizeof(int));
        build_models(p,ts,mods,data,pos,unseen);
        if(single)mixed=mods[0];
        else if(use_nn){
            build_neural_probs(p,ts,mods,mx,data,pos,nnprobs);
            if(p->nn_mode==NN_RESIDUAL||p->nn_mode==NN_BAYES)mixer_make(mx,mods,&base,p->alphabet_size);
            nn_predict(nm,nnprobs,&base,&raw,&mixed,p->alphabet_size);
        }else mixer_make(mx,mods,&mixed,p->alphabet_size);
        uint8_t sym=data[pos];
        if(use_nn){
            nn_feedback(nm,nnprobs,&base,&raw,sym,lr_schedule->current);
            lr_schedule_observe(lr_schedule,p,&mixed,sym);
        }
        update_models(p,ts,mods,unseen,data,pos,sym,mx);
        progress_update(&progress,pos+1u);
    }
    progress_finish(&progress);
}

/* ------------------------------------------------------------------------- */
/* Compression */

static void print_model_summary(const Params *p) {
    fprintf(stderr,"CODIX %d.%d.%d | alphabet=%u | CM=%u TCM=%u DM=%u | lr=%.6g hs=%u\n",CMDIS_VERSION_MAJOR,CMDIS_VERSION_MINOR,CMDIS_VERSION_PATCH,p->alphabet_size,p->ncm,p->ntcm,p->ndm,p->lr,p->hs);
    fprintf(stderr,"  NN mode=%s features=%s hs2=%u LR mode=%s start=%.6g end=%.6g decay_bases=%"PRIu64"\n",
        nn_mode_name(p->nn_mode),nn_features_name(p->nn_features),p->hs2,lr_mode_name(p->lr_mode),p->lr,p->lr_end,p->lr_decay_bases);
    for(uint32_t i=0;i<p->ncm;++i) {
        const CModel*m=&p->cm[i];
        fprintf(stderr,"  CM[%u] order=%u den=%u gamma=%.5g IR=%s storage=%s%s\n",
                i,m->order,m->den,m->gamma,m->inverted==0?"regular":(m->inverted==1?"both":"inverted-only"),m->dense?"array":"hash",
                (p->legacy_shared_tcm && m->edits)?" + legacy-shared-TCM":"");
    }
    for(uint32_t i=0;i<p->ntcm;++i) {
        const CModel*m=&p->tcm[i];
        fprintf(stderr,"  TCM[%u] order=%u den=%u gamma=%.5g edits=%u IR=%s storage=%s (independent%s)\n",
                i,m->order,m->den,m->gamma,m->edits,m->inverted==0?"regular":(m->inverted==1?"both":"inverted-only"),m->dense?"array":"hash",
                p->legacy_tcm_corrected_training ? ", legacy corrected-context training" : "");
    }

    for(uint32_t i=0;i<p->ndm;++i) {
        const DistanceClass*d=&p->dm[i];
        fprintf(stderr,"  DM%u[%u] maxdist=%u alpha=%.5g mixgamma=%.5g gamma=%.5g weights=(%.4g,%.4g,%.4g)%s\n",
                d->order,i,d->max_distance,d->alpha,d->mix_gamma,d->gamma,
                d->mix_weight[0],d->mix_weight[1],d->mix_weight[2],
                d->order > 1u ? " storage=sparse" : "");
    }

}

static void reverse_symbols(uint8_t *data, uint64_t n) {
    for (uint64_t i = 0, j = n ? n - 1u : 0u; i < j; ++i, --j) {
        uint8_t t = data[i]; data[i] = data[j]; data[j] = t;
    }
}

static void minlr_direction_pass(Params *p, AnalysisState *a, uint8_t *data,
                                 uint64_t n, float *profile, int reverse_pass) {
    TolerantState *ts; Mixer mx; PModel *mods;
    init_all_models(p, &ts, &mx, &mods);
    uint32_t nsub = total_submodels(p);
    int *unseen = xcalloc(nsub ? nsub : 1u, sizeof(int));
    int single = (p->ncm == 0 && p->ntcm == 0 && p->ndm == 1);
    int use_nn = (p->lr > 0.0 && !single);
    NeuralMix nm; memset(&nm, 0, sizeof nm);
    float *nnprobs = NULL;
    if (use_nn) {
        nm_init(&nm, nsub + 1u, p->alphabet_size, p->hs,p->hs2,p->nn_mode,p->nn_features);
        nnprobs = xcalloc((size_t)(nsub + 1u) * p->alphabet_size, sizeof(float));
    }
    PModel mixed, nn_base, nn_raw;
    if (p->verbose && !reverse_pass) print_model_summary(p);
    /* The reference prefix is separate from the analyzed target. It is fed
       through the very same training procedure as standard compression,
       without writing bits or including it in the Min-LR profile. The R->L
       pass receives a reversed reference prefix (and a reversed target),
       so neither pass learns from bytes lying ahead in its own direction. */
    LRSchedule lr_schedule;lr_schedule_init(&lr_schedule,p);
    reference_train(p, ts, &mx, mods, &nm, nnprobs, use_nn, &lr_schedule,
                    data, p->reference_size, unseen);
    Progress progress;
    progress_init(&progress, reverse_pass ? "Analyzing R->L" : "Analyzing L->R", n);

    for (uint64_t pos = 0; pos < n; ++pos) {
        uint64_t context_pos = p->reference_size + pos;
        memset(unseen, 0, (size_t)nsub * sizeof(int));
        build_models(p, ts, mods, data, context_pos, unseen);
        if (single) mixed = mods[0];
        else if (use_nn) {
            build_neural_probs(p, ts, mods, &mx, data, context_pos, nnprobs);
            if(p->nn_mode==NN_RESIDUAL || p->nn_mode==NN_BAYES)mixer_make(&mx,mods,&nn_base,p->alphabet_size);
            nn_predict(&nm,nnprobs,&nn_base,&nn_raw,&mixed,p->alphabet_size);
        } else mixer_make(&mx, mods, &mixed, p->alphabet_size);

        uint8_t sym = data[context_pos];
        float bits[CMDIS_ANALYSIS_MAX_ROWS];
        analysis_compute_bits(a, mods, &mx, &mixed, sym, bits);
        uint64_t original_pos = reverse_pass ? (n - 1u - pos) : pos;
        float *dst = profile + (size_t)original_pos * a->nrows;
        if (!reverse_pass) {
            for (unsigned c = 0; c < a->nrows; ++c) dst[c] = bits[c];
        } else {
            for (unsigned c = 0; c < a->nrows; ++c) {
                if (!isfinite(bits[c])) continue;
                if (!isfinite(dst[c]) || bits[c] < dst[c]) dst[c] = bits[c];
            }
        }
        if (use_nn && !p->relative_only){
            nn_feedback(&nm, nnprobs, &nn_base, &nn_raw, sym, lr_schedule.current);
            lr_schedule_observe(&lr_schedule,p,&mixed,sym);
        }
        if (!p->relative_only)
            update_models(p, ts, mods, unseen, data, context_pos, sym, &mx);
        else
            advance_frozen_models(p, ts, mods, unseen, sym);
        progress_update(&progress, pos + 1u);
    }
    progress_finish(&progress);
    free(unseen);
    if (use_nn) { nm_free(&nm); free(nnprobs); }
    free_all_models(p, ts, &mx, mods);
}

static void analyze_min_lr(Params *p, uint8_t *data) {
    uint64_t n = p->original_size;
    uint32_t nsub = total_submodels(p);
    AnalysisState analysis;
    analysis_init(&analysis, p, nsub);

    if (n == 0u) {
        analysis_finish_and_print(&analysis, 0u, p->alphabet_size);
        return;
    }
    if (analysis.nrows && n > (uint64_t)(SIZE_MAX / analysis.nrows / sizeof(float)))
        die("--min-LR profile is too large for this address space");
    size_t cells = (size_t)n * analysis.nrows;
    size_t bytes = cells * sizeof(float);
    if ((uint64_t)bytes > (uint64_t)INT64_MAX) die("--min-LR temporary profile is too large");

    FILE *tmp = tmpfile();
    if (!tmp) die_errno("create --min-LR temporary profile");
    int tfd = fileno(tmp);
    if (ftruncate(tfd, (off_t)bytes) != 0) die_errno("size --min-LR temporary profile");
    float *profile = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, tfd, 0);
    if (profile == MAP_FAILED) die_errno("mmap --min-LR temporary profile");

    /* Each directional analysis must start from an entirely fresh copy of
       the configured models.  The normal model cleanup frees/clears runtime
       state (and some model structs also clear configuration fields), so reusing
       the same Params object for the second direction can corrupt e.g. CM
       configuration.  Two by-value Params snapshots are safe here because no
       model runtime storage has been initialized before entering --min-LR. */
    if (p->reference_arg)
        fprintf(stderr, "[Min-LR: training on reference(s) separately in each direction; analyzing%s target]\n",
                p->relative_only ? " frozen" : " adaptive");
    Params lr = *p;
    minlr_direction_pass(&lr, &analysis, data, n, profile, 0);

    /* In R->L, the complete concatenated reference prefix must be reversed
       separately from the target. Reversing the full joined buffer would put
       the target ahead of the reference, destroying the training boundary. */
    reverse_symbols(data, p->reference_size);
    reverse_symbols(data + p->reference_size, n);
    Params rl = *p;
    minlr_direction_pass(&rl, &analysis, data, n, profile, 1);
    reverse_symbols(data + p->reference_size, n);
    reverse_symbols(data, p->reference_size);

    for (uint64_t pos = 0; pos < n; ++pos)
        analysis_observe_bits(&analysis, profile + (size_t)pos * analysis.nrows, pos);
    analysis_finish_and_print(&analysis, n, p->alphabet_size);

    munmap(profile, bytes);
    fclose(tmp);
}

typedef struct {
    double bits;
    double bpb;
    double seconds;
    double cpu_seconds;
    double ram_mb;
    uint64_t symbols;
} EstimateResult;

static EstimateResult estimate_file(Params *p) {
    EstimateResult er;
    memset(&er, 0, sizeof er);
    const double t0 = monotonic_seconds();
    const double cpu0 = cpu_seconds_self();

    int fd = open(p->input, O_RDONLY);
    if (fd < 0) die_errno("open input");
    uint64_t input_size = file_size_fd(fd);
    if (input_size > (uint64_t)SIZE_MAX) die("input too large for address space");

    uint64_t start = 0u, end = input_size;
    if (p->range_enabled) {
        start = p->range_start;
        end = p->range_end;
        if (start >= input_size) die("range START is outside input file");
        if (end > input_size) die("range END is outside input file");
    }
    p->original_size = end - start;
    er.symbols = p->original_size;

    uint8_t *map_base = NULL, *data = NULL;
    if (input_size) {
        map_base = mmap(NULL, (size_t)input_size, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
        if (map_base == MAP_FAILED) die_errno("mmap input");
        data = map_base + start;
    }
    ReferenceData refs={0};uint8_t *joined=NULL;
    if(p->reference_arg){joined=reference_merge_input(p,&refs,data,p->original_size);data=joined;}
    alphabet_detect_and_remap(p,data,p->reference_size+p->original_size);
    prepare_inverted_complements(p);
    const double rss_baseline_mb = peak_rss_mb();
    const double vms_baseline_mb = process_vms_mb();

    TolerantState *ts;
    Mixer mx;
    PModel *mods;
    init_all_models(p, &ts, &mx, &mods);
    const uint32_t nsub = total_submodels(p);
    int *unseen = xcalloc(nsub ? nsub : 1u, sizeof(int));
    const int single = (p->ncm == 0 && p->ntcm == 0 &&
                        p->ndm == 1);
    const int use_nn = (p->lr > 0.0 && !single);
    NeuralMix nm;
    memset(&nm, 0, sizeof nm);
    float *nnprobs = NULL;
    if (use_nn) {
        nm_init(&nm, nsub + 1u, p->alphabet_size, p->hs,p->hs2,p->nn_mode,p->nn_features);
        nnprobs = xcalloc((size_t)(nsub + 1u) * p->alphabet_size, sizeof(float));
    }
    PModel mixed, nn_base, nn_raw;
    LRSchedule lr_schedule;lr_schedule_init(&lr_schedule,p);
    reference_train(p,ts,&mx,mods,&nm,nnprobs,use_nn,&lr_schedule,data,p->reference_size,unseen);
    if (p->verbose && !p->estimate_machine) print_model_summary(p);
    Progress progress;
    memset(&progress, 0, sizeof progress);
    if (!p->estimate_machine) progress_init(&progress, "Estimating", p->original_size);

    double bits = 0.0, bits_baseline = 0.0, bits_neural = 0.0;
    for (uint64_t pos = 0; pos < p->original_size; ++pos) {
        memset(unseen, 0, (size_t)nsub * sizeof(int));
        build_models(p, ts, mods, data, pos+p->reference_size, unseen);
        if (single) mixed = mods[0];
        else if (use_nn) {
            build_neural_probs(p, ts, mods, &mx, data, pos+p->reference_size, nnprobs);
            if(p->nn_mode==NN_RESIDUAL || p->nn_mode==NN_BAYES)mixer_make(&mx,mods,&nn_base,p->alphabet_size);
            nn_predict(&nm,nnprobs,&nn_base,&nn_raw,&mixed,p->alphabet_size);
        } else {
            mixer_make(&mx, mods, &mixed, p->alphabet_size);
        }
        const uint8_t sym = data[pos+p->reference_size];
        bits += log2((double)mixed.total / (double)mixed.f[sym]);
        if(p->nn_report_bytes && use_nn){
            if(p->nn_mode==NN_LEGACY || p->nn_mode==NN_SOFTMAX)mixer_make(&mx,mods,&nn_base,p->alphabet_size);
            bits_baseline+=log2((double)nn_base.total/(double)nn_base.f[sym]);
            bits_neural+=log2((double)nn_raw.total/(double)nn_raw.f[sym]);
            if((pos+1u)%p->nn_report_bytes==0u || pos+1u==p->original_size){
                double n=(double)(pos+1u);
                fprintf(stderr,"NN_REPORT bytes=%"PRIu64" baseline=%.9f neural=%.9f final=%.9f delta_nn=%.9f\n",pos+1u,
                        bits_baseline/n,bits_neural/n,bits/n,(bits_neural-bits_baseline)/n);
            }
        }
        if (use_nn && !p->relative_only){
            nn_feedback(&nm,nnprobs,&nn_base,&nn_raw,sym,lr_schedule.current);
            lr_schedule_observe(&lr_schedule,p,&mixed,sym);
        }
        if(!p->relative_only)update_models(p, ts, mods, unseen, data, pos+p->reference_size, sym, &mx);
        else advance_frozen_models(p,ts,mods,unseen,sym);
        if (!p->estimate_machine) progress_update(&progress, pos + 1u);
    }
    if (!p->estimate_machine) progress_finish(&progress);

    const double vms_model_mb = process_vms_mb() - vms_baseline_mb;
    const double rss_model_mb = peak_rss_mb() - rss_baseline_mb;

    free(unseen);
    if (use_nn) { nm_free(&nm); free(nnprobs); }
    free_all_models(p, ts, &mx, mods);
    free(joined);free(refs.bytes);
    if (map_base) munmap(map_base, (size_t)input_size);
    close(fd);

    er.bits = bits;
    er.bpb = p->original_size ? bits / (double)p->original_size : 0.0;
    er.seconds = monotonic_seconds() - t0;
    er.cpu_seconds = cpu_seconds_self() - cpu0;
    er.ram_mb = vms_model_mb > rss_model_mb ? vms_model_mb : rss_model_mb;
    if (er.ram_mb < 0.0) er.ram_mb = 0.0;

    if (p->estimate_machine) {
        printf("ESTIMATE bpb=%.12g seconds=%.9g cpu=%.9g ram_mb=%.9g bits=%.12g symbols=%" PRIu64 "\n",
               er.bpb, er.seconds, er.cpu_seconds, er.ram_mb, er.bits, er.symbols);
    } else {
        printf("estimate: input=%" PRIu64 " symbols bits=%.3f bpb=%.9f wall=%.3f s cpu=%.3f s peak_model_ram=%.1f MB\n",
               er.symbols, er.bits, er.bpb, er.seconds, er.cpu_seconds, er.ram_mb);
    }
    return er;
}

/* ------------------------------------------------------------------------- */
/* Automatic estimator / optimizer.

   Search evaluations are orchestrated by a pthread pool.  Each worker launches
   a fresh CMDIS --estimate-machine process so wall time and peak RSS are isolated
   per candidate.  This avoids cross-thread memory accounting contamination and
   also keeps model runtime state completely independent. */

extern char **environ;

typedef struct {
    Params p;                 /* configuration only; never initialized in parent */
    char label[96];
    EstimateResult er;
    double score;
    int valid;
    int pareto;
    char error[128]; /* most recent isolated estimator failure reason */
} OptCandidate;

typedef struct {
    OptCandidate *v;
    size_t n;
    size_t cap;
} CandidateVec;

static void cv_free(CandidateVec *cv) {
    free(cv->v);
    memset(cv, 0, sizeof *cv);
}

static OptCandidate *cv_push(CandidateVec *cv, const char *label) {
    if (cv->n == cv->cap) {
        size_t nc = cv->cap ? cv->cap * 2u : 64u;
        cv->v = xrealloc(cv->v, nc * sizeof(*cv->v));
        cv->cap = nc;
    }
    OptCandidate *c = &cv->v[cv->n++];
    memset(c, 0, sizeof *c);
    c->p.lr = 0.0;
    c->p.hs = CMDIS_DEFAULT_HS;
    c->p.hs2 = CMDIS_DEFAULT_HS2;
    c->p.custom_models = 1;
    snprintf(c->label, sizeof c->label, "%s", label ? label : "candidate");
    return c;
}

static void opt_params_reset(Params *q, const Params *ctrl) {
    memset(q, 0, sizeof *q);
    q->lr = 0.0;
    q->hs = ctrl ? ctrl->hs : CMDIS_DEFAULT_HS;
    q->hs2 = ctrl ? ctrl->hs2 : CMDIS_DEFAULT_HS2;
    q->nn_mode = ctrl ? ctrl->nn_mode : NN_SOFTMAX;
    q->nn_features = ctrl ? ctrl->nn_features : NN_FULL;
    q->lr_mode=ctrl ? ctrl->lr_mode : LR_CONSTANT;
    q->lr_end=ctrl ? ctrl->lr_end : 0.005;
    q->lr_decay_bases=ctrl ? ctrl->lr_decay_bases : 50000000u;
    q->custom_models = 1;
    if (ctrl) {
        q->ram_budget_mb = ctrl->ram_budget_mb;
        q->opt_worker_ram_mb = ctrl->opt_worker_ram_mb;
        q->hash_cache_mb=ctrl->hash_cache_mb;
        q->hash_cache_ways=ctrl->hash_cache_ways;
        q->time_weight = ctrl->time_weight;
        q->threads = ctrl->threads;
        q->optimize_effort = ctrl->optimize_effort;
        q->sample_bytes = ctrl->sample_bytes;
        q->reference_arg=ctrl->reference_arg;
        q->reference_hash=ctrl->reference_hash;
        q->relative_only=ctrl->relative_only;
    }
}

static void opt_copy_models(Params *dst, const Params *src) {
    clear_models(dst);
    for (uint32_t i = 0; i < src->ncm; ++i) {
        add_cm(dst, src->cm[i].order, src->cm[i].den, src->cm[i].gamma);
        dst->cm[dst->ncm-1].inverted=src->cm[i].inverted;
    }
    for (uint32_t i = 0; i < src->ntcm; ++i) {
        add_tcm(dst, src->tcm[i].order, src->tcm[i].den, src->tcm[i].gamma, src->tcm[i].edits);
        dst->tcm[dst->ntcm-1].inverted=src->tcm[i].inverted;
    }

    for (uint32_t i = 0; i < src->ndm; ++i)
        add_dm(dst, src->dm[i].order, src->dm[i].max_distance, src->dm[i].alpha,
               src->dm[i].mix_gamma, src->dm[i].gamma);

    dst->lr = src->lr;
    dst->hs = src->hs;
    dst->hs2 = src->hs2;
    dst->nn_mode=src->nn_mode;dst->nn_features=src->nn_features;
    dst->lr_mode=src->lr_mode;dst->lr_end=src->lr_end;dst->lr_decay_bases=src->lr_decay_bases;
    dst->hash_cache_mb=src->hash_cache_mb;
    dst->hash_cache_ways=src->hash_cache_ways;
}

static int opt_same_model_sets(const Params *a, const Params *b) {
    if(a->ncm!=b->ncm||a->ntcm!=b->ntcm||a->ndm!=b->ndm)return 0;
    /* Config structs contain runtime pointers/padding; compare semantic fields. */
    for (uint32_t i=0;i<a->ncm;++i)
        if(a->cm[i].order!=b->cm[i].order||a->cm[i].den!=b->cm[i].den||a->cm[i].inverted!=b->cm[i].inverted||fabs(a->cm[i].gamma-b->cm[i].gamma)>1e-12) return 0;
    for (uint32_t i=0;i<a->ntcm;++i)
        if(a->tcm[i].order!=b->tcm[i].order||a->tcm[i].den!=b->tcm[i].den||a->tcm[i].edits!=b->tcm[i].edits||a->tcm[i].inverted!=b->tcm[i].inverted||fabs(a->tcm[i].gamma-b->tcm[i].gamma)>1e-12) return 0;

    for (uint32_t i=0;i<a->ndm;++i) {
        const DistanceClass*x=&a->dm[i],*y=&b->dm[i];
        if(x->order!=y->order||x->max_distance!=y->max_distance||fabs(x->alpha-y->alpha)>1e-12||
           fabs(x->mix_gamma-y->mix_gamma)>1e-12||fabs(x->gamma-y->gamma)>1e-12) return 0;
    }

    return fabs(a->lr-b->lr)<1e-12 && a->hs==b->hs && a->hs2==b->hs2 && a->nn_mode==b->nn_mode &&
        a->nn_features==b->nn_features && a->lr_mode==b->lr_mode &&
        (a->lr_mode==LR_CONSTANT || (fabs(a->lr_end-b->lr_end)<1e-12 && a->lr_decay_bases==b->lr_decay_bases));
}

static int opt_contains_singleton(const Params *base, const Params *one) {
    if (one->ncm == 1 && !one->ntcm && !one->ndm) {
        for (uint32_t i=0;i<base->ncm;++i) {
            Params a,b; opt_params_reset(&a,NULL); opt_params_reset(&b,NULL);
            add_cm(&a,base->cm[i].order,base->cm[i].den,base->cm[i].gamma); a.cm[0].inverted=base->cm[i].inverted;
            add_cm(&b,one->cm[0].order,one->cm[0].den,one->cm[0].gamma); b.cm[0].inverted=one->cm[0].inverted;
            if(opt_same_model_sets(&a,&b)) return 1;
        }
    }
    if (one->ntcm == 1 && !one->ncm && !one->ndm) {
        for (uint32_t i=0;i<base->ntcm;++i)
            if(base->tcm[i].order==one->tcm[0].order&&base->tcm[i].den==one->tcm[0].den&&base->tcm[i].edits==one->tcm[0].edits&&base->tcm[i].inverted==one->tcm[0].inverted&&fabs(base->tcm[i].gamma-one->tcm[0].gamma)<1e-12) return 1;
    }
    if (one->ndm == 1 && !one->ncm && !one->ntcm) {
        for (uint32_t i=0;i<base->ndm;++i) if(base->dm[i].order==one->dm[0].order&&base->dm[i].max_distance==one->dm[0].max_distance) return 1;
    }
    return 0;
}

static int opt_merge_models(Params *dst, const Params *a, const Params *b, const Params *ctrl) {
    opt_params_reset(dst, ctrl);
    opt_copy_models(dst, a);
    if (b->ncm && dst->ncm + b->ncm > CMDIS_MAX_CM) return 0;
    if (b->ntcm && dst->ntcm + b->ntcm > CMDIS_MAX_TCM) return 0;

    if (b->ndm && dst->ndm + b->ndm > CMDIS_MAX_DM) return 0;

    for(uint32_t i=0;i<b->ncm;++i) { add_cm(dst,b->cm[i].order,b->cm[i].den,b->cm[i].gamma); dst->cm[dst->ncm-1].inverted=b->cm[i].inverted; }
    for(uint32_t i=0;i<b->ntcm;++i) { add_tcm(dst,b->tcm[i].order,b->tcm[i].den,b->tcm[i].gamma,b->tcm[i].edits); dst->tcm[dst->ntcm-1].inverted=b->tcm[i].inverted; }

    for(uint32_t i=0;i<b->ndm;++i) add_dm(dst,b->dm[i].order,b->dm[i].max_distance,b->dm[i].alpha,b->dm[i].mix_gamma,b->dm[i].gamma);

    dst->lr = 0.0;
    dst->hs = ctrl ? ctrl->hs : CMDIS_DEFAULT_HS;
    dst->hs2 = ctrl ? ctrl->hs2 : CMDIS_DEFAULT_HS2;
    return 1;
}

static void opt_add_single_library(CandidateVec *lib, const Params *ctrl) {
    static const uint32_t cm_orders[] = {0,1,2,4,6,8,12,13,16,20,24,32};
    for (size_t i=0;i<sizeof(cm_orders)/sizeof(cm_orders[0]);++i) {
        uint32_t o=cm_orders[i];
        static const uint32_t dens[] = {1u,20u,200u};
        for (unsigned d=0;d<sizeof(dens)/sizeof(dens[0]);++d) {
            char lab[96]; snprintf(lab,sizeof lab,"CM%u-d%u",o,dens[d]);
            OptCandidate*c=cv_push(lib,lab); opt_params_reset(&c->p,ctrl); add_cm(&c->p,o,dens[d],0.96);
            if (o > 0) {
                snprintf(lab,sizeof lab,"CM%u-d%u-both",o,dens[d]); c=cv_push(lib,lab); opt_params_reset(&c->p,ctrl); add_cm(&c->p,o,dens[d],0.96); c->p.cm[0].inverted=1;
                snprintf(lab,sizeof lab,"CM%u-d%u-inv",o,dens[d]); c=cv_push(lib,lab); opt_params_reset(&c->p,ctrl); add_cm(&c->p,o,dens[d],0.96); c->p.cm[0].inverted=2;
            }
        }
    }
    static const uint32_t t_orders[] = {4,8,12,16,20,24};
    static const uint32_t t_dens[] = {1u,20u,200u};
    static const uint32_t t_edits[] = {1u,2u,3u};
    for(size_t i=0;i<sizeof(t_orders)/sizeof(t_orders[0]);++i) {
        uint32_t o=t_orders[i];
        for(unsigned d=0;d<sizeof(t_dens)/sizeof(t_dens[0]);++d) {
            for(unsigned e=0;e<sizeof(t_edits)/sizeof(t_edits[0]);++e) {
                char lab[96];
                snprintf(lab,sizeof lab,"TCM%u-d%u-e%u",o,t_dens[d],t_edits[e]);
                OptCandidate*c=cv_push(lib,lab); opt_params_reset(&c->p,ctrl);
                add_tcm(&c->p,o,t_dens[d],0.96,t_edits[e]);
                snprintf(lab,sizeof lab,"TCM%u-d%u-e%u-both",o,t_dens[d],t_edits[e]);
                c=cv_push(lib,lab); opt_params_reset(&c->p,ctrl);
                add_tcm(&c->p,o,t_dens[d],0.96,t_edits[e]); c->p.tcm[0].inverted=1;
                snprintf(lab,sizeof lab,"TCM%u-d%u-e%u-inv",o,t_dens[d],t_edits[e]);
                c=cv_push(lib,lab); opt_params_reset(&c->p,ctrl);
                add_tcm(&c->p,o,t_dens[d],0.96,t_edits[e]); c->p.tcm[0].inverted=2;
            }
        }
    }
    static const uint32_t dm_dist[] = {64u,256u,1024u,4096u,65536u};
    for(uint32_t order=1;order<=3;++order) for(unsigned j=0;j<sizeof(dm_dist)/sizeof(dm_dist[0]);++j) {
        uint32_t md=dm_dist[j]; char lab[96]; snprintf(lab,sizeof lab,"DM%u-d%u",order,md);
        OptCandidate*c=cv_push(lib,lab); opt_params_reset(&c->p,ctrl); add_dm(&c->p,order,md,0.10,0.95,0.90);
    }
}

static void argv_add(char **av, int *ac, char store[][128], int *ns, const char *fmt, ...) {
    if (*ac >= 250 || *ns >= 120) die("internal optimizer argv overflow");
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(store[*ns], 128, fmt, ap);
    va_end(ap);
    av[(*ac)++] = store[(*ns)++];
}

static double opt_trunc_real3(double x) {
    /* Optimizer search/child-command canonical precision: at most 3 decimal
       places, by truncation (not rounding).  The tiny epsilon prevents values
       that are mathematically exact decimals, such as 0.9, from becoming
       0.899 only because of binary floating-point representation. */
    if (!isfinite(x)) return x;
    double y = trunc(x * 1000.0 + (x >= 0.0 ? 1e-9 : -1e-9)) / 1000.0;
    if (fabs(y) < 0.0005) y = 0.0;
    return y;
}

static void opt_fmt_real3(char *buf, size_t n, double x) {
    x = opt_trunc_real3(x);
    snprintf(buf, n, "%.3f", x);
    char *dot = strchr(buf, '.');
    if (dot) {
        char *e = buf + strlen(buf) - 1;
        while (e > dot && *e == '0') *e-- = '\0';
        if (e == dot) *e = '\0';
    }
}

static void opt_canonicalize_real3(Params *p) {
    p->lr = opt_trunc_real3(p->lr);
    for (uint32_t i=0;i<p->ncm;++i)
        p->cm[i].gamma = opt_trunc_real3(p->cm[i].gamma);
    for (uint32_t i=0;i<p->ntcm;++i)
        p->tcm[i].gamma = opt_trunc_real3(p->tcm[i].gamma);

    for (uint32_t i=0;i<p->ndm;++i) {
        p->dm[i].alpha = opt_trunc_real3(p->dm[i].alpha);
        p->dm[i].mix_gamma = opt_trunc_real3(p->dm[i].mix_gamma);
        p->dm[i].gamma = opt_trunc_real3(p->dm[i].gamma);
    }

}

/* Linux resident-memory guard for isolated optimizer workers.
   RSS is checked by the parent every ~50 ms; it is not a cgroup hard limit.
   Default disabled; no changes to non-optimizer encoding/decoding. */
static double cmdis_opt_worker_ram_guard_mb = 0.0;
static double estimator_rss_mib(pid_t pid) {
#if defined(__linux__)
    char path[64], line[256];
    snprintf(path,sizeof(path),"/proc/%ld/status",(long)pid);
    FILE *f=fopen(path,"r");
    if(!f) return -1.0;
    double rss=-1.0;
    while(fgets(line,sizeof(line),f)) {
        unsigned long long kb;
        if(sscanf(line,"VmRSS: %llu kB",&kb)==1) {
            rss=(double)kb/1024.0;
            break;
        }
    }
    fclose(f);
    return rss;
#else
    UNUSED(pid);
    return -1.0;
#endif
}

static int spawn_estimate_candidate(const char *self, const char *input,
                                    OptCandidate *c, double timeout) {
    c->valid=0; c->error[0]=0;
    char *av[256];
    char store[120][128];
    int ac=0, ns=0;
    av[ac++]=(char*)self;
    av[ac++]="--estimate-machine";
    argv_add(av,&ac,store,&ns,"-lr"); { char z[32]; opt_fmt_real3(z,sizeof z,c->p.lr); argv_add(av,&ac,store,&ns,"%s",z); }
    argv_add(av,&ac,store,&ns,"-hs"); argv_add(av,&ac,store,&ns,"%u",c->p.hs);
    argv_add(av,&ac,store,&ns,"-hs2"); argv_add(av,&ac,store,&ns,"%u",c->p.hs2);
    argv_add(av,&ac,store,&ns,"--nn-mode"); av[ac++]=(char*)nn_mode_name(c->p.nn_mode);
    argv_add(av,&ac,store,&ns,"--nn-features"); av[ac++]=(char*)nn_features_name(c->p.nn_features);
    if(c->p.lr_mode!=LR_CONSTANT && c->p.lr>0.0){
        argv_add(av,&ac,store,&ns,"--lr-mode"); av[ac++]=(char*)lr_mode_name(c->p.lr_mode);
        argv_add(av,&ac,store,&ns,"--lr-end");argv_add(av,&ac,store,&ns,"%.9g",c->p.lr_end);
        argv_add(av,&ac,store,&ns,"--lr-decay-bases");argv_add(av,&ac,store,&ns,"%"PRIu64,c->p.lr_decay_bases);
    }
    /* Match estimator cache policy to the candidate (and final output CLI). */
    argv_add(av,&ac,store,&ns,"--hash-cache-mb");
    argv_add(av,&ac,store,&ns,"%u",c->p.hash_cache_mb?c->p.hash_cache_mb:CMDIS_HASH_CACHE_MB_DEFAULT);
    argv_add(av,&ac,store,&ns,"--hash-cache-ways");
    argv_add(av,&ac,store,&ns,"%u",c->p.hash_cache_ways?c->p.hash_cache_ways:CMDIS_HASH_CACHE_WAYS_DEFAULT);
    for(uint32_t i=0;i<c->p.ncm;++i) {
        av[ac++]="-cm"; { char z[32]; opt_fmt_real3(z,sizeof z,c->p.cm[i].gamma); argv_add(av,&ac,store,&ns,"%u:%u:%s:%u",c->p.cm[i].order,c->p.cm[i].den,z,c->p.cm[i].inverted); }
    }
    for(uint32_t i=0;i<c->p.ntcm;++i) {
        av[ac++]="-tcm"; { char z[32]; opt_fmt_real3(z,sizeof z,c->p.tcm[i].gamma); argv_add(av,&ac,store,&ns,"%u:%u:%s:%u:%u",c->p.tcm[i].order,c->p.tcm[i].den,z,c->p.tcm[i].edits,c->p.tcm[i].inverted); }
    }

    for(uint32_t i=0;i<c->p.ndm;++i) {
        const DistanceClass*d=&c->p.dm[i];
        av[ac++]=(d->order==1u)?"-dm1":(d->order==2u)?"-dm2":"-dm3";
        { char a[32],b[32],g[32]; opt_fmt_real3(a,sizeof a,d->alpha); opt_fmt_real3(b,sizeof b,d->mix_gamma); opt_fmt_real3(g,sizeof g,d->gamma); argv_add(av,&ac,store,&ns,"%u:%s:%s:%s",d->max_distance,a,b,g); }
    }

    if(c->p.reference_arg){av[ac++]="--reference";av[ac++]=(char*)c->p.reference_arg;}
    if(c->p.relative_only)av[ac++]="--relative-only";
    av[ac++]=(char*)input;
    av[ac]=NULL;

    int pipefd[2];
    if (pipe(pipefd)!=0) {snprintf(c->error,sizeof c->error,"pipe: %s",strerror(errno));return 0;}
    posix_spawn_file_actions_t fa;
    if (posix_spawn_file_actions_init(&fa)!=0) { close(pipefd[0]); close(pipefd[1]); return 0; }
    posix_spawn_file_actions_adddup2(&fa,pipefd[1],STDOUT_FILENO);
    posix_spawn_file_actions_addclose(&fa,pipefd[0]);
    posix_spawn_file_actions_addclose(&fa,pipefd[1]);
    pid_t pid;
    int rc=posix_spawnp(&pid,self,&fa,NULL,av,environ);
    posix_spawn_file_actions_destroy(&fa);
    close(pipefd[1]);
    if(rc!=0){ close(pipefd[0]); snprintf(c->error,sizeof c->error,"spawn: %s",strerror(rc));return 0; }

    /* Nonblocking pipe + WNOHANG: one pathological estimator must never
       block the entire optimizer indefinitely. Timeout is per subprocess. */
    int flags=fcntl(pipefd[0],F_GETFL,0);
    if(flags>=0) (void)fcntl(pipefd[0],F_SETFL,flags|O_NONBLOCK);
    char buf[512];size_t used=0;int status=0,done=0,eof=0,timed_out=0;
    double began=monotonic_seconds();
    int memory_exceeded=0; double detected_rss_mb=0.0;
    while(!done || !eof){
        if(!eof){
            for(;;){
                char extra[256];char *dst=used+1u<sizeof buf ? buf+used:extra;
                size_t avail=used+1u<sizeof buf ? sizeof(buf)-1u-used:sizeof extra;
                ssize_t n=read(pipefd[0],dst,avail);
                if(n>0){if(dst!=extra)used+=(size_t)n;continue;}
                if(n==0){eof=1;break;}
                if(errno==EINTR)continue;
                if(errno==EAGAIN||errno==EWOULDBLOCK)break;
                eof=1;break;
            }
        }
        if(!done){
            pid_t w=waitpid(pid,&status,WNOHANG);
            if(w==pid)done=1;
            else if(w<0&&errno!=EINTR){done=1;snprintf(c->error,sizeof c->error,"waitpid: %s",strerror(errno));}
        }
        if(done&&eof)break;
        if(!done && cmdis_opt_worker_ram_guard_mb>0.0){
            double rss=estimator_rss_mib(pid);
            if(rss>cmdis_opt_worker_ram_guard_mb){
                memory_exceeded=1; detected_rss_mb=rss;
                (void)kill(pid,SIGKILL);
                while(waitpid(pid,&status,0)<0 && errno==EINTR){}
                done=1;
                break;
            }
        }
        if(monotonic_seconds()-began>=timeout){
            timed_out=1;
            if(!done){
                (void)kill(pid,SIGKILL);
                while(waitpid(pid,&status,0)<0 && errno==EINTR){}
                done=1;
            }
            break;
        }
        struct pollfd pfd={.fd=pipefd[0],.events=POLLIN|POLLHUP};
        (void)poll(&pfd,1,50);
    }
    buf[used]='\0';close(pipefd[0]);
    if(memory_exceeded){snprintf(c->error,sizeof c->error,"worker RSS %.1f MiB > limit %.1f MiB",
                                 detected_rss_mb,cmdis_opt_worker_ram_guard_mb);return 0;}
    if(timed_out){snprintf(c->error,sizeof c->error,"timeout after %.1fs",timeout);return 0;}
    if(!WIFEXITED(status)||WEXITSTATUS(status)!=0){
        if(!c->error[0]){
            if(WIFSIGNALED(status))snprintf(c->error,sizeof c->error,"killed by signal %d",WTERMSIG(status));
            else snprintf(c->error,sizeof c->error,"child exit status %d",WIFEXITED(status)?WEXITSTATUS(status):-1);
        }
        return 0;
    }
    double bpb=0,sec=0,cpu=0,ram=0,bits=0; uint64_t syms=0;
    if(sscanf(buf,"ESTIMATE bpb=%lf seconds=%lf cpu=%lf ram_mb=%lf bits=%lf symbols=%"SCNu64,
              &bpb,&sec,&cpu,&ram,&bits,&syms)!=6){
        snprintf(c->error,sizeof c->error,"malformed child output: %.80s",buf);
        return 0;
    }
    c->er.bpb=bpb; c->er.seconds=sec; c->er.cpu_seconds=cpu;
    c->er.ram_mb=ram; c->er.bits=bits; c->er.symbols=syms;
    c->valid=isfinite(bpb)&&isfinite(sec)&&isfinite(cpu)&&isfinite(ram)&&
             bpb>=0.0&&sec>=0.0&&cpu>=0.0&&ram>=0.0&&syms>0;
    if(!c->valid)snprintf(c->error,sizeof c->error,"invalid/nonfinite estimator metrics");
    return c->valid;
}

static int cmdis_opt_show_progress = 0;
typedef struct {
    OptCandidate *cands;
    size_t n;
    size_t next;
    size_t completed;
    double best_bpb;
    pthread_mutex_t lock;
    const char *self;
    const char *input;
    double timeout;
} EvalPool;

static void *eval_worker(void *vp) {
    EvalPool *ep=(EvalPool*)vp;
    for(;;) {
        size_t i;
        pthread_mutex_lock(&ep->lock);
        i=ep->next++;
        pthread_mutex_unlock(&ep->lock);
        if(i>=ep->n) break;
        spawn_estimate_candidate(ep->self,ep->input,&ep->cands[i],ep->timeout);
        if (cmdis_opt_show_progress) {
            pthread_mutex_lock(&ep->lock);
            ep->completed++;
            if(ep->cands[i].valid && ep->cands[i].er.bpb < ep->best_bpb)
                ep->best_bpb = ep->cands[i].er.bpb;
            if(ep->completed % 25u == 0u || ep->completed == ep->n)
                fprintf(stderr,"  optimizer evaluated %zu/%zu in current batch; best so far: %s",
                        ep->completed,ep->n,isfinite(ep->best_bpb)?"":"not yet available\n");
            if((ep->completed % 25u == 0u || ep->completed == ep->n) && isfinite(ep->best_bpb))
                fprintf(stderr,"%.9f bpb (current sample)\n",ep->best_bpb);
            pthread_mutex_unlock(&ep->lock);
        }
    }
    return NULL;
}

static void evaluate_candidates(OptCandidate *c, size_t n, const char *self,
                                const char *input, uint32_t threads,double timeout) {
    if(!n) return;
    /* Make the search space itself 3-decimal canonical, so the estimator
       subprocess command line, measured candidate and final reported command
       are identical. */
    for (size_t i=0; i<n; ++i) opt_canonicalize_real3(&c[i].p);
    if(!threads) threads=1;
    if(threads>n) threads=(uint32_t)n;
    EvalPool ep;
    memset(&ep,0,sizeof ep); ep.best_bpb=HUGE_VAL; ep.cands=c; ep.n=n; ep.self=self; ep.input=input; ep.timeout=timeout;
    pthread_mutex_init(&ep.lock,NULL);
    pthread_t *th=xcalloc(threads,sizeof(*th));
    for(uint32_t i=0;i<threads;++i)
        if(pthread_create(&th[i],NULL,eval_worker,&ep)!=0) die("pthread_create failed");
    for(uint32_t i=0;i<threads;++i) pthread_join(th[i],NULL);
    pthread_mutex_destroy(&ep.lock); free(th);
}

static void score_candidates(OptCandidate *c, size_t n, const Params *ctrl) {
    double fastest=HUGE_VAL;
    for(size_t i=0;i<n;++i) if(c[i].valid&&c[i].er.cpu_seconds>0.0&&c[i].er.cpu_seconds<fastest) fastest=c[i].er.cpu_seconds;
    if(!isfinite(fastest)) fastest=1.0;
    for(size_t i=0;i<n;++i) {
        if(!c[i].valid){ c[i].score=HUGE_VAL; continue; }
        double tr=c[i].er.cpu_seconds/fastest;
        if(tr<1.0) tr=1.0;
        double ram_pen=0.0;
        if(c[i].er.ram_mb>ctrl->ram_budget_mb)
            ram_pen=log2(c[i].er.ram_mb/ctrl->ram_budget_mb);
        c[i].score=c[i].er.bpb + ctrl->time_weight*log2(tr) + ram_pen;
    }
}

static int cmp_score(const void *A,const void *B){
    const OptCandidate*a=A,*b=B;
    if(a->score<b->score) return -1;
    if(a->score>b->score) return 1;
    return a->er.bpb<b->er.bpb?-1:a->er.bpb>b->er.bpb?1:0;
}
static int cmp_bpb(const void *A,const void *B){
    const OptCandidate*a=A,*b=B;
    if(!a->valid&&!b->valid)return 0;
    if(!a->valid)return 1;
    if(!b->valid)return -1;
    return a->er.bpb<b->er.bpb?-1:a->er.bpb>b->er.bpb?1:0;
}

static int candidate_dominates(const OptCandidate *a,const OptCandidate*b){
    if(!a->valid||!b->valid) return 0;
    int le=a->er.bpb<=b->er.bpb&&a->er.cpu_seconds<=b->er.cpu_seconds&&a->er.ram_mb<=b->er.ram_mb;
    int lt=a->er.bpb<b->er.bpb||a->er.cpu_seconds<b->er.cpu_seconds||a->er.ram_mb<b->er.ram_mb;
    return le&&lt;
}
static void mark_pareto(OptCandidate*c,size_t n){
    for(size_t i=0;i<n;++i){ c[i].pareto=c[i].valid; if(!c[i].valid) continue;
        for(size_t j=0;j<n;++j) if(i!=j&&candidate_dominates(&c[j],&c[i])){ c[i].pareto=0; break; }
    }
}

static char *make_distributed_sample(const char *input, uint64_t want) {
    int fd=open(input,O_RDONLY); if(fd<0) die_errno("open optimizer input");
    uint64_t n=file_size_fd(fd);
    if(!n){ close(fd); die("cannot optimize an empty file"); }
    if(want>n) want=n;
    char tmpl[]="/tmp/cmdis-opt-sample-XXXXXX";
    int ofd=mkstemp(tmpl); if(ofd<0) die_errno("mkstemp optimizer sample");
    uint8_t *data=mmap(NULL,(size_t)n,PROT_READ,MAP_PRIVATE,fd,0);
    if(data==MAP_FAILED) die_errno("mmap optimizer input");
    if(want==n) {
        uint64_t off=0;
        while(off<n){ ssize_t w=write(ofd,data+off,(size_t)((n-off)>(1u<<20)?(1u<<20):(n-off))); if(w<0){if(errno==EINTR)continue;die_errno("write sample");} off+=(uint64_t)w; }
    } else {
        uint32_t blocks=16u;
        if(want<blocks*4096u) blocks=(uint32_t)(want/4096u);
        if(blocks<1u) blocks=1u;
        uint64_t done=0;
        for(uint32_t b=0;b<blocks;++b){
            uint64_t len=(want-done)/(blocks-b);
            uint64_t maxstart=n-len;
            uint64_t pos=(blocks==1u)?(n-len)/2u:(uint64_t)b*maxstart/(blocks-1u);
            uint64_t o=0;
            while(o<len){ ssize_t w=write(ofd,data+pos+o,(size_t)((len-o)>(1u<<20)?(1u<<20):(len-o))); if(w<0){if(errno==EINTR)continue;die_errno("write sample");} o+=(uint64_t)w; }
            done+=len;
        }
    }
    if(fsync(ofd)!=0) die_errno("fsync sample");
    close(ofd); munmap(data,(size_t)n); close(fd);
    return strdup(tmpl);
}

static void print_candidate_cli(FILE *f,const char*self,const char*input,const OptCandidate*c){
    char a[32],b[32],g[32];
    opt_fmt_real3(a,sizeof a,c->p.lr);
    fprintf(f,"%s -v -f -lr %s -hs %u -hs2 %u --nn-mode %s --nn-features %s --hash-cache-mb %u --hash-cache-ways %u",self,a,c->p.hs,c->p.hs2,nn_mode_name(c->p.nn_mode),nn_features_name(c->p.nn_features),c->p.hash_cache_mb?c->p.hash_cache_mb:CMDIS_HASH_CACHE_MB_DEFAULT,c->p.hash_cache_ways?c->p.hash_cache_ways:CMDIS_HASH_CACHE_WAYS_DEFAULT);
    if(c->p.lr_mode!=LR_CONSTANT && c->p.lr>0.0)
        fprintf(f," --lr-mode %s --lr-end %.9g --lr-decay-bases %"PRIu64,
                lr_mode_name(c->p.lr_mode),c->p.lr_end,c->p.lr_decay_bases);
    for(uint32_t i=0;i<c->p.ncm;++i) {
        opt_fmt_real3(g,sizeof g,c->p.cm[i].gamma);
        fprintf(f," -cm %u:%u:%s:%u",c->p.cm[i].order,c->p.cm[i].den,g,c->p.cm[i].inverted);
    }
    for(uint32_t i=0;i<c->p.ntcm;++i) {
        opt_fmt_real3(g,sizeof g,c->p.tcm[i].gamma);
        fprintf(f," -tcm %u:%u:%s:%u:%u",c->p.tcm[i].order,c->p.tcm[i].den,g,c->p.tcm[i].edits,c->p.tcm[i].inverted);
    }

    for(uint32_t i=0;i<c->p.ndm;++i){
        const DistanceClass*d=&c->p.dm[i];
        char m[32]; opt_fmt_real3(a,sizeof a,d->alpha); opt_fmt_real3(b,sizeof b,d->mix_gamma); opt_fmt_real3(m,sizeof m,d->gamma);
        fprintf(f," -dm%u %u:%s:%s:%s",d->order,d->max_distance,a,b,m);
    }

    if(c->p.reference_arg)fprintf(f," --reference %s",c->p.reference_arg);
    if(c->p.relative_only)fprintf(f," --relative-only");
    fprintf(f," %s",input);
}

static void add_unique_candidate(CandidateVec *dst,const OptCandidate*c);

static int opt_single_family(const Params *p) {
    uint32_t total=p->ncm+p->ntcm+p->ndm;
    if(total!=1u) return -1;
    if(p->ncm==1) return 0;
    if(p->ntcm==1) return 1;

    if(p->ndm==1) return 1+(int)p->dm[0].order; /* 2,3,4 */

    return -1;
}

static void racing_reduce(CandidateVec *cv,size_t target){
    if(target>=cv->n) return;
    CandidateVec out={0};
    /* Keep one representative of every family so a model class is not erased
       only because it is weak in isolation on the smallest sample. */
    for(int fam=0;fam<(int)CMDIS_OPT_FAMILY_COUNT;++fam){
        OptCandidate *best=NULL;
        for(size_t i=0;i<cv->n;++i) if(cv->v[i].valid&&opt_single_family(&cv->v[i].p)==fam)
            if(!best||cv->v[i].score<best->score) best=&cv->v[i];
        if(best) add_unique_candidate(&out,best);
    }
    OptCandidate *tmp=xmalloc(cv->n*sizeof(*tmp)); memcpy(tmp,cv->v,cv->n*sizeof(*tmp));
    qsort(tmp,cv->n,sizeof(*tmp),cmp_score);
    for(size_t i=0;i<cv->n&&out.n<target;++i) if(tmp[i].valid) add_unique_candidate(&out,&tmp[i]);
    free(tmp); free(cv->v); *cv=out;
}

static void select_top_union(OptCandidate *src,size_t n,CandidateVec*out,size_t by_score,size_t by_bpb){
    OptCandidate *tmp=xmalloc(n*sizeof(*tmp)); memcpy(tmp,src,n*sizeof(*tmp));
    qsort(tmp,n,sizeof(*tmp),cmp_score);
    for(size_t i=0;i<n&&i<by_score;++i) if(tmp[i].valid){ OptCandidate*c=cv_push(out,tmp[i].label); *c=tmp[i]; }
    qsort(tmp,n,sizeof(*tmp),cmp_bpb);
    for(size_t i=0;i<n&&i<by_bpb;++i) if(tmp[i].valid){
        int dup=0; for(size_t j=0;j<out->n;++j) if(opt_same_model_sets(&out->v[j].p,&tmp[i].p)){dup=1;break;}
        if(!dup){ OptCandidate*c=cv_push(out,tmp[i].label); *c=tmp[i]; }
    }
    free(tmp);
}

static void add_mutation(CandidateVec *v,const OptCandidate*base,const char*lab){
    OptCandidate*c=cv_push(v,lab); *c=*base; c->valid=0; c->pareto=0; c->score=HUGE_VAL; snprintf(c->label,sizeof c->label,"%s",lab);
}

static void build_local_mutations(const OptCandidate *base,CandidateVec *v,unsigned refinement){
    char lab[96];
    double div = ldexp(1.0, (int)(refinement % 6u));
    double cm_gstep = 0.02/div;

    for(uint32_t i=0;i<base->p.ncm;++i){
        const CModel*m=&base->p.cm[i];
        if(m->order>0){snprintf(lab,sizeof lab,"CM%u order-",i+1);add_mutation(v,base,lab);v->v[v->n-1].p.cm[i].order=m->order>=2?m->order-2:0;}
        if(m->order<CMDIS_MAX_ORDER){snprintf(lab,sizeof lab,"CM%u order+",i+1);add_mutation(v,base,lab);v->v[v->n-1].p.cm[i].order=m->order+2<=CMDIS_MAX_ORDER?m->order+2:CMDIS_MAX_ORDER;}
        snprintf(lab,sizeof lab,"CM%u den/2",i+1);add_mutation(v,base,lab);v->v[v->n-1].p.cm[i].den=m->den>1?m->den/2:1;
        snprintf(lab,sizeof lab,"CM%u den*2",i+1);add_mutation(v,base,lab);v->v[v->n-1].p.cm[i].den=m->den<=32767?m->den*2:m->den;
        snprintf(lab,sizeof lab,"CM%u gamma-",i+1);add_mutation(v,base,lab);v->v[v->n-1].p.cm[i].gamma=fmax(0.0,m->gamma-cm_gstep);
        snprintf(lab,sizeof lab,"CM%u gamma+",i+1);add_mutation(v,base,lab);v->v[v->n-1].p.cm[i].gamma=fmin(0.999,m->gamma+cm_gstep);
        if (m->order > 0) for(uint8_t mode=0; mode<=2u; ++mode) if(mode != m->inverted) {
            snprintf(lab,sizeof lab,"CM%u mode=%u",i+1,(unsigned)mode); add_mutation(v,base,lab); v->v[v->n-1].p.cm[i].inverted=mode;
        }
    }
    for(uint32_t i=0;i<base->p.ntcm;++i){
        const CModel*m=&base->p.tcm[i];
        snprintf(lab,sizeof lab,"TCM%u den/2",i+1);add_mutation(v,base,lab);v->v[v->n-1].p.tcm[i].den=m->den>1?m->den/2:1;
        snprintf(lab,sizeof lab,"TCM%u den*2",i+1);add_mutation(v,base,lab);v->v[v->n-1].p.tcm[i].den=m->den<=32767?m->den*2:m->den;
        snprintf(lab,sizeof lab,"TCM%u gamma-",i+1);add_mutation(v,base,lab);v->v[v->n-1].p.tcm[i].gamma=fmax(0.0,m->gamma-cm_gstep);
        snprintf(lab,sizeof lab,"TCM%u gamma+",i+1);add_mutation(v,base,lab);v->v[v->n-1].p.tcm[i].gamma=fmin(0.999,m->gamma+cm_gstep);
        if(m->edits<4){snprintf(lab,sizeof lab,"TCM%u edits+",i+1);add_mutation(v,base,lab);v->v[v->n-1].p.tcm[i].edits=m->edits+1;}
        if (m->order > 0) for(uint8_t mode=0; mode<=2u; ++mode) if(mode != m->inverted) {
            snprintf(lab,sizeof lab,"TCM%u mode=%u",i+1,(unsigned)mode); add_mutation(v,base,lab); v->v[v->n-1].p.tcm[i].inverted=mode;
        }
    }
    for(uint32_t i=0;i<base->p.ndm;++i){
        const DistanceClass*d=&base->p.dm[i];
        snprintf(lab,sizeof lab,"DM%u dist/2",d->order);add_mutation(v,base,lab);v->v[v->n-1].p.dm[i].max_distance=d->max_distance>2?d->max_distance/2:1;
        snprintf(lab,sizeof lab,"DM%u dist*2",d->order);add_mutation(v,base,lab);v->v[v->n-1].p.dm[i].max_distance=d->max_distance<=32767?d->max_distance*2:d->max_distance;
        snprintf(lab,sizeof lab,"DM%u alpha/2",d->order);add_mutation(v,base,lab);v->v[v->n-1].p.dm[i].alpha=fmax(0.001,d->alpha*0.5);
        snprintf(lab,sizeof lab,"DM%u alpha*2",d->order);add_mutation(v,base,lab);v->v[v->n-1].p.dm[i].alpha=fmin(1.0,d->alpha*2.0);
    }
}

static void add_unique_candidate(CandidateVec *dst,const OptCandidate*c){
    for(size_t i=0;i<dst->n;++i) if(opt_same_model_sets(&dst->v[i].p,&c->p)) return;
    OptCandidate*n=cv_push(dst,c->label); *n=*c;
}

/* Produce only safe model options; drop the program and input filename. */
static char *optimizer_candidate_params(const char *self,const char *input,
                                         const OptCandidate *c){
    char *cmd=NULL;size_t n=0;
    FILE *m=open_memstream(&cmd,&n);if(!m)die_errno("open optimizer command buffer");
    print_candidate_cli(m,self,input,c);
    if(fclose(m)!=0)die_errno("close optimizer command buffer");
    char *begin=strstr(cmd," -lr ");
    if(!begin)die("missing -lr in optimized command");
    begin++;
    size_t len=strlen(begin),tail=strlen(input);
    if(len<tail+1u||begin[len-tail-1u]!=' '||strcmp(begin+len-tail,input))
        die("invalid optimizer command tail");
    begin[len-tail-1u]=0;
    /* Cache stores only model flags; references are supplied by the caller. */
    char *rflag=strstr(begin," --reference ");
    if(rflag)*rflag=0;
    char *relflag=strstr(begin," --relative-only");
    if(relflag)*relflag=0;
    char *ret=strdup(begin);if(!ret)die_errno("strdup optimized flags");
    free(cmd);return ret;
}
static void optimizer_cache_checkpoint(const Params *ctrl,const char *self,
                                       uint32_t crc,const char *variant,
                                       const OptCandidate *c){
    if(!ctrl->inteligent_file || !c || !c->valid)return;
    char *params=optimizer_candidate_params(self,ctrl->input,c);
    char refkey[24];
    if(ctrl->reference_arg)snprintf(refkey,sizeof refkey,"%016"PRIX64,ctrl->reference_hash);
    else snprintf(refkey,sizeof refkey,"no-ref");
    cmdis_cache_update(ctrl->inteligent_file,crc,c->er.bpb,params,variant,refkey,
                    ctrl->relative_only?"relative-only":"adaptive");
    free(params);
}
/* Print AND checkpoint best and balanced separately after each search stage.
   Scores are recomputed on the current comparison population, so bpb and
   score are distinguished; these are sample estimates until full validation. */
static void optimizer_report_round(const char *name,OptCandidate*c,size_t n,
                                   const Params*ctrl,const char*self,uint32_t crc){
    score_candidates(c,n,ctrl);
    OptCandidate *best=NULL,*balanced=NULL;
    for(size_t i=0;i<n;++i)if(c[i].valid){
        if(!best || c[i].er.bpb<best->er.bpb)best=&c[i];
        if(!balanced || c[i].score<balanced->score)balanced=&c[i];
    }
    if(balanced){
        fprintf(stderr,"%-18s balanced: %.6f bpb cpu=%.3fs %.1fMB score=%.6f [%s]\n",
                name,balanced->er.bpb,balanced->er.cpu_seconds,balanced->er.ram_mb,
                balanced->score,balanced->label);
        fprintf(stderr,"  balanced command: ");
        print_candidate_cli(stderr,self,ctrl->input,balanced);fputc('\n',stderr);
    }else fprintf(stderr,"%-18s balanced: no valid candidate\n",name);
    if(best){
        fprintf(stderr,"%-18s best:     %.6f bpb cpu=%.3fs %.1fMB [%s]\n",
                name,best->er.bpb,best->er.cpu_seconds,best->er.ram_mb,best->label);
        fprintf(stderr,"  best command:     ");
        print_candidate_cli(stderr,self,ctrl->input,best);fputc('\n',stderr);
    }else fprintf(stderr,"%-18s best: no valid candidate\n",name);
    optimizer_cache_checkpoint(ctrl,self,crc,"best",best);
    optimizer_cache_checkpoint(ctrl,self,crc,"balanced",balanced);
}

static uint32_t opt_model_count(const Params *p) {
    return p->ncm + p->ntcm + p->ndm;
}

static void optimize_file(Params *ctrl,const char*self){
#if !defined(__linux__)
    if(ctrl->opt_worker_ram_mb>0) die("--optimize-worker-ram-mb requires Linux /proc");
#endif
    cmdis_opt_worker_ram_guard_mb=ctrl->opt_worker_ram_mb;
    if(ctrl->reference_arg)ctrl->reference_hash=reference_fingerprint(ctrl->reference_arg);
    unsigned effort = ctrl->optimize_effort ? ctrl->optimize_effort : 1u;
    size_t beam_each = (effort == 9u) ? 24u : 2u * effort;
    if (beam_each > 24u) beam_each = 24u;
    unsigned max_models = CMDIS_DEFAULT_OPT_MAX_MODELS + 2u*(effort-1u);
    if (max_models > CMDIS_MAX_OPT_MODELS) max_models = CMDIS_MAX_OPT_MODELS;
    int fd=open(ctrl->input,O_RDONLY); if(fd<0) die_errno("open optimizer input");
    uint64_t fsize=file_size_fd(fd); close(fd);
    if(!fsize) die("cannot optimize an empty file");
    uint32_t crc=ctrl->inteligent_file ? cmdis_crc32_file(ctrl->input) : 0u;
    uint64_t s3=ctrl->sample_bytes; if(s3>fsize)s3=fsize;
    uint64_t s2=s3/4u; if(s2<65536u)s2=s3<65536u?s3:65536u;
    uint64_t s1=s3/16u; if(s1<32768u)s1=s3<32768u?s3:32768u;
    if(s2<s1)s2=s1;
    if(s3<s2)s3=s2;

    char *sample1=make_distributed_sample(ctrl->input,s1);
    char *sample2=(s2==s1)?strdup(sample1):make_distributed_sample(ctrl->input,s2);
    char *sample3=(s3==s2)?strdup(sample2):make_distributed_sample(ctrl->input,s3);

    cmdis_opt_show_progress = (effort >= 4u);
    fprintf(stderr,"CODIX optimizer: file=%"PRIu64" bytes, samples=%"PRIu64"/%"PRIu64"/%"PRIu64" bytes, threads=%u\n",fsize,s1,s2,s3,ctrl->threads);
    fprintf(stderr,"              RAM penalty budget=%.0f MB, worker RSS guard=%.0f MiB, hash cache=%u MiB, time weight=%.3g, effort=%u, parameter precision=0.001 (truncate)\n",ctrl->ram_budget_mb,ctrl->opt_worker_ram_mb,ctrl->hash_cache_mb,ctrl->time_weight,effort);

    CandidateVec lib={0}; opt_add_single_library(&lib,ctrl);
    if(ctrl->optimize_families != CMDIS_OPT_ALL_FAMILIES) {
        size_t write=0;
        for(size_t i=0;i<lib.n;++i) {
            int fam=opt_single_family(&lib.v[i].p);
            if(fam>=0 && (ctrl->optimize_families & (1u << fam))) {
                if(write!=i) lib.v[write]=lib.v[i];
                ++write;
            }
        }
        lib.n=write;
    }
    if(!lib.n) die("no optimizer candidates for selected model families");
    fprintf(stderr,"Stage 1/6: broad model racing (%zu candidates)\n",lib.n);
    evaluate_candidates(lib.v,lib.n,self,sample1,ctrl->threads,ctrl->opt_eval_timeout);
    optimizer_report_round("racing round 1",lib.v,lib.n,ctrl,self,crc);
    score_candidates(lib.v,lib.n,ctrl);
    size_t keep1=(lib.n+2u)/3u; if(keep1<12u&&lib.n>=12u)keep1=12u; if(keep1>lib.n)keep1=lib.n;
    racing_reduce(&lib,keep1);

    for(size_t i=0;i<lib.n;++i){lib.v[i].valid=0;lib.v[i].score=HUGE_VAL;}
    fprintf(stderr,"Stage 2/6: successive halving (%zu candidates)\n",lib.n);
    evaluate_candidates(lib.v,lib.n,self,sample2,ctrl->threads,ctrl->opt_eval_timeout);
    optimizer_report_round("racing round 2",lib.v,lib.n,ctrl,self,crc);
    score_candidates(lib.v,lib.n,ctrl);
    size_t keep2=(lib.n+2u)/3u; if(keep2<10u&&lib.n>=10u)keep2=10u; if(keep2>lib.n)keep2=lib.n;
    racing_reduce(&lib,keep2);

    for(size_t i=0;i<lib.n;++i){lib.v[i].valid=0;lib.v[i].score=HUGE_VAL;}
    fprintf(stderr,"Stage 3/6: final singleton race (%zu candidates)\n",lib.n);
    evaluate_candidates(lib.v,lib.n,self,sample3,ctrl->threads,ctrl->opt_eval_timeout);
    optimizer_report_round("racing round 3",lib.v,lib.n,ctrl,self,crc);
    score_candidates(lib.v,lib.n,ctrl);
    qsort(lib.v,lib.n,sizeof(*lib.v),cmp_score);

    CandidateVec beam={0};
    select_top_union(lib.v,lib.n,&beam,beam_each,beam_each);
    fprintf(stderr,"Stage 4/6: subset beam search (max %u models; beam %zu+%zu)\n",max_models,beam_each,beam_each);
    for(unsigned depth=2;depth<=max_models;++depth){
        CandidateVec ex={0};
        /* Re-evaluate current beam together with all one-model expansions so
           the relative CPU-time score has the same reference population and
           adding a model is never forced when the simpler solution is better. */
        for(size_t b=0;b<beam.n;++b){
            OptCandidate *keep=cv_push(&ex,beam.v[b].label);
            *keep=beam.v[b]; keep->valid=0; keep->score=HUGE_VAL;
            for(size_t j=0;j<lib.n;++j){
                if(opt_contains_singleton(&beam.v[b].p,&lib.v[j].p)) continue;
                char lab[96]; snprintf(lab,sizeof lab,"beam%u-%zu-%zu",depth,b,j);
                OptCandidate*c=cv_push(&ex,lab);
                if(!opt_merge_models(&c->p,&beam.v[b].p,&lib.v[j].p,ctrl)){ex.n--;continue;}
            }
        }
        if(!ex.n){cv_free(&ex);break;}
        evaluate_candidates(ex.v,ex.n,self,sample3,ctrl->threads,ctrl->opt_eval_timeout);
        score_candidates(ex.v,ex.n,ctrl);
        CandidateVec nb={0}; select_top_union(ex.v,ex.n,&nb,beam_each,beam_each);
        if(!nb.n){cv_free(&ex);cv_free(&nb);break;}
        int grew=0;
        for(size_t i=0;i<nb.n;++i) if(opt_model_count(&nb.v[i].p)>=depth) { grew=1; break; }
        double new_best=HUGE_VAL;
        for(size_t i=0;i<nb.n;++i)if(nb.v[i].score<new_best)new_best=nb.v[i].score;
        fprintf(stderr,"  depth %u: %zu candidates, best score %.6f%s\n",depth,ex.n,new_best,grew?"":" (no useful addition)");
        char depth_name[64];snprintf(depth_name,sizeof depth_name,"beam depth %u",depth);
        optimizer_report_round(depth_name,nb.v,nb.n,ctrl,self,crc);
        cv_free(&beam); beam=nb; cv_free(&ex);
        if(!grew) break;
    }
    optimizer_report_round("subset search",beam.v,beam.n,ctrl,self,crc);

    unsigned refine_rounds = effort == 9u ? 24u : effort;
    fprintf(stderr,"Stage 5/6: local parameter search (%u refinement round%s)\n",refine_rounds,refine_rounds==1u?"":"s");
    CandidateVec seeds={0}, mut={0};
    for(unsigned round=0; round<refine_rounds; ++round) {
        cv_free(&seeds); cv_free(&mut);
        select_top_union(beam.v,beam.n,&seeds,beam_each,beam_each);
        for(size_t i=0;i<seeds.n;++i) {
            build_local_mutations(&seeds.v[i],&mut,round);
            OptCandidate keep=seeds.v[i]; keep.valid=0; keep.score=HUGE_VAL;
            add_unique_candidate(&mut,&keep);
        }
        for(size_t i=0;i<beam.n;++i){OptCandidate keep=beam.v[i]; keep.valid=0; keep.score=HUGE_VAL; add_unique_candidate(&mut,&keep);}
        if(!mut.n) break;
        evaluate_candidates(mut.v,mut.n,self,sample3,ctrl->threads,ctrl->opt_eval_timeout);
        score_candidates(mut.v,mut.n,ctrl);
        CandidateVec tuned={0}; select_top_union(mut.v,mut.n,&tuned,beam_each,beam_each);
        cv_free(&beam); beam=tuned;
        char rname[64]; snprintf(rname,sizeof rname,"local search %u",round+1u);
        optimizer_report_round(rname,beam.v,beam.n,ctrl,self,crc);
    }

    fprintf(stderr,"Stage 6/6: neural mixer tuning + full-file validation\n");
    CandidateVec nn={0};
    static const double lrs[]={0.0,0.005,0.01,0.02,0.03,0.04,0.06,0.08,0.10};
    static const uint32_t hss[]={16,24,32,40,48,64,80,96};
    size_t nlrs = effort==1u ? 4u : (effort==2u ? 7u : sizeof(lrs)/sizeof(lrs[0]));
    size_t nhss = effort==1u ? 3u : (effort==2u ? 6u : sizeof(hss)/sizeof(hss[0]));
    /* Effort 1 keeps the historical {0,.01,.03,.06} x {24,40,64}. */
    static const size_t lr_e1[]={0,2,4,6};
    static const size_t hs_e1[]={1,3,5};
    CandidateVec core={0}; select_top_union(beam.v,beam.n,&core,beam_each,beam_each);
    for(size_t i=0;i<core.n;++i){
        for(size_t ll=0;ll<nlrs;++ll){
            size_t l = effort==1u ? lr_e1[ll] : ll;
            if(lrs[l]==0.0){ OptCandidate*c=cv_push(&nn,"NN-off"); *c=core.v[i]; c->p.lr=0.0; c->p.lr_mode=LR_CONSTANT; c->p.hs2=0; c->valid=0; continue; }
            for(size_t hh=0;hh<nhss;++hh){
                size_t h = effort==1u ? hs_e1[hh] : hh;
                char lab[96];snprintf(lab,sizeof lab,"NN-lr%.3g-h%u",lrs[l],hss[h]);
                OptCandidate*c=cv_push(&nn,lab); *c=core.v[i]; c->p.lr=lrs[l]; c->p.hs=hss[h]; c->p.nn_mode=ctrl->nn_mode; c->p.nn_features=ctrl->nn_features; c->p.hs2=0; c->valid=0;
                if(effort>=2u){
                    for(unsigned mode=NN_SOFTMAX;mode<=NN_BAYES;++mode){
                        /* Bayes also runs a neural model and thus costs more; include at high effort. */
                        if(mode==NN_BAYES && effort<3u)continue;
                        unsigned fmax=effort>=4u ? 2u : 1u;
                        for(unsigned feat=0;feat<fmax;++feat){
                            snprintf(lab,sizeof lab,"NN-%s-%s-lr%.3g-h%u",nn_mode_name(mode),nn_features_name(feat),lrs[l],hss[h]);
                            OptCandidate*v=cv_push(&nn,lab); *v=core.v[i]; v->p.lr=lrs[l];v->p.hs=hss[h];v->p.nn_mode=(uint8_t)mode;v->p.nn_features=(uint8_t)feat;v->p.hs2=0;v->valid=0;
                        }
                    }
                }
            }
        }
    }
    if(ctrl->custom_models){
        OptCandidate*c=cv_push(&nn,"user-seed"); opt_params_reset(&c->p,ctrl); opt_copy_models(&c->p,ctrl); c->p.lr=ctrl->lr; c->p.hs=ctrl->hs; c->p.hs2=ctrl->hs2; c->p.nn_mode=ctrl->nn_mode;c->p.nn_features=ctrl->nn_features;
    }
    evaluate_candidates(nn.v,nn.n,self,sample3,ctrl->threads,ctrl->opt_eval_timeout); score_candidates(nn.v,nn.n,ctrl);
    optimizer_report_round("neural tuning",nn.v,nn.n,ctrl,self,crc);
    /* Efficient causal LR schedule sweep on a few successful neural survivors.
       This runs AFTER static LR tuning, not at every candidate combination. */
    if(effort>=3u){
        CandidateVec ranked={0},scheduled={0};
        select_top_union(nn.v,nn.n,&ranked,effort>=6u?4u:2u,effort>=6u?4u:2u);
        const double starts[]={0.05,0.10};
        const double ends[]={0.005,0.01};
        const uint64_t decays[]={10000000u,50000000u};
        for(size_t i=0;i<ranked.n;++i)if(ranked.v[i].valid&&ranked.v[i].p.lr>0.0){
            for(uint8_t mode=LR_EXPONENTIAL;mode<=LR_ADAPTIVE;++mode)
                for(unsigned a=0;a<2;++a)for(unsigned b=0;b<2;++b)for(unsigned d=0;d<2;++d){
                    OptCandidate c=ranked.v[i];c.p.lr=starts[a];c.p.lr_mode=mode;
                    c.p.lr_end=ends[b];c.p.lr_decay_bases=decays[d];
                    c.valid=0;c.score=HUGE_VAL;
                    snprintf(c.label,sizeof(c.label),"LR-%s-%.3g-%.3g-%"PRIu64,
                             lr_mode_name(mode),c.p.lr,c.p.lr_end,c.p.lr_decay_bases);
                    add_unique_candidate(&scheduled,&c);
                }
        }
        if(scheduled.n){
            fprintf(stderr,"Neural LR schedule search: %zu candidates\n",scheduled.n);
            evaluate_candidates(scheduled.v,scheduled.n,self,sample3,ctrl->threads,ctrl->opt_eval_timeout);
            score_candidates(scheduled.v,scheduled.n,ctrl);
            optimizer_report_round("LR schedule tuning",scheduled.v,scheduled.n,ctrl,self,crc);
            for(size_t i=0;i<scheduled.n;++i)if(scheduled.v[i].valid)add_unique_candidate(&nn,&scheduled.v[i]);
            score_candidates(nn.v,nn.n,ctrl);
        }
        cv_free(&scheduled);cv_free(&ranked);
    }
    /* At effort >=4, explore an extra layer around promising *single-layer*
       configurations. Effort 1 stays exactly the original fast search. */
    if(effort>=4u){
        static const uint32_t widths[]={8,16,32,48,64};
        size_t nwidths=effort>=7u ? 5u : 3u;
        CandidateVec survivors={0}, deep={0};
        size_t nkeep=effort>=7u ? 8u : 4u;
        select_top_union(nn.v,nn.n,&survivors,nkeep,nkeep);
        for(size_t i=0;i<survivors.n;++i){
            if(!survivors.v[i].valid||survivors.v[i].p.lr<=0.0)continue;
            for(size_t j=0;j<nwidths;++j){
                OptCandidate c=survivors.v[i];
                c.p.hs2=widths[j];c.valid=0;c.score=HUGE_VAL;
                snprintf(c.label,sizeof c.label,"NN-%s-%s-%u-%u",nn_mode_name(c.p.nn_mode),nn_features_name(c.p.nn_features),c.p.hs,c.p.hs2);
                add_unique_candidate(&deep,&c);
            }
        }
        if(ctrl->hs2>0 && ctrl->lr>0.0){
            for(size_t i=0;i<survivors.n;++i){
                if(!survivors.v[i].valid||survivors.v[i].p.lr<=0.0)continue;
                OptCandidate c=survivors.v[i];c.p.hs2=ctrl->hs2;c.valid=0;c.score=HUGE_VAL;
                snprintf(c.label,sizeof c.label,"NN-user-h2%u",ctrl->hs2);
                add_unique_candidate(&deep,&c);
            }
        }
        if(deep.n){
            fprintf(stderr,"Neural depth search: %zu additional two-layer candidates\n",deep.n);
            evaluate_candidates(deep.v,deep.n,self,sample3,ctrl->threads,ctrl->opt_eval_timeout);
            score_candidates(deep.v,deep.n,ctrl);
            optimizer_report_round("neural depth tuning",deep.v,deep.n,ctrl,self,crc);
            for(size_t i=0;i<deep.n;++i)add_unique_candidate(&nn,&deep.v[i]);
        }
        cv_free(&survivors);cv_free(&deep);
    }

    if(effort>=3u){
        /* Joint local search around neural survivors: the legacy optimizer
           selected/optimized model subsets only with NN disabled. */
        CandidateVec seeds_nn={0}, joint={0};
        OptCandidate *best=NULL;
        for(size_t i=0;i<nn.n;++i) if(nn.v[i].valid && nn.v[i].p.lr>0 &&
            (!best || nn.v[i].score<best->score))best=&nn.v[i];
        if(best){
            add_unique_candidate(&seeds_nn,best);
            if(effort>=6u){
                OptCandidate *second=NULL;
                for(size_t i=0;i<nn.n;++i)if(nn.v[i].valid && nn.v[i].p.lr>0 && &nn.v[i]!=best &&
                    (!second || nn.v[i].score<second->score))second=&nn.v[i];
                if(second)add_unique_candidate(&seeds_nn,second);
            }
        }
        for(size_t k=0;k<seeds_nn.n;++k){
            CandidateVec mutations={0};
            build_local_mutations(&seeds_nn.v[k],&mutations,0u);
            /* Limit combinatorial explosion; deeper efforts evaluate more. */
            size_t cap=effort>=6u?96u:32u;
            size_t stride=mutations.n>cap?(mutations.n+cap-1u)/cap:1u;
            for(size_t j=0;j<mutations.n;j+=stride){
                if(joint.n>=cap*seeds_nn.n)break;
                add_unique_candidate(&joint,&mutations.v[j]);
            }
            cv_free(&mutations);
        }
        if(joint.n){
            fprintf(stderr,"Stage 6: joint NN/model refinement (%zu candidates)\n",joint.n);
            evaluate_candidates(joint.v,joint.n,self,sample3,ctrl->threads,ctrl->opt_eval_timeout);
            score_candidates(joint.v,joint.n,ctrl);
            optimizer_report_round("joint NN/model refinement",joint.v,joint.n,ctrl,self,crc);
            for(size_t j=0;j<joint.n;++j)if(joint.v[j].valid)add_unique_candidate(&nn,&joint.v[j]);
            score_candidates(nn.v,nn.n,ctrl);
        }
        cv_free(&seeds_nn); cv_free(&joint);
    }
    /* NN-off candidates remain available as explicit fallbacks. The pool
       always carries sample-validated model configurations, not only NNs. */
    CandidateVec finalists={0};
    select_top_union(nn.v,nn.n,&finalists,beam_each,beam_each);
    for(size_t i=0;i<core.n;++i) {
        OptCandidate baseline=core.v[i];baseline.p.lr=0.0;baseline.p.lr_mode=LR_CONSTANT;
        if(baseline.valid)add_unique_candidate(&finalists,&baseline);
    }
    if(!finalists.n){
        fprintf(stderr,"CODIX optimizer: no valid NN candidates; reusing sampled model pool\n");
        select_top_union(beam.v,beam.n,&finalists,beam_each,beam_each);
    }
    if(!finalists.n) {
        fprintf(stderr,"CODIX optimizer: no valid sampled finalists; previous checkpoints retained\n");
        goto optimizer_cleanup;
    }
    score_candidates(finalists.v,finalists.n,ctrl);
    optimizer_report_round("stage 6 shortlist",finalists.v,finalists.n,ctrl,self,crc);

    /* Preserve the most recent VALID evaluation, and never overwrite it
       with failed estimations. Stages are sample3 -> 4x -> 16x -> full file. */
    CandidateVec last={0};
    select_top_union(finalists.v,finalists.n,&last,beam_each,beam_each);
    /* Always keep the fastest NN-off baseline for fallback validation. */
    OptCandidate *off=NULL;
    for(size_t i=0;i<core.n;++i) if(core.v[i].valid &&
        (!off || core.v[i].score<off->score))off=&core.v[i];
    if(off) {OptCandidate c=*off;c.p.lr=0.0;c.p.lr_mode=LR_CONSTANT;add_unique_candidate(&last,&c);}
    uint64_t last_bytes=s3;
    int full_valid=0;
    int can_validate=1;
    uint64_t step=s3;
    while(step < fsize && can_validate) {
        /* Overflow-safe progression; skip to the full file when close. */
        uint64_t next=(step>UINT64_MAX/4u)?fsize:step*4u;
        if(next>=fsize)next=fsize;
        const int full=next==fsize;
        char *validation_sample=full?NULL:make_distributed_sample(ctrl->input,next);
        const char *validation_input=full?ctrl->input:validation_sample;
        const double limit=full?ctrl->opt_final_timeout:ctrl->opt_eval_timeout;
        CandidateVec trial={0};
        for(size_t i=0;i<last.n;++i){
            OptCandidate *c=cv_push(&trial,last.v[i].label);
            *c=last.v[i];c->valid=0;c->score=HUGE_VAL;c->error[0]=0;
        }
        /* Avoid spending many minutes on candidates whose measured CPU cost
           projects well above the explicit full-file wall time budget.
           It does NOT erase them from `last`: they remain available as
           clearly labeled sample-based fallback configurations. */
        if(full) for(size_t i=0;i<trial.n;++i){
            double predicted=last.v[i].er.seconds*((double)fsize/(double)last_bytes);
            if(predicted>limit*1.5 && isfinite(predicted)){
                trial.v[i].valid=-1; /* flagged skip, never submitted */
                snprintf(trial.v[i].error,sizeof trial.v[i].error,
                         "projected %.0fs > time budget %.0fs",predicted,limit);
            }
        }
        fprintf(stderr,"  stage 6 validation: %s (%"PRIu64" bytes, %zu candidates, limit %.0fs/candidate)\n",
                full?"full file":"distributed sample",next,trial.n,limit);
        /* Evaluate only nonskipped candidates: the worker resets valid to 0. */
        CandidateVec work={0};
        for(size_t i=0;i<trial.n;++i)if(trial.v[i].valid!=-1) {
            OptCandidate *c=cv_push(&work,trial.v[i].label);*c=trial.v[i];
        }
        if(work.n)evaluate_candidates(work.v,work.n,self,validation_input,ctrl->threads,limit);
        for(size_t i=0;i<work.n;++i){
            if(!work.v[i].valid)
                fprintf(stderr,"    FAILED [%s]: %s\n",work.v[i].label,
                        work.v[i].error[0]?work.v[i].error:"unknown child error");
        }
        /* Keep skipped rows only in diagnostics, never as valid estimates. */
        for(size_t i=0;i<trial.n;++i)if(trial.v[i].valid==-1)
            fprintf(stderr,"    SKIPPED [%s]: %s\n",trial.v[i].label,trial.v[i].error);
        cv_free(&trial);
        score_candidates(work.v,work.n,ctrl);
        size_t valid_count=0;
        for(size_t i=0;i<work.n;++i)if(work.v[i].valid)++valid_count;
        if(valid_count){
            optimizer_report_round(full?"full-file validation":"progressive validation",
                                   work.v,work.n,ctrl,self,crc);
            CandidateVec winners={0};
            select_top_union(work.v,work.n,&winners,beam_each,beam_each);
            cv_free(&last);last=winners;last_bytes=next;
            if(full)full_valid=1;
        }else{
            fprintf(stderr,"CODIX optimizer: no valid %"PRIu64"-byte results; retaining %"PRIu64"-byte checkpoint.\n",
                    next,last_bytes);
            can_validate=0;
        }
        cv_free(&work);
        if(validation_sample){unlink(validation_sample);free(validation_sample);}
        step=next;
    }
    /* The full input can equal the search sample (no progressive loop). */
    if(step==fsize && s3==fsize)full_valid=1;
    OptCandidate *best_b=NULL,*best_s=NULL;
    score_candidates(last.v,last.n,ctrl);mark_pareto(last.v,last.n);
    for(size_t i=0;i<last.n;++i)if(last.v[i].valid){
        if(!best_b||last.v[i].er.bpb<best_b->er.bpb)best_b=&last.v[i];
        if(!best_s||last.v[i].score<best_s->score)best_s=&last.v[i];
    }
    if(!best_b||!best_s){
        fprintf(stderr,"CODIX optimizer: all evaluations invalid; earlier intelligent checkpoints retained\n");
        cv_free(&last);goto optimizer_cleanup;
    }
    /* Store BOTH outcomes even when progressive/full validation failed. Their
       bpb values always correspond to the most recently successful sample. */
    optimizer_cache_checkpoint(ctrl,self,crc,"best",best_b);
    optimizer_cache_checkpoint(ctrl,self,crc,"balanced",best_s);
    if(!full_valid)
        fprintf(stderr,"WARNING: no valid FULL-FILE estimate. Reporting only the latest valid %"PRIu64"-byte sample; these bpb values are NOT full-file measurements.\n",last_bytes);
    if(ctrl->inteligent_file)
        fprintf(stderr,"Intelligent CRC32=%08"PRIX32": stored best and balanced (%s, %"PRIu64" bytes)\n",
                crc,full_valid?"full-file validated":"sample-estimated",last_bytes);

    printf("\nOptimization result (%s, %"PRIu64" bytes, ideal code length):\n",
           full_valid?"FULL FILE":"SAMPLE FALLBACK - NOT FULL FILE",last_bytes);
    printf("  Best compression: bpb=%.9f cpu=%.3fs wall=%.3fs peak_model_ram=%.1fMB\n    ",
           best_b->er.bpb,best_b->er.cpu_seconds,best_b->er.seconds,best_b->er.ram_mb);
    print_candidate_cli(stdout,self,ctrl->input,best_b);putchar('\n');
    printf("  Best balanced:    bpb=%.9f cpu=%.3fs wall=%.3fs peak_model_ram=%.1fMB score=%.9f\n    ",
           best_s->er.bpb,best_s->er.cpu_seconds,best_s->er.seconds,best_s->er.ram_mb,best_s->score);
    print_candidate_cli(stdout,self,ctrl->input,best_s);putchar('\n');
    printf("\n  Pareto front (bpb / CPU time / model RAM):\n");
    for(size_t i=0;i<last.n;++i)if(last.v[i].pareto)
        printf("    %.9f  %.3fs  %.1fMB  %s\n",last.v[i].er.bpb,last.v[i].er.cpu_seconds,last.v[i].er.ram_mb,last.v[i].label);
    cv_free(&last);
optimizer_cleanup:
    unlink(sample1); if(strcmp(sample2,sample1))unlink(sample2); if(strcmp(sample3,sample2)&&strcmp(sample3,sample1))unlink(sample3);
    free(sample1);free(sample2);free(sample3);
    cv_free(&lib);cv_free(&beam);cv_free(&seeds);cv_free(&mut);cv_free(&core);cv_free(&nn);cv_free(&finalists);
    cmdis_opt_show_progress = 0;
}

static void validate_profile_path(const Params *p,const char *archive,const char *info) {
    if(!p->profile_path)return;
    if(same_file(p->profile_path,p->input)||same_file(p->profile_path,archive)||same_file(p->profile_path,info))die("profile path conflicts with input/archive/info");
    if(p->reference_arg){
        char *copy=strdup(p->reference_arg);if(!copy)die_errno("strdup reference list");char *save=NULL;
        for(char *t=strtok_r(copy,",",&save);t;t=strtok_r(NULL,",",&save))if(same_file(p->profile_path,t))die("profile path conflicts with reference");
        free(copy);
    }
    if(!p->force&&file_exists(p->profile_path))die("profile exists; use -f to overwrite");
}
static void compress_file(Params *p) {
    int fd=open(p->input,O_RDONLY); if(fd<0) die_errno("open input");
    uint64_t input_size=file_size_fd(fd);
    if (input_size > (uint64_t)SIZE_MAX) die("input too large for address space");

    uint64_t start = 0u, range_end = input_size;
    if (p->range_enabled) {
        start = p->range_start;
        range_end = p->range_end;
        if (start >= input_size) die("range START is outside input file");
        if (range_end > input_size) die("range END is outside input file");
    }
    if (p->zoom_enabled) {
        if (p->zoom_start >= input_size) die("zoom START is outside input file");
        if (p->zoom_end > input_size) die("zoom END is outside input file");
        if (p->zoom_start < start || p->zoom_end > range_end)
            die("--zoom must lie inside the compressed --range interval");
    }
    p->original_size = range_end - start;

    uint8_t *map_base=NULL, *data=NULL;
    if(input_size) {
        map_base=mmap(NULL,(size_t)input_size,PROT_READ|PROT_WRITE,MAP_PRIVATE,fd,0);
        if(map_base==MAP_FAILED) die_errno("mmap input");
        data=map_base + start;
    }
    p->checksum=fnv1a64(data,p->original_size);
    ReferenceData refs={0};uint8_t *joined=NULL;
    if(p->reference_arg){joined=reference_merge_input(p,&refs,data,p->original_size);data=joined;}
    alphabet_detect_and_remap(p,data,p->reference_size+p->original_size);
    prepare_inverted_complements(p);

    if (p->min_lr) {
        validate_profile_path(p,p->output,NULL);
        analyze_min_lr(p, data);
        free(joined);
        free(refs.bytes);
        if (map_base) munmap(map_base,(size_t)input_size);
        close(fd);
        return;
    }

    char *auto_out=NULL;
    if(!p->output) { auto_out=default_out_compress(p->input); p->output=auto_out; }
    if(same_file(p->input,p->output))die("input and output must be different files");
    if(!p->force && file_exists(p->output)) die("output exists; use -f to overwrite");
    FILE *info=NULL; char *info_name=NULL;
    if(p->info) {
        info_name=info_out_name(p->output);
        if(!p->force && file_exists(info_name)) die("info output exists; use -f to overwrite");
    }
    validate_profile_path(p,p->output,info_name);
    FILE*out=fopen(p->output,"wb"); if(!out) die_errno("open output"); setvbuf(out,NULL,_IOFBF,CMDIS_IO_BUFSIZE);
    if(p->info) {
        info=fopen(info_name,"w"); if(!info) die_errno("open info output");
        setvbuf(info,NULL,_IOFBF,CMDIS_IO_BUFSIZE);
    }

    write_header(out,p);

    TolerantState *ts; Mixer mx; PModel *mods;
    init_all_models(p,&ts,&mx,&mods);
    uint32_t nsub=total_submodels(p);
    int *unseen=xcalloc(nsub,sizeof(int));
    AnalysisState analysis;
    analysis_init(&analysis,p,nsub);
    int use_nn=(p->lr>0.0 && !(p->ncm==0 && p->ntcm==0 && p->ndm==1));
    NeuralMix nm; memset(&nm,0,sizeof nm);
    float *nnprobs=NULL;
    if(use_nn){ nm_init(&nm,nsub+1,p->alphabet_size,p->hs,p->hs2,p->nn_mode,p->nn_features); nnprobs=xcalloc((size_t)(nsub+1)*p->alphabet_size,sizeof(float)); }
    PModel mixed, nn_base, nn_raw;
    LRSchedule lr_schedule;lr_schedule_init(&lr_schedule,p);
    reference_train(p,ts,&mx,mods,&nm,nnprobs,use_nn,&lr_schedule,data,p->reference_size,unseen);
    if(p->reference_arg)
        fprintf(stderr,"[trained on reference(s) -> compressing%s input%s]\n",
                p->analysis?" and analyzing":"",p->relative_only?" (relative-only, frozen learned parameters)":"");
    RangeEnc re; rc_enc_init(&re,out);

    if(p->verbose) print_model_summary(p);
    Progress progress;
    progress_init(&progress, "Compressing", p->original_size);

    for(uint64_t pos=0;pos<p->original_size;++pos) {
        memset(unseen,0,total_submodels(p)*sizeof(int));
        build_models(p,ts,mods,data,pos+p->reference_size,unseen);
        if (p->ncm == 0 && p->ntcm == 0 && p->ndm == 1) mixed = mods[0];
        else if(use_nn){
            build_neural_probs(p,ts,mods,&mx,data,pos+p->reference_size,nnprobs);
            if(p->nn_mode==NN_RESIDUAL || p->nn_mode==NN_BAYES)mixer_make(&mx,mods,&nn_base,p->alphabet_size);
            nn_predict(&nm,nnprobs,&nn_base,&nn_raw,&mixed,p->alphabet_size);
        } else mixer_make(&mx,mods,&mixed,p->alphabet_size);
        uint8_t sym=data[pos+p->reference_size];
        analysis_observe(&analysis,mods,&mx,&mixed,sym,pos);
        if(info) {
            const double bits = log2((double)mixed.total / (double)mixed.f[sym]);
            if(fprintf(info,"%.5g\n",bits) < 0) die_errno("write info output");
        }
        pm_encode_symbol(&re,&mixed,sym);
        if(use_nn && !p->relative_only){
            nn_feedback(&nm,nnprobs,&nn_base,&nn_raw,sym,lr_schedule.current);
            lr_schedule_observe(&lr_schedule,p,&mixed,sym);
        }
        if(!p->relative_only)update_models(p,ts,mods,unseen,data,pos+p->reference_size,sym,&mx);
        else advance_frozen_models(p,ts,mods,unseen,sym);
        progress_update(&progress, pos + 1u);
    }
    rc_enc_finish(&re);
    progress_finish(&progress);
    analysis_finish_and_print(&analysis,p->original_size,p->alphabet_size);

    long end=ftell(out);
    if(info && fclose(info)!=0) die_errno("close info output");
    if(fclose(out)!=0) die_errno("close output");
    free(joined);free(refs.bytes);
    if(map_base) munmap(map_base,(size_t)input_size);
    close(fd);
    free(unseen); if(use_nn){ nm_free(&nm); free(nnprobs); } free_all_models(p,ts,&mx,mods);

    if(p->verbose && end>=0) {
        double bpb=p->original_size?8.0*(double)end/(double)p->original_size:0.0;
        if (p->range_enabled)
            fprintf(stderr,"range=[%"PRIu64",%"PRIu64") selected=%"PRIu64" bytes\n",
                    p->range_start,p->range_end,p->original_size);
        fprintf(stderr,"input=%"PRIu64" bytes output=%ld bytes bpb=%.6f\n",p->original_size,end,bpb);
        if(p->info) fprintf(stderr,"info=%s\n",info_name);
    }
    free(info_name);
    free(auto_out);
}

/* ------------------------------------------------------------------------- */
/* Decompression */

static void decompress_file(Params *p) {
    FILE*in=fopen(p->input,"rb"); if(!in) die_errno("open input"); setvbuf(in,NULL,_IOFBF,CMDIS_IO_BUFSIZE);
    read_header(in,p);
    if(total_submodels(p)==0) die("corrupt stream: no models");

    char *auto_out=NULL;
    if(!p->output) { auto_out=default_out_decompress(p->input); p->output=auto_out; }
    if(same_file(p->input,p->output))die("input and output must be different files");
    if(!p->force && file_exists(p->output)) die("output exists; use -f to overwrite");

    ReferenceData refs={0};
    if(p->reference_stream){
        refs=reference_load(p->reference_arg);
        if(refs.len!=p->reference_size||refs.hash!=p->reference_hash)
            die("reference hash/size mismatch: archive requires exact ordered reference files");
    }
    int ofd=open(p->output,O_RDWR|O_CREAT|O_TRUNC,0644); if(ofd<0) die_errno("open output");
    if(ftruncate(ofd,(off_t)p->original_size)!=0) die_errno("ftruncate output");
    uint8_t *data=NULL;
    if(p->original_size) {
        data=mmap(NULL,(size_t)p->original_size,PROT_READ|PROT_WRITE,MAP_SHARED,ofd,0);
        if(data==MAP_FAILED) die_errno("mmap output");
    }

    uint8_t *joined=NULL,*out_data=data;
    if(p->reference_stream){
        if(p->reference_size>SIZE_MAX-p->original_size)die("reference plus decoded data exceed address space");
        joined=xmalloc((size_t)(p->reference_size+p->original_size));
        reference_check_and_map(p,joined,&refs);
        data=joined;
    }
    TolerantState *ts; Mixer mx; PModel *mods;
    init_all_models(p,&ts,&mx,&mods);
    uint32_t nsub=total_submodels(p);
    int *unseen=xcalloc(nsub,sizeof(int));
    int use_nn=(p->lr>0.0 && !(p->ncm==0 && p->ntcm==0 && p->ndm==1));
    NeuralMix nm; memset(&nm,0,sizeof nm);
    float *nnprobs=NULL;
    if(use_nn){ nm_init(&nm,nsub+1,p->alphabet_size,p->hs,p->hs2,p->nn_mode,p->nn_features); nnprobs=xcalloc((size_t)(nsub+1)*p->alphabet_size,sizeof(float)); }
    PModel mixed, nn_base, nn_raw;
    LRSchedule lr_schedule;lr_schedule_init(&lr_schedule,p);
    reference_train(p,ts,&mx,mods,&nm,nnprobs,use_nn,&lr_schedule,data,p->reference_size,unseen);
    RangeDec rd; rc_dec_init(&rd,in);

    if(p->verbose) print_model_summary(p);
    Progress progress;
    progress_init(&progress, "Decompressing", p->original_size);

    for(uint64_t pos=0;pos<p->original_size;++pos) {
        memset(unseen,0,total_submodels(p)*sizeof(int));
        build_models(p,ts,mods,data,pos+p->reference_size,unseen);
        if (p->ncm == 0 && p->ntcm == 0 && p->ndm == 1) mixed = mods[0];
        else if(use_nn){
            build_neural_probs(p,ts,mods,&mx,data,pos+p->reference_size,nnprobs);
            if(p->nn_mode==NN_RESIDUAL || p->nn_mode==NN_BAYES)mixer_make(&mx,mods,&nn_base,p->alphabet_size);
            nn_predict(&nm,nnprobs,&nn_base,&nn_raw,&mixed,p->alphabet_size);
        } else mixer_make(&mx,mods,&mixed,p->alphabet_size);
        uint8_t sym=pm_decode_symbol(&rd,&mixed,p->alphabet_size);
        data[pos+p->reference_size]=sym;
        if(use_nn && !p->relative_only){
            nn_feedback(&nm,nnprobs,&nn_base,&nn_raw,sym,lr_schedule.current);
            lr_schedule_observe(&lr_schedule,p,&mixed,sym);
        }
        if(!p->relative_only)update_models(p,ts,mods,unseen,data,pos+p->reference_size,sym,&mx);
        else advance_frozen_models(p,ts,mods,unseen,sym);
        progress_update(&progress, pos + 1u);
    }
    progress_finish(&progress);

    uint8_t *decoded=data?data+p->reference_size:NULL;
    alphabet_unmap(p,decoded,p->original_size);
    uint64_t got=fnv1a64(decoded,p->original_size);
    if(joined && p->original_size)memcpy(out_data,decoded,(size_t)p->original_size);
    if(out_data) { if(msync(out_data,(size_t)p->original_size,MS_SYNC)!=0) die_errno("msync"); munmap(out_data,(size_t)p->original_size); }
    free(joined);free(refs.bytes);
    close(ofd); fclose(in);
    free(unseen); if(use_nn){ nm_free(&nm); free(nnprobs); } free_all_models(p,ts,&mx,mods);
    if(got!=p->checksum) die("checksum mismatch after decompression");
    if(p->verbose) fprintf(stderr,"decoded=%"PRIu64" bytes checksum=OK\n",p->original_size);
    free(auto_out);
}

int main(int argc, char **argv) {
    if (argc == 1) {
        print_help();
        return 0;
    }

    Params p;
    parse_args(&p,argc,argv);
    if (p.optimize) optimize_file(&p, argv[0]);
    else if (p.estimate) { (void)estimate_file(&p); }
    else if (p.decompress) decompress_file(&p);
    else {
        if(p.inteligent_file){
            uint32_t crc=cmdis_crc32_file(p.input);double old_bpb=0;
            char refkey[24];
            if(p.reference_arg)snprintf(refkey,sizeof refkey,"%016"PRIX64,reference_fingerprint(p.reference_arg));
            else snprintf(refkey,sizeof refkey,"no-ref");
            int choice=p.inteligent_choice,mismatch=0;
            char *stored=cmdis_cache_lookup(p.inteligent_file,crc,choice,refkey,
                                          p.relative_only?"relative-only":"adaptive",&old_bpb,&mismatch);
            if(stored){
                cmdis_cache_apply(&p,stored);
                if(mismatch){
                    fprintf(stderr,"WARNING: intelligent reference hash/mode mismatch for CRC32=%08"PRIX32
                                   " (current reference=%s, mode=%s); disabling --reference and --relative-only, using cached model parameters without references\n",crc,refkey,p.relative_only?"relative-only":"adaptive");
                    p.reference_arg=NULL;p.relative_only=0;
                }else fprintf(stderr,"Intelligent CRC32=%08"PRIX32" ref=%s: first %s entry loaded (stored bpb=%.9f)\n",crc,refkey,choice==1?"best":choice==2?"balanced":"matching",old_bpb);
                free(stored);
            }else{
                if(p.reference_arg){
                    fprintf(stderr,"WARNING: no intelligent parameters with reference hash %s for CRC32=%08"PRIX32
                                   "; compressing with selected/default models without reference\n",refkey,crc);
                    p.reference_arg=NULL;p.relative_only=0;
                }else fprintf(stderr,"Intelligent CRC32=%08"PRIX32": no entry; using selected/default parameters\n",crc);
            }
        }
        compress_file(&p);
    }
    return 0;
}
