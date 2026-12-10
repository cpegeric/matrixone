/*
 * Copyright 2026 Matrix Origin
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "pbitmap.h"
#include <stdlib.h>
#include <string.h>

#define MO_PB_PAGE_WORDS ((size_t)1 << (MO_PBITMAP_PAGE_BITS - 6))
#define MO_PB_PAGE_BYTES ((uint64_t)MO_PB_PAGE_WORDS * sizeof(uint64_t))
#define MO_PB_OFF_MASK ((1ULL << MO_PBITMAP_PAGE_BITS) - 1)
#define MO_PB_MIN_KEYS 2048
#define MO_PB_MIN_SLOTS 64

typedef struct {
  uint64_t idx;
  uint64_t *words;  // NULL for an empty slot
} mo_pb_page_t;

typedef struct {
  mo_pb_page_t *slots;  // bitmap pages, open addressing
  size_t cap;           // power of two, or 0
  size_t npages;
  uint64_t *keys;       // keys of the pages without a bitmap
  size_t nkeys, keycap;
  size_t nsorted;       // keys[0..nsorted) are sorted and distinct
  bool compact;         // no key of keys[0..nsorted) is in a bitmap page
  uint64_t added;       // non-NULL keys added
  uint64_t lo, hi;      // smallest and largest key added
  uint64_t max_bytes;   // budget of the current call, 0 for none
  uint64_t need;        // memory the last refused allocation needs in all
  size_t next;          // first row the last add did not add
} mo_pbitmap_t;

static inline uint64_t mo_pb_decode(const unsigned char *p, size_t elemsz) {
  switch (elemsz) {
  case 1:
    return p[0];
  case 2: {
    uint16_t x;
    memcpy(&x, p, sizeof(x));
    return x;
  }
  case 4: {
    uint32_t x;
    memcpy(&x, p, sizeof(x));
    return x;
  }
  default: {
    uint64_t x;
    memcpy(&x, p, sizeof(x));
    return x;
  }
  }
}

static inline bool mo_pb_null(const void *nulls, size_t i) {
  uint64_t w;
  memcpy(&w, (const unsigned char *)nulls + (i >> 6) * sizeof(uint64_t), sizeof(w));
  return (w >> (i & 63)) & 1;
}

// mo_pb_radix sorts a[0..n) in place: a most-significant-byte radix sort from the byte
// at shift down, insertion sort below 64 values.
static void mo_pb_radix(uint64_t *a, size_t n, int shift) {
  if (n < 64) {
    for (size_t i = 1; i < n; i++) {
      uint64_t v = a[i];
      size_t j = i;
      for (; j > 0 && a[j - 1] > v; j--) a[j] = a[j - 1];
      a[j] = v;
    }
    return;
  }
  size_t count[256];
  for (;;) {
    memset(count, 0, sizeof(count));
    for (size_t i = 0; i < n; i++) count[(a[i] >> shift) & 255]++;
    if (count[(a[0] >> shift) & 255] != n) break;
    if (shift == 0) return;
    shift -= 8;
  }
  size_t next[256], end[256], at = 0;
  for (int d = 0; d < 256; d++) {
    next[d] = at;
    at += count[d];
    end[d] = at;
  }
  for (int d = 0; d < 256; d++) {
    while (next[d] < end[d]) {
      uint64_t v = a[next[d]];
      int vd = (int)((v >> shift) & 255);
      while (vd != d) {
        uint64_t t = a[next[vd]];
        a[next[vd]++] = v;
        v = t;
        vd = (int)((v >> shift) & 255);
      }
      a[next[d]++] = v;
    }
  }
  if (shift == 0) return;
  for (int d = 0; d < 256; d++) {
    if (count[d] > 1) mo_pb_radix(a + end[d] - count[d], count[d], shift - 8);
  }
}

void mo_pbitmap_sort_keys(uint64_t *a, size_t n) {
  for (size_t i = 1; i < n; i++) {
    if (a[i - 1] > a[i]) {
      mo_pb_radix(a, n, 56);
      return;
    }
  }
}

static inline size_t mo_pb_hash(uint64_t idx, size_t cap) {
  return (size_t)((idx * 0x9E3779B97F4A7C15ULL) >> 16) & (cap - 1);
}

static inline uint64_t mo_pb_bytes(const mo_pbitmap_t *b) {
  return (uint64_t)b->keycap * sizeof(uint64_t) + (uint64_t)b->npages * MO_PB_PAGE_BYTES +
         (uint64_t)b->cap * sizeof(mo_pb_page_t);
}

// mo_pb_fits reports whether extra bytes on top of the memory held stay within the
// budget; otherwise it records the memory needed.
static bool mo_pb_fits(mo_pbitmap_t *b, uint64_t extra) {
  const uint64_t total = mo_pb_bytes(b) + extra;
  if (b->max_bytes && total > b->max_bytes) {
    b->need = total;
    return false;
  }
  return true;
}

// mo_pb_slots_for returns the page table capacity for n pages.
static size_t mo_pb_slots_for(const mo_pbitmap_t *b, size_t n) {
  size_t cap = b->cap ? b->cap : MO_PB_MIN_SLOTS;
  while (n * 2 > cap) cap *= 2;
  return cap;
}

static inline uint64_t *mo_pb_find(const mo_pbitmap_t *b, uint64_t idx) {
  if (!b->npages) return NULL;
  size_t h = mo_pb_hash(idx, b->cap);
  while (b->slots[h].words) {
    if (b->slots[h].idx == idx) return b->slots[h].words;
    h = (h + 1) & (b->cap - 1);
  }
  return NULL;
}

static int mo_pb_rehash(mo_pbitmap_t *b, size_t cap) {
  if (cap == b->cap) return MO_PBITMAP_OK;
  mo_pb_page_t *slots = calloc(cap, sizeof(mo_pb_page_t));
  if (!slots) return MO_PBITMAP_OOM;
  for (size_t i = 0; i < b->cap; i++) {
    if (!b->slots[i].words) continue;
    size_t h = mo_pb_hash(b->slots[i].idx, cap);
    while (slots[h].words) h = (h + 1) & (cap - 1);
    slots[h] = b->slots[i];
  }
  free(b->slots);
  b->slots = slots;
  b->cap = cap;
  return MO_PBITMAP_OK;
}

// mo_pb_insert_page adds an empty bitmap page idx, which must not exist; the table
// must have room for it.
static uint64_t *mo_pb_insert_page(mo_pbitmap_t *b, uint64_t idx) {
  uint64_t *words = calloc(MO_PB_PAGE_WORDS, sizeof(uint64_t));
  if (!words) return NULL;
  size_t h = mo_pb_hash(idx, b->cap);
  while (b->slots[h].words) h = (h + 1) & (b->cap - 1);
  b->slots[h].idx = idx;
  b->slots[h].words = words;
  b->npages++;
  return words;
}

static inline void mo_pb_set(uint64_t *words, uint64_t key) {
  const uint64_t off = key & MO_PB_OFF_MASK;
  words[off >> 6] |= 1ULL << (off & 63);
}

static inline bool mo_pb_test(const uint64_t *words, uint64_t key) {
  const uint64_t off = key & MO_PB_OFF_MASK;
  return (words[off >> 6] >> (off & 63)) & 1;
}

// mo_pb_sort_distinct sorts and deduplicates a[0..n) and returns the distinct count.
static size_t mo_pb_sort_distinct(uint64_t *a, size_t n) {
  mo_pbitmap_sort_keys(a, n);
  size_t m = 0;
  for (size_t i = 0; i < n; i++) {
    if (m == 0 || a[m - 1] != a[i]) a[m++] = a[i];
  }
  return m;
}

// mo_pb_page_end returns the end of the keys of the page idx from a[i] on.
static inline size_t mo_pb_page_end(const uint64_t *a, size_t i, size_t n, uint64_t idx) {
  while (i < n && a[i] >> MO_PBITMAP_PAGE_BITS == idx) i++;
  return i;
}

// mo_pb_common returns the number of keys in both sorted distinct runs.
static size_t mo_pb_common(const uint64_t *x, size_t nx, const uint64_t *y, size_t ny) {
  size_t i = 0, j = 0, n = 0;
  while (i < nx && j < ny) {
    if (x[i] < y[j]) {
      i++;
    } else if (y[j] < x[i]) {
      j++;
    } else {
      n++, i++, j++;
    }
  }
  return n;
}

// mo_pb_merge_runs replaces the key buffer by the distinct keys of the sorted distinct
// runs x and y whose page has no bitmap and fewer than MO_PBITMAP_DENSE_KEYS of them;
// the keys of the other pages are set in their bitmaps, created for the dense pages.
// With grow the new buffer has room for at least as many keys again; else it holds
// exactly the keys.
static int mo_pb_merge_runs(mo_pbitmap_t *b, const uint64_t *x, size_t nx,
                            const uint64_t *y, size_t ny, bool grow) {
  size_t keep = 0, ndense = 0;
  for (size_t i = 0, j = 0; i < nx || j < ny;) {
    const uint64_t idx = (j == ny || (i < nx && x[i] < y[j]) ? x[i] : y[j]) >> MO_PBITMAP_PAGE_BITS;
    const size_t ie = mo_pb_page_end(x, i, nx, idx), je = mo_pb_page_end(y, j, ny, idx);
    const size_t n = (ie - i) + (je - j) - mo_pb_common(x + i, ie - i, y + j, je - j);
    if (!mo_pb_find(b, idx)) {
      if (n >= MO_PBITMAP_DENSE_KEYS) {
        ndense++;
      } else {
        keep += n;
      }
    }
    i = ie;
    j = je;
  }
  size_t cap = keep;
  if (grow) {
    cap = b->keycap > MO_PB_MIN_KEYS ? b->keycap : MO_PB_MIN_KEYS;
    while (keep > cap / 2) cap *= 2;
  }
  if (cap > SIZE_MAX / sizeof(uint64_t)) return MO_PBITMAP_OOM;
  const size_t slots = ndense ? mo_pb_slots_for(b, b->npages + ndense) : b->cap;
  const uint64_t extra = ndense * MO_PB_PAGE_BYTES + (uint64_t)cap * sizeof(uint64_t) +
                         (slots != b->cap ? slots * sizeof(mo_pb_page_t) : 0);
  if (!mo_pb_fits(b, extra)) return MO_PBITMAP_BUDGET;
  int status = mo_pb_rehash(b, slots);
  if (status != MO_PBITMAP_OK) return status;
  uint64_t *out = cap ? malloc(cap * sizeof(uint64_t)) : NULL;
  if (cap && !out) return MO_PBITMAP_OOM;
  size_t m = 0;
  for (size_t i = 0, j = 0; i < nx || j < ny;) {
    const uint64_t idx = (j == ny || (i < nx && x[i] < y[j]) ? x[i] : y[j]) >> MO_PBITMAP_PAGE_BITS;
    const size_t ie = mo_pb_page_end(x, i, nx, idx), je = mo_pb_page_end(y, j, ny, idx);
    uint64_t *words = mo_pb_find(b, idx);
    if (!words && (ie - i) + (je - j) - mo_pb_common(x + i, ie - i, y + j, je - j) >= MO_PBITMAP_DENSE_KEYS &&
        !(words = mo_pb_insert_page(b, idx))) {
      free(out);
      return MO_PBITMAP_OOM;
    }
    if (words) {
      for (; i < ie; i++) mo_pb_set(words, x[i]);
      for (; j < je; j++) mo_pb_set(words, y[j]);
      continue;
    }
    while (i < ie || j < je) {
      if (j == je || (i < ie && x[i] < y[j])) {
        out[m++] = x[i++];
      } else if (i == ie || y[j] < x[i]) {
        out[m++] = y[j++];
      } else {
        out[m++] = x[i++];
        j++;
      }
    }
  }
  free(b->keys);
  b->keys = out;
  b->keycap = cap;
  b->nkeys = b->nsorted = m;
  b->compact = true;
  return MO_PBITMAP_OK;
}

// mo_pb_shrink shrinks the key buffer to its keys.
static void mo_pb_shrink(mo_pbitmap_t *b) {
  if (b->nkeys == 0) {
    free(b->keys);
    b->keys = NULL;
    b->keycap = 0;
  } else if (b->nkeys < b->keycap) {
    uint64_t *keys = realloc(b->keys, b->nkeys * sizeof(uint64_t));
    if (keys) {
      b->keys = keys;
      b->keycap = b->nkeys;
    }
  }
}

// mo_pb_compact_run compacts a sorted distinct key buffer in place: the keys of bitmap
// pages and of pages with at least MO_PBITMAP_DENSE_KEYS keys are set in their bitmaps,
// created for the dense pages, and the buffer is shrunk to the other keys.
static int mo_pb_compact_run(mo_pbitmap_t *b) {
  uint64_t *k = b->keys;
  const size_t n = b->nkeys;
  size_t ndense = 0, moved = 0;
  uint64_t cur = UINT64_MAX;
  bool bitmap = false;
  for (size_t i = 0; i < n;) {
    const uint64_t idx = k[i] >> MO_PBITMAP_PAGE_BITS;
    if (idx != cur) {
      cur = idx;
      bitmap = mo_pb_find(b, idx) != NULL;
    }
    if (bitmap || (i + MO_PBITMAP_DENSE_KEYS - 1 < n &&
                   k[i + MO_PBITMAP_DENSE_KEYS - 1] >> MO_PBITMAP_PAGE_BITS == idx)) {
      const size_t e = mo_pb_page_end(k, i, n, idx);
      ndense += !bitmap;
      moved += e - i;
      i = e;
    } else {
      i++;
    }
  }
  if (moved) {
    const size_t slots = ndense ? mo_pb_slots_for(b, b->npages + ndense) : b->cap;
    if (!mo_pb_fits(b, ndense * MO_PB_PAGE_BYTES + (slots != b->cap ? slots * sizeof(mo_pb_page_t) : 0)))
      return MO_PBITMAP_BUDGET;
    int status = mo_pb_rehash(b, slots);
    if (status != MO_PBITMAP_OK) return status;
    size_t m = 0;
    for (size_t i = 0; i < n;) {
      const uint64_t idx = k[i] >> MO_PBITMAP_PAGE_BITS;
      const size_t e = mo_pb_page_end(k, i, n, idx);
      uint64_t *words = mo_pb_find(b, idx);
      if (!words && e - i >= MO_PBITMAP_DENSE_KEYS && !(words = mo_pb_insert_page(b, idx))) {
        memmove(k + m, k + i, (n - i) * sizeof(uint64_t));
        b->nkeys = b->nsorted = m + (n - i);
        return MO_PBITMAP_OOM;
      }
      if (words) {
        for (; i < e; i++) mo_pb_set(words, k[i]);
      } else {
        memmove(k + m, k + i, (e - i) * sizeof(uint64_t));
        m += e - i;
        i = e;
      }
    }
    b->nkeys = m;
  }
  b->nsorted = b->nkeys;
  b->compact = true;
  mo_pb_shrink(b);
  return MO_PBITMAP_OK;
}

// mo_pb_make_room makes room in a full key buffer. When the keys added since the last
// merge are dense enough to fill a page, it sorts them and merges them into the sorted
// keys, growing the buffer when they take more than half of it; otherwise it grows the
// buffer.
static int mo_pb_make_room(mo_pbitmap_t *b) {
  if (!b->keycap) {
    if (!mo_pb_fits(b, MO_PB_MIN_KEYS * sizeof(uint64_t))) return MO_PBITMAP_BUDGET;
    if (!(b->keys = malloc(MO_PB_MIN_KEYS * sizeof(uint64_t)))) return MO_PBITMAP_OOM;
    b->keycap = MO_PB_MIN_KEYS;
    return MO_PBITMAP_OK;
  }
  const size_t ns = b->nsorted, nq = b->nkeys - ns;
  uint64_t lo = UINT64_MAX, hi = 0;
  for (size_t i = ns; i < b->nkeys; i++) {
    lo = b->keys[i] < lo ? b->keys[i] : lo;
    hi = b->keys[i] > hi ? b->keys[i] : hi;
  }
  const uint64_t pages = ((hi >> MO_PBITMAP_PAGE_BITS) - (lo >> MO_PBITMAP_PAGE_BITS)) + 1;
  if (pages <= nq / MO_PBITMAP_DENSE_KEYS) {
    b->nkeys = ns + mo_pb_sort_distinct(b->keys + ns, nq);
    return mo_pb_merge_runs(b, b->keys, ns, b->keys + ns, b->nkeys - ns, true);
  }
  const size_t cap = b->keycap * 2;
  if (cap > SIZE_MAX / sizeof(uint64_t)) return MO_PBITMAP_OOM;
  // realloc may hold the old and the new buffer at once.
  if (!mo_pb_fits(b, (uint64_t)cap * sizeof(uint64_t))) return MO_PBITMAP_BUDGET;
  uint64_t *keys = realloc(b->keys, cap * sizeof(uint64_t));
  if (!keys) return MO_PBITMAP_OOM;
  b->keys = keys;
  b->keycap = cap;
  return MO_PBITMAP_OK;
}

// MO_PB_DEFINE_ADD defines NAME, which adds the non-NULL keys of type T. A key of a
// bitmap page sets its bit: bits of the same word are or-ed in a register and stored once
// per run of keys in that word. Another key is appended to the key buffer.
#define MO_PB_DEFINE_ADD(T, NAME)                                                     \
  static int NAME(mo_pbitmap_t *b, const unsigned char *data, size_t nitem,           \
                  const void *nulls, size_t start) {                                  \
    uint64_t lo = b->lo, hi = b->hi, added = 0, cur = UINT64_MAX, acc = 0;            \
    uint64_t *words = NULL, *accw = NULL;                                             \
    size_t word = 0, i = start;                                                       \
    int status = MO_PBITMAP_OK;                                                       \
    for (; i < nitem; i++) {                                                          \
      if (nulls && mo_pb_null(nulls, i)) continue;                                    \
      T x;                                                                            \
      memcpy(&x, data + i * sizeof(T), sizeof(T));                                    \
      const uint64_t k = (uint64_t)x;                                                 \
      if (b->npages && k >> MO_PBITMAP_PAGE_BITS != cur) {                            \
        cur = k >> MO_PBITMAP_PAGE_BITS;                                              \
        words = mo_pb_find(b, cur);                                                   \
      }                                                                               \
      if (!words && b->nkeys == b->keycap) {                                          \
        const size_t pages = b->npages;                                               \
        if ((status = mo_pb_make_room(b)) != MO_PBITMAP_OK) break;                    \
        if (b->npages != pages) {                                                     \
          cur = k >> MO_PBITMAP_PAGE_BITS;                                            \
          words = mo_pb_find(b, cur);                                                 \
        }                                                                             \
      }                                                                               \
      if (words) {                                                                    \
        const size_t w = (size_t)((k & MO_PB_OFF_MASK) >> 6);                         \
        if (words != accw || w != word) {                                             \
          if (accw) accw[word] |= acc;                                                \
          accw = words;                                                               \
          word = w;                                                                   \
          acc = 0;                                                                    \
        }                                                                             \
        acc |= 1ULL << (k & 63);                                                      \
      } else {                                                                        \
        b->keys[b->nkeys++] = k;                                                      \
      }                                                                               \
      added++;                                                                        \
      lo = k < lo ? k : lo;                                                           \
      hi = k > hi ? k : hi;                                                           \
    }                                                                                 \
    if (accw) accw[word] |= acc;                                                      \
    b->added += added;                                                                \
    b->lo = lo;                                                                       \
    b->hi = hi;                                                                       \
    b->next = i;                                                                      \
    return status;                                                                    \
  }

MO_PB_DEFINE_ADD(uint8_t, mo_pb_add_u8)
MO_PB_DEFINE_ADD(uint16_t, mo_pb_add_u16)
MO_PB_DEFINE_ADD(uint32_t, mo_pb_add_u32)
MO_PB_DEFINE_ADD(uint64_t, mo_pb_add_u64)

int mo_pbitmap_create(void **out) {
  if (!out) return MO_PBITMAP_INVALID_INPUT;
  mo_pbitmap_t *b = calloc(1, sizeof(mo_pbitmap_t));
  if (!b) return MO_PBITMAP_OOM;
  b->lo = UINT64_MAX;
  b->compact = true;
  *out = b;
  return MO_PBITMAP_OK;
}

void mo_pbitmap_free(void *pb) {
  mo_pbitmap_t *b = pb;
  if (!b) return;
  for (size_t i = 0; i < b->cap; i++) free(b->slots[i].words);
  free(b->slots);
  free(b->keys);
  free(b);
}

int mo_pbitmap_add_fixed_from(void *pb, const void *key, size_t len, size_t elemsz,
                              size_t nitem, const void *nullmap, size_t nullmaplen,
                              size_t start, uint64_t max_bytes) {
  if (!pb || (elemsz != 1 && elemsz != 2 && elemsz != 4 && elemsz != 8) ||
      nitem > len / elemsz || (nitem && !key) || start > nitem ||
      (nullmap && nitem && (nitem - 1) / 8 >= nullmaplen)) return MO_PBITMAP_INVALID_INPUT;
  mo_pbitmap_t *b = pb;
  int status;
  b->max_bytes = max_bytes;
  switch (elemsz) {
  case 1:
    status = mo_pb_add_u8(b, key, nitem, nullmap, start);
    break;
  case 2:
    status = mo_pb_add_u16(b, key, nitem, nullmap, start);
    break;
  case 4:
    status = mo_pb_add_u32(b, key, nitem, nullmap, start);
    break;
  default:
    status = mo_pb_add_u64(b, key, nitem, nullmap, start);
  }
  b->max_bytes = 0;
  return status;
}

int mo_pbitmap_add_fixed(void *pb, const void *key, size_t len, size_t elemsz,
                         size_t nitem, const void *nullmap, size_t nullmaplen) {
  int status = mo_pbitmap_add_fixed_from(pb, key, len, elemsz, nitem, nullmap, nullmaplen, 0, 0);
  return status == MO_PBITMAP_OK ? mo_pbitmap_finalize(pb, 0) : status;
}

size_t mo_pbitmap_next(const void *pb) {
  return pb ? ((const mo_pbitmap_t *)pb)->next : 0;
}

uint64_t mo_pbitmap_need(const void *pb) {
  return pb ? ((const mo_pbitmap_t *)pb)->need : 0;
}

int mo_pbitmap_finalize(void *pb, uint64_t max_bytes) {
  mo_pbitmap_t *b = pb;
  if (!b) return MO_PBITMAP_INVALID_INPUT;
  if (b->compact && b->nsorted == b->nkeys) {
    mo_pb_shrink(b);
    return MO_PBITMAP_OK;
  }
  const size_t ns = b->nsorted;
  if (b->nkeys > ns) b->nkeys = ns + mo_pb_sort_distinct(b->keys + ns, b->nkeys - ns);
  b->max_bytes = max_bytes;
  int status = ns == 0 || ns == b->nkeys
                   ? (b->nsorted = b->nkeys, mo_pb_compact_run(b))
                   : mo_pb_merge_runs(b, b->keys, ns, b->keys + ns, b->nkeys - ns, false);
  b->max_bytes = 0;
  return status;
}

typedef struct {
  const uint64_t *at, *end;
} mo_pb_run_t;

static inline void mo_pb_sift(mo_pb_run_t *h, size_t n, size_t i) {
  for (;;) {
    size_t c = 2 * i + 1;
    if (c >= n) return;
    if (c + 1 < n && *h[c + 1].at < *h[c].at) c++;
    if (*h[i].at <= *h[c].at) return;
    mo_pb_run_t t = h[i];
    h[i] = h[c];
    h[c] = t;
    i = c;
  }
}

// mo_pb_merge_sorted writes the distinct keys of the sorted runs into out and returns
// their number; it reorders runs.
static size_t mo_pb_merge_sorted(mo_pb_run_t *runs, size_t n, uint64_t *out) {
  size_t h = 0, m = 0;
  for (size_t i = 0; i < n; i++)
    if (runs[i].at < runs[i].end) runs[h++] = runs[i];
  for (size_t i = h; i-- > 0;) mo_pb_sift(runs, h, i);
  while (h) {
    const uint64_t k = *runs[0].at++;
    if (m == 0 || out[m - 1] != k) out[m++] = k;
    if (runs[0].at == runs[0].end) runs[0] = runs[--h];
    mo_pb_sift(runs, h, 0);
  }
  return m;
}

int mo_pbitmap_merge_all(void *dst, void *const *srcs, size_t n, uint64_t max_bytes) {
  mo_pbitmap_t *d = dst;
  if (!d || (n && !srcs) || d->nsorted != d->nkeys) return MO_PBITMAP_INVALID_INPUT;
  size_t newpages = 0, total = d->nkeys;
  for (size_t r = 0; r < n; r++) {
    const mo_pbitmap_t *s = srcs[r];
    if (!s || s == d || s->nsorted != s->nkeys) return MO_PBITMAP_INVALID_INPUT;
    for (size_t i = 0; i < s->cap; i++)
      if (s->slots[i].words && !mo_pb_find(d, s->slots[i].idx)) newpages++;
    if (s->nkeys > SIZE_MAX / sizeof(uint64_t) - total) return MO_PBITMAP_OOM;
    total += s->nkeys;
  }
  const size_t cap = newpages ? mo_pb_slots_for(d, d->npages + newpages) : d->cap;
  d->max_bytes = max_bytes;
  int status = MO_PBITMAP_OK;
  if (!mo_pb_fits(d, newpages * MO_PB_PAGE_BYTES + (cap != d->cap ? cap * sizeof(mo_pb_page_t) : 0))) {
    status = MO_PBITMAP_BUDGET;
  } else {
    status = mo_pb_rehash(d, cap);
  }
  // The pages are merged first, so a retry after a budget stop merges no page twice;
  // keys merged twice are deduplicated.
  for (size_t r = 0; status == MO_PBITMAP_OK && r < n; r++) {
    const mo_pbitmap_t *s = srcs[r];
    for (size_t i = 0; i < s->cap; i++) {
      const uint64_t *w = s->slots[i].words;
      if (!w) continue;
      uint64_t *to = mo_pb_find(d, s->slots[i].idx);
      if (!to && !(to = mo_pb_insert_page(d, s->slots[i].idx))) {
        status = MO_PBITMAP_OOM;
        break;
      }
      d->compact = false;
      for (size_t j = 0; j < MO_PB_PAGE_WORDS; j++) to[j] |= w[j];
    }
  }
  if (status == MO_PBITMAP_OK && total > d->nkeys) {
    mo_pb_run_t *runs = malloc((n + 1) * sizeof(mo_pb_run_t));
    if (!mo_pb_fits(d, total * sizeof(uint64_t) + (n + 1) * sizeof(mo_pb_run_t))) {
      status = MO_PBITMAP_BUDGET;
    } else if (!runs) {
      status = MO_PBITMAP_OOM;
    } else {
      uint64_t *out = malloc(total * sizeof(uint64_t));
      if (!out) {
        status = MO_PBITMAP_OOM;
      } else {
        runs[0].at = d->keys;
        runs[0].end = d->keys + d->nkeys;
        for (size_t r = 0; r < n; r++) {
          const mo_pbitmap_t *s = srcs[r];
          runs[r + 1].at = s->keys;
          runs[r + 1].end = s->keys + s->nkeys;
        }
        const size_t m = mo_pb_merge_sorted(runs, n + 1, out);
        free(d->keys);
        d->keys = out;
        d->keycap = total;
        d->nkeys = d->nsorted = m;
        d->compact = false;
      }
    }
    free(runs);
  }
  if (status == MO_PBITMAP_OK && !d->compact) status = mo_pb_compact_run(d);
  d->max_bytes = 0;
  if (status != MO_PBITMAP_OK) return status;
  for (size_t r = 0; r < n; r++) {
    const mo_pbitmap_t *s = srcs[r];
    if (!s->added) continue;
    d->lo = s->lo < d->lo ? s->lo : d->lo;
    d->hi = s->hi > d->hi ? s->hi : d->hi;
    d->added += s->added;
  }
  return MO_PBITMAP_OK;
}

int mo_pbitmap_merge(void *dst, const void *src, uint64_t max_bytes) {
  void *const srcs[1] = {(void *)src};
  return mo_pbitmap_merge_all(dst, srcs, 1, max_bytes);
}

uint64_t mo_pbitmap_bytes(const void *pb) {
  return pb ? mo_pb_bytes(pb) : 0;
}

uint64_t mo_pbitmap_pages(const void *pb) {
  return pb ? ((const mo_pbitmap_t *)pb)->npages : 0;
}

uint64_t mo_pbitmap_buffer_keys(const void *pb) {
  return pb ? ((const mo_pbitmap_t *)pb)->nkeys : 0;
}

uint64_t mo_pbitmap_buffer_pages(const void *pb) {
  const mo_pbitmap_t *b = pb;
  uint64_t n = 0;
  for (size_t i = 0; b && i < b->nkeys; i++)
    n += i == 0 || b->keys[i] >> MO_PBITMAP_PAGE_BITS != b->keys[i - 1] >> MO_PBITMAP_PAGE_BITS;
  return n;
}

uint64_t mo_pbitmap_added(const void *pb) {
  return pb ? ((const mo_pbitmap_t *)pb)->added : 0;
}

bool mo_pbitmap_range(const void *pb, uint64_t *min, uint64_t *max) {
  const mo_pbitmap_t *b = pb;
  if (!b || !b->added) return false;
  *min = b->lo;
  *max = b->hi;
  return true;
}

uint64_t mo_pbitmap_count(const void *pb) {
  const mo_pbitmap_t *b = pb;
  if (!b) return 0;
  uint64_t n = b->nkeys;
  for (size_t i = 0; i < b->cap; i++) {
    const uint64_t *w = b->slots[i].words;
    if (!w) continue;
    for (size_t j = 0; j < MO_PB_PAGE_WORDS; j++) n += (uint64_t)__builtin_popcountll(w[j]);
  }
  return n;
}

int mo_pbitmap_or_words(const void *pb, uint64_t base, uint64_t nbits, uint64_t *words) {
  const mo_pbitmap_t *b = pb;
  if (!b || (base & 63) || (nbits && !words)) return MO_PBITMAP_INVALID_INPUT;
  const size_t nwords = (size_t)((nbits + 63) / 64);
  for (size_t i = 0; i < b->cap; i++) {
    const uint64_t *w = b->slots[i].words;
    if (!w) continue;
    const uint64_t first = b->slots[i].idx << MO_PBITMAP_PAGE_BITS;
    for (size_t j = 0; j < MO_PB_PAGE_WORDS; j++) {
      const uint64_t at = first + j * 64;
      if (!w[j] || at < base) continue;
      const uint64_t to = (at - base) >> 6;
      if (to < nwords) words[to] |= w[j];
    }
  }
  for (size_t i = 0; i < b->nkeys; i++) {
    const uint64_t k = b->keys[i];
    if (k >= base && k - base < nbits) words[(k - base) >> 6] |= 1ULL << ((k - base) & 63);
  }
  return MO_PBITMAP_OK;
}

static int mo_pb_cmp_page(const void *a, const void *b) {
  uint64_t x = (*(const mo_pb_page_t *const *)a)->idx;
  uint64_t y = (*(const mo_pb_page_t *const *)b)->idx;
  return x < y ? -1 : x > y;
}

// mo_pb_walk calls fn on each key in ascending order: the bitmap pages and the key
// buffer, merged. It returns false when fn stops it or allocation fails.
static bool mo_pb_walk(const mo_pbitmap_t *b, bool (*fn)(uint64_t key, void *state), void *state) {
  if (!b) return true;
  const mo_pb_page_t **pages = NULL;
  if (b->npages) {
    pages = malloc(b->npages * sizeof(*pages));
    if (!pages) return false;
    size_t np = 0;
    for (size_t i = 0; i < b->cap; i++)
      if (b->slots[i].words) pages[np++] = &b->slots[i];
    qsort(pages, np, sizeof(*pages), mo_pb_cmp_page);
  }
  size_t ki = 0;
  bool ok = true;
  for (size_t p = 0; ok && p < b->npages; p++) {
    const uint64_t first = pages[p]->idx << MO_PBITMAP_PAGE_BITS;
    while (ok && ki < b->nkeys && b->keys[ki] < first) ok = fn(b->keys[ki++], state);
    for (size_t j = 0; ok && j < MO_PB_PAGE_WORDS; j++) {
      uint64_t w = pages[p]->words[j];
      while (ok && w) {
        ok = fn(first + j * 64 + (uint64_t)__builtin_ctzll(w), state);
        w &= w - 1;
      }
    }
  }
  while (ok && ki < b->nkeys) ok = fn(b->keys[ki++], state);
  free(pages);
  return ok;
}

typedef struct {
  uint64_t *out;
  size_t n, cap;
} mo_pb_out_t;

static bool mo_pb_put(uint64_t key, void *state) {
  mo_pb_out_t *o = state;
  if (o->n == o->cap) return false;
  o->out[o->n++] = key;
  return true;
}

size_t mo_pbitmap_keys(const void *pb, uint64_t *out, size_t cap) {
  mo_pb_out_t o = {out, 0, cap};
  return mo_pb_walk(pb, mo_pb_put, &o) ? o.n : SIZE_MAX;
}

static inline bool mo_pb_search(const uint64_t *keys, size_t n, uint64_t key) {
  size_t lo = 0, hi = n;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (keys[mid] < key) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo < n && keys[lo] == key;
}

bool mo_pbitmap_contains(const void *pb, uint64_t key) {
  const mo_pbitmap_t *b = pb;
  if (!b) return false;
  const uint64_t *w = mo_pb_find(b, key >> MO_PBITMAP_PAGE_BITS);
  return w ? mo_pb_test(w, key) : mo_pb_search(b->keys, b->nkeys, key);
}

void mo_pbitmap_test_fixed(const void *pb, const void *key, size_t len, size_t elemsz,
                           size_t nitem, const void *nullmap, size_t nullmaplen,
                           void *result) {
  (void)nullmaplen;
  const mo_pbitmap_t *b = pb;
  const unsigned char *p = (const unsigned char *)key;
  uint8_t *out = (uint8_t *)result;
  uint64_t cur = UINT64_MAX;
  const uint64_t *words = NULL;
  for (size_t i = 0, j = 0; i < nitem; i++, j += elemsz) {
    if (!b || (nullmap && mo_pb_null(nullmap, i)) || j >= len) {
      out[i] = 0;
      continue;
    }
    const uint64_t v = mo_pb_decode(p + j, elemsz);
    const uint64_t idx = v >> MO_PBITMAP_PAGE_BITS;
    if (idx != cur) {
      cur = idx;
      words = mo_pb_find(b, idx);
    }
    out[i] = (words ? mo_pb_test(words, v) : mo_pb_search(b->keys, b->nkeys, v)) ? 1 : 0;
  }
}

void mo_pbitmap_foreach(const void *pb, bool (*fn)(uint64_t key, void *state), void *state) {
  if (fn) mo_pb_walk(pb, fn, state);
}

#define MO_PB_SER_PAGE_BYTES (sizeof(uint64_t) + MO_PB_PAGE_BYTES)

size_t mo_pbitmap_serialized_size(const void *pb) {
  const mo_pbitmap_t *b = pb;
  if (!b) return 2 * sizeof(uint64_t);
  return 2 * sizeof(uint64_t) + b->npages * MO_PB_SER_PAGE_BYTES + b->nkeys * sizeof(uint64_t);
}

bool mo_pbitmap_serialize_into(const void *pb, uint8_t *buf, size_t len) {
  const mo_pbitmap_t *b = pb;
  if (!b || !buf || len != mo_pbitmap_serialized_size(pb)) return false;
  const mo_pb_page_t **pages = NULL;
  if (b->npages) {
    pages = malloc(b->npages * sizeof(*pages));
    if (!pages) return false;
    size_t np = 0;
    for (size_t i = 0; i < b->cap; i++)
      if (b->slots[i].words) pages[np++] = &b->slots[i];
    qsort(pages, np, sizeof(*pages), mo_pb_cmp_page);
  }
  const uint64_t head[2] = {b->npages, b->nkeys};
  memcpy(buf, head, sizeof(head));
  uint8_t *at = buf + sizeof(head);
  for (size_t p = 0; p < b->npages; p++, at += MO_PB_SER_PAGE_BYTES) {
    memcpy(at, &pages[p]->idx, sizeof(uint64_t));
    memcpy(at + sizeof(uint64_t), pages[p]->words, MO_PB_PAGE_BYTES);
  }
  if (b->nkeys) memcpy(at, b->keys, b->nkeys * sizeof(uint64_t));
  free(pages);
  return true;
}

int mo_pbitmap_deserialize(const void *data, size_t len, void **out) {
  if (!out || !data || len < 2 * sizeof(uint64_t)) return MO_PBITMAP_INVALID_INPUT;
  *out = NULL;
  uint64_t head[2];
  memcpy(head, data, sizeof(head));
  const uint64_t np = head[0], nk = head[1];
  const size_t rest = len - sizeof(head);
  if (np > rest / MO_PB_SER_PAGE_BYTES || nk > (rest - np * MO_PB_SER_PAGE_BYTES) / sizeof(uint64_t) ||
      rest != np * MO_PB_SER_PAGE_BYTES + nk * sizeof(uint64_t))
    return MO_PBITMAP_INVALID_INPUT;
  void *pb = NULL;
  int status = mo_pbitmap_create(&pb);
  if (status != MO_PBITMAP_OK) return status;
  mo_pbitmap_t *b = pb;
  if ((status = mo_pb_rehash(b, mo_pb_slots_for(b, np))) != MO_PBITMAP_OK) {
    mo_pbitmap_free(pb);
    return status;
  }
  const uint8_t *at = (const uint8_t *)data + sizeof(head);
  uint64_t prev = 0;
  for (uint64_t p = 0; p < np; p++, at += MO_PB_SER_PAGE_BYTES) {
    uint64_t idx;
    memcpy(&idx, at, sizeof(idx));
    uint64_t *words = (p > 0 && idx <= prev) || idx > (UINT64_MAX >> MO_PBITMAP_PAGE_BITS) ? NULL : mo_pb_insert_page(b, idx);
    if (!words) {
      mo_pbitmap_free(pb);
      return (p > 0 && idx <= prev) ? MO_PBITMAP_INVALID_INPUT : MO_PBITMAP_OOM;
    }
    prev = idx;
    memcpy(words, at + sizeof(uint64_t), MO_PB_PAGE_BYTES);
    for (size_t j = 0; j < MO_PB_PAGE_WORDS; j++) {
      const uint64_t w = words[j];
      if (!w) continue;
      const uint64_t first = (idx << MO_PBITMAP_PAGE_BITS) + j * 64;
      const uint64_t lo = first + (uint64_t)__builtin_ctzll(w);
      const uint64_t hi = first + 63 - (uint64_t)__builtin_clzll(w);
      b->lo = lo < b->lo ? lo : b->lo;
      b->hi = hi > b->hi ? hi : b->hi;
      b->added += (uint64_t)__builtin_popcountll(w);
    }
  }
  if (nk) {
    b->keys = malloc(nk * sizeof(uint64_t));
    if (!b->keys) {
      mo_pbitmap_free(pb);
      return MO_PBITMAP_OOM;
    }
    memcpy(b->keys, at, nk * sizeof(uint64_t));
    b->keycap = b->nkeys = b->nsorted = nk;
    for (size_t i = 0; i < nk; i++) {
      const uint64_t k = b->keys[i];
      if ((i > 0 && k <= b->keys[i - 1]) || mo_pb_find(b, k >> MO_PBITMAP_PAGE_BITS)) {
        mo_pbitmap_free(pb);
        return MO_PBITMAP_INVALID_INPUT;
      }
      b->lo = k < b->lo ? k : b->lo;
      b->hi = k > b->hi ? k : b->hi;
    }
    b->added += nk;
  }
  b->compact = true;
  *out = pb;
  return MO_PBITMAP_OK;
}
