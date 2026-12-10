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

#ifndef MO_PBITMAP_H
#define MO_PBITMAP_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// A paged bitmap: integer keys in 2^MO_PBITMAP_PAGE_BITS-key pages. A page with at
// least MO_PBITMAP_DENSE_KEYS distinct keys is a bitmap; the keys of the other pages
// are kept in one key buffer. Its memory is the key buffer (8 bytes per key), the
// bitmap pages (at most 8 bytes per key each) and their page table.
//
// Adds append to the key buffer and set the bits of bitmap pages. A full key buffer
// is compacted: sorted, deduplicated, and its pages that reach MO_PBITMAP_DENSE_KEYS
// keys become bitmaps; it grows when compaction leaves it more than half full.
// mo_pbitmap_finalize compacts it for reads; the read functions need a finalized
// bitmap, and then are safe from concurrent readers.
#define MO_PBITMAP_PAGE_BITS 16
#define MO_PBITMAP_DENSE_KEYS 1024
#define MO_PBITMAP_OK 0
#define MO_PBITMAP_OOM 2
#define MO_PBITMAP_INVALID_INPUT 3
// Returned when an allocation would exceed the byte budget of the call.
#define MO_PBITMAP_BUDGET 5

int mo_pbitmap_create(void **out);
void mo_pbitmap_free(void *pb);
// Adds the non-NULL keys of a fixed-width little-endian unsigned column (1, 2, 4 or 8
// bytes, zero-extended; nullmap bit i set for a NULL row) and
// finalizes, with no budget.
int mo_pbitmap_add_fixed(void *pb, const void *key, size_t len, size_t elemsz,
                         size_t nitem, const void *nullmap, size_t nullmaplen);
// Adds rows start..nitem-1, holding at most max_bytes in all (0: no limit). On
// MO_PBITMAP_BUDGET the rows before mo_pbitmap_next are added and mo_pbitmap_need is
// the memory the refused allocation needs in all.
int mo_pbitmap_add_fixed_from(void *pb, const void *key, size_t len, size_t elemsz,
                              size_t nitem, const void *nullmap, size_t nullmaplen,
                              size_t start, uint64_t max_bytes);
size_t mo_pbitmap_next(const void *pb);
uint64_t mo_pbitmap_need(const void *pb);
// Compacts the key buffer for reads and shrinks it to its keys, holding at most
// max_bytes (0: no limit); MO_PBITMAP_BUDGET as mo_pbitmap_add_fixed_from.
int mo_pbitmap_finalize(void *pb, uint64_t max_bytes);
// Adds the bitmap pages and the keys of the finalized src (or of the n finalized srcs,
// in one pass) to the finalized dst, holding at most max_bytes (0: no limit). On
// MO_PBITMAP_BUDGET dst may hold some of the keys added; repeating the call adds the rest.
int mo_pbitmap_merge(void *dst, const void *src, uint64_t max_bytes);
int mo_pbitmap_merge_all(void *dst, void *const *srcs, size_t n, uint64_t max_bytes);
// Memory held: the key buffer capacity, the bitmap pages and the page table.
uint64_t mo_pbitmap_bytes(const void *pb);
// Number of bitmap pages, of keys in the key buffer, and of the distinct pages of
// those keys (finalized).
uint64_t mo_pbitmap_pages(const void *pb);
uint64_t mo_pbitmap_buffer_keys(const void *pb);
uint64_t mo_pbitmap_buffer_pages(const void *pb);
// Number of non-NULL keys added, duplicates included, and the smallest and largest
// key added (false when none).
uint64_t mo_pbitmap_added(const void *pb);
bool mo_pbitmap_range(const void *pb, uint64_t *min, uint64_t *max);

// Read functions of a finalized bitmap.
// Number of keys.
uint64_t mo_pbitmap_count(const void *pb);
// ORs every key into the words of a bitset whose bit i is the key base + i, for
// i < nbits; base is a multiple of 64.
int mo_pbitmap_or_words(const void *pb, uint64_t base, uint64_t nbits, uint64_t *words);
// Writes the keys in ascending order into out (cap values); returns the number
// written, or SIZE_MAX when cap is too small.
size_t mo_pbitmap_keys(const void *pb, uint64_t *out, size_t cap);
// One key, and the non-NULL keys of a fixed-width column (result[i] = 1 when present,
// 0 when absent or NULL).
bool mo_pbitmap_contains(const void *pb, uint64_t key);
void mo_pbitmap_test_fixed(const void *pb, const void *key, size_t len, size_t elemsz,
                           size_t nitem, const void *nullmap, size_t nullmaplen,
                           void *result);
// Calls fn on each key in ascending order until fn returns false.
void mo_pbitmap_foreach(const void *pb, bool (*fn)(uint64_t key, void *state), void *state);
// [npages u64][nkeys u64], then in ascending page order [idx u64][2^MO_PBITMAP_PAGE_BITS
// bits], then the nkeys buffer keys in ascending order, none in a bitmap page. The
// size, and the serialization written into buf of exactly that size.
size_t mo_pbitmap_serialized_size(const void *pb);
bool mo_pbitmap_serialize_into(const void *pb, uint8_t *buf, size_t len);
int mo_pbitmap_deserialize(const void *data, size_t len, void **out);

// Sorts a[0..n) in place (an in-place radix sort); keys already in order are left.
void mo_pbitmap_sort_keys(uint64_t *a, size_t n);

#ifdef __cplusplus
}
#endif

#endif  // MO_PBITMAP_H
