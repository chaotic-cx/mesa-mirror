/*
 * Copyright © 2026 Valve Corporation
 *
 * SPDX-License-Identifier: MIT
 */
#ifndef ACO_BITSET_H
#define ACO_BITSET_H

#include "aco_helpers.h"

#include "util/bitset.h"

#include <array>
#include <utility>

namespace aco {

template <unsigned N> class bitset_ranges;

/* Bitset class with iteration. */
template <unsigned N> class bitset {
   friend bitset_ranges<N>;
   template <unsigned> friend class bitset;

public:
   class iterator {
      friend bitset;

   public:
      constexpr bool operator==(const iterator& other) const { return i == other.i; }
      constexpr bool operator<(const iterator& other) const { return i < other.i; }
      constexpr bool operator!=(const iterator& other) const { return !(*this == other); }
      constexpr bool operator>(const iterator& other) const { return other < *this; }
      constexpr bool operator<=(const iterator& other) const { return !(other < *this); }
      constexpr bool operator>=(const iterator& other) const { return !(*this < other); }
      constexpr unsigned operator*() const { return i; }

      iterator& operator++()
      {
         i = __bitset_next_set(i, &tmp, storage, N);
         return *this;
      }

      iterator operator++(int)
      {
         iterator res = *this;
         ++(*this);
         return res;
      }

   private:
      unsigned i;
      BITSET_WORD tmp;
      const BITSET_WORD* storage;
   };

   using value_type = bool;
   using reference = bit_reference<BITSET_WORD>;
   using const_reference = bit_reference<const BITSET_WORD>;
   using const_iterator = iterator;
   using size_type = unsigned;
   using difference_type = int;

   bitset() { reset(); }

   bitset(const char* data) : bitset()
   {
      for (unsigned i = 0; i < N; i++)
         (*this)[N - i - 1] = data[i] == '1';
   }

   bitset(const bitset& other) : storage(other.storage) {}

   template <unsigned M> bitset(const bitset<M>& src)
   {
      static_assert(N <= M);
      memcpy(storage.data(), src.storage.data(), BITSET_BYTES(N));
      clear_padding();
   }

   reference operator[](unsigned idx)
   {
      return bit_reference(storage[BITSET_BITWORD(idx)], idx % BITSET_WORDBITS);
   }

   const_reference operator[](unsigned idx) const
   {
      return bit_reference(storage[BITSET_BITWORD(idx)], idx % BITSET_WORDBITS);
   }

   bitset<N>& operator&=(const bitset<N>& other)
   {
      __bitset_and(storage.data(), storage.data(), other.storage.data(), BITSET_WORDS(N));
      return *this;
   }

   bitset<N>& operator|=(const bitset<N>& other)
   {
      __bitset_or(storage.data(), storage.data(), other.storage.data(), BITSET_WORDS(N));
      return *this;
   }

   bool operator==(const bitset<N>& other) const
   {
      return !memcmp(storage.data(), other.storage.data(), BITSET_BYTES(N));
   }

   bool operator!=(const bitset<N>& other) const
   {
      return memcmp(storage.data(), other.storage.data(), BITSET_BYTES(N));
   }

   const_iterator begin() const
   {
      const_iterator iter;
      iter.i = 0;
      iter.tmp = storage[0];
      iter.storage = storage.data();
      iter++;
      return iter;
   }

   const_iterator end() const
   {
      const_iterator iter;
      iter.i = N;
      iter.tmp = 0;
      iter.storage = NULL;
      return iter;
   }

   bool test(unsigned idx) const { return (*this)[idx]; }

   size_t size() const { return N; }

   size_t count() const { return __bitset_count(storage.data(), storage.size()); }

   bool is_empty() const { return __bitset_is_empty(storage.data(), storage.size()); }

   bool any() const { return !is_empty(); }

   void set_range(unsigned start, unsigned end) { BITSET_SET_RANGE(storage.data(), start, end); }

   void set_range_inside_word(unsigned start, unsigned end)
   {
      BITSET_SET_RANGE_INSIDE_WORD(storage.data(), start, end);
   }

   void set_count(unsigned start, unsigned count)
   {
      if (count)
         set_range(start, start + count - 1);
   }

   void clear_range(unsigned start, unsigned end)
   {
      BITSET_CLEAR_RANGE(storage.data(), start, end);
   }

   void clear_range_inside_word(unsigned start, unsigned end)
   {
      BITSET_CLEAR_RANGE_INSIDE_WORD(storage.data(), start, end);
   }

   void clear_count(unsigned start, unsigned count)
   {
      if (count)
         clear_range(start, start + count - 1);
   }

   bool test_range(unsigned start, unsigned end) const
   {
      return BITSET_TEST_RANGE(storage.data(), start, end);
   }

   bool test_count(unsigned start, unsigned count) const
   {
      return count && test_range(start, start + count - 1);
   }

   void set()
   {
      memset(storage.data(), 0xff, BITSET_BYTES(N));
      clear_padding();
   }

   void set(unsigned idx) { (*this)[idx] = true; }

   void reset() { memset(storage.data(), 0, BITSET_BYTES(N)); }

   void reset(unsigned idx) { (*this)[idx] = false; }

   void flip()
   {
      __bitset_not(storage.data(), storage.size());
      clear_padding();
   }

   bitset_ranges<N> ranges() const;

private:
   void clear_padding()
   {
      if constexpr (N % BITSET_WORDBITS != 0)
         storage.back() &= BITSET_MASK(N);
   }

   std::array<BITSET_WORD, BITSET_WORDS(N)> storage;
};

template <unsigned N> class bitset_ranges {
public:
   friend bitset<N>;

   class iterator {
      friend bitset_ranges;

   public:
      constexpr bool operator==(const iterator& other) const { return start == other.start; }
      constexpr bool operator<(const iterator& other) const { return start < other.start; }
      constexpr bool operator!=(const iterator& other) const { return !(*this == other); }
      constexpr bool operator>(const iterator& other) const { return other < *this; }
      constexpr bool operator<=(const iterator& other) const { return !(other < *this); }
      constexpr bool operator>=(const iterator& other) const { return !(*this < other); }
      constexpr std::pair<unsigned, unsigned> operator*() const { return {start, end}; }

      iterator& operator++()
      {
         __bitset_next_range(&start, &end, storage, N);
         return *this;
      }

      iterator operator++(int)
      {
         iterator res = *this;
         ++(*this);
         return res;
      }

   private:
      unsigned start, end;
      const BITSET_WORD* storage;
   };

   using const_iterator = iterator;

   iterator begin() const
   {
      iterator iter;
      iter.start = 0;
      iter.end = 0;
      iter.storage = storage;
      iter++;
      return iter;
   }

   iterator end() const
   {
      iterator iter;
      iter.start = N;
      iter.end = N;
      iter.storage = NULL;
      return iter;
   }

   iterator cbegin() const { return begin(); }

   iterator cend() const { return end(); }

private:
   bitset_ranges(const bitset<N>& set) : storage(set.storage.data()) {}

   const BITSET_WORD* storage;
};

template <unsigned N>
bitset_ranges<N>
bitset<N>::ranges() const
{
   return bitset_ranges<N>{*this};
}

} // namespace aco

#endif // ACO_BITSET_H
