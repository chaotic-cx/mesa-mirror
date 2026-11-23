/*
 * Copyright © 2026 Valve Corporation
 *
 * SPDX-License-Identifier: MIT
 */
#ifndef ACO_SMALLVEC_H
#define ACO_SMALLVEC_H

#include "aco_helpers.h"

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <memory>
#include <stdint.h>
#include <stdlib.h>
#include <type_traits>

namespace aco {

/*
 * Resizable array optimized for small lengths. If it's smaller than Size, the elements will be
 * inlined into the object.
 */
template <typename T, uint32_t Size> class small_vec {
public:
   /* We could support destructors with some effort, but currently there's no use case. */
   static_assert(std::is_trivially_destructible<T>::value);

   using value_type = T;
   using pointer = value_type*;
   using const_pointer = const value_type*;
   using reference = value_type&;
   using const_reference = const value_type&;
   using iterator = pointer;
   using const_iterator = const_pointer;
   using reverse_iterator = std::reverse_iterator<iterator>;
   using const_reverse_iterator = std::reverse_iterator<const_iterator>;
   using size_type = uint32_t;
   using difference_type = std::ptrdiff_t;

   constexpr small_vec() = default;
   constexpr small_vec(const small_vec& other) { *this = other; }
   constexpr small_vec(small_vec&& other) noexcept { *this = std::move(other); }

   ~small_vec()
   {
      if (capacity > Size)
         free(data);
   }

   constexpr small_vec& operator=(const small_vec& other)
   {
      if (&other == this)
         return *this;
      clear();
      reserve(other.capacity);
      length = other.length;
      std::uninitialized_copy(other.begin(), other.end(), begin());
      return *this;
   }

   constexpr small_vec& operator=(small_vec&& other) noexcept
   {
      if (&other == this)
         return *this;
      clear();
      length = other.length;
      capacity = other.capacity;
      if (capacity > Size)
         data = other.data;
      else
         std::uninitialized_move(other.begin(), other.end(), begin());
      other.length = 0;
      other.capacity = Size;
      return *this;
   }

   constexpr iterator begin() noexcept { return capacity > Size ? data : (T*)inline_data; }

   constexpr const_iterator begin() const noexcept
   {
      return capacity > Size ? data : (T*)inline_data;
   }

   constexpr iterator end() noexcept { return std::next(begin(), length); }

   constexpr const_iterator end() const noexcept { return std::next(begin(), length); }

   constexpr const_iterator cbegin() const noexcept { return begin(); }

   constexpr const_iterator cend() const noexcept { return std::next(begin(), length); }

   constexpr reverse_iterator rbegin() noexcept { return reverse_iterator(end()); }

   constexpr const_reverse_iterator rbegin() const noexcept
   {
      return const_reverse_iterator(end());
   }

   constexpr reverse_iterator rend() noexcept { return reverse_iterator(begin()); }

   constexpr const_reverse_iterator rend() const noexcept
   {
      return const_reverse_iterator(begin());
   }

   constexpr const_reverse_iterator crbegin() const noexcept
   {
      return const_reverse_iterator(cend());
   }

   constexpr const_reverse_iterator crend() const noexcept
   {
      return const_reverse_iterator(cbegin());
   }

   constexpr reference operator[](const size_type index) noexcept
   {
      assert(length > index);
      return *(std::next(begin(), index));
   }

   constexpr const_reference operator[](const size_type index) const noexcept
   {
      assert(length > index);
      return *(std::next(begin(), index));
   }

   constexpr reference back() noexcept
   {
      assert(length > 0);
      return *(std::next(begin(), length - 1));
   }

   constexpr const_reference back() const noexcept
   {
      assert(length > 0);
      return *(std::next(begin(), length - 1));
   }

   constexpr reference front() noexcept
   {
      assert(length > 0);
      return *begin();
   }

   constexpr const_reference front() const noexcept
   {
      assert(length > 0);
      return *cbegin();
   }

   constexpr bool empty() const noexcept { return length == 0; }

   constexpr size_type size() const noexcept { return length; }

   constexpr void pop_back() noexcept
   {
      assert(length > 0);
      --length;
   }

   constexpr void reserve(size_type n)
   {
      if (n > capacity) {
         if constexpr (std::is_trivial<T>::value) {
            if (capacity > Size) {
               data = (T*)realloc(data, sizeof(T) * n);
               capacity = n;
               return;
            }
         }
         T* ptr = (T*)malloc(sizeof(T) * n);
         std::uninitialized_move(begin(), end(), ptr);
         if (capacity > Size)
            free(data);
         data = ptr;
         capacity = n;
      }
   }

   constexpr void push_back(const value_type& val) noexcept
   {
      if (length == capacity)
         reserve(2 * capacity);

      new (std::next(begin(), length++)) T(val);
   }

   template <typename... Args> constexpr void emplace_back(Args... args) noexcept
   {
      if (length == capacity)
         reserve(2 * capacity);

      new (std::next(begin(), length++)) T(args...);
   }

   constexpr void insert(const_iterator it, const value_type& val) noexcept
   {
      size_t idx = it - begin();
      assert(idx <= size());

      if (length == capacity)
         reserve(2 * capacity);

      if (idx == length) {
         new (end()) T(val);
      } else {
         /* We can't do this one as part of move_backward because end() is uninitialized. */
         new (end()) T(std::move(*(end() - 1)));
         std::move_backward(std::next(begin(), idx), std::prev(end(), 1), end());
         *std::next(begin(), idx) = val;
      }
      length++;
   }

   constexpr void erase(const_iterator it) noexcept
   {
      std::move(iterator(it) + 1, end(), iterator(it));
      length--;
   }

   constexpr void resize(uint32_t new_size) noexcept
   {
      if (new_size > capacity)
         reserve(new_size);

      for (uint32_t i = length; i < new_size; i++)
         new (std::next(begin(), i)) T();

      length = new_size;
   }

   constexpr void clear() noexcept
   {
      if (capacity > Size)
         free(data);
      length = 0;
      capacity = Size;
   }

   constexpr bool operator==(const small_vec& other) const
   {
      if (size() != other.size())
         return false;
      for (unsigned i = 0; i < size(); i++) {
         if (*(std::next(begin(), i)) != other[i])
            return false;
      }
      return true;
   }

private:
   uint32_t length = 0;
   uint32_t capacity = Size;
   union {
      T* data = NULL;
      alignas(T) uint8_t inline_data[sizeof(T) * Size];
   };
};

} // namespace aco

#endif // ACO_SMALLVEC_H
