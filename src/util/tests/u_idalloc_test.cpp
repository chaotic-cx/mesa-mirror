/*
 * Copyright 2026 Matt Turner
 * SPDX-License-Identifier: MIT
 */

#include "util/u_idalloc.h"

#include <climits>
#include <gtest/gtest.h>
#include <memory>
#include <vector>

class u_idalloc_sparse_test : public ::testing::Test {
protected:
   void SetUp() override
   {
      buf = std::make_unique<util_idalloc_sparse>();
      util_idalloc_sparse_init(buf.get());
      seg_ids = UTIL_IDALLOC_MAX_IDS_PER_SEGMENT(buf.get());
   }

   void TearDown() override
   {
      util_idalloc_sparse_fini(buf.get());
   }

   std::vector<unsigned> visited()
   {
      std::vector<unsigned> ids;
      util_idalloc_sparse_foreach_no_zero_safe(buf.get(), id)
         ids.push_back(id);
      return ids;
   }

   std::unique_ptr<util_idalloc_sparse> buf;
   unsigned seg_ids;
};

TEST_F(u_idalloc_sparse_test, foreach_visits_first_id_of_segment)
{
   util_idalloc_sparse_reserve(buf.get(), 0);
   util_idalloc_sparse_reserve(buf.get(), 1);
   util_idalloc_sparse_reserve(buf.get(), seg_ids);
   util_idalloc_sparse_reserve(buf.get(), 2 * seg_ids + 1);

   std::vector<unsigned> expected = { 1, seg_ids, 2 * seg_ids + 1 };
   EXPECT_EQ(visited(), expected);
}

TEST_F(u_idalloc_sparse_test, alloc_moves_to_next_segment)
{
   /* The range leaves 5 elements, so doubling overshoots the segment. */
   ASSERT_EQ(util_idalloc_sparse_alloc_range(buf.get(), 96), 0u);
   for (unsigned i = 96; i < seg_ids; i++)
      ASSERT_EQ(util_idalloc_sparse_alloc(buf.get()), i);

   unsigned id = util_idalloc_sparse_alloc(buf.get());
   EXPECT_EQ(id, seg_ids);
   EXPECT_LE(buf->segment[0].num_elements,
             UTIL_IDALLOC_MAX_ELEMS_PER_SEGMENT(buf.get()));

   util_idalloc_sparse_free(buf.get(), id);
   EXPECT_EQ(visited().back(), seg_ids - 1);

   /* A freed ID in the full segment is handed out again. */
   util_idalloc_sparse_free(buf.get(), seg_ids - 1);
   EXPECT_EQ(util_idalloc_sparse_alloc(buf.get()), seg_ids - 1);
}

TEST_F(u_idalloc_sparse_test, alloc_skips_segment_filled_by_reserve)
{
   for (unsigned i = 0; i < seg_ids; i++)
      util_idalloc_sparse_reserve(buf.get(), i);

   unsigned id = util_idalloc_sparse_alloc(buf.get());
   EXPECT_EQ(id, seg_ids);

   util_idalloc_sparse_free(buf.get(), id);
   EXPECT_EQ(visited().back(), seg_ids - 1);
}

TEST_F(u_idalloc_sparse_test, alloc_range_stays_inside_segment)
{
   ASSERT_EQ(util_idalloc_sparse_alloc_range(buf.get(), seg_ids - 64), 0u);
   ASSERT_EQ(util_idalloc_sparse_alloc(buf.get()), seg_ids - 64);

   /* 63 IDs are left in segment 0, but ranges take whole elements and only
    * the last one is empty, so 64 IDs go to segment 1.
    */
   EXPECT_EQ(util_idalloc_sparse_alloc_range(buf.get(), 64), seg_ids);
   EXPECT_LE(buf->segment[0].num_elements,
             UTIL_IDALLOC_MAX_ELEMS_PER_SEGMENT(buf.get()));

   /* The failed attempt left the last element of segment 0 free. */
   EXPECT_EQ(util_idalloc_sparse_alloc_range(buf.get(), 32), seg_ids - 32);
}

TEST_F(u_idalloc_sparse_test, alloc_range_fills_whole_segment)
{
   EXPECT_EQ(util_idalloc_sparse_alloc_range(buf.get(), seg_ids), 0u);
   EXPECT_EQ(buf->segment[0].num_elements,
             UTIL_IDALLOC_MAX_ELEMS_PER_SEGMENT(buf.get()));
   EXPECT_EQ(util_idalloc_sparse_alloc_range(buf.get(), seg_ids), seg_ids);
   EXPECT_EQ(util_idalloc_sparse_alloc(buf.get()), 2 * seg_ids);
}

TEST_F(u_idalloc_sparse_test, reserve_stays_inside_segment)
{
   util_idalloc_sparse_reserve(buf.get(), seg_ids - 1);
   EXPECT_EQ(buf->segment[0].num_elements,
             UTIL_IDALLOC_MAX_ELEMS_PER_SEGMENT(buf.get()));
}

TEST_F(u_idalloc_sparse_test, alloc_range_larger_than_segment_fails)
{
   EXPECT_EQ(util_idalloc_sparse_alloc_range(buf.get(), seg_ids + 1), 0u);
   EXPECT_EQ(util_idalloc_sparse_alloc_range(buf.get(), UINT_MAX), 0u);
   EXPECT_EQ(util_idalloc_sparse_alloc(buf.get()), 0u);
}
