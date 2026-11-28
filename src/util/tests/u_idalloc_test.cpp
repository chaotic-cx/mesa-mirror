/*
 * Copyright 2026 Matt Turner
 * SPDX-License-Identifier: MIT
 */

#include "util/u_idalloc.h"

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
