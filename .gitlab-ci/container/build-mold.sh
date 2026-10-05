#!/usr/bin/env bash

# When changing this file, you need to bump the following
# .gitlab-ci/image-tags.yml tags:
# ALPINE_X86_64_BUILD_TAG
# DEBIAN_BUILD_TAG
# DEBIAN_TEST_BASE_TAG
# FEDORA_X86_64_BUILD_TAG

set -ex

section_start mold "Building mold"

MOLD_VERSION=3.1.0

cargo install mold --version "$MOLD_VERSION"

# Always use mold from now on
find /usr/bin \( -name '*-ld' -o -name 'ld' \) \
  -exec ln -sf ~/.cargo/bin/mold {} \; \
  -exec ls -l {} +

section_end mold
