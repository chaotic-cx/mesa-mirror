# Copyright 2026 Tomeu Vizoso <tomeu@tomeuvizoso.net>
#
# SPDX-License-Identifier: MIT

"""
Hash of the Torx Python sources.  The build writes it to a header for the
test binary; the compile scripts record it beside each program, taken from
the sources they imported.
"""

import hashlib
import sys
from pathlib import Path


def hash_files(paths):
    digest = hashlib.sha1()
    for path in sorted((Path(path) for path in paths),
                       key=lambda path: path.name):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(
        f'#define TORX_SOURCES_HASH "{hash_files(sys.argv[2:])}"\n')
