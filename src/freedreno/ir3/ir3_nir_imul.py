#
# Copyright © 2019 Igalia S.L.
#
# SPDX-License-Identifier: MIT

import argparse
import sys

imul_lowering = [
        # Fold an add into the innermost mul of the lowering, whose
        # full-register mad.u16 has a 32-bit src3.  nir_algebraic visits
        # the iadd before the mul it uses, so these see the mul unlowered.
        (('iadd@32', ('imul(is_used_once)', 'a', 'b'), 'c'), ('imadsh_mix16_ir3', 'b', 'a', ('imadsh_mix16_ir3', 'a', 'b', ('umad_16x16_ir3', 'a', 'b', 'c')))),
        (('iadd', ('umul_32x16(is_used_once)', 'a', 'b'), 'c'), ('imadsh_mix16_ir3', 'b', 'a', ('umad_16x16_ir3', 'a', 'b', 'c'))),
        (('imul', 'a@32', 'b@32'), ('imadsh_mix16_ir3', 'b', 'a', ('imadsh_mix16_ir3', 'a', 'b', ('umul_16x16', 'a', 'b')))),
        (('umul_32x16', 'a', 'b'), ('imadsh_mix16_ir3', 'b', 'a', ('umul_16x16', 'a', 'b'))),
        # We want to run the imad24 rule late so that it doesn't fight
        # with constant folding the (imul24, a, b).  Since this pass is
        # run late, and this is kinda imul related, this seems like a
        # good place for it:
        (('iadd', ('umul_16x16(is_only_used_by_iadd)', 'a', 'b'), 'c'), ('umad_16x16_ir3', 'a', 'b', 'c')),
        (('iadd', ('imul24(is_only_used_by_iadd)', 'a', 'b'), 'c'), ('imad24_ir3', 'a', 'b', 'c')),
        (('iadd', ('umul24(is_only_used_by_iadd)', 'a', 'b'), 'c'), ('umad24', 'a', 'b', 'c')),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-p', '--import-path', required=True)
    args = parser.parse_args()
    sys.path.insert(0, args.import_path)
    run()


def run():
    import nir_algebraic  # pylint: disable=import-error

    print('#include "ir3_nir.h"')
    print(nir_algebraic.AlgebraicPass("ir3_nir_lower_imul",
                                      imul_lowering).render())


if __name__ == '__main__':
    main()
