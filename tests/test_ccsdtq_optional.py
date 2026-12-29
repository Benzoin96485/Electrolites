"""The optional JIT dependency is needed only for a CCSDTQ calculation."""

import subprocess
import sys


def test_feature_without_numba():
    # Exercise a new interpreter so this check also covers import-time work
    # when the numerical tests have already loaded and compiled the kernels.
    subprocess.run([sys.executable, '-c', """
import sys
sys.modules['numba'] = None
import electrolites
from pyscf import gto, scf

assert 'ccsdtq' in electrolites.enable('ccsdtq')
from electrolites.ccsdtq import CCSDTQ
mol = gto.M(atom='He 0 0 0', basis='sto-3g', verbose=0)
mf = scf.RHF(mol).run()
try:
    CCSDTQ(mf).estimate()
except ImportError as err:
    assert 'electrolites[selected-ci]' in str(err)
else:
    raise AssertionError('missing JIT dependency')
"""], check=True)
