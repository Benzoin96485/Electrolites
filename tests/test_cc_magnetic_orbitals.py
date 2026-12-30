"""Spin-conserving orbital response against a dense AO Fock derivative."""
import numpy as np
import pytest

from electrolites import cc_magnetic as mag
from tests.test_nmr_response import NH2, WATER, _run

TRIPLET = 'H 0 .1 -.2; H .3 0 1.3; H 1.55 .54 .2'


def _ao_hessian(st, parity):
    """Perturb each occupied orbital, then contract the AO Coulomb and exchange."""
    w = st.work
    eri = st.mf.mol.intor('int2e')
    orbital = {p: (s, w.c[s][:, k]) for s, rows in enumerate(w.index)
               for k, p in enumerate(rows)}
    rotations = [(a, i, orbital[a][0]) for a in range(w.no, len(w.spin))
                 for i in range(w.no) if orbital[a][0] == orbital[i][0]]
    matrix = np.empty((len(rotations),)*2)
    for col, (b, j, spin) in enumerate(rotations):
        dm = np.outer(orbital[b][1], orbital[j][1])
        dm = dm+parity*dm.T
        coulomb = np.einsum('mnkl,lk->mn', eri, dm)
        exchange = np.einsum('mnkl,nk->ml', eri, dm)
        for row, (a, i, s) in enumerate(rotations):
            fock = coulomb-exchange if s == spin else coulomb
            matrix[row, col] = orbital[a][1] @ fock @ orbital[i][1]
        matrix[col, col] += w.eps[b]-w.eps[j]
    return matrix, [(a-w.no, i) for a, i, _ in rotations]


@pytest.mark.parametrize('atom,spin,charge,frozen', [
    (TRIPLET, 2, 1, 0), (NH2, 1, 0, 1), (WATER, 0, 0, 1)])
def test_dense_orbital_equations(atom, spin, charge, frozen):
    mf = _run(atom, spin=spin, charge=charge, basis='6-31g' if charge else 'sto-3g')
    st = mag.solve(mf, frozen=frozen)
    w = st.work
    rng = np.random.default_rng(11)
    for parity in (1, -1):
        h, allowed = _ao_hessian(st, parity)
        np.testing.assert_allclose(mag._hessian(w, parity), h, atol=2.e-12, rtol=0.)
        a, i = np.array(allowed).T
        src = np.zeros((3, len(w.spin)-w.no, w.no))
        src[:, a, i] = rng.normal(size=(len(src), len(a)))
        expect = np.zeros_like(src)
        expect[:, a, i] = np.linalg.solve(h, -src[:, a, i].T).T
        np.testing.assert_allclose(mag._vo_solve(w, src, parity), expect, atol=1.e-11)
        src.reshape(len(src), -1)[0, w.flip[0]] = 1.
        with pytest.raises(NotImplementedError, match='spin-conserving'):
            mag._vo_solve(w, src, parity)

