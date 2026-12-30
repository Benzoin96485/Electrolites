"""Independent molecular CVS-IP-ADC(2) controls.

    python -m benchmarks.uadc_cvs --cpu-only
    python -m benchmarks.uadc_cvs

The small control constructs antisymmetric spin-orbital tensors directly
from AO integrals. It does not call an ADC implementation. Compare it with
both dense PySCF operators before checking the GPU solver.
"""
import argparse
import json
from types import SimpleNamespace

import numpy as np
import pyscf
from pyscf.adc import uadc_ip_cvs
from pyscf.data.nist import HARTREE2EV

from .uadc import CH2, NH2, explicit, reference

CO = 'C 0 0 0; O 0 0 1.13'
OH = 'O 0 0 -.4846431965; H 0 0 .4846431965'
N2 = 'N 0 0 -.549; N 0 0 .549'


def spin_orbital(mf, cores, frozen=((), ()), approximate=False, *, ao_eri=None,
                 correlate_core=True, include_double_core=True):
    """Build the strict ADC(2) secular and transition matrices for tiny cases.

    Indices i, j, k are occupied and a, b, c are virtual. Input orbital
    selections use the original, pre-freeze UHF indices. All four-index
    objects have explicit spin indices and physicists' ordering.
    """
    orbitals = [[(s, i) for i, n in enumerate(mf.mo_occ[s])
                 if n == occ and i not in frozen[s]]
                for occ in (1, 0) for s in (0, 1)]
    mo = sum(orbitals, [])
    coeff = np.column_stack([mf.mo_coeff[s][:, p] for s, p in mo])
    eps = np.array([mf.mo_energy[s][p] for s, p in mo])
    spin = np.array([s for s, p in mo])
    delta = spin[:, None] == spin[None, :]
    if ao_eri is None:
        ao_eri = mf.mol.intor('int2e', aosym='s1')
    g = np.einsum('pqrs,pi,rj,qk,sl->ijkl', ao_eri,
                  coeff, coeff, coeff, coeff, optimize=True)
    g *= delta[:, None, :, None] & delta[None, :, None, :]
    g -= g.swapaxes(2, 3).copy()

    oa, ob, va, vb = [range(sum(map(len, orbitals[:k])), sum(map(len, orbitals[:k+1])))
                      for k in range(4)]
    no = len(oa) + len(ob)
    o, v = slice(None, no), slice(no, None)
    gap = eps[o, None] - eps[None, v]
    t = g[o, o, v, v] / (gap[:, None, :, None] + gap[None, :, None, :])
    selected = {i for i, (s, p) in enumerate(mo) if p in cores[s]}
    holes = sorted(selected)
    if not correlate_core:
        t[holes] = 0.
        t[:, holes] = 0.
    corr = .25 * np.einsum('ikab,jkab->ij', t, g[o, o, v, v])
    h = -np.diag(eps[o]) - corr - corr.T
    trans = np.eye(no) - .25 * np.einsum('ikab,jkab->ij', t, t)
    singles = (.5 * np.einsum('ajbc,ijbc->ia', g[v, o, v, v], t)
               - .5 * np.einsum('jkib,jkab->ia', g[o, o, o, v], t)) / gap
    if not correlate_core:
        singles[holes] = 0.

    # Enumerate every IP configuration in the unrestricted storage order.
    # A selected hole may occur in either position, including both.
    triples = [(a, j, k)
               for particles, first, second in ((va, oa, oa), (vb, ob, oa),
                                                (va, oa, ob), (vb, ob, ob))
               for a in particles for j in first for k in second
               if first != second or j > k]
    doubles = [(no+i, a, j, k) for i, (a, j, k) in enumerate(triples)
               if (j in selected or k in selected)
               and (include_double_core or j not in selected or k not in selected)]
    rows = np.array(holes + [d[0] for d in doubles])
    m = np.zeros((len(rows), len(rows)))
    tr = np.zeros((len(mo), len(rows)))
    c = len(holes)
    m[:c, :c] = h[np.ix_(holes, holes)]
    tr[o, :c] = trans[:, holes]
    if not approximate:
        tr[v, :c] = singles[holes].T
    for col, (_, a, j, k) in enumerate(doubles, start=c):
        m[col, col] = eps[a] - eps[j] - eps[k]
        m[col, :c] = m[:c, col] = -g[j, k, a, holes]
        tr[v, col] = t[k, j, :, a-no]
    return SimpleNamespace(matrix=m, rows=rows, dimension=no+len(triples),
                           transition=tuple(tr[spin == s] for s in (0, 1)),
                           orbitals=mo, reference=(1 << no)-1,
                           configurations=([((i,), ()) for i in holes] +
                                           [((j, k), (a,)) for _, a, j, k in doubles]),
                           mp2=np.trace(corr))


def native_dense(ref, ncvs):
    """PySCF's specialized CVS matrix with its own core/valence packing."""
    # Use the verified AO amplitudes even on CH2, whose compressed (3,4,3)
    # OVvv tensor is ambiguous to PySCF 2.13.0. The native ADC(2) CVS
    # operator does not access this block once the amplitudes are known.
    es = uadc_ip_cvs.UADCIPCVS(ref)
    es.ncvs = ncvs
    sigma, diag = es.gen_matvec(eris=ref.transform_integrals())
    matrix = np.column_stack([sigma(u) for u in np.eye(len(diag))])
    np.testing.assert_allclose(matrix, matrix.T, atol=1.e-11, rtol=0.)
    np.testing.assert_allclose(np.diag(matrix), diag, atol=1.e-11, rtol=0.)
    es.E, es.U = np.linalg.eigh(matrix)
    es.P, es.X = es.get_properties(len(diag))
    return es


def controls(mf, ncvs):
    """Compare every eigenvalue and the pole sum of each degenerate cluster."""
    data = spin_orbital(mf, (range(ncvs),) * 2)
    ref, full = explicit(mf, 'ip', None)
    moments = ref._adc_es.get_trans_moments()
    errors = dict(matrix=np.max(abs(full[np.ix_(data.rows, data.rows)] - data.matrix)),
                  transition=max(np.max(abs(np.asarray(t)[:, data.rows] - z))
                                 for t, z in zip(moments, data.transition)),
                  mp2=abs(ref.e_corr-data.mp2))
    es = native_dense(ref, ncvs)
    e, u = np.linalg.eigh(data.matrix)
    p = np.sum((np.vstack(data.transition) @ u)**2, axis=0)
    groups = np.split(np.arange(len(e)), np.where(np.diff(e) > 1.e-8)[0]+1)
    errors.update(energy=np.max(abs(e-es.E)),
                  strength=max(abs(p[group].sum() - es.P[group].sum()) for group in groups))
    return data, errors


def gpu_errors(data, solver):
    """Compare phase-independent actions, including degenerate roots."""
    q = solver.U[data.rows]
    energy = np.linalg.eigvalsh(data.matrix)[:len(solver.E)]
    x = tuple(t @ q for t in data.transition)
    p = sum(np.sum(y*y, axis=0) for y in x)
    outside = np.delete(solver.U, data.rows, axis=0)
    return dict(mp2=abs(data.mp2-solver.e_corr), energy=max(abs(solver.E-energy)),
                omitted=np.max(abs(outside), initial=0.),
                residual=max(np.linalg.norm(data.matrix @ q - q * solver.E, axis=0)),
                transition=max(np.max(abs(z-y)) for z, y in zip(x, solver.X)),
                strength=max(abs(p-solver.P)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu-only', action='store_true')
    args = parser.parse_args()
    print('PySCF', pyscf.__version__)
    if not args.cpu_only:
        import cupy
        from electrolites.uadc_cvs import CVSIP
        print('CuPy', cupy.__version__, cupy.cuda.runtime.getDeviceProperties(0)['name'])

    for label, atom, spin, ncvs in (('NH2', NH2, 1, 1), ('CH2', CH2, 2, 1), ('CO', CO, 0, 2)):
        mf = reference(atom, spin)
        data, errors = controls(mf, ncvs)
        print(label, len(data.rows), 'CPU', json.dumps(errors))
        if max(errors.values()) > 1.e-9:
            raise ArithmeticError('independent CPU references disagree')
        if not args.cpu_only:
            solver = CVSIP(mf, ncvs=ncvs)
            solver.kernel(nroots=6)
            errors = gpu_errors(data, solver)
            print(label, 'GPU', json.dumps(errors))
            if max(errors.values()) > 1.e-9:
                raise ArithmeticError('GPU disagrees with spin-orbital reference')
    if args.cpu_only:
        return

    for label, atom, spin, ncvs, roots in (('OH', OH, 1, 1, 3), ('N2', N2, 0, 2, 2)):
        mf = reference(atom, spin, 'aug-cc-pvdz')
        solver = CVSIP(mf, ncvs=ncvs)
        solver.tol_residual = 1.e-10
        solver.kernel(nroots=roots)
        r2 = sum(np.einsum('pq,npq->n', mf.mol.intor('int1e_r2'), d)
                 for d in solver.make_rdm1(ao_repr=True))
        print(label, len(solver.configuration_indices),
              json.dumps(dict(E=solver.E.tolist(), eV=(solver.E*HARTREE2EV).tolist(),
                              poles=solver.P.tolist(), channels=solver.spin_channels,
                              r2=r2.tolist(), residual=solver.residual.tolist())))


if __name__ == '__main__':
    main()
