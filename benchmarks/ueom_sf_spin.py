"""Independent spin-orbital and molecular checks of DF-EOM-SF spin squared.

Only the small PySCF controls construct a four-index integral tensor.
Run with python -m benchmarks.ueom_sf_spin on a GPU node.
"""
import argparse
import json

import numpy as np
from numpy.testing import assert_allclose
from pyscf import gto, scf
from pyscf.cc import addons, eom_uccsd, gccsd
from pyscf.data.nist import HARTREE2EV

from benchmarks.ueom_sf_left import CH2, converge, metrics
from electrolites import ueom_sf_spin as sf


def _integrals(mc):
    """Normal order 3N/4 + 2 sum_{i<j} s_i . s_j in all spin orbitals."""
    ca, cb = mc.mo_coeff
    cross = ca.T @ mc.mol.intor_symmetric('int1e_ovlp') @ cb
    spin = np.repeat([0, 1], cross.shape)
    occ = np.concatenate(mc.mo_occ).astype(bool)
    active = np.concatenate(mc.get_frozen_mask())
    # Occupied alpha/beta, then virtual alpha/beta in the active space.
    order = np.r_[np.flatnonzero(occ & active), np.flatnonzero(~occ & active)]
    z = np.diag(.5-spin)
    up = np.zeros_like(z)
    up[:len(cross), len(cross):] = cross
    v = 2*np.einsum('pr,qs->pqrs', z, z)
    v += np.einsum('pr,sq->pqrs', up, up)
    v += np.einsum('rp,qs->pqrs', up, up)
    v -= v.swapaxes(2, 3).copy()
    f = .75*np.eye(len(spin))
    for i in np.flatnonzero(occ):
        f += v[:, i, :, i]
    determinant = .5*(.75*sum(occ) + np.trace(f[occ][:, occ]))
    no = sum(mc.nocc)
    ints = gccsd._PhysicistsERIs()
    ints.fock = f[np.ix_(order, order)]
    # Artificial denominators of -1 and -2, canceled immediately below.
    ints.mo_energy = np.r_[np.zeros(no), np.ones(len(order)-no)]
    parts = dict(o=order[:no], v=order[no:])
    for name in ('oooo', 'ooov', 'oovv', 'ovvo', 'ovov', 'ovvv', 'vvvv'):
        setattr(ints, name, v[np.ix_(*(parts[x] for x in name))])
    return spin[order], determinant, ints


def conventional(mc, pairs):
    """Project a dense PySCF GCCSD residual at T and T+R onto the duals."""
    spin, det, ints = _integrals(mc)
    solver = gccsd.GCCSD(mc._scf.to_ghf())
    t = tuple(addons.spatial2spin(a, spin) for a in (mc.t1, mc.t2))
    lam = tuple(addons.spatial2spin(a, spin) for a in (mc.l1, mc.l2))

    def residual(x, y):
        a, b = gccsd.update_amps(solver, x, y, ints)
        return x-a, 2*(y-b)

    def sf_amplitudes(row):
        s, d = eom_uccsd.vector_to_amplitudes_eomsf(row, mc.nmo, mc.nocc)
        return tuple(eom_uccsd.spatial2spin_eomsf(a, spin) for a in (s, d))

    def dot(bra, ket):
        return sum(w*np.sum(x*y) for w, x, y in zip((1., .25), bra, ket))

    ref = residual(*t)
    e0 = det + gccsd.energy(solver, *t, ints)
    parent = e0 + dot(lam, ref)
    left = [sf_amplitudes(row) for row in pairs.left]
    matrix = np.empty((len(left),)*2)
    for k, row in enumerate(pairs.right):
        x, y = sf_amplitudes(row)
        # The delta_ms component at T+R contains exactly one power of R.
        # This is [Sbar^2, R]. Add back R Sbar^2 |0> at ranks one and two.
        a, b = residual(t[0]+x, t[1]+y)
        tmp = np.einsum('ia,jb->ijab', x, ref[0])
        tmp -= tmp.swapaxes(0, 1).copy()
        column = a+e0*x, b+e0*y+tmp-tmp.swapaxes(2, 3)
        matrix[:, k] = [dot(bra, column) for bra in left]
    return det, parent, matrix


# Q-Chem Fall Workshop 2024, Excited States, methylene.xyz (angstrom).
# https://downloads.q-chem.com/istcp_2024/Exercises_ExStates/Example_EOM_SF.pdf
WORKSHOP = 'C 0 .0280206 0; H 0 -.4986817 -.9058016; H 0 -.4986817 .9058016'
ENERGIES_EV = np.array([.0086, 1.1777, 2.2171, 4.3607])
NH2 = 'N 0 0 0; H .03 .8 .62; H 0 -.82 .59'


def _reference(name, method):
    atom, spin, basis = WORKSHOP, 2, '6-31g'
    if name == 'doublet':
        atom, spin, basis = NH2, 1, 'cc-pvdz'
    if name == 'methylene':
        r, angle, _ = CH2['X']
        x, z = r*np.sin(np.deg2rad(angle/2)), -r*np.cos(np.deg2rad(angle/2))
        atom = [('C', (0., 0., 0.)), ('H', (x, 0., z)), ('H', (-x, 0., z))]
        basis = 'cc-pvtz'
    mol = gto.M(atom=atom, basis=basis, spin=spin, verbose=0)
    mf = getattr(scf, method)(mol)
    if name == 'doublet' and method == 'ROHF':
        mf = mf.density_fit(auxbasis='cc-pvdz-jkfit')
    mf.run(conv_tol=1e-13, conv_tol_grad=1e-10, max_cycle=160)
    if not mf.converged:
        raise RuntimeError('HF failed')
    return mf


def _dense_workshop():
    """Conventional integrals, independent CCSD, dense SF eigensolve and S^2."""
    from types import SimpleNamespace
    from scipy.linalg import eig
    from pyscf import cc
    from benchmarks.ueom_sf_spin_fock import explicit

    mf = _reference('workshop', 'UHF')
    mc = cc.UCCSD(mf, frozen=1)
    converge(mc)
    mc.solve_lambda()
    if not mc.converged_lambda:
        raise RuntimeError('PySCF Lambda failed')
    obj = eom_uccsd.EOMEESpinFlip(mc)
    imds = obj.make_imds()
    dim = obj.vector_size()
    (s, _), (_, d, p, _) = obj.vector_to_amplitudes(np.arange(1, dim+1))
    ids = np.sort(np.concatenate([x[x > 0] for x in (s, d, p)])) - 1
    j = np.empty((len(ids),)*2)
    unit = np.zeros(dim)
    for k, i in enumerate(ids):
        unit[i] = 1.
        j[:, k] = obj.matvec(unit, imds)[ids]
        unit[i] = 0.
    w, left, right = eig(j, left=True)
    sel = np.argsort(w.real)[:4]
    assert np.max(abs(w[sel].imag)) < 1e-12
    r, dual = right[:, sel].real, left[:, sel].real
    dual /= np.sum(dual*r, axis=0)
    assert_allclose(dual.T @ r, np.eye(4), atol=1e-10)
    pairs = SimpleNamespace(left=np.zeros((4, dim)), right=np.zeros((4, dim)))
    pairs.left[:, ids], pairs.right[:, ids] = dual.T, r.T
    det, parent, matrix = conventional(mc, pairs)
    n, blocks = explicit(mc, dual, r)
    errors = [np.max(abs(matrix-block)) for block in blocks]
    assert max(errors) < 1e-10
    return dict(size=len(ids), determinant=det, parent=parent,
                active_determinants=n, ladder_errors=errors,
                energies_eV=(w.real[sel]*HARTREE2EV).tolist(),
                spin_square=matrix.diagonal().tolist(), total_Eh=mc.e_tot+w[sel[0]].real)


def _device(name, method):
    from electrolites.dfuccsd import DFUCCSD

    mf = _reference(name, method)
    frozen, aux = 1, None
    if name in ('workshop', 'truncated'):
        aux = 'cc-pv5z-ri'
    if name == 'truncated':
        # Remove the lowest beta virtual alone, leaving the corresponding
        # alpha space intact. This is a deliberate imbalance.
        frozen = ([0], [0, 3])
    if name == 'doublet' and method == 'UHF':
        frozen = ([1, 17], [0])
    mc = DFUCCSD(mf, frozen=frozen, auxbasis=aux)
    converge(mc)
    if name != 'methylene':
        mc.solve_lambda()
        if not mc.converged_lambda:
            raise RuntimeError('Lambda failed')
    selected = ((-1, 4),) if name == 'methylene' else ((-1, 4), (1, 2))
    for delta, count in selected:
        spin = sf.kernel(mc, count, delta_ms=delta, parent=True)
        p = spin.pairs
        record = dict(name=name, reference=method, frozen=frozen, **metrics(p),
                      total_Eh=mc.e_tot+p.energies[0], ms=spin.ms.tolist(),
                      determinant=spin.determinant, parent=spin.parent,
                      spin_square=spin.spin_square.tolist(), matrix=spin.matrix.tolist())
        if name != 'methylene':
            det, parent, matrix = conventional(mc, p)
            record.update(delta_determinant=spin.determinant-det, delta_parent=spin.parent-parent,
                          max_matrix_error=np.max(abs(matrix-spin.matrix)))
            assert_allclose([spin.determinant, spin.parent], [det, parent], atol=2e-10, rtol=0.)
            assert_allclose(spin.matrix, matrix, atol=1e-10, rtol=0.)
        if name == 'workshop' and method == 'UHF' and delta == -1:
            diffs = p.energies*HARTREE2EV - ENERGIES_EV
            record.update(workshop_delta_eV=diffs.tolist(),
                          workshop_delta_spin=spin.spin_square[0]-2.000864)
            assert np.max(abs(diffs)) < 2e-4
        if name == 'methylene':
            gaps = (p.energies[1:]-p.energies[0])*HARTREE2EV
            record.update(gaps_eV=gaps.tolist())
            assert_allclose(gaps, [.94, 1.52, 3.29], atol=.015, rtol=0.)
        yield record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cases = ('workshop', 'truncated', 'doublet', 'methylene')
    parser.add_argument('--cases', nargs='+', choices=cases, default=cases)
    parser.add_argument('--output', help='optional path for the complete JSON report')
    args = parser.parse_args()
    report = []
    for name in args.cases:
        methods = ('UHF',) if name == 'truncated' else ('UHF', 'ROHF')
        for method in methods:
            for row in _device(name, method):
                print(json.dumps(row), flush=True)
                report.append(row)
        if name == 'workshop':
            dense = _dense_workshop()
            row = next(r for r in report if r['name'] == name and r['reference'] == 'UHF'
                       and r['delta_ms'][0] == -1)
            diff = np.array(row['spin_square']) - dense['spin_square']
            row.update(dense=dense, dense_delta_spin=diff.tolist())
            print('Conventional PySCF', json.dumps(dense), 'DF minus conventional', diff,
                  flush=True)
            assert np.max(abs(diff)) < 1e-5
    if args.output:
        with open(args.output, 'w') as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write('\n')


if __name__ == '__main__':
    main()
