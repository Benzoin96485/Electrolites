"""Independent AO and full-CI checks for DF-EOM-SF-CCSD tracking.

    python -m benchmarks.ueom_sf_tracking --cpu-only
    python -m benchmarks.ueom_sf_tracking
"""
import argparse
import json
from types import SimpleNamespace

import numpy as np
from pyscf import df, fci, gto, lib, scf
from pyscf.cc import dfuccsd, eom_uccsd

from electrolites import ueom_sf_density as sf
from electrolites._ueom_sf_left import SpinFlipPairs
from electrolites.ueom_sf_tracking import SFTracker


def _snapshot(mol, energies, delta_ms, forward, reverse):
    return SimpleNamespace(mol=mol, energies=np.asarray(energies), delta_ms=np.asarray(delta_ms),
                           forward=tuple(forward), reverse=tuple(reverse))


def snapshot(cc, d):
    """AO matrices from the public spin-flip property interface."""
    p = d.pairs
    return _snapshot(cc.mol, p.energies, p.delta_ms,
                     (d.transition(k, '0k', ao=True) for k in range(len(p.energies))),
                     (d.transition(k, 'k0', ao=True) for k in range(len(p.energies))))


def ao_scores(old, new, k):
    """Four AO indices per direction, with explicit within-geometry metrics."""
    s = old.mol.intor_symmetric('int1e_ovlp')
    t = new.mol.intor_symmetric('int1e_ovlp')
    cross = gto.intor_cross('int1e_ovlp', old.mol, new.mol)

    def contract(x, y, overlap):
        return np.einsum('ij,ab,ia,jb->', x, y, overlap, overlap, optimize=False)

    def cosine(x, y):
        weight = contract(x, x, s) * contract(y, y, t)
        return contract(x, y, cross) / np.sqrt(weight) if weight > 0. else 0.

    result = np.zeros(len(new.energies))
    for j in np.flatnonzero(new.delta_ms == old.delta_ms[k]):
        a = cosine(old.forward[k], new.forward[j])
        b = cosine(old.reverse[k], new.reverse[j])
        result[j] = np.sqrt(max(0., a*b))
    return result


def _heh_fci(mf, aux):
    """Complete two-electron CI with the normal-ordered DF-CC Hamiltonian."""
    c = mf.mo_coeff
    b = c.T @ lib.unpack_tril(np.vstack(list(aux.loop()))) @ c
    eri = np.einsum('Ppq,Prs->pqrs', b, b)
    # Match the unapproximated SCF Fock in the DF Jacobian.
    h = c.T @ mf.get_fock() @ c - 2*eri[:, :, 0, 0] + eri[:, 0, 0, :]
    n = c.shape[1]
    solver = fci.direct_spin1.FCI(mf.mol)
    solver.conv_tol = 1.e-14
    e0, ground = solver.kernel(h, eri, n, (1, 1))
    result = {}
    for delta, electrons, destroy, create in (
            (-1, (0, 2), fci.addons.des_b, fci.addons.cre_a),
            (1, (2, 0), fci.addons.des_a, fci.addons.cre_b)):
        energies, states = solver.kernel(h, eri, n, electrons, nroots=6)
        # Insert a single spin-changing operator between the two CI states.
        forward = []
        for state in states:
            matrix = np.empty((n, n))
            for i in range(n):
                tmp = destroy(state, n, electrons, i)
                for j in range(n):
                    moved = create(tmp, n, tuple(np.array(electrons)//2), j)
                    matrix[i, j] = np.vdot(ground, moved)
            forward.append(c @ matrix @ c.T)
        result[delta] = _snapshot(mf.mol, energies-e0, [delta]*len(states),
                                  forward, (d.T for d in forward))
    return result


def _host_heh(mf, aux):
    """PySCF dense right Jacobian and dual eigenbasis for HeH+/6-31G."""
    cc = dfuccsd.UCCSD(mf.to_uhf())
    cc.reference = 'UHF'
    cc.with_df = aux
    eris = cc.ao2mo()
    cc.conv_tol, cc.conv_tol_normt, cc.max_cycle = 1.e-12, 1.e-10, 160
    cc.kernel(eris=eris)
    cc.solve_lambda(eris=eris)
    if not cc.converged or not cc.converged_lambda:
        raise RuntimeError('host UCCSD or Lambda did not converge')
    obj = eom_uccsd.EOMEESpinFlip(cc)
    h = obj.make_imds(eris)
    jac = np.column_stack([obj.matvec(x, h) for x in np.eye(obj.vector_size())])
    # With one occupied orbital per spin, there are three singles and
    # three distinct virtual pairs per direction. Embed both sectors.
    right = np.zeros((12, 12))
    energy = np.empty(12)
    for offset, rows in enumerate(([0, 1, 2, 9, 10, 11], [3, 4, 5, 6, 7, 8])):
        w, u = np.linalg.eig(jac[np.ix_(rows, rows)])
        if np.iscomplexobj(w):
            raise RuntimeError('complex HeH+ roots')
        order = np.argsort(w)
        right[offset::2, rows] = u[:, order].T
        energy[offset::2] = w[order]
    left = np.linalg.inv(right.T)
    rn = np.linalg.norm(right @ jac.T - energy[:, None]*right, axis=1) / np.linalg.norm(right, axis=1)
    ln = np.linalg.norm(left @ jac - energy[:, None]*left, axis=1) / np.linalg.norm(left, axis=1)
    groups = tuple((i, i+1) for i in range(0, 12, 2))
    p = SpinFlipPairs(energy, np.tile([-1, 1], 6), right, left, energy.copy(), rn, ln, groups, 12)
    sf._validate(cc.t1, p)
    return cc, sf._assemble(cc, p, np, obj.vector_to_amplitudes)


def heh(gpu=False):
    """Every match in both complete spin sectors against exact CI."""
    records = []
    for radius in (.78, .94):
        mol = gto.M(atom=f'He 0 0 0; H 0 0 {radius}', charge=1, basis='6-31g', verbose=0)
        mf = scf.RHF(mol).run(conv_tol=1.e-13)
        aux = df.DF(mol, auxbasis=df.make_auxbasis(mol, mp2fit=True))
        exact = _heh_fci(mf, aux)
        if gpu:
            from .ueom_sf_density import solve
            cc = solve(mf.to_uhf())
            d = sf.kernel(cc, nroots=12)
        else:
            cc, d = _host_heh(mf, aux)
        records.append((cc, d, exact))
    (cc0, d0, old), (cc1, d1, new) = records
    errors = dict(energy=0., score=0., forbidden=0.)
    for delta in (-1, 1):
        i = np.flatnonzero(d0.pairs.delta_ms == delta)
        j = np.flatnonzero(d1.pairs.delta_ms == delta)
        errors['energy'] = max(errors['energy'], abs(old[delta].energies-d0.pairs.energies[i]).max(),
                               abs(new[delta].energies-d1.pairs.energies[j]).max())
        for rank, k in enumerate(i):
            tracker = SFTracker(k)
            tracker.update(cc0, d0)
            choice = tracker.update(cc1, d1)
            expected = ao_scores(old[delta], new[delta], rank)
            errors['score'] = max(errors['score'], abs(expected-choice.scores[j]).max())
            other = d1.pairs.delta_ms != delta
            errors['forbidden'] = max(errors['forbidden'], abs(choice.scores[other]).max())
            if not choice.accepted or choice.index != j[np.argmax(expected)]:
                raise RuntimeError('unexpected root selection against complete HeH+ CI')
    return {k: float(v) for k, v in errors.items()}


def bent(method, center, degrees):
    """Methylene lowering and amidogen raising tests with the 1s frozen."""
    from .ueom_sf_left import prepare
    spin, distance, nroots, delta = {'C': (2, 1.10, 6, -1), 'N': (1, 1.03, 5, 1)}[center]
    angle = np.deg2rad(degrees/2)
    y, z = distance*np.sin(angle), distance*np.cos(angle)
    atom = [(center, (0., 0., 0.)), ('H', (0., y, z)), ('H', (0., -y, z))]
    _, cc = prepare(atom, spin, method, 'sto-3g', 1)
    return cc, sf.kernel(cc, nroots=nroots, delta_ms=delta)


def parity(point, k):
    """Direct AO reflections for bent CH2 or NH2 in STO-3G in the yz plane."""
    labels = [a[2]+a[3] for a in point.mol.ao_labels(fmt=False)]
    if labels != ['1s', '2s', '2px', '2py', '2pz', '1s', '1s']:
        raise ValueError('expected ordered CH2 or NH2 STO-3G AOs')
    result = []
    for axis in (2, 3):
        reflection = np.eye(7)
        reflection[axis, axis] = -1.
        if axis == 3:
            reflection[[5, 6]] = reflection[[6, 5]]
        signs = []
        for d in (point.forward[k], point.reverse[k]):
            r = reflection @ d @ reflection.T
            even, odd = np.linalg.norm(r-d), np.linalg.norm(r+d)
            if not min(even, odd) < 1.e-6 * np.linalg.norm(d):
                raise RuntimeError('indeterminate reflection parity')
            signs.append(1 if even < odd else -1)
        if signs[0] != signs[1]:
            raise RuntimeError('ordered transitions disagree on reflection parity')
        result.append(signs[0])
    return tuple(result)


def crossing(method, center):
    """Verify both crossing branches by symmetry, without an energy target."""
    start_angle, indices = (94, (3, 4)) if center == 'C' else (92, (0, 1))
    a, da = bent(method, center, start_angle)
    b, db = bent(method, center, 102)
    old, new = snapshot(a, da), snapshot(b, db)
    report = []
    for initial in indices:
        tracker = SFTracker(initial)
        start = tracker.update(a, da)
        step = tracker.update(b, db)
        if not step.accepted:
            raise RuntimeError('failed the angular scan')
        k = step.index
        returned = tracker.update(a, da.pairs)
        error = max(abs(step.scores-ao_scores(old, new, initial)).max(),
                    abs(returned.scores-ao_scores(new, old, k)).max())
        initial_parity = parity(old, initial)
        if (not returned.accepted or returned.index != initial or initial == k
                or initial_parity != parity(new, k) or initial_parity == parity(new, initial)):
            raise RuntimeError('did not recover the same transition character in both directions')
        report.append(dict(method=method, system=center+'H2', delta_ms=int(old.delta_ms[initial]),
                           index=[start.index, k, returned.index], reflection=initial_parity,
                           energy_eh=[float(old.energies[initial]), float(new.energies[k])],
                           score=float(step.scores[k]), score_error=float(error)))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu-only', action='store_true', help='dense host vs full CI')
    args = parser.parse_args()
    for gpu in ([False] if args.cpu_only else [False, True]):
        errors = heh(gpu)
        print(json.dumps(dict(system='HeH+', gpu=gpu, error=errors)), flush=True)
        if max(errors.values()) > 2.e-8:
            raise RuntimeError('full-CI comparison failed')
    if not args.cpu_only:
        for method in ('UHF', 'ROHF'):
            for center in ('C', 'N'):
                for row in crossing(method, center):
                    print(json.dumps(row), flush=True)
                    if row['score_error'] > 1.e-10:
                        raise RuntimeError('AO contraction comparison failed')


if __name__ == '__main__':
    main()
