"""Small independent determinant-space CVS-EE-ADC(2) and XAS controls.

    python -m benchmarks.uadc_xas --cpu-only
    python -m benchmarks.uadc_xas
    python -m benchmarks.uadc_xas --adcc   # optional external package

The direct construction uses canonical spin orbitals and normal-ordered
Slater-Condon rules. The determinant calculation uses no PySCF or
Electrolites ADC operators, amplitudes, transitions or projectors.
"""
import argparse
import json
from itertools import combinations
from types import SimpleNamespace

import numpy as np
from pyscf.data.nist import HARTREE2EV

from .uadc import CH2, NH2, reference

WATER = 'O 0 0 0; H 0 .75 .49; H 0 -.8 .52'
CO = 'C 0 0 0; O 0 0 1.13'


def _excite(det, holes, particles):
    """Apply annihilations and then reversed creations to a bit determinant."""
    sign = 1
    for i in (*holes, *reversed(particles)):
        sign *= (-1)**((det & ((1 << i) - 1)).bit_count())
        det ^= 1 << i
    return det, sign


def _bits(det):
    while det:
        bit = det & -det
        yield bit.bit_length()-1
        det ^= bit


def _interaction(bra, ket, ground, g):
    """Fluctuation potential V, with zero reference Fock and energy terms."""
    lost, gained = ket & ~bra, bra & ~ket
    rank = lost.bit_count()
    if rank > 2:
        return 0.
    i, a = list(_bits(lost)), list(_bits(gained))
    _, sign = _excite(ket, i, a)
    if rank == 2:
        return sign*g[a[0], a[1], i[0], i[1]]
    diff = [(k, 1 if ket & (1 << k) else -1) for k in _bits(ket ^ ground)]
    if rank == 1:
        return sign*sum(d*g[a[0], k, i[0], k] for k, d in diff)
    return .5 * sum(d*e*g[j, k, j, k] for j, d in diff for k, e in diff)


def _density(left, right, spin, roots):
    """Return <left|p+ q|right> with axes (root, q, p)."""
    dm = np.zeros((roots, len(spin), len(spin)))
    for det, amplitudes in right.items():
        for q in _bits(det):
            for p in range(len(spin)):
                if spin[p] != spin[q] or (p != q and det & (1 << p)):
                    continue
                bra, sign = _excite(det, (q,), (p,))
                if bra in left:
                    dm[:, q, p] += sign * left[bra] * amplitudes
    return dm


def determinants(mf, cores, nroots=4, *, correlate_core=False,
                 include_double_core=False, frozen=((), ()), ao_eri=None,
                 spin_basis=None, state_pairs=None, mixed_valence_roots=None,
                 configuration_vectors=False):
    """Strict ADC(2) on tiny molecules using explicit Fock-space states.

    For a first-order doubles generator T, the singles space couples to
    triples through T. Build that map explicitly, including Pauli blocking
    and fermionic phases. The ground amplitudes are obtained from V on
    singles/doubles, independently of the spin-block tensor equations.
    Optional state_pairs requests ordered off-diagonal densities and
    their matching ground-subtracted diagonal ISR blocks. To
    include a disjoint valence solve, set mixed_valence_roots and index
    first the valence roots, then the nroots CVS roots.
    Set configuration_vectors to retain all excited determinant labels
    and coefficients in the excitation-operator phase convention.
    """
    orbitals = [(s, i) for occ in (1, 0) for s in (0, 1)
                for i, n in enumerate(mf.mo_occ[s]) if n == occ and i not in frozen[s]]
    c = np.column_stack([mf.mo_coeff[s][:, p] for s, p in orbitals])
    eps = np.array([mf.mo_energy[s][p] for s, p in orbitals])
    spin = np.array([s for s, p in orbitals])
    nocc = sum(mf.mo_occ[s][i] == 1 for s, i in orbitals)
    nocc = int(nocc)
    core = {p for p, (s, i) in enumerate(orbitals) if i in cores[s]}
    ref = (1 << nocc) - 1
    if ao_eri is None:
        ao_eri = mf.mol.intor('int2e', aosym='s1')
    g = np.einsum('pqrs,pi,rj,qk,sl->ijkl', ao_eri,
                  c, c, c, c, optimize=True)
    delta = spin[:, None] == spin[None, :]
    g *= delta[:, None, :, None] & delta[None, :, None, :]
    g -= g.swapaxes(2, 3).copy()

    def configurations(rank):
        for holes in combinations(range(nocc), rank):
            for particles in combinations(range(nocc, len(spin)), rank):
                if sum(spin[i] for i in holes) != sum(spin[a] for a in particles):
                    continue
                det, _ = _excite(ref, holes, particles)
                gap = sum(eps[a] for a in particles)-sum(eps[i] for i in holes)
                yield det, holes, particles, gap, len(core.intersection(holes))

    singles = list(configurations(1))
    doubles = list(configurations(2))
    keep = [i for i, row in enumerate(singles) if row[4]]
    s = [singles[i] for i in keep]
    d = [row for row in doubles if row[4] == 1 or (include_double_core and row[4] == 2)]
    if mixed_valence_roots is not None:
        if correlate_core:
            raise ValueError('mixed control uses frozen-core ground amplitudes')
        keep = list(range(len(singles)))
        s = singles
        d = d+[row for row in doubles if row[4] == 0]

    def interaction(i, j):
        return _interaction(i, j, ref, g)

    # First and second order ground coefficients, intermediate normalization.
    t = {det: -interaction(det, ref)/gap for det, _, _, gap, count in doubles
         if correlate_core or not count}
    mp2 = sum(value*interaction(det, ref) for det, value in t.items())
    t2 = {det: -sum(interaction(det, j)*amp for j, amp in t.items())/gap
          for det, _, _, gap, count in singles+doubles if correlate_core or not count}

    # Singles -> triples map: bare integral R and MP amplitude B.
    triples = {}
    for i, (single, *_) in enumerate(singles):
        for det, holes, particles, gap, _ in doubles:
            if det not in t or (single ^ ref) & (det ^ ref):
                continue
            triple, phase = _excite(single, holes, particles)
            _, origin = _excite(ref, holes, particles)
            row = triples.setdefault(triple, np.zeros(len(singles)))
            row[i] = phase*origin*t[det]
    b = np.array(list(triples.values())).reshape(-1, len(singles))
    r = np.array([[interaction(triple, det) for det, *_ in s]
                  for triple in triples]).reshape(-1, len(s))
    z = r.T @ b[:, keep]
    m = np.diag([row[3] for row in s+d])
    m[:len(s), :len(s)] += .5*(z+z.T) - mp2*np.eye(len(s))
    m[:len(s), :] += [[interaction(i[0], j[0]) for j in s+d] for i in s]
    m[len(s):, :len(s)] = m[:len(s), len(s):].T
    def diagonalize(matrix, dets, count):
        if spin_basis is None:
            w, v = np.linalg.eigh(matrix)
        else:
            q = spin_basis(orbitals, dets)
            block = q.T @ matrix @ q
            np.testing.assert_allclose(matrix @ q, q @ block, atol=1.e-11, rtol=0.)
            w, v = np.linalg.eigh(block)
            v = q @ v
        return w[:count], v[:, :count]

    dets = [det for det, *_ in s+d]
    if mixed_valence_roots is None:
        w, v = diagonalize(m, dets, nroots)
    else:
        # Count core occupations of each determinant independently of
        # any ADC vector layout. No coupling across the two projections.
        mask = sum(1 << i for i in core)
        selected = np.array([det & mask != mask for det in dets])
        w, v = [], []
        for use, n in [(~selected, mixed_valence_roots), (selected, nroots)]:
            rows = np.flatnonzero(use)
            a, x = diagonalize(m[np.ix_(rows, rows)], [dets[i] for i in rows], n)
            y = np.zeros((len(m), n))
            y[rows] = x
            w.append(a)
            v.append(y)
        w, v = np.concatenate(w), np.column_stack(v)
    roots = len(w)

    # Transform the one-electron operator with exp(T - T^dagger).
    # Singles retain through second order, doubles through first order.
    y = dict(zip([row[0] for row in s+d], v))
    single = {i: y[i] for i, *_ in s}
    triples_1 = b[:, keep] @ v[:len(s)]
    y1 = {**y, **dict(zip(triples, triples_1))}
    y2 = dict(zip([row[0] for row in singles], -.5 * b.T @ triples_1))
    for det, amp in single.items():
        y2[det] = y2[det] + amp
    y2[ref] = -sum(t2.get(i, 0.)*a for i, a in single.items())
    y2[ref] -= sum(t.get(i, 0.)*y[i] for i, *_ in d)
    t2[ref] = -.5*sum(value**2 for value in t.values())
    transition = (_density({ref: 1.}, y2, spin, roots) + _density(t, y1, spin, roots)
                  + _density(t2, single, spin, roots))
    # State density to balanced ADC(2) orders SS/SD/DD = 2/1/0.
    # Only terms connected by a one-body operator to the other state
    # are needed. For instance, a quadruple cannot contribute here.
    first = dict(zip(triples, triples_1))
    z1 = {**first, ref: -sum(t.get(i, 0.)*y[i] for i, *_ in d)}
    z2 = dict(zip([row[0] for row in singles], -.5 * b.T @ triples_1))
    z2[ref] = -sum(t2.get(i, 0.)*a for i, a in single.items())
    for det, value in single.items():
        for j, holes, particles, *_ in singles:
            if j not in t2 or (det ^ ref) & (j ^ ref):
                continue
            double, sign = _excite(det, holes, particles)
            _, origin = _excite(ref, holes, particles)
            z2[double] = z2.get(double, 0.) + sign*origin*t2[j]*value
    cross = (_density(y, z1, spin, roots) + _density(single, z2, spin, roots)
             - _density({ref: 1.}, t2, spin, roots))
    difference = (_density(y, y, spin, roots) + _density(first, first, spin, roots)
                  - _density({ref: 1.}, {ref: 1.}, spin, roots)
                  - _density(t, t, spin, roots) + cross + cross.swapaxes(1, 2))

    def atomic(dm):
        return np.stack([c @ (dm * (spin == s)[None, :, None]) @ c.T for s in (0, 1)])

    ao = atomic(transition)
    mu = -np.einsum('snpq,xpq->nx', ao, mf.mol.intor('int1e_r', comp=3))
    f = 2./3*w*np.sum(mu**2, axis=1)
    result = SimpleNamespace(energy=w, f=f, mu=mu, transition=ao, matrix=m, mp2=mp2,
                             difference=atomic(difference))
    # Convert determinant signs to the excitation operator convention.
    # Keep only the small singles block for CIS character comparisons.
    signs = np.array([_excite(ref, holes, particles)[1] for _, holes, particles, *_ in s])
    result.signed_singles = signs[:, None]*v[:len(s)]
    if configuration_vectors:
        result.configurations = [
            (tuple(orbitals[i] for i in holes), tuple(orbitals[a] for a in particles))
            for _, holes, particles, *_ in s+d]
        phases = [_excite(ref, holes, particles)[1] for _, holes, particles, *_ in s+d]
        result.coefficients = np.array(phases)[:, None]*v
    if state_pairs is not None:
        i, j = np.asarray(state_pairs).T
        if np.any(i == j):
            raise ValueError('select distinct state pairs')

        def ordered(left, right):
            return _density({k: u[i] for k, u in left.items()},
                            {k: v[j] for k, v in right.items()}, spin, len(i))

        # Keep both directions of every cross term. In the subtracted ISR
        # operator (Schirmer & Trofimov, Eqs. 24-27) only the SS block
        # reaches second order. The zeroth-order reference cancels by
        # orthogonality but the singles alone are generally not orthogonal.
        raw = (ordered(y, y)+ordered(first, first)
               + ordered(y, z1)+ordered(z1, y)
               + ordered(single, z2)+ordered(z2, single))
        p02 = (_density(t, t, spin, 1) + _density(t2, {ref: 1.}, spin, 1)
               + _density({ref: 1.}, t2, spin, 1))
        ss = np.sum(v[:len(s), i]*v[:len(s), j], axis=0)
        result.unsubtracted = atomic(raw)
        result.state_pairs = atomic(raw-ss[:, None, None]*p02)
        # The state-density convention above removes the entire MP2
        # correction. For a diagonal element of the subtracted ISR
        # operator only the singles sector reaches second order.
        dd = np.sum(v[len(s):]**2, axis=0)
        result.isr_diagonal = atomic(difference+dd[:, None, None]*p02)
    return result


def packed_rows(mf, cores, frozen=((), ()), include_double_core=False):
    """Independent enumeration in PySCF's full EE order."""
    holes, particles = [], []
    for s, occ in enumerate(mf.mo_occ):
        holes.append([i for i, n in enumerate(occ) if n == 1 and i not in frozen[s]])
        particles.append([a for a, n in enumerate(occ) if n == 0 and a not in frozen[s]])
    counts = [int(i in cores[s]) for s in (0, 1) for i in holes[s] for _ in particles[s]]
    for s, t in ((0, 0), (0, 1), (1, 1)):
        for i in holes[s]:
            for j in holes[t]:
                if s == t and i <= j:
                    continue
                count = int(i in cores[s]) + int(j in cores[t])
                for a in particles[s]:
                    for b in particles[t]:
                        if s != t or a > b:
                            counts.append(count)
    return np.array([i for i, n in enumerate(counts)
                     if n == 1 or (n == 2 and include_double_core)])


def full_projection(mf, cores, nroots=4, *, include_double_core=False):
    """Host PySCF comparison for the correlate_core=True convention."""
    from .uadc import explicit
    ref, matrix = explicit(mf, 'ee', (0, 0))
    es = ref._adc_es
    rows = packed_rows(mf, cores, include_double_core=include_double_core)
    e, u = np.linalg.eigh(matrix[np.ix_(rows, rows)])
    es.E = e[:nroots]
    es.U = np.zeros((len(matrix), nroots))
    es.U[rows] = u[:, :nroots]
    es.P, es.X = es.get_properties(nroots)
    t = np.stack([c @ x.swapaxes(1, 2) @ c.T for c, x in zip(es.mo_coeff, es.X)])
    diff = np.array(ref.make_rdm1(ao_repr=True)) - np.array(ref.make_ref_rdm1(ao_repr=True))[:, None]
    return SimpleNamespace(energy=es.E, f=es.P, transition=t, difference=diff, mp2=ref.e_corr)


def device_results(solver):
    """Collect the public solver's moments in a common AO convention."""
    td = np.array(solver.transition_density(ao_repr=True)).swapaxes(2, 3)
    ground = np.array(solver.make_ref_rdm1(ao_repr=True))
    dd = np.array(solver.make_rdm1(ao_repr=True)) - ground[:, None]
    dipole = getattr(solver, 'transition_dipole', None)
    return SimpleNamespace(energy=solver.E, f=solver.P, transition=td, difference=dd,
                           mu=None if dipole is None else dipole(), mp2=solver.e_corr)


def errors(expected, actual, tol=1.e-8):
    """Align complete near-degenerate subspaces, using both spins together."""
    result = dict(energy=np.max(abs(expected.energy-actual.energy)), f=0., transition=0.,
                  difference=0.)
    if hasattr(expected, 'mp2'):
        result['mp2'] = abs(expected.mp2-actual.mp2)
    boundaries = np.flatnonzero(np.diff(expected.energy) > tol) + 1
    for group in np.split(np.arange(len(expected.energy)), boundaries):
        x, y = [r.transition[:, group].swapaxes(0, 1).reshape(len(group), -1)
                for r in (expected, actual)]
        u, _, vh = np.linalg.svd(x @ y.T)
        rotation = u @ vh
        diff = expected.difference[:, group] - actual.difference[:, group]
        result['difference'] = max(result['difference'], np.max(abs(diff.mean(axis=1))))
        if hasattr(expected, 'doubles_correction'):
            residual = diff - expected.doubles_correction[:, group]
            result['difference_residual'] = max(result.get('difference_residual', 0.),
                                                np.max(abs(residual.mean(axis=1))))
        result['transition'] = max(result['transition'], np.max(abs(x - rotation @ y)))
        result['f'] = max(result['f'], abs(expected.f[group].sum()-actual.f[group].sum()))
        if getattr(expected, 'mu', None) is not None and getattr(actual, 'mu', None) is not None:
            delta = expected.mu[group] - rotation @ actual.mu[group]
            result['dipole'] = max(result.get('dipole', 0.), np.max(abs(delta)))
    return {key: float(value) for key, value in result.items()}


def external(mf, count, nroots=4):
    """Optional independent CVS reference using adcc's native interface."""
    import adcc
    from adcc.backends.pyscf import import_scf

    # Explicitly select the PySCF adapter. Auto-detection would import
    # unrelated optional backends and their native libraries.
    states = adcc.cvs_adc2(import_scf(mf), n_states=nroots, core_orbitals=count,
                           conv_tol=1.e-9, output=None)
    if not states.converged or len(states.excitation_energy) != nroots:
        raise RuntimeError('adcc failed to converge all requested roots')

    def atomic(operators):
        return np.array([[a.to_ndarray() for a in op.to_ao_basis()]
                         for op in operators]).swapaxes(0, 1)

    ref = SimpleNamespace(energy=states.excitation_energy, f=states.oscillator_strength,
                          transition=atomic(states.transition_dm),
                          difference=atomic(states.state_diffdm))
    if adcc.__version__ == '0.17.0':
        # The two reference-density subtractions differ by w_D * P0^(2).
        # Report both the raw discrepancy and this independent residual.
        p0 = states.matrix.intermediates.cvs_p0
        corr = np.array([a.to_ndarray() for a in p0.to_ao_basis(states.reference_state)])
        weights = np.array([np.sum(v.pphh.to_ndarray()**2) for v in states.excitation_vector])
        ref.doubles_correction = corr[:, None] * weights[None, :, None, None]
    return ref


def report(label, solver, expected, **settings):
    data = device_results(solver)
    delta = errors(expected, data)
    delta['residual'] = float(solver.residual.max())
    print(json.dumps(dict(system=label, **settings, rows=len(solver.configuration_indices),
                          energy_eh=data.energy.tolist(), energy_ev=(data.energy*HARTREE2EV).tolist(),
                          f=data.f.tolist(), error=delta)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu-only', action='store_true', help='tiny host checks only')
    parser.add_argument('--adcc', action='store_true', help='also run external adcc comparisons')
    args = parser.parse_args()
    if not args.cpu_only:
        from electrolites.uadc_xas import CVSEE
    if args.adcc:
        import adcc
        print(json.dumps(dict(adcc=adcc.__version__)), flush=True)

    selection = ([0], [0])
    for label, atom, spin in (('NH2', NH2, 1), ('CH2', CH2, 2)):
        mf = reference(atom, spin)
        for corr, double in ((False, False), (True, False), (False, True), (True, True)):
            flags = dict(correlate_core=corr, include_double_core=double)
            control = determinants(mf, selection, **flags)
            record = dict(system=label, control='determinants', **flags,
                          energy_eh=control.energy.tolist(), f=control.f.tolist())
            if corr:
                host = full_projection(mf, selection, include_double_core=double)
                record['pyscf_error'] = errors(control, host)
            if args.adcc and args.cpu_only and not corr and not double:
                record['adcc_error'] = errors(external(mf, 1), control)
            print(json.dumps(record), flush=True)
            if not args.cpu_only:
                a = CVSEE(mf, ncvs=1, **flags)
                a.kernel(nroots=4)
                report(label, a, control, reference='determinants', **flags)

    if args.cpu_only:
        return
    for label, core, frozen in (('NH2 frozen', ([1], [1]), ([0], [0, 6])),
                                ('NH2 index test', ([0, 2], [0, 1]), ((), ()))):
        mf = reference()
        control = determinants(mf, core, frozen=frozen)
        a = CVSEE(mf, core_orbitals=core, frozen=frozen)
        a.kernel(nroots=4)
        report(label, a, control, reference='determinants')

    if args.adcc:
        for label, atom, spin, basis, count in (
                ('NH2', NH2, 1, 'sto-3g', 1), ('CH2', CH2, 2, 'sto-3g', 1),
                ('H2O', WATER, 0, 'sto-3g', 1), ('CO', CO, 0, 'sto-3g', 2),
                ('NH2 cc-pVDZ', NH2, 1, 'cc-pvdz', 1)):
            mf = reference(atom, spin, basis)
            other = external(mf, count)
            a = CVSEE(mf, ncvs=count)
            a.tol_residual = 1.e-9
            a.kernel(nroots=4)
            report(label, a, other, reference='adcc')


if __name__ == '__main__':
    main()
