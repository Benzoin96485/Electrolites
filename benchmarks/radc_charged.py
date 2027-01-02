"""Explicit determinant controls for charged RHF ADC(2) observables.

    python -m benchmarks.radc_charged --cpu-only
    python -m benchmarks.radc_charged
    python -m benchmarks.radc_charged --cc-pvdz

Only tiny systems are suitable. Use Slater-Condon elements of V and
explicit products of bit determinants, independent of any library ADC
tensor expressions. The spin-raising operator enforces S=1/2.
"""
from itertools import combinations
from types import SimpleNamespace

import numpy as np

from .radc_cvs import _highest_weight
from .uadc_xas import _bits, _density, _excite, _interaction


def determinants(mf, kind, *, frozen=(), core=(), correlate_core=True, include_double_core=True,
                 eri=None, nroots=None, configuration_vectors=False):
    """ADC(2) energies and one-body operators at M_s=+1/2.

    Bare determinants carry no external string phase. The ground
    amplitudes below are coefficients in this determinant basis. For
    configuration_vectors return just the signed excitation coefficients.
    This mode also accepts UHF, with both spin sectors and no spin projection.
    """
    ea = kind == 'ea'
    if kind not in ('ip', 'ea') or (ea and core):
        raise ValueError('use IP, CVS-IP or EA')
    uhf = np.ndim(mf.mo_occ) == 2
    if uhf and not configuration_vectors:
        raise ValueError('UHF supports the configuration control only')
    occupations, coeff, energies = ((mf.mo_occ, mf.mo_coeff, mf.mo_energy) if uhf else
                                    ((mf.mo_occ/2.,)*2, (mf.mo_coeff,)*2, (mf.mo_energy,)*2))
    masks = frozen if uhf and frozen else (frozen, frozen)
    selected_mos = core if uhf and core else (core, core)
    mo = [(s, i) for occ in (1, 0) for s in (0, 1)
          for i, n in enumerate(occupations[s]) if n == occ and i not in masks[s]]
    spin = np.array([s for s, _ in mo])
    no = int(sum(occupations[s][i] == 1 for s, i in mo))
    c = np.column_stack([coeff[s][:, i] for s, i in mo])
    eps = np.array([energies[s][i] for s, i in mo])
    occ, vir = range(no), range(no, len(mo))
    ref = (1 << no)-1
    selected = {i for i in occ if mo[i][1] in selected_mos[mo[i][0]]}
    if eri is None:
        eri = mf.mol.intor('int2e', aosym='s1')
    g = np.einsum('pqrs,pi,rj,qk,sl->ijkl', eri, c, c, c, c, optimize=True)
    delta = spin[:, None] == spin[None, :]
    g *= delta[:, None, :, None] & delta[None, :, None, :]
    g -= g.swapaxes(2, 3).copy()

    def interaction(bra, ket):
        return _interaction(bra, ket, ref, g)

    def space(nh, npart, beta=(0,)):
        for h in combinations(occ, nh):
            for p in combinations(vir, npart):
                if sum(spin[j] for j in h)-sum(spin[a] for a in p) not in beta:
                    continue
                gap = sum(eps[a] for a in p)-sum(eps[j] for j in h)
                det, sign = _excite(ref, h, p)
                yield det, h, p, sign, gap, len(selected.intersection(h))

    # First-order doubles and second-order singles. The second-order
    # doubles never connect two main configurations by a one-body O.
    ground_d = [x for x in space(2, 2) if correlate_core or not x[-1]]
    ground_s = [x for x in space(1, 1) if correlate_core or not x[-1]]
    t = {i: -interaction(i, ref)/gap for i, _, _, _, gap, _ in ground_d}
    s = {i: -sum(interaction(i, j)*v for j, v in t.items())/gap
         for i, _, _, _, gap, _ in ground_s}
    mp2 = sum(interaction(ref, i)*v for i, v in t.items())
    s[ref] = -.5 * sum(v*v for v in t.values())
    ground = _density({ref: 1.}, {ref: 1.}, spin, 1) + _density(t, t, spin, 1)
    corr = _density({ref: 1.}, s, spin, 1)
    ground += corr + corr.swapaxes(1, 2)

    # Remove beta or add alpha for the highest-weight member.
    sectors = (0, -1 if ea else 1) if uhf else (int(not ea),)
    single = list(space(int(not ea), int(ea), sectors))
    keep = [i for i, row in enumerate(single) if not selected or row[-1]]
    main = [single[i] for i in keep]
    higher = [row for row in space(1+int(not ea), 1+int(ea), sectors)
              if not selected or row[-1] == 1 or (include_double_core and row[-1] == 2)]

    def generator(rows, amps):
        """Matrix of T acting on every bare single, including Pauli blocking."""
        result = {}
        for i, (det, *_) in enumerate(single):
            for source, h, p, phase, *_ in rows:
                if (source ^ ref) & (det ^ ref):
                    continue
                target, sign = _excite(det, h, p)
                col = result.setdefault(target, np.zeros(len(single)))
                col[i] = phase*sign*amps[source]
        return result

    triples = generator(ground_d, t)
    b = np.array(list(triples.values())).reshape(-1, len(single))
    r = np.array([[interaction(tdet, det) for det, *_ in main]
                  for tdet in triples]).reshape(-1, len(main))
    z = r.T @ b[:, keep]
    basis = main + higher
    ns = len(main)
    matrix = np.diag([row[4] for row in basis])
    matrix[:ns, :ns] += .5*(z+z.T) - mp2*np.eye(ns)
    matrix[:ns] += [[interaction(det, j) for j, *_ in basis] for det, *_ in main]
    matrix[ns:, :ns] = matrix[:ns, ns:].T
    q = np.eye(len(basis)) if uhf else _highest_weight(mo, [row[0] for row in basis], twice_ms=1)
    small = q.T @ matrix @ q
    np.testing.assert_allclose(matrix @ q, q @ small, atol=1.e-11, rtol=0.)
    w, vec = np.linalg.eigh(small)
    w, vec = w[:nroots], q @ vec[:, :nroots]
    nr = len(w)
    if configuration_vectors:
        labels = [(tuple(mo[i] for i in h), tuple(mo[a] for a in p)) for _, h, p, *_ in basis]
        phase = np.array([row[3] for row in basis])
        return SimpleNamespace(energy=w, mp2=mp2, coefficients=phase[:, None]*vec,
                               configurations=labels)

    # BCH applied to the wavefunctions. Keep SS through second order,
    # SD through first order and DD at zeroth order.
    y = {row[0]: a for row, a in zip(basis, vec)}
    main_y = {det: y[det] for det, *_ in main}
    dressed = b[:, keep] @ vec[:ns]
    first = dict(zip(triples, dressed))
    second = {det: amp for (det, *_), amp in zip(single, -.5*b.T @ dressed)}
    for det, row in generator(ground_s, s).items():
        second[det] = row[keep] @ vec[:ns]
    dm = _density(y, y, spin, nr) + _density(first, first, spin, nr)
    cross = _density(y, first, spin, nr) + _density(main_y, second, spin, nr)
    dm += cross + cross.swapaxes(1, 2)

    def transition(left, right):
        """Bare creation/annihilation strings for the two charge sectors."""
        out = np.zeros((len(mo), nr))
        for det, amp in right.items():
            for p in (_bits(det) if not ea else _bits(det ^ ((1 << len(mo))-1))):
                bra, sign = _excite(det, () if ea else (p,), (p,) if ea else ())
                if bra in left:
                    out[p] += sign * amp * left[bra]
        return out

    x = (transition(y, {ref: 1.}) + transition({**y, **first}, t)
         + transition(main_y, s) + transition(second, {ref: 1.}))
    np.testing.assert_allclose(x[spin == int(ea)], 0., atol=1.e-12)
    occupied = mf.mo_coeff[:, [i for i in frozen if mf.mo_occ[i] == 2]]
    baseline = occupied @ occupied.T

    def atomic(d):
        return np.stack([baseline + c @ (d * (spin == j)[None, :, None]) @ c.T for j in (0, 1)])

    return SimpleNamespace(energy=w, mp2=mp2, ground=atomic(ground)[:, 0], excited=atomic(dm),
                           dyson=c @ x, strength=np.sum(x*x, axis=0))


def control(mf, kind, *, frozen=None, nroots=4, ncvs=None):
    """Exact small CPU eigensystem in PySCF's native restricted layout."""
    from pyscf.adc import radc
    from scipy.linalg import eigh

    if kind not in ('ip', 'ea') or (ncvs is not None and kind != 'ip'):
        raise ValueError('use IP, CVS-IP or EA')
    ref = radc.RADC(mf, frozen=frozen)
    ref.method_type, ref.ncvs = kind, ncvs
    ref.if_heri_eris = True
    *_, eris = ref.kernel(nroots=1)
    es = ref._adc_es
    sigma, diag = es.gen_matvec(eris=eris)
    eye = np.eye(len(diag))
    h = np.column_stack([sigma(row.copy()) for row in eye])
    n, m = es._nocc, es._nvir
    if kind == 'ea':
        n, m = m, n
    blocks = [(range(n), range(n))]
    if ncvs is not None:
        core, val = range(ncvs), range(ncvs, n)
        blocks = [(core, core), (core, val), (val, core)]
        n = ncvs
    pairs = [(a, i, j) for x, y in blocks for a in range(m) for i in x for j in y]
    index = {key: n+k for k, key in enumerate(pairs)}
    swap = list(range(n)) + [index[a, j, i] for a, i, j in pairs]
    g = 2*eye-eye[swap]
    np.testing.assert_allclose(g @ h, h.T @ g, atol=1.e-11, rtol=0.)
    w, u = eigh(g @ h, g)
    es.E, es.U = w[:nroots], u[:, :nroots].copy()
    es.P, es.X = es.get_properties(len(es.E))
    return ref


def device(mf, kind, *, frozen=None, core=(), fit=False, nroots=4,
           correlate_core=True, include_double_core=True):
    """Use the user's RHF orbitals and keep fitting independent of HF."""
    from electrolites.adc_gpu import RADC
    from electrolites.radc_cvs import CVSIP
    from .adc_df import RI

    if core:
        if kind != 'ip':
            raise ValueError('only IP admits this CVS selection')
        adc = CVSIP(mf, core_orbitals=core, frozen=frozen,
                    correlate_core=correlate_core, include_double_core=include_double_core)
    else:
        adc = RADC(mf, frozen=frozen, method_type=kind, compute_properties=True)
    if fit:
        adc.density_fit(RI)
    adc.max_cycle, adc.max_space = 180, 70
    adc.conv_tol, adc.tol_residual = 1.e-12, 1.e-9
    adc.kernel(nroots=nroots)
    return adc


def comparison(ref, state):
    """Independent AO Cholesky decomposition and explicit AO partition traces."""
    from scipy.linalg import cholesky
    from electrolites._population import host
    from .uadc_population import decomposition, reference_table

    st = state.to_cpu()
    ix = list(st.indices)
    excited = ref.excited[:, ix].mean(axis=1)
    x = ref.dyson[:, ix]
    ea = st.method == 'EA-ADC(2)'
    factor = 2 if st.component == 'average' else 1
    zero = np.zeros_like(x)
    if st.component == 'average':
        excited = np.stack([excited.mean(axis=0)]*2)
        dyson = np.stack((x, x))
    else:
        if ea != (st.component == 'alpha'):
            excited = excited[::-1]
        dyson = np.stack((x, zero) if st.component == 'alpha' else (zero, x))
    spectral = dyson @ dyson.swapaxes(1, 2)
    errors = dict(energy=abs(st.excitation-ref.energy[ix].mean()),
                  ground=np.max(abs(st.ground-ref.ground)),
                  excited=np.max(abs(st.excited-excited)),
                  strength=abs(st.pole_strength-factor*ref.strength[ix].sum()),
                  dyson_density=np.max(abs(st.dyson_density-spectral)), dyson=0.,
                  ndo=0., split=0., populations=0.)
    if len(ix) == 1:
        sign = -1. if np.vdot(st.dyson, dyson[:, :, 0]) < 0. else 1.
        errors['dyson'] = np.max(abs(st.dyson-sign*dyson[:, :, 0]))
    elif st.dyson is not None:
        raise AssertionError('a group has no unique Dyson amplitude')
    chol = cholesky(st.mol.intor_symmetric('int1e_ovlp'), lower=True)
    diff = excited - ref.ground
    for spin in (False, True):
        channels = diff if spin else diff.sum(axis=0, keepdims=True)
        occ, attach, detach = [np.stack(y) for y in zip(
            *(decomposition(d, chol) for d in channels))]
        ndo = state.ndo(spin_resolved=spin)
        errors['ndo'] = max(errors['ndo'], np.max(abs(host(ndo.occupations)-occ)))
        for got, expected in zip(ndo.split(), (attach, detach)):
            errors['split'] = max(errors['split'], np.max(abs(host(got)-expected)))
        out = state.analyze(spin_resolved=spin)
        for method in ('mulliken', 'lowdin'):
            table = reference_table(st.mol, ref.ground, excited, attach, detach,
                                    dict(dyson=spectral), method)
            for key, expected in table.items():
                errors['populations'] = max(errors['populations'],
                                            np.max(abs(out[method][key]-expected)))
    return {key: float(value) for key, value in errors.items()}


def doublet(mf, kind, *, frozen=None, core=(), fit=False):
    """Compare a restricted root to both explicitly solved UHF channels."""
    from electrolites import adc_population, uadc_population
    from electrolites.uadc_gpu import UADC
    from electrolites.uadc_cvs import CVSIP
    from .adc_df import RI

    r = device(mf, kind, frozen=frozen, core=core, fit=fit, nroots=1)
    uhf = mf.to_uhf()
    freeze = (frozen, frozen) if frozen else None
    if core:
        u = CVSIP(uhf, core_orbitals=(core, core), frozen=freeze)
    else:
        u = UADC(uhf, frozen=freeze, method_type=kind, compute_properties=True)
    if fit:
        u.density_fit(RI)
    u.max_cycle, u.max_space = 180, 80
    u.conv_tol, u.tol_residual = 1.e-12, 1.e-9
    u.kernel(nroots=2)
    if set(u.spin_channels) != {'alpha', 'beta'}:
        raise AssertionError('expected an isolated spatial doublet')
    mean, = adc_population.solve(r)
    pair, = uadc_population.solve(u, (0, 1), group_degenerate=True)
    state = mean.to_cpu()
    other = pair.to_cpu()
    result = dict(energy=np.max(abs(state.excitation-u.E)), mp2=abs(r.e_corr-u.e_corr),
                  strength=abs(state.pole_strength-other.pole_strength),
                  dyson_density=np.max(abs(state.dyson_density-other.dyson_density)),
                  ground=np.max(abs(state.ground-other.ground)),
                  excited=np.max(abs(state.excited-other.excited)), dyson=0., spin_density=0.)
    final = np.stack(u.make_rdm1(ao_repr=True))
    dyson = np.stack(u.compute_dyson_mo())
    for j, spin in enumerate(u.spin_channels):
        single, = adc_population.solve(r, component=spin)
        signed = single.to_cpu()
        phase = -1. if np.vdot(signed.dyson, dyson[:, :, j]) < 0. else 1.
        result['dyson'] = max(result['dyson'], np.max(abs(signed.dyson-phase*dyson[:, :, j])))
        result['spin_density'] = max(result['spin_density'],
                                     np.max(abs(signed.excited-final[:, j])))
    return state, {key: float(val) for key, val in result.items()}


def bend(angle):
    """Water at fixed 0.96 Å bond lengths and the specified angle in degrees."""
    from .radc_cvs import reference

    y = .96*np.sin(np.deg2rad(angle/2))
    z = .96*np.cos(np.deg2rad(angle/2))
    return reference(f'O 0 0 0; H 0 {y} {z}; H 0 {-y} {z}')


def cc_pvdz():
    """Closed-shell limits with independently diagonalized UADC spin blocks."""
    import json
    from .radc_cvs import CO, WATER, reference

    water = reference(WATER, 'cc-pvdz')
    co = reference(CO, 'cc-pvdz')
    for label, mf, kind, frozen, core in (
            ('water', water, 'ip', None, ()),
            ('water', water, 'ea', (0, water.mol.nao-1), ()),
            ('water', water, 'ip', None, (0,)),
            ('CO', co, 'ip', (0, co.mol.nao-1), (1,))):
        for fit in (False, True):
            state, errors = doublet(mf, kind, frozen=frozen, core=core, fit=fit)
            pop = state.analyze()
            print(json.dumps(dict(system=label, sector=kind, core=core, frozen=frozen, fit=fit,
                                  backend='GPU', roots=1, errors=errors, energy=state.excitation,
                                  pole=state.pole_strength, attachment=pop['attachment_weight'],
                                  detachment=pop['detachment_weight'],
                                  charges=pop['lowdin']['delta_charges'].tolist())), flush=True)
            if not max(errors.values()) < 1.e-7:
                raise AssertionError(errors)


def main():
    import argparse
    import json
    from electrolites import adc_population
    from .adc_df import ao_fit
    from .radc_cvs import CO, WATER, reference

    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--cpu-only', action='store_true')
    group.add_argument('--cc-pvdz', action='store_true')
    args = parser.parse_args()
    if args.cc_pvdz:
        return cc_pvdz()
    for mol, atom, frozen in [('water', WATER, ()), ('water frozen', WATER, (0, 6)),
                              ('CO frozen', CO, (0, 9))]:
        mf = reference(atom)
        for kind, core in [('ip', ()), ('ea', ()), ('ip', (int(bool(frozen)),))]:
            if mol == 'water frozen' and core:
                continue
            for fit in ([False] if args.cpu_only else [False, True]):
                count = 4 if not frozen else 2
                ref = determinants(mf, kind, frozen=frozen, core=core,
                                   eri=ao_fit(mf.mol) if fit else None)
                # The CO valence IP pi pair and a core satellite group
                # start at root two. Compare the complete spaces.
                while count < len(ref.energy) and ref.energy[count]-ref.energy[count-1] <= 1.e-8:
                    count += 1
                solvers = {}
                if not fit:
                    solvers['CPU'] = control(mf, kind, frozen=frozen or None,
                                             ncvs=1 if core else None, nroots=count)
                if not args.cpu_only:
                    solvers['GPU'] = device(mf, kind, frozen=frozen or None, core=core,
                                            fit=fit, nroots=count)
                for label, adc in solvers.items():
                    changes = {}
                    for component in ('average', 'alpha', 'beta'):
                        states = adc_population.solve(adc, range(count), component=component,
                                                      group_degenerate=True)
                        for st in states:
                            for k, value in comparison(ref, st).items():
                                changes[k] = max(changes.get(k, 0.), value)
                    changes['mp2'] = float(abs(adc.e_corr-ref.mp2))
                    print(json.dumps(dict(system=mol, sector=kind, core=core, frozen=frozen,
                                          fit=fit, backend=label, roots=count, errors=changes)),
                          flush=True)
                    if not max(changes.values()) < 1.e-7:
                        raise AssertionError(changes)


if __name__ == '__main__':
    main()
