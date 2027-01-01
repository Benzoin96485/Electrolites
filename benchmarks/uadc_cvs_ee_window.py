"""Independent spin-conserving CVS-EE-UADC(2) energy-window controls.

python -m benchmarks.uadc_cvs_ee_window --tiny [--gpu]
python -m benchmarks.uadc_cvs_ee_window --adcc [--gpu]
python -m benchmarks.uadc_cvs_ee_window --homing [--gpu]
python -m benchmarks.uadc_cvs_ee_window --closed [--gpu]
python -m benchmarks.uadc_cvs_ee_window --mixed [--gpu]
python -m benchmarks.uadc_cvs_ee_window --gradient [--gpu]
"""
import argparse
import itertools
import json
from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose
from pyscf.data.nist import HARTREE2EV

from electrolites import adc_configurations as configurations, adc_ee, adc_ops, uadc_count
from . import adc_cis_homing, adc_configurations, adc_df, radc_cvs, radc_triplet, uadc_grad, uadc_xas
from .uadc import CH2, NH2, reference


PREFIX = ((0,), (0,))
EMPTY = ((), ())
SYSTEMS = {
    'prefix': (PREFIX, EMPTY),
    'nonprefix': (((1, 3), (1,)), ((0, 6), (0, 5, 6))),
    'unequal': (((0,), (0, 1)), ((6,), (5,))),
}


def _maximum(a):
    return float(np.max(abs(a)))


def compare(a, ref, tol=1.e-8):
    """Energies, strengths and both spin AO transition densities, up to group rotations."""
    n = len(a.E)
    result = dict(energy=_maximum(a.E-ref.energy[:n]), strength=0., transition=0.)
    if hasattr(ref, 'mp2'):
        result['mp2'] = abs(float(a.e_corr)-ref.mp2)
    assert a.rank_check['complete'] and uadc_count.audit(a)['complete']
    spin = np.stack([c[:, mask] @ x.swapaxes(1, 2) @ c[:, mask].T
                     for c, mask, x in zip(a._scf.mo_coeff, a.get_frozen_mask(), a.X, strict=True)])
    for i, j in a.rank_check['observed']:
        left, right = [t[:, i:j].swapaxes(0, 1).reshape(j-i, -1) for t in (ref.transition, spin)]
        u, _, vt = np.linalg.svd(left @ right.T)
        delta = _maximum(left-u @ vt @ right)
        result['transition'] = max(result['transition'], delta)
        result['strength'] = max(result['strength'], abs(float(a.P[i:j].sum()-ref.f[i:j].sum())))
    assert max(result.values()) < tol, result
    return result


def tiny(name, fit, corr, both, *, solver='auto', gpu=False):
    mf = uadc_grad.reference(uadc_grad.radical(), jk=not fit)[0]
    core, frozen = SYSTEMS[name]
    eri = adc_df.ao_fit(mf.mol) if fit else mf.mol.intor('int2e')
    ref = uadc_xas.determinants(mf, core, nroots=None, frozen=frozen, ao_eri=eri,
                                correlate_core=corr, include_double_core=both,
                                configuration_vectors=True)
    rows = uadc_xas.packed_rows(mf, core, frozen, both)
    assert len(rows) == len(ref.energy)
    options = dict(ncvs=1) if name == 'prefix' else dict(core_orbitals=core)
    a = adc_ee.solve(mf, len(rows), frozen=frozen, gpu=gpu, solver=solver,
                     auxbasis=adc_df.RI if fit else None, correlate_core=corr,
                     include_double_core=both, **options)
    assert a.dimension == len(rows) and a.core_orbitals == core and np.isinf(a.next_energy)
    assert np.array_equal(a.configuration_indices, rows)
    outside = np.ones(len(a.U), dtype=bool)
    outside[rows] = False
    assert not np.any(a.U[outside])
    norm = sum(w.sum(axis=0) for w in a.single_weights())
    for start, stop in a.rank_check['observed']:
        assert_allclose(norm[start:stop].sum(), np.sum(ref.signed_singles[:, start:stop]**2),
                        atol=1.e-8, rtol=0.)
    errors = compare(a, ref)
    config = adc_configurations.compare(a, ref)
    return dict(name=name, fit=fit, corr=corr, both=both, gpu=gpu, solver=solver,
                **config, **{k: v for k, v in errors.items() if k != 'energy'})


def external(atom, basis, fit=False, *, gpu=False, solver='auto'):
    geom, spin = dict(NH2=(NH2, 1), CH2=(CH2, 2))[atom]
    mf = reference(geom, spin, basis)
    n = 4
    eri = adc_df.ao_fit(mf.mol) if fit else None
    states = radc_cvs.external_states(mf, 1, n+1, eri)
    densities = [[a.to_ndarray() for a in op.to_ao_basis()] for op in states.transition_dm]
    ref = SimpleNamespace(energy=states.excitation_energy, f=states.oscillator_strength,
                          transition=np.asarray(densities).swapaxes(0, 1))
    assert ref.energy[n]-ref.energy[n-1] > 2.e-6
    a = adc_ee.solve(mf, n, ncvs=1, solver=solver, gpu=gpu, auxbasis=adc_df.RI if fit else None)
    assert len(a.E) == n and a.next_energy > a.E[-1]
    check = adc_ops.analyze(a, multipoles=False)
    assert check['method'] == 'CVS-EE-UADC(2)'
    errors = compare(a, ref)
    return dict(atom=atom, basis=basis, fit=fit, solver=solver, gpu=gpu, dimension=a.dimension,
                poles_ev=(a.E*HARTREE2EV).tolist(), windows=a.window_sizes, **errors)


def closed(fit, both, *, gpu=False, solver='auto'):
    """Match the low singlet and triplet states in a closed-shell UHF reference."""
    mf = radc_triplet.reference()
    opts = dict(gpu=gpu, ncvs=1, include_double_core=both,
                auxbasis=adc_df.RI if fit else None, solver=solver)
    singlet = adc_ee.solve(mf, 4, **opts)
    triplet = adc_ee.solve(mf, 4, triplet=True, **opts)
    a = adc_ee.solve(mf.to_uhf(), 4, **opts)
    e = np.r_[singlet.E, triplet.E]
    f = np.r_[singlet.P, triplet.P]
    order = np.argsort(e)[:len(a.E)]
    errors = dict(energy=_maximum(a.E-e[order]), strength=_maximum(a.P-f[order]),
                  mp2=max(abs(float(a.e_corr-s.e_corr)) for s in (singlet, triplet)))
    assert max(errors.values()) < 1.e-8, errors
    return dict(fit=fit, both=both, solver=solver, gpu=gpu, **errors)


def helium(*, solver='auto', gpu=False, verify=True, limit=None):
    """One 1s pair, three p orbitals, exact six-dimensional singles-only CVS space."""
    from pyscf import ao2mo, gto, scf

    mol = gto.M(atom='He 0 0 0', basis={'He': [[0, [1.7, 1.]], [1, [.6, 1.]]]}, verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-13)
    ao = mol.intor('int2e')
    eri = ao2mo.kernel(ao, mf.mo_coeff, compact=False).reshape(4, 4, 4, 4)
    gap = mf.mo_energy[1]-mf.mo_energy[0]
    triplet = gap-eri[0, 0, 1, 1]
    singlet = triplet+2*eri[0, 1, 0, 1]
    a = adc_ee.solve(mf.to_uhf(), 1, ncvs=1, solver=solver, gpu=gpu, verify_count=verify,
                     max_roots=limit)
    assert a.dimension == 6 and abs(float(a.e_corr)) < 1.e-13
    if verify:
        assert a.window_sizes == (1, 3) and not a.truncated_multiplet
        assert_allclose(a.E, triplet, atol=1.e-9, rtol=0.)
        assert_allclose(a.next_energy, singlet, atol=1.e-9, rtol=0.)
        assert_allclose(a.P, 0., atol=1.e-12, rtol=0.)
        g, = configurations.analyze(a)
        assert g.indices == (0, 1, 2)
        assert_allclose([g.singles, g.doubles], [3., 0.], atol=1.e-10)
        for label in ('alpha', 'beta'):
            assert_allclose(g.channels[label], 1.5, atol=1.e-10)
    else:
        assert a.truncated_multiplet and len(a.E) == 1
        assert not uadc_count.audit(a)['complete']
    return a


def gradient(fit, corr, both, *, gpu=False):
    """Differentiate a one-root window with independent reoptimized determinant controls."""
    from electrolites import uadc_grad as derivative

    mol = uadc_grad.radical()
    mf = uadc_grad.reference(mol)[0]
    frozen = ((1, 2, 3), (1, 2))
    options = dict(frozen=frozen, correlate_core=corr, include_double_core=both)
    systems = [dict(kind='ee', fit=fit, core=PREFIX, **options)]
    a = adc_ee.solve(mf, 1, ncvs=1, auxbasis=adc_df.RI if fit else None, gpu=gpu, **options)
    g = derivative.kernel(a, origin=uadc_grad.ORIGIN)
    assert_allclose(g.gap, a.next_energy-a.E[0], atol=1.e-10, rtol=0.)
    target = uadc_grad.independent(mf, systems)[0]
    field, motion, potential = uadc_grad.probes(mol)
    df = uadc_grad.directional(mol, systems, field=field)[0]
    dg = uadc_grad.directional(mol, systems, motion=motion)[0]
    dd = uadc_grad.directional(mol, systems, potential=potential)[0]
    errors = dict(energy=_maximum(np.array([g.energy, g.reference_energy])-target),
                  field=_maximum(-np.array([g.dipole, g.reference_dipole]) @ field-df),
                  geometry=_maximum(np.einsum('nij,ij->n', [g.gradient, g.reference_gradient],
                                              motion)-dg),
                  density=_maximum(np.einsum('nsij,sij->n', [g.dm1, g.reference_dm1],
                                             potential)-dd))
    assert errors['energy'] < 1.e-9 and max(errors.values()) < 4.e-7, errors
    return dict(fit=fit, corr=corr, both=both, gpu=gpu, **errors)


def mixed(fit, both, asymmetric, *, gpu=False, solver='auto'):
    """Two independently solved windows with a shared reference and core spectators."""
    from electrolites import adc_rixs
    from . import adc_core_valence, adc_rixs as scattering

    mf = reference()
    core = ((1,), (0,)) if asymmetric else PREFIX
    spectators = (2, 3)
    opts = dict(gpu=gpu, solver=solver, auxbasis=adc_df.RI if fit else None)
    valence = adc_ee.solve(mf, 2, frozen=tuple(c+spectators for c in core), **opts)
    intermediate = adc_ee.solve(mf, 3, core_orbitals=core, frozen=(spectators,)*2,
                                include_double_core=both, **opts)
    old = adc_ops.core_states(valence, core, nroots=3, include_double_core=both)
    delta = _maximum(intermediate.E-old.E)
    lines = adc_ops.core_valence(valence, intermediate, 'all', return_density=True, multipoles=True)
    errors = adc_core_valence.determinant_errors(mf, lines, spectators, fit=fit)
    result = adc_rixs.analyze(valence, intermediate)
    ref = scattering.determinant_reference(mf, result, spectators, fit=fit)
    rixs = scattering.checks(result, ref)
    assert delta < 1.e-8 and max(errors.values()) < 1.e-6 and max(rixs.values()) < 1.e-6, (
        delta, errors, rixs)
    return dict(fit=fit, both=both, asymmetric=asymmetric, solver=solver, gpu=gpu,
                pairs=len(lines['initial']), transfer=delta, moments=max(errors.values()),
                **rixs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ('tiny', 'adcc', 'homing', 'closed', 'gradient', 'mixed'):
        mode.add_argument('--'+name, action='store_true')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--solver', default='auto')
    args = parser.parse_args()
    flags = (False, True)
    options = dict(gpu=args.gpu, solver=args.solver)
    if args.tiny:
        for case in itertools.product(SYSTEMS, flags, flags, flags):
            print(json.dumps(tiny(*case, **options)), flush=True)
    elif args.adcc:
        for atom, basis in [('NH2', 'sto-3g'), ('CH2', 'sto-3g'), ('NH2', 'cc-pvdz')]:
            for fit in flags:
                print(json.dumps(external(atom, basis, fit, **options)), flush=True)
    elif args.homing:
        for fit, corr, both in itertools.product(flags, repeat=3):
            row = adc_cis_homing.tiny('radical_core', fit, corr=corr, both=both, **options)
            print(json.dumps(row), flush=True)
    elif args.mixed:
        for flags3 in itertools.product(flags, repeat=3):
            print(json.dumps(mixed(*flags3, **options)), flush=True)
    elif args.gradient:
        for fit, corr, both in itertools.product(flags, repeat=3):
            print(json.dumps(gradient(fit, corr, both, gpu=args.gpu)), flush=True)
    elif args.closed:
        for fit, both in itertools.product(flags, repeat=2):
            print(json.dumps(closed(fit, both, **options)), flush=True)


if __name__ == '__main__':
    main()
