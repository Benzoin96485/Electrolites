"""Compare ADC(2) configuration weights against independent determinants.

python -m benchmarks.adc_configurations --tiny [--gpu]
python -m benchmarks.adc_configurations --helium [--gpu]
python -m benchmarks.adc_configurations --adcc [--gpu]
python -m benchmarks.adc_configurations --native [--gpu]
"""
import argparse
import itertools
import json

import numpy as np
from numpy.testing import assert_allclose
from pyscf import gto, scf

from electrolites import adc_configurations as configurations
from electrolites import adc_ee

from . import adc_configurations_orca as native
from . import adc_df, adc_ri_control, radc_cvs, radc_grad, radc_triplet, uadc_grad, uadc_xas


def _label(group):
    return tuple((int(s == 'beta'), i) for s, i in group)


def _maximum(x):
    return float(np.max(abs(x)))


def compare(result, ref, *, tol=1.e-8):
    """Check labels, phases, orbital marginals and multiplet projectors."""
    groups = configurations.analyze(result, min_amplitude=0.)
    labels = {key: i for i, key in enumerate(ref.configurations)}
    energy = _maximum(result.E-ref.energy[:len(result.E)])
    errors = dict(energy=energy, weight=0., coefficient=0., marginal=0., gram=0.)
    for group in groups:
        idx = list(group.indices)
        exact = ref.coefficients[:, idx]
        expected = np.sum(exact**2, axis=1)
        weights = np.zeros_like(expected)
        signed = np.zeros_like(expected)
        used = set()
        for row in group.entries:
            key = _label(row.holes), _label(row.particles)
            assert key not in used and key in labels
            used.add(key)
            pos = labels[key]
            weights[pos] = row.weight
            if len(idx) == 1:
                signed[pos] = row.amplitude
            else:
                assert row.amplitude is None
        errors['weight'] = max(errors['weight'], _maximum(weights-expected))
        if len(idx) == 1:
            v = exact[:, 0]
            errors['coefficient'] = max(errors['coefficient'], _maximum(signed*np.sign(signed@v)-v))
        for side, actual in enumerate((group.hole_weights, group.particle_weights)):
            target = [np.zeros_like(z) for z in actual]
            for row, w in zip(ref.configurations, expected, strict=True):
                for s, i in row[side]:
                    target[s][i] += w
            for x, y in zip(actual, target, strict=True):
                errors['marginal'] = max(errors['marginal'], _maximum(x-y))
            assert_allclose(sum(z.sum() for z in actual), group.singles+2*group.doubles, atol=tol, rtol=0.)
        assert_allclose(group.retained, len(idx), atol=tol, rtol=0.)
        errors['gram'] = max(errors['gram'], abs(group.singles+group.doubles-len(idx)))
    assert max(errors.values()) < tol, errors
    return dict(roots=len(result.E), groups=len(groups), rows=len(labels), **errors)


def tiny(mode, fit, *, gpu=False, corr=False, both=False):
    triplet = mode.startswith('triplet')
    core = (2,) if mode.endswith('core') else None
    if mode == 'radical':
        mf = uhf = uadc_grad.reference(uadc_grad.radical(), jk=not fit)[0]
        frozen = masks = ((0, 6), (0, 1))
        spin = None
    else:
        mf = radc_grad.reference(radc_grad.water(), jk=not fit)[0]
        uhf = mf.to_uhf()
        frozen = (0, 3)
        masks = (frozen, frozen)
        spin = radc_triplet._spin_one if triplet else radc_cvs._highest_weight
    selected = (core, core) if core else tuple(np.flatnonzero(x) for x in uhf.mo_occ)
    eri = adc_df.ao_fit(mf.mol) if fit else mf.mol.intor('int2e')
    ref = uadc_xas.determinants(
        uhf, selected, nroots=None, correlate_core=corr or not core,
        include_double_core=both or not core, frozen=masks, ao_eri=eri, spin_basis=spin,
        configuration_vectors=True)
    result = adc_ee.solve(
        mf, len(ref.energy), frozen=frozen, gpu=gpu, triplet=triplet,
        auxbasis=adc_df.RI if fit else None, core_orbitals=core,
        correlate_core=corr, include_double_core=both)
    return dict(mode=mode, fit=fit, gpu=gpu, both=both, corr=corr, **compare(result, ref))


def helium(exp, *, gpu=False, row=None):
    mol = gto.M(atom='He 0 0 0', basis={'He': [[0, [x, 1.]] for x in exp]}, verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-13)
    result = adc_ee.solve(mf, 1, gpu=gpu)
    group, = configurations.analyze(result, min_amplitude=0.)
    e0, corr, matrix, delta = adc_ri_control.two_electron(exp)
    energies, vectors = np.linalg.eigh(matrix)
    assert_allclose([mf.e_tot, result.e_corr, result.E[0]], [e0, corr, energies[0]], atol=1.e-8, rtol=0.)
    singlet = vectors[:2, 0]
    pair = vectors[2:, 0]
    expected = np.r_[singlet**2, pair**2]
    measured = np.zeros_like(expected)
    table = [(1,), (2,), (1, 1), (1, 2), (2, 2)]
    for entry in group.entries:
        key = tuple(sorted(x.index for x in entry.particles))
        measured[table.index(key)] += entry.weight
    assert_allclose(measured, expected, atol=1.e-8, rtol=0.)
    ordered = np.linalg.eig(matrix+delta)
    right = ordered[1][:, ordered[0].argmin()]
    ratio = float(np.sqrt(2*measured[2]/measured[0]))
    asymmetric = float(abs(np.sqrt(2.)*right[2]/right[0]))
    out = dict(exponents=exp, gpu=gpu, error=_maximum(measured-expected),
               ratio=ratio, ordered=asymmetric)
    if row is not None:
        printed = abs(row['pair_01']/row['singles'][0][0][-1])
        out.update(native=printed, diff=abs(printed-ratio), ordered_diff=abs(printed-asymmetric))
        assert out['diff'] < 7.e-5 and out['ordered_diff'] < 1.1e-6
    return out


def external(mode, fit, *, gpu=False):
    """Compare every determinant weight with native adcc spin tensors."""
    triplet = mode == 'triplet'
    if mode == 'radical':
        mf = uadc_grad.reference(uadc_grad.radical())[0]
    else:
        mf = radc_grad.reference(radc_grad.water())[0]
    frozen = 1 if mode == 'frozen' else 0
    model = adc_ee.solve(mf, 3, triplet=triplet, gpu=gpu, frozen=frozen,
                         auxbasis=adc_df.RI if fit else None)
    eri = adc_df.ao_fit(mf.mol) if fit else None
    n = len(model.E)
    ref = radc_cvs.external_states(mf, 0, n+1, eri, triplet=triplet, frozen=frozen)
    assert ref.excitation_energy[n]-ref.excitation_energy[n-1] > 2.e-6
    error = _maximum(ref.excitation_energy[:n]-model.E)
    vectors = ref.excitation_vector[:n]
    s = np.stack([u.ph.to_ndarray() for u in vectors])
    d = np.stack([u.pphh.to_ndarray() for u in vectors])
    occ, vir = {}, {}
    for spin, no in zip(('alpha', 'beta'), mf.mol.nelec):
        for i in range(frozen, no):
            occ[spin, i] = len(occ)
        for a in range(no, mf.mol.nao):
            vir[spin, a] = len(vir)
    assert s.shape[1:] == (len(occ), len(vir))
    coefficient = norm = 0.
    for group in configurations.analyze(model, min_amplitude=0.):
        idx = list(group.indices)
        norm = max(norm, abs(group.singles-np.sum(s[idx]**2)),
                   abs(group.doubles-np.sum(d[idx]**2)))
        total = 0.
        for config in group.entries:
            holes = [occ[o] for o in config.holes]
            particles = [vir[o] for o in config.particles]
            if len(holes) == 1:
                value = s[idx, holes[0], particles[0]]
            else:
                i, j = holes
                a, b = particles
                value = 2*d[idx, i, j, a, b]
            w = np.dot(value, value)
            total += w
            coefficient = max(coefficient, abs(config.weight-w))
        assert_allclose(total, len(idx), atol=1.e-8, rtol=0.)
    assert max(error, coefficient, norm) < 1.e-8
    return dict(mode=mode, fit=fit, gpu=gpu, energy=error, weight=float(coefficient), norm=float(norm))


def molecules(name, cases, *, gpu=False):
    """Printed spin representatives from native RHS, compared in absolute value."""
    from .triplet_grad import _polish

    if name == 'ch2o':
        basis, atom = 'cc-pvdz', native.CH2O
    else:
        basis, atom, _ = native.blocks.SYSTEMS[name]
    mf = scf.RHF(gto.M(atom=atom, basis=basis, verbose=0)).run(conv_tol=1.e-13)
    _polish(mf)

    def representative(label):
        # In a restricted singlet the simultaneous swap of the two
        # hole/particle pairs has the same coefficient. Count it once
        # here only, without discarding distinct spin determinants.
        i = tuple(label)
        return max(i, i[2:]+i[:2])

    for key, row in cases.items():
        if not key.startswith(name+'/'):
            continue
        frozen = 2 if key in ('ch2o/manual', 'ch2o/frozen') else 0
        parent = adc_ee.solve(mf, row['nroots'], frozen=frozen, auxbasis=adc_df.RI, gpu=gpu)
        groups = configurations.analyze(parent, min_amplitude=.02)
        errors = []
        labelled, printed = set(), set()
        for j, g in enumerate(groups):
            assert len(g.indices) == 1
            values = {}
            for x in g.entries:
                if x.channel not in ('alpha', 'ab'):
                    continue
                label = tuple(q for hole, particle in zip(x.holes, x.particles, strict=True)
                              for q in (hole.index, particle.index))
                label = representative(label)
                values[label] = abs(x.amplitude)
                if abs(x.amplitude) >= .1:
                    labelled.add((j, label))
            idx = row['printed_order'][j]-1
            for *label, value in row['singles'][idx]+row['doubles'][idx]:
                rep = representative(label)
                printed.add((j, rep))
                errors.append(abs(values[rep]-abs(value)))
        missing = {(6, (4, 11))} if key == 'ch2o/manual' else set()
        extra = {(8, (6, 8, 5, 9))} if name == 'ch2o' else set()
        assert printed-labelled == missing and labelled-printed == extra
        omega = _maximum(parent.E-adc_ri_control.omega(row))
        assert omega < 3.e-4 and max(errors) < 8.e-3
        yield dict(case=key, gpu=gpu, frozen=frozen, roots=len(groups),
                   omega=omega,
                   amplitude=max(errors), printed=len(printed), identified=len(printed & labelled),
                   extra=len(labelled-printed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--tiny', action='store_true')
    mode.add_argument('--helium', action='store_true')
    mode.add_argument('--adcc', action='store_true')
    mode.add_argument('--native', action='store_true')
    args = parser.parse_args()
    if args.tiny:
        names = ('singlet', 'triplet', 'radical', 'singlet_core', 'triplet_core')
        for name, fit in itertools.product(names, (False, True)):
            models = itertools.product((False, True), repeat=2) if name.endswith('core') else [(False, False)]
            for corr, both in models:
                print(json.dumps(tiny(name, fit, gpu=args.gpu, corr=corr, both=both)), flush=True)
    elif args.adcc:
        for name, fit in itertools.product(('singlet', 'triplet', 'frozen', 'radical'), (False, True)):
            print(json.dumps(external(name, fit, gpu=args.gpu)), flush=True)
    elif args.native:
        cases = native.archive()
        for name in ('water', 'methanal', 'ch2o'):
            for row in molecules(name, cases, gpu=args.gpu):
                print(json.dumps(row), flush=True)
    else:
        cases = native.archive()
        for name, exp in native.HELIUM.items():
            row = cases['helium/'+name]
            print(json.dumps(dict(name=name, **helium(exp, gpu=args.gpu, row=row))), flush=True)


if __name__ == '__main__':
    main()
