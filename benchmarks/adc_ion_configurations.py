"""Independent charged ADC configurations from bare Slater determinants.

python -m benchmarks.adc_ion_configurations --tiny [--gpu]
python -m benchmarks.adc_ion_configurations --cvs [--gpu]
python -m benchmarks.adc_ion_configurations --closed [--gpu]
python -m benchmarks.adc_ion_configurations --pyscf [--gpu]
"""
import argparse
import itertools
import json

import numpy as np
from numpy.testing import assert_allclose

from electrolites import adc_charged as ions
from electrolites import adc_ion_configurations as config
from . import adc_df, adc_lanczos, radc_charged, radc_grad, uadc, uadc_grad


def _labels(entry):
    return tuple(tuple((int(o.spin == 'beta'), o.index) for o in side)
                 for side in (entry.holes, entry.particles))


def _maximum(x):
    return float(np.max(abs(x), initial=0.))


def compare(a, ref):
    groups = config.analyze(a, min_amplitude=0.)
    mapping = {label: k for k, label in enumerate(ref.configurations)}
    assert len(mapping) == len(ref.configurations)
    sector = a.method_type
    errors = dict(energy=_maximum(a.E-ref.energy[:len(a.E)]), mp2=abs(float(a.e_corr)-ref.mp2),
                  weight=0., signed=0., marginal=0., pole=0.)
    closure = np.zeros(len(mapping))
    for g, pole in zip(groups, a.pole_groups, strict=True):
        assert g.indices == pole.indices and g.sector == sector
        columns = ref.coefficients[:, list(g.indices)]
        expected = np.sum(columns**2, axis=1)
        observed = np.zeros_like(expected)
        signed = np.zeros_like(expected)
        seen = set()
        totals = dict.fromkeys(g.channels, 0.)
        sides = [[np.zeros_like(w) for w in weights]
                 for weights in (g.hole_weights, g.particle_weights)]
        for (hole, particle), w in zip(ref.configurations, expected, strict=True):
            major, minor = (hole, particle) if sector == 'ip' else (particle, hole)
            spin = sum(i for i, _ in major)-sum(i for i, _ in minor)
            label = 'ab'[spin]+'ab'[minor[0][0]] if minor else ('alpha', 'beta')[spin]
            totals[label] += w
            for side, indices in zip(sides, (hole, particle), strict=True):
                for s, i in indices:
                    side[s][i] += w
        for line in g.entries:
            label = _labels(line)
            assert label not in seen
            seen.add(label)
            k = mapping[label]
            hole, particle = label
            major, minor = (hole, particle) if sector == 'ip' else (particle, hole)
            spin = sum(i for i, _ in major)-sum(i for i, _ in minor)
            assert line.spin == ('alpha', 'beta')[spin]
            assert line.channel == ('ab'[spin]+'ab'[minor[0][0]] if minor else line.spin)
            assert line.family == (('1h', '2h1p') if sector == 'ip' else ('1p', '2p1h'))[len(minor)]
            observed[k] = line.weight
            if len(g.indices) == 1:
                signed[k] = line.amplitude
            else:
                assert line.amplitude is None
        errors['weight'] = max(errors['weight'], _maximum(expected-observed),
                               *[abs(totals[key]-value) for key, value in g.channels.items()])
        if len(g.indices) == 1:
            v = columns[:, 0]
            errors['signed'] = max(errors['signed'], _maximum(signed*np.sign(signed@v)-v))
        for i, weights in enumerate((g.hole_weights, g.particle_weights)):
            for x, y in zip(weights, sides[i], strict=True):
                errors['marginal'] = max(errors['marginal'], _maximum(x-y))
            primary_side = (i == 0) == (sector == 'ip')
            count = len(g.indices) if primary_side else 0
            assert_allclose(sum(x.sum() for x in weights), count+g.satellite, atol=1.e-8, rtol=0.)
        errors['pole'] = max(errors['pole'], abs(g.pole_strength-pole.pole_strength))
        assert_allclose(g.retained, len(g.indices), atol=1.e-8, rtol=0.)
        closure += observed
    # Closure over the full spectrum gives the identity for UHF.
    # For RHF three distinct open shells have one quartet and two
    # doublets at M_s=1/2. Each product state loses exactly one third.
    assert len(a.E) == len(ref.energy)
    target = np.ones_like(closure)
    if np.ndim(a._scf.mo_occ) == 1:
        for (h, p), k in mapping.items():
            if len({i for _, i in h+p}) == 3:
                target[k] = 2./3.
    errors['closure'] = _maximum(closure-target)
    assert max(errors.values()) < 1.e-8, errors
    return dict(roots=len(a.E), groups=len(groups), determinants=len(mapping), **errors)


def tiny(uhf, sector, fit, *, gpu=False, solver='auto', core=False, corr=True, both=True):
    if uhf:
        mf = uadc_grad.reference(uadc_grad.radical(), jk=not fit)[0]
        frozen = ((0, 6), (0, 1))
        selected = ((1, 3), (2,)) if core else ()
    else:
        mf = radc_grad.reference(radc_grad.water(), jk=not fit)[0]
        frozen = (0, 3)
        selected = (2,) if core else ()
    eri = adc_df.ao_fit(mf.mol) if fit else mf.mol.intor('int2e')
    control = radc_charged.determinants(
        mf, sector, frozen=frozen, core=selected, correlate_core=corr,
        include_double_core=both, eri=eri, configuration_vectors=True)
    a = ions.solve(mf, sector, len(control.energy), frozen=frozen,
                   auxbasis=adc_df.RI if fit else None, gpu=gpu, solver=solver,
                   core_orbitals=selected or None, correlate_core=corr, include_double_core=both)
    return dict(uhf=uhf, sector=sector, fit=fit, core=selected, corr=corr, both=both,
                gpu=gpu, solver=solver, **compare(a, control))


def closed(sector, fit, *, gpu=False, solver='auto'):
    mf = radc_grad.reference(radc_grad.water())[0]
    opts = dict(auxbasis=adc_df.RI if fit else None, gpu=gpu, solver=solver)
    r = ions.solve(mf, sector, 2, **opts)
    u = ions.solve(mf.to_uhf(), sector, 4, **opts)
    left = config.analyze(r, min_amplitude=0.)
    right = config.analyze(u, min_amplitude=0.)
    assert len(left) == len(right) == 2
    error = dict(energy=_maximum(np.repeat(r.E, 2)-u.E), weight=0., pole=0.)
    for a, b in zip(left, right, strict=True):
        expected = {}
        for entry in a.entries:
            label = _labels(entry)
            partner = tuple(tuple(sorted((1-s, i) for s, i in part)) for part in label)
            expected[label] = expected[partner] = entry.weight
        actual = {_labels(entry): entry.weight for entry in b.entries}
        delta = max(abs(expected.get(k, 0.)-actual.get(k, 0.)) for k in expected.keys() | actual.keys())
        error['weight'] = max(error['weight'], delta)
        error['pole'] = max(error['pole'], abs(a.pole_strength-b.pole_strength))
    assert max(error.values()) < 1.e-8, error
    return dict(sector=sector, fit=fit, solver=solver, gpu=gpu, **error)


def external(uhf, sector, *, gpu=False, solver='auto'):
    """PySCF on independently fitted AO integrals in cc-pVDZ."""
    mf = uadc.reference(basis='cc-pvdz') if uhf else adc_lanczos.reference('water')
    frozen = ((0,), (0,)) if uhf else None
    model = adc_df.fitted_reference(mf, adc_df.ao_fit(mf.mol))
    native = uadc.native if uhf else adc_df.restricted_reference
    ref, _ = native(model, sector, frozen, nroots=5)
    es = ref._adc_es
    a = ions.solve(mf, sector, 3, frozen=frozen, auxbasis=adc_df.RI, gpu=gpu, solver=solver)
    groups = config.analyze(a, min_amplitude=0.)
    assert len(groups) == 3 and np.min(np.diff(es.E[:4])) > 1.e-6
    first = es._nocc if sector == 'ip' else es._nvir
    n = int(np.sum(first))
    error = dict(energy=_maximum(a.E-es.E[:3]), main=0., satellite=0., pole=0., vector=0.)
    for k, g in enumerate(groups):
        v = es.U[:, k]
        # Compare with PySCF in its native metric and phase. The signs of
        # the unpacked operators are tested by the determinant control.
        single = float(v[:n] @ v[:n])
        satellite = float(v[n:] @ v[n:])
        if not uhf:
            d = v[n:].reshape(-1, n, n)
            satellite = 2.*satellite - float(np.einsum('aij,aji', d, d))
        error['main'] = max(error['main'], abs(single-g.main))
        error['satellite'] = max(error['satellite'], abs(satellite-g.satellite))
        error['pole'] = max(error['pole'], abs(g.pole_strength-es.P[k]))
        u = a.U[:, k]
        error['vector'] = max(error['vector'], _maximum(u*np.sign(u@v)-v))
    assert max(error.values()) < 2.e-8, error
    return dict(uhf=uhf, sector=sector, gpu=gpu, solver=solver, **error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--solver', default='auto')
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ('tiny', 'cvs', 'closed', 'pyscf'):
        mode.add_argument('--'+name, action='store_true')
    args = parser.parse_args()
    opts = dict(solver=args.solver, gpu=args.gpu)
    flags, sectors = (False, True), ('ip', 'ea')
    if args.tiny:
        for case in itertools.product(flags, sectors, flags):
            print(json.dumps(tiny(*case, **opts)), flush=True)
    elif args.cvs:
        for uhf, fit, corr, both in itertools.product(flags, repeat=4):
            print(json.dumps(tiny(uhf, 'ip', fit, core=True, corr=corr, both=both, **opts)),
                  flush=True)
    elif args.pyscf:
        for case in itertools.product(flags, sectors):
            print(json.dumps(external(*case, **opts)), flush=True)
    else:
        for case in itertools.product(sectors, flags):
            print(json.dumps(closed(*case, **opts)), flush=True)


if __name__ == '__main__':
    main()
