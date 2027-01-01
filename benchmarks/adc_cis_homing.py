"""Independent CIS target, ADC projector and omitted-weight controls.

python -m benchmarks.adc_cis_homing [--gpu] [--adcc]
python -m benchmarks.adc_cis_homing --tiny [--gpu]
"""
import argparse
import itertools
import json

import numpy as np
from numpy.testing import assert_allclose
from pyscf import gto, scf, tdscf

from electrolites import adc_cis_homing as homing

from . import adc_cis_homing_orca as native
from . import adc_df, adc_lanczos, radc_cvs, radc_grad, radc_triplet, uadc_grad, uadc_xas
from .adc_ri_control import fitted_provider
from .triplet_grad import _polish


def _maximum(x):
    return float(np.max(abs(x)))


def tda(mf, eri, frozen, triplet, core):
    """Probe the independent PySCF AO response on each unit vector."""
    ref = adc_df.fitted_reference(mf, eri)
    if mf.mo_occ.ndim == 1:
        matvec, diag = tdscf.rhf.gen_tda_operation(ref, singlet=not triplet)
        blocks = [(mf.mo_occ, frozen, core)]
    else:
        matvec, diag = tdscf.uhf.gen_tda_operation(ref)
        blocks = zip(mf.mo_occ, frozen, core if core is not None else (None, None), strict=True)
    use = [i not in excluded and a not in excluded and (chosen is None or i in chosen)
           for occ, excluded, chosen in blocks
           for i in np.flatnonzero(occ) for a in np.flatnonzero(occ == 0)]
    matrix = matvec(np.eye(len(diag))[use])[:, use].T
    return np.linalg.eigh(matrix)


def _scores(cis, singles, targets, groups):
    return np.array([[np.linalg.norm(cis[:, i].T @ singles[:, j])**2/len(i)
                      for j in groups] for i in targets])


def tiny(mode, fit, *, gpu=False, solver='auto', both=False, corr=False):
    """Enumerate every spin-adapted determinant and every assignment."""
    triplet = mode.startswith('triplet')
    core = (2,) if mode.endswith('core') else None
    if mode.startswith('radical'):
        mf = uhf = uadc_grad.reference(uadc_grad.radical(), jk=not fit)[0]
        frozen = masks = ((0, 6), (0, 1))
        spin = None
        if core:
            core = ((2, 3), (2,))
    else:
        mf = radc_grad.reference(radc_grad.water(), jk=not fit)[0]
        uhf = mf.to_uhf()
        frozen = (0, 3)
        masks = (frozen, frozen)
        spin = radc_triplet._spin_one if triplet else radc_cvs._highest_weight
    selected = (core if spin is None else (core, core)) if core else tuple(
        np.flatnonzero(x) for x in uhf.mo_occ)
    eri = adc_df.ao_fit(mf.mol) if fit else mf.mol.intor('int2e')
    cis, c = tda(mf, eri, frozen, triplet, core)
    full = uadc_xas.determinants(
        uhf, selected, nroots=None, correlate_core=corr or not core,
        include_double_core=both or not core, frozen=masks, ao_eri=eri, spin_basis=spin)
    v = full.signed_singles
    if spin is not None:
        a, b = np.split(v, 2)
        v = (a-b if triplet else a+b)/np.sqrt(2.)
    count = len(full.energy)
    starts = np.flatnonzero(np.diff(full.energy) > 2.e-6)+1
    groups = tuple(tuple(map(int, g)) for g in np.split(np.arange(count), starts))
    allowed = [i for i, g in enumerate(groups) if len(g) == 1]
    assert_allclose(v @ v.T, np.eye(len(v)), atol=1.e-11, rtol=0.)
    result = homing.select(
        mf, (1, 0), nroots=1, gpu=gpu, triplet=triplet, solver=solver, frozen=frozen,
        auxbasis=adc_df.RI if fit else None, core_orbitals=core, correlate_core=corr,
        include_double_core=both)
    scores = _scores(c, v, ((1,), (0,)), groups)
    order = sorted(((scores[0, i]+scores[1, j], (groups[i][0], groups[j][0]))
                    for i, j in itertools.permutations(allowed, 2)), reverse=True)
    assert tuple(result.indices) == order[0][1]
    assert len(result.windows) >= 2 and not result.windows[0].resolved
    for window in result.windows:
        k = len(window.adc_groups)
        assert window.adc_groups == groups[:k]
        diff = abs(window.scores-scores[:, :k])
        assert np.all(diff <= window.errors+1.e-12)
        assert np.all(scores[:, k:].sum(axis=1) <= window.tail+1.e-12)
    assert order[0][0]+1.e-12 >= window.lower > window.alternative_upper >= order[1][0]-1.e-12
    k = len(result.adc.E)
    row = dict(cis=_maximum(cis-result.cis_energy),
               energy=_maximum(full.energy[:k]-result.adc.E),
               strength=_maximum(full.f[:k]-result.adc.P), scores=_maximum(diff))
    assert_allclose(list(row.values()), 0., atol=1.e-8, rtol=0.)
    return dict(mode=mode, fit=fit, gpu=gpu, both=both, corr=corr, roots=count,
                exact_gap=float(order[0][0]-order[1][0]),
                gap=window.lower-window.alternative_upper, **row)


def _adcc(mf, eri, result):
    import adcc

    provider, seen = fitted_provider(mf, eri)
    n = len(result.adc.E)
    kwargs = dict(n_singlets=n+2, conv_tol=1.e-9, output=None)
    first = adcc.adc1(provider, **kwargs)
    second = adcc.adc2(provider, **kwargs)
    if not (first.converged and second.converged and {'OVOV', 'OOVV'} <= seen):
        raise RuntimeError('incomplete adcc calculation')
    if second.excitation_energy[n]-second.excitation_energy[n-1] <= 2.e-6:
        raise RuntimeError('adcc window cuts a multiplet')

    def singles(states):
        return np.column_stack([u.ph.to_ndarray().ravel() for u in states.excitation_vector])

    window = result.windows[-1]
    scores = _scores(singles(first), singles(second), result.cis_groups, window.adc_groups)

    def sum_groups(f):
        return np.array([f[list(group)].sum() for group in window.adc_groups])

    row = dict(cis=_maximum(first.excitation_energy[:3]-result.cis_energy[:3]),
               energy=_maximum(second.excitation_energy[:n]-result.adc.E),
               scores=_maximum(scores-window.scores),
               strengths=_maximum(sum_groups(second.oscillator_strength)-sum_groups(result.adc.P)))
    assert_allclose(list(row.values()), 0., atol=2.e-8, rtol=0.)
    return row


def _standalone(mf, control):
    """Compare standalone conventional RHF-CIS, retaining complete multiplets."""
    e, c = tda(mf, mf.mol.intor('int2e'), (), False, None)
    n = len(control['ev'])
    assert e[n]-e[n-1] > 2.e-6
    occ = mf.mol.nelec[0]
    op = mf.mo_coeff[:, :occ].T @ mf.mol.intor('int1e_r', comp=3) @ mf.mo_coeff[:, occ:]
    mu = np.sqrt(2.)*(op.reshape(3, -1) @ c[:, :n])
    f = 2./3*e[:n]*np.sum(mu**2, axis=0)
    starts = np.r_[0, np.flatnonzero(np.diff(e[:n]) > 2.e-6)+1]
    delta = _maximum(np.add.reduceat(f-control['strength'], starts))
    error = _maximum(e[:n]-np.array(control['ev'])/native.ri.EV)
    assert delta < 5.e-5 and error < 1.e-6
    return dict(energy=error, strength=delta)


def compare(name, cases, *, gpu=False, adcc=False):
    if name == 'co':
        basis, atom, charge = native.CO
        mf = scf.RHF(gto.M(atom=atom, basis=basis, charge=charge, verbose=0)).run(conv_tol=1.e-13)
        _polish(mf)
    else:
        mf = adc_lanczos.reference(name)
    result = homing.select(mf, (0, 1, 2), gpu=gpu, auxbasis=adc_df.RI)
    eri = adc_df.ao_fit(mf.mol)
    cis, _ = tda(mf, eri, (), False, None)
    delta = _maximum(result.cis_energy-cis)
    assert delta < 1.e-10
    expected = dict(water=((0,), (1,), (2,)), methanal=((0,), (2,), (3,)),
                    co=((0, 1), (2,)), lih=((0,), (1, 2)))
    assert result.matches == expected[name]
    ref = cases[name+('/off_n5' if name == 'methanal' else '/off')]
    row = dict(name=name, cis=result.cis_energy[:5].tolist(), tda=delta,
               energy=result.adc.E.tolist(), matches=result.matches,
               standalone=_standalone(mf, cases[name+'/cis']),
               native_shift=(np.array(ref['ev'][:len(result.adc.E)])/native.ri.EV-result.adc.E).tolist(),
               ranks={k: native.ranks(cases, k) for k in cases
                      if k.startswith(name+'/') and cases[k].get('converged')},
               windows=[dict(attempts=w.attempts, scores=w.scores.tolist(), tail=w.tail.tolist(),
                             lower=w.lower, upper=w.alternative_upper, resolved=w.resolved)
                        for w in result.windows])
    if adcc:
        row.update(adcc=_adcc(mf, eri, result))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--tiny', action='store_true')
    parser.add_argument('--adcc', action='store_true')
    parser.add_argument('--case', choices=['water', 'methanal', 'lih', 'co'])
    args = parser.parse_args()
    if args.tiny:
        for mode, fit in itertools.product(('singlet', 'triplet', 'radical', 'singlet_core',
                                            'triplet_core'), (True, False)):
            print(json.dumps(tiny(mode, fit, gpu=args.gpu)), flush=True)
        return
    if args.adcc:
        import adcc
        adcc.set_n_threads(1)
    cases = native.archive()
    for name in ([args.case] if args.case else ['water', 'methanal', 'lih', 'co']):
        print(json.dumps(compare(name, cases, gpu=args.gpu, adcc=args.adcc)), flush=True)


if __name__ == '__main__':
    main()
