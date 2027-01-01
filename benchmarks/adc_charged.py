"""Complete spin spectra, particle-hole duals and independently fitted IP/EA controls.

python -m benchmarks.adc_charged --tiny [--gpu]
python -m benchmarks.adc_charged [--gpu] [--solver auto lanczos rootwise]
"""
import argparse
from copy import copy
import json
from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose

from electrolites import adc_charged, radc_count, uadc_count

from . import adc_charged_orca, adc_df, adc_lanczos, radc_cvs, radc_grad, uadc, uadc_cvs, uadc_grad


def _max(x):
    return float(np.max(np.abs(x)))


def _ao(mf, masks, orbitals):
    blocks = mf.mo_coeff if mf.mo_occ.ndim == 2 else (mf.mo_coeff, mf.mo_coeff)
    return np.stack([np.delete(c, list(mask), axis=1) @ x
                     for c, mask, x in zip(blocks, masks, orbitals, strict=True)])


def full(mf, sector, frozen, eri, *, core=None, corr=True, both=True):
    """Explicit spin-orbital IP, including EA as IP in the particle-hole dual."""
    unrestricted = mf.mo_occ.ndim == 2
    masks = frozen if unrestricted else (frozen, frozen)
    model = copy(mf)
    if sector == 'ea':
        model.mo_occ = (1. if unrestricted else 2.)-np.asarray(mf.mo_occ)
        model.mo_energy = -np.asarray(mf.mo_energy)
    occupations = model.mo_occ if unrestricted else (model.mo_occ, model.mo_occ)
    holes = tuple(tuple(np.flatnonzero(occ)) for occ in occupations)
    if unrestricted:
        data = uadc_cvs.spin_orbital(model, core or holes, frozen, ao_eri=eri,
                                     correlate_core=corr, include_double_core=both)
        e, v = np.linalg.eigh(data.matrix)
        x = tuple(t @ v for t in data.transition)
    else:
        # Build S+ explicitly and keep only the highest-weight doublets.
        data = radc_cvs.independent(model, 'ip', core or holes[0], frozen, eri=eri,
                                     correlate_core=corr, include_double_core=both)
        e = data.energy
        x = (data.x.T, data.x.T)
    if sector == 'ea':
        x = tuple(np.roll(z, -len(set(h)-set(mask)), axis=0)
                  for z, h, mask in zip(x, holes, masks, strict=True))
    return SimpleNamespace(energy=e, mp2=data.mp2, dyson=_ao(mf, masks, x))


def errors(mf, actual, exact, *, atol=1.e-8):
    """Check both AO residues and first moments before taking any trace."""
    n = len(actual.E)
    assert actual.rank_check['complete']
    assert all(actual.conv) and np.max(actual.residual) < actual.tol_residual
    assert n == len(exact.energy) or exact.energy[n]-exact.energy[n-1] > 2.e-6
    score = dict(mp2=float(abs(actual.e_corr-exact.mp2)),
                 energy=_max(actual.E-exact.energy[:n]), residue=0., moment=0., pole=0.)
    metric = mf.get_ovlp()
    for group in actual.pole_groups:
        idx = list(group.indices)
        x = exact.dyson[:, :, idx]
        for order, key in enumerate(('residue', 'moment')):
            ref = (x*exact.energy[idx]**order) @ x.swapaxes(1, 2)
            score[key] = max(score[key], _max(group.density(order)-ref))
            trace = float(np.sum(ref*metric.T))
            expected = group.first_moment if order else group.pole_strength
            score['pole'] = max(score['pole'], abs(trace-expected))
    assert_allclose(list(score.values()), 0., atol=atol, rtol=0.)
    return score


def tiny(uhf, sector, fit, *, gpu=False, solver='auto', complete=True):
    """Unrelated HF and correlation fits. Include main and satellite states."""
    if uhf:
        mf = uadc_grad.reference(uadc_grad.radical(), jk=not fit)[0]
        frozen = ((0, 6), (0, 1))
    else:
        mf = radc_grad.reference(radc_grad.water(), jk=not fit)[0]
        frozen = (0, 3)
    eri = adc_df.ao_fit(mf.mol) if fit else mf.mol.intor('int2e')
    exact = full(mf, sector, frozen, eri)
    n = len(exact.energy) if complete else 3
    result = adc_charged.solve(mf, sector, n, frozen=frozen,
                               auxbasis=adc_df.RI if fit else None, gpu=gpu, solver=solver)
    err = errors(mf, result, exact)
    if complete:
        for order in (0, 1):
            x = exact.dyson
            moment = (x*exact.energy**order) @ x.swapaxes(1, 2)
            assert_allclose(sum(g.density(order) for g in result.pole_groups), moment,
                            atol=1.e-8, rtol=0.)
    return dict(uhf=uhf, sector=sector, gpu=gpu, fit=fit, roots=n,
                groups=len(result.pole_groups), **err)


def triplet(sector, *, gpu=False):
    """All CH2 poles, including the ambiguous (3, 4, 3) packed virtual axis."""
    mf = uadc.reference(uadc.CH2, spin=2)
    exact = full(mf, sector, ((), ()), mf.mol.intor('int2e'))
    result = adc_charged.solve(mf, sector, len(exact.energy), gpu=gpu)
    return dict(name='ch2', uhf=True, sector=sector, gpu=gpu, fit=False,
                roots=len(result.E), groups=len(result.pole_groups),
                **errors(mf, result, exact))


def _reference(mf, sector, uhf, frozen, n):
    """Independent PySCF reference on fitted AO integrals, with extra roots."""
    model = adc_df.fitted_reference(mf, adc_df.ao_fit(mf.mol))
    solve = uadc.native if uhf else adc_df.restricted_reference
    ref, _ = solve(model, sector, frozen, nroots=n+2)
    es = ref._adc_es
    counter = uadc_count if uhf else radc_count
    report = counter.audit(ref, nroots=n)
    if not report['complete']:
        raise RuntimeError('PySCF reference lacks a complete prefix')
    masks = frozen if uhf else ((), ())
    x = _ao(mf, masks, es.X if uhf else (es.X, es.X))
    defect = 0.
    for i, j in report['observed']:
        if j-i == 1:
            continue
        assert np.ptp(es.E[i:j]) < 1.e-9
        # The nonsymmetric Davidson control normalizes columns separately.
        # Form the orthogonal projector of each repeated eigenspace.
        u = es.U[:, i:j]
        if uhf:
            gram = u.T @ u
        else:
            p, q = es._nocc, es._nvir
            if sector == 'ea':
                p, q = q, p
            d = u[p:].reshape(q, p, p, j-i)
            metric_d = (2*d-d.swapaxes(1, 2)).reshape(u[p:].shape)
            gram = u[:p].T @ u[:p]+u[p:].T @ metric_d
        defect = max(defect, _max(gram-np.eye(j-i)))
        eig, rotation = np.linalg.eigh(gram)
        assert eig.min() > 1.e-7
        x[:, :, i:j] = x[:, :, i:j] @ (rotation/np.sqrt(eig)) @ rotation.T
    return SimpleNamespace(energy=es.E, mp2=ref.e_corr, dyson=x, gram_defect=defect)


def compare(name, sector, solvers, *, gpu=False):
    uhf = name == 'nh2'
    if uhf:
        mf = uadc.reference(basis='cc-pvdz')
        frozen = ((0,), (0,))
    else:
        mf = adc_lanczos.reference(name)
        frozen = None
    n = 2 if name == 'lih' else 3
    exact = _reference(mf, sector, uhf, frozen, 3 if sector == 'ea' else n)
    if name == 'lih':
        explicit = full(mf, sector, (), adc_df.ao_fit(mf.mol))
    for solver in solvers:
        result = adc_charged.solve(mf, sector, n, frozen=frozen, auxbasis=adc_df.RI,
                                   gpu=gpu, solver=solver)
        row = dict(name=name, sector=sector, gpu=gpu, solver=solver, windows=result.window_sizes,
                   energy=result.E.tolist(), strength=result.P.tolist(), spin=result.spin_channels,
                   residual=float(max(result.residual)), ranks=result.rank_check['observed'].tolist(),
                   errors=errors(mf, result, exact, atol=2.e-8), gram_defect=exact.gram_defect)
        if name == 'lih':
            row['explicit'] = errors(mf, result, explicit)
        if solver != 'auto':
            row['history'] = getattr(result, solver+'_history')
        if not uhf:
            cases = adc_charged_orca.archive()
            key = name+'/'+sector+'_dav'+('_n2' if name == 'lih' and sector == 'ip' else '')
            # The printed precision is useful only for diagnosing dispatch.
            # Every native charged run in this archive terminated abnormally.
            row['failed_rhs'] = {key: cases[key]['printed_rhs']}
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tiny', action='store_true')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--case', choices=('water', 'lih', 'nh2'))
    parser.add_argument('--sector', choices=('ip', 'ea'))
    parser.add_argument('--solver', nargs='+', choices=('auto', 'lanczos', 'rootwise'),
                        default=['auto', 'lanczos', 'rootwise'])
    args = parser.parse_args()
    for sector in ([args.sector] if args.sector else ('ip', 'ea')):
        if args.tiny:
            for uhf in (False, True):
                for fit in (False, True):
                    print(json.dumps(tiny(uhf, sector, fit, gpu=args.gpu)), flush=True)
            print(json.dumps(triplet(sector, gpu=args.gpu)), flush=True)
        else:
            for name in ([args.case] if args.case else ('water', 'lih', 'nh2')):
                for row in compare(name, sector, args.solver, gpu=args.gpu):
                    print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
