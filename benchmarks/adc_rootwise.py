"""Native, independent adcc, memory and missing-root controls.

python -m benchmarks.adc_rootwise [--gpu] [--adcc] [--memory]
python -m benchmarks.adc_rootwise --case cation [--gpu]
python -m benchmarks.adc_rootwise --ordered
"""
import argparse
import json

import numpy as np

from electrolites import adc_ee

from .adc_lanczos import reference
from .adc_ri_control import external, omega
from .adc_rootwise_orca import archive, matching_ranks

METHODS = ('davidson', 'lanczos')


def _group(name, f):
    if name == 'lih':
        return np.array([f[0], f[1]+f[2]])
    return np.asarray(f)


def _errors(name, result, energy, strength):
    e = float(np.max(abs(result.E-energy)))
    f = float(np.max(abs(_group(name, result.P)-_group(name, strength))))
    if not (e < 1.e-9 and f < 1.e-8):
        raise AssertionError(f'{name} root or strength mismatch {e}, {f}')
    return dict(energy=e, strength=f)


def _report(name, result):
    if not result.rank_check['complete']:
        raise AssertionError('failed spectral ranks')
    return dict(case=name, energy=result.E.tolist(), strengths=_group(name, result.P).tolist(),
                ranks=result.rank_check['observed'].tolist(), windows=result.window_sizes,
                history=result.rootwise_history)


def compare(name, cases, *, methods=METHODS, gpu=False, adcc=False, memory=False):
    from .adc_df import ao_fit

    mf = reference(name)
    n = 5 if name == 'methanal' else 3
    opts = dict(auxbasis='cc-pvdz-ri')
    auto = adc_ee.solve(mf, n, **opts)
    if adcc:
        e, f, blocks = external(mf, ao_fit(mf.mol), nroots=n+2)
        if e[n]-e[n-1] < 1.e-6:
            raise AssertionError('adcc control cuts a multiplet')
    control = cases[name+('/dav_n5' if name == 'methanal' else '/dav')]
    if memory and name == 'water':
        together = adc_ee.solve(mf, n, gpu=gpu, solver='lanczos', **opts)
    for method in methods:
        cfg = adc_ee.Rootwise(method=method, max_cycle=800)
        result = adc_ee.solve(mf, n, gpu=gpu, solver=cfg, **opts)
        if len(result.E) != n:
            raise AssertionError('unexpected multiplet extension')
        row = _report(name, result)
        row.update(method=method, auto=_errors(name, result, auto.E, auto.P),
                   native_shift=(omega(control)-result.E).tolist())
        if name == 'lih':
            row['pi_split'] = float(result.E[2]-result.E[1])
            if abs(row['pi_split']) > 1.e-10:
                raise AssertionError('lost Pi degeneracy')
        if name == 'methanal':
            row['native_ranks'] = {k: matching_ranks(cases, k) for k in cases
                                   if k.startswith('methanal/each_') and cases[k]['converged']}
        if adcc:
            row.update(adcc=_errors(name, result, e[:n], f[:n]), blocks=blocks)
        if memory and name == 'water':
            cfg = adc_ee.Rootwise(method=method, max_memory=3., max_cycle=1200)
            limited = adc_ee.solve(mf, n, gpu=gpu, solver=cfg, **opts)
            info = limited.rootwise_history[-1]
            if not (info['workspace_mb'] <= 3. and info['restarts'] and info['max_space'] < 40):
                raise AssertionError('workspace limit did not trigger a reduced basis')
            row.update(limited=info, simultaneous=together.lanczos_history[-1],
                       limited_delta=_errors(name, limited, result.E, result.P),
                       simultaneous_delta=_errors(name, together, result.E, result.P))
        yield row


def cation(*, methods=METHODS, gpu=False):
    from pyscf import gto, scf

    from electrolites import uadc_count

    from .adc_core_valence import WATER
    from .uadc import native

    mf = scf.UHF(gto.M(atom=WATER, basis='cc-pvdz', spin=1, charge=1, verbose=0))
    mf.run(conv_tol=1.e-13)
    ref, _ = native(mf, 'ee', ((0,), (0,)), nroots=5)
    if not uadc_count.audit(ref)['complete']:
        raise AssertionError('incomplete five-root UHF reference')
    for method in methods:
        cfg = adc_ee.Rootwise(method=method, max_cycle=800)
        result = adc_ee.solve(mf, 4, frozen=1, gpu=gpu, solver=cfg)
        row = _report('cation', result)
        row.update(method=method,
                   refined=_errors('cation', result, ref._adc_es.E[:4], ref._adc_es.P[:4]))
        yield row


def ordered(cases):
    """Extend the independent ordered-product diagnostic to five singlets."""
    from .adc_df import ao_fit, fitted_reference, restricted_reference
    from .adc_ri_control import _ratios, parts, roots

    mf = reference('methanal')
    tensor = ao_fit(mf.mol)
    ref, _ = restricted_reference(fitted_reference(mf, tensor), 'ee', None, nroots=5)
    eris = ref.transform_integrals()
    es = ref._adc_es
    singles = es.get_imds(eris=eris)
    cis, occ, vir, q = parts(mf, eris)
    raw = occ+vir+q
    np.testing.assert_allclose(cis+.5*(raw+raw.T), singles, atol=1.e-10, rtol=0.)
    row = cases['methanal/dav_n5']
    delta = .5*(q-q.T)
    result = dict(case='methanal', energy=es.E.tolist(), shift=(omega(row)-es.E).tolist())
    for name, perturbation in [('ordered', delta), ('transpose', -delta)]:
        e, vec, res, overlap = roots(es, eris, singles+perturbation)
        result[name] = dict(prediction=(e-es.E).tolist(), residual=(omega(row)-e).tolist(),
                            solver=res, min_cosine=overlap, ratios=_ratios(row, es, vec))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--adcc', action='store_true')
    parser.add_argument('--memory', action='store_true')
    parser.add_argument('--ordered', action='store_true')
    parser.add_argument('--case', choices=['water', 'methanal', 'lih', 'cation'])
    parser.add_argument('--method', choices=METHODS)
    args = parser.parse_args()
    if args.ordered:
        if args.adcc or args.gpu or args.case or args.memory or args.method:
            parser.error('--ordered is a separate CPU diagnostic')
        print(json.dumps(ordered(archive()), allow_nan=False))
        return
    methods = [args.method] if args.method else METHODS
    if args.case == 'cation' and (args.adcc or args.memory):
        parser.error('use --adcc and --memory with a neutral water control or the full set')
    if args.adcc:
        import adcc
        adcc.set_n_threads(1)
    cases = archive()
    for name in ([args.case] if args.case else ['water', 'methanal', 'lih', 'cation']):
        if name == 'cation':
            rows = cation(methods=methods, gpu=args.gpu)
        else:
            rows = compare(name, cases, methods=methods, gpu=args.gpu,
                           adcc=args.adcc, memory=args.memory)
        for row in rows:
            print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
