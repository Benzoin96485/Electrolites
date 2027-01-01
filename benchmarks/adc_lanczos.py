"""Compare Lanczos with auto, independent adcc and native ORCA 7 controls.

python -m benchmarks.adc_lanczos [--adcc] [--memory] [--gpu]
python -m benchmarks.adc_lanczos --cation [--gpu]
"""
import argparse
import json

import numpy as np

from .adc_lanczos_orca import SYSTEMS, archive
from .adc_ri_control import external, omega


def reference(name):
    from pyscf import gto, scf

    from .triplet_grad import _polish

    basis, atoms, charge = SYSTEMS[name]
    if name == 'lih':
        li = gto.basis.load(basis, 'Li')
        if li[-1][0] != 2 or len(li[-1]) != 2:
            raise ValueError('unexpected Li d shell')
        li[-1][1][0] = .1239
        basis = {'H': basis, 'Li': li}
    mf = scf.RHF(gto.M(atom=atoms, basis=basis, charge=charge, verbose=0))
    mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-7)
    if not mf.converged:
        raise RuntimeError('SCF did not converge')
    _polish(mf)
    return mf


def check(name, rows, *, gpu=False, adcc=False, memory=False):
    from electrolites import adc_ee

    from .adc_df import ao_fit

    def group(f):
        # The two perpendicular Pi states may undergo an arbitrary rotation.
        if name == 'lih':
            return np.array([f[0], f[1]+f[2]])
        return np.asarray(f)

    def maximum(x):
        return float(np.max(np.abs(x)))

    aux = 'cc-pvdz-ri'
    mf = reference(name)
    baseline = adc_ee.solve(mf, 3, auxbasis=aux)
    controls = adc_ee.Lanczos(max_space=100, max_cycle=500)
    result = adc_ee.solve(mf, 3, auxbasis=aux, gpu=gpu, solver=controls)
    if not result.rank_check['complete'] or len(result.E) != 3:
        raise AssertionError('incomplete Lanczos window')
    if name == 'lih' and abs(result.E[1]-result.E[2]) > 1.e-10:
        raise AssertionError('expected LiH degeneracy')
    f = group(result.P)
    row = dict(case=name, info=result.lanczos_history, energy=result.E.tolist(),
               grouped_strength=f.tolist(), auto_energy=maximum(result.E-baseline.E),
               auto_strength=maximum(f-group(baseline.P)))
    if adcc:
        e, p, blocks = external(mf, ao_fit(mf.mol, aux), nroots=5)
        if e[3]-e[2] < 1.e-6:
            raise AssertionError('adcc window cuts a multiplet')
        row.update(adcc_energy=maximum(e[:3]-result.E), adcc_strength=maximum(group(p[:3])-f),
                   adcc_blocks=blocks)
    native, davidson = rows[name+'/lanczos'], rows[name+'/davidson']
    row.update(reference=mf.e_tot-native['reference'], mp2=result.e_corr-native['correlation'],
               native_energy=(omega(native)-result.E).tolist(),
               native_solver=maximum(omega(native)-omega(davidson)),
               native_right=(group(native['right'])-f).tolist(),
               native_left=(group(native['left'])-f).tolist(),
               native_left_right=(group(native['left_right'])-f).tolist())
    if memory and name == 'water':
        small = adc_ee.Lanczos(max_memory=5.75, max_cycle=500)
        other = adc_ee.solve(mf, 3, auxbasis=aux, gpu=gpu, solver=small)
        row.update(limited=other.lanczos_history, limited_energy=maximum(other.E-result.E),
                   limited_strength=maximum(group(other.P)-f))
    return row


def _cation_reference():
    """PySCF four- and five-root windows and their independent spin counts."""
    from pyscf import gto, scf

    from electrolites import uadc_count

    from .adc_core_valence import WATER
    from .uadc import native

    mf = scf.UHF(gto.M(atom=WATER, basis='cc-pvdz', spin=1, charge=1, verbose=0))
    mf.run(conv_tol=1.e-13)
    row = {}
    for nroots in (4, 5):
        ref, sigma = native(mf, 'ee', ((0,), (0,)), nroots)
        es = ref._adc_es
        audit = uadc_count.audit(ref)
        res = max(np.linalg.norm(sigma(v.copy())-e*v) for v, e in zip(es.U.T, es.E))
        row['pyscf_refined_'+str(nroots)] = dict(
            fourth=float(es.E[3]), residual=float(res), ranks=audit['observed'][3].tolist(),
            complete=bool(audit['complete']))
    return mf, es, row


def cation(gpu):
    """Four-root request with a known missing state under coordinate seeding."""
    from electrolites import adc_ee

    mf, es, row = _cation_reference()
    result = adc_ee.solve(mf, 4, frozen=1, gpu=gpu, solver=adc_ee.Lanczos(max_space=72))
    np.testing.assert_allclose(result.E, es.E[:4], atol=1.e-9, rtol=0.)
    np.testing.assert_allclose(result.P, es.P[:4], atol=1.e-8, rtol=0.)
    row.update(energy=result.E.tolist(), info=result.lanczos_history,
               ranks=result.rank_check['observed'].tolist(), attempts=result.window_sizes)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--adcc', action='store_true')
    parser.add_argument('--memory', action='store_true')
    parser.add_argument('--case', choices=SYSTEMS)
    parser.add_argument('--cation', action='store_true')
    args = parser.parse_args()
    if args.cation:
        if args.case or args.adcc or args.memory:
            parser.error('--cation supports only --gpu')
        print(json.dumps(cation(args.gpu), allow_nan=False))
        return
    if args.adcc:
        import adcc
        adcc.set_n_threads(1)
    rows = archive()
    for name in ([args.case] if args.case else SYSTEMS):
        row = check(name, rows, gpu=args.gpu, adcc=args.adcc, memory=args.memory)
        print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
