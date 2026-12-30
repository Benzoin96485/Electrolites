"""Count the singlet ADC(2) roots around nine peroxide lines independently."""
import argparse
import json
from pathlib import Path

import numpy as np
from pyscf.data.nist import HARTREE2EV

from electrolites import radc_count
from . import adc_peroxide as reference


def brackets(roots_ev, margin=1.e-5):
    roots = np.asarray(roots_ev)
    if (roots.ndim != 1 or not len(roots) or not np.isfinite(roots).all()
            or not margin > 0. or not np.all(np.diff(roots) > 2*margin)
            or roots[0]-margin <= 6.08):
        raise ValueError('expected separated candidate roots above 6.08 eV')
    return np.r_[6.08, np.column_stack((roots-margin, roots+margin)).ravel()]


def check(mode='ri', *, cache=None, nroots=1):
    import cupy as cp
    from electrolites.adc_gpu import RADC
    from .adc_ops import conventional_blocks, host_pairs

    if mode not in ('ri', 'direct', 'packed') or not 1 <= nroots <= 9:
        raise ValueError('select ri, direct or packed and one to nine singlets')
    if cache is not None:
        cache.mkdir(exist_ok=True, parents=True)
        cache = cache/'center.npz'
    mf = reference.reference(reference.molecule(reference.CENTER), cache)

    class Packed(RADC):
        def _conventional(self, with_vvvv):
            return conventional_blocks(self, pairs, cp, with_vvvv=with_vvvv)

    if mode == 'packed':
        pairs = cp.asarray(host_pairs(mf))
        adc = Packed(mf)
    else:
        adc = RADC(mf)
        if mode == 'ri':
            adc.density_fit('aug-cc-pvtz-ri')
    adc.conv_tol, adc.tol_residual = 1.e-11, 3.e-8
    adc.max_cycle, adc.max_space = 140, 110
    adc.kernel(nroots=nroots)
    es = adc._adc_es
    if not np.all(es.conv) or not np.all(es.guard_converged):
        raise RuntimeError('unconverged ADC singlets')
    target = 'ri' if mode == 'ri' else 'conventional'
    spectrum = json.loads(reference.DATA.read_text())[target]['spectrum']
    roots = np.asarray(spectrum)[:, 0]
    cuts = brackets(roots)
    report = radc_count.below(adc, cuts/HARTREE2EV, block_size=24)
    np.testing.assert_array_equal(report['count'], np.searchsorted(roots, cuts))
    np.testing.assert_allclose(es.E*HARTREE2EV, roots[:nroots], atol=1.e-7, rtol=0.)
    return dict(mode=mode, energy_ev=es.E*HARTREE2EV, residual=es.residual,
                guards_ev=es.guard_energies*HARTREE2EV, guard_residuals=es.guard_residuals,
                **report)


def lithium_hydride(*, gpu=False):
    """Expose a redundant doubles pole with and without CPU refinement."""
    from pyscf import adc, __version__
    from .adc_df import refine_restricted
    from .adc_ops import determinant_lines
    from .radc_cvs import reference

    mf = reference('Li 0 0 0; H 0 0 1.6', 'sto-3g')
    roots, _ = determinant_lines(mf, nroots=44)
    thresholds = np.array([.80, .815, .825])
    result = dict(version=__version__, determinant=roots, thresholds=thresholds)
    for tight in (False, True):
        a = adc.radc.RADC(mf)
        a.method_type = 'ee'
        a.compute_properties, a.approx_trans_moments, a.if_heri_eris = True, False, True
        if tight:
            a.conv_tol, a.tol_residual, a.max_cycle, a.max_space = 1.e-12, 1.e-9, 150, 64
        *_, eris = a.kernel(nroots=6)
        es = a._adc_es
        sigma, diag = es.gen_matvec(eris=eris)
        n, v = es._nocc, es._nvir
        ns = n*v
        label = 'tight' if tight else 'default'
        for extra in (False, True):
            if extra:
                refine_restricted(a, eris, 6)
            d = es.U[ns:].reshape(n, n, v, v, -1)
            err = np.max(abs(d-d.transpose(1, 0, 3, 2, 4)), axis=(0, 1, 2, 3))
            res = np.linalg.norm(sigma(es.U[:, -1].copy())-es.E[-1]*es.U[:, -1])
            result[label+('_refined' if extra else '')] = dict(
                energies=es.E.copy(), pair_defect=err, last_residual=res,
                last_pole_distance=min(abs(diag[ns:]-es.E[-1])),
                last_transition_norm=np.linalg.norm(es.X[-1]))
        report = radc_count.below(a, thresholds)
        np.testing.assert_array_equal(report['count'], np.searchsorted(roots, thresholds))
        result['counts'] = report['count']
    if gpu:
        from electrolites.adc_gpu import RADC
        device = RADC(mf, compute_properties=True)
        w, u, _, _ = device.kernel(nroots=7)
        np.testing.assert_allclose(w, roots[:7], rtol=0., atol=2.e-10)
        pairs = u[ns:].reshape(n, n, v, v, -1)
        result['gpu'] = dict(energies=w, pair_defect=abs(pairs-pairs.transpose(1, 0, 3, 2, 4)).max())
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['ri', 'direct', 'packed'], default='ri')
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--nroots', type=int, default=1)
    parser.add_argument('--lih', action='store_true', help='LiH redundant-pole test instead of peroxide')
    parser.add_argument('--gpu', action='store_true', help='also run the LiH spin-adapted GPU solve')
    args = vars(parser.parse_args())
    lih, gpu = args.pop('lih'), args.pop('gpu')
    print(json.dumps(lithium_hydride(gpu=gpu) if lih else check(**args), default=lambda a: a.tolist()))
