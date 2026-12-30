"""ISR-ADC(2) water ESA versus Širůček et al., DOI 10.1021/acs.jctc.5c00159.s001.

Geometry S1.30 (bohr), S13 (levels) and S32 (B1 -> A2 gap and length f).
Run python -m benchmarks.adc_esa_water on one GPU.
"""
import argparse
import gc
import json
from time import perf_counter

import numpy as np
from pyscf import gto, scf, symm
from pyscf.data.nist import HARTREE2EV

from electrolites import adc_ops
from .adc_ops import conventional_blocks, host_pairs
from .td_esa_water import ATOM, basis as davtz


PUBLISHED = {'AVDZ': (6.967, 8.622, 1.655, .324), 'dAVDZ': (6.943, 8.570, 1.627, .321),
             'AVTZ': (7.181, 8.838, 1.657, .321), 'dAVTZ': (7.173, 8.816, 1.643, .316)}


def basis(name):
    if name == 'dAVTZ':
        return davtz()
    if name == 'dAVDZ':
        # Basis Set Exchange, d-aug-cc-pVDZ v0, additional uncontracted shells.
        diffuse = {'O': [.0206, .0171, .0930], 'H': [.00725, .02730]}
        return {k: gto.basis.load('aug-cc-pvdz', k) + [[ell, [x, 1.]] for ell, x in enumerate(v)]
                for k, v in diffuse.items()}
    return 'aug-cc-pvdz' if name == 'AVDZ' else 'aug-cc-pvtz'


def assigned(es, name):
    mol = gto.M(atom=ATOM, basis=basis(name), unit='Bohr', verbose=0, symmetry='C2v')
    labels = symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, es.mo_coeff, check=False)
    no = es._nocc
    products = labels[:no, None] ^ labels[None, no:]
    kinds = []
    for u in es.U[:products.size].T:
        weights = np.bincount(products.ravel(), u*u)
        if weights.max() < .8 or weights.max() < .9999*weights.sum():
            raise ValueError('root needs explicit symmetry or doubles assignment')
        kinds.append(symm.irrep_id2name('C2v', int(weights.argmax())))
    return kinds


def calculate(name, fit, nroots, *, direct=False):
    import cupy as cp
    from electrolites.adc_gpu import RADC
    mol = gto.M(atom=ATOM, basis=basis(name), unit='Bohr', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-11, conv_tol_grad=1.e-7, max_cycle=100)
    if not mf.converged:
        raise RuntimeError('RHF failed to converge')
    aux = ('aug-cc-pvdz-ri' if name.endswith('DZ') else 'aug-cc-pvtz-ri') if fit else None
    if fit and direct:
        raise ValueError("choose conventional or fitted integrals")
    pairs = None if fit or direct else cp.asarray(host_pairs(mf))
    for core in (1, 0):
        start = perf_counter()
        a = RADC(mf, frozen=core or None, compute_properties=True, approx_trans_moments=False)
        if fit:
            a.density_fit(aux)
        a.conv_tol, a.tol_residual = 1.e-11, 5.e-8
        a.max_cycle, a.max_space = 150, 96
        eris = None if pairs is None else conventional_blocks(a, pairs, cp)
        a.kernel(nroots=nroots, eris=eris)
        es = a._adc_es
        labels = assigned(es, name)
        i, j = labels.index('B1'), labels.index('A2')
        cp.cuda.get_current_stream().synchronize()
        warm = perf_counter()
        x = adc_ops.transient(a, i, indices=(i, j), multipoles=False)
        cp.cuda.get_current_stream().synchronize()
        end = perf_counter()
        values = [es.E[i]*HARTREE2EV, es.E[j]*HARTREE2EV, x['energy_ev'][0], x['f_length'][0]]
        yield dict(basis=name, nao=mol.nao, frozen=core, aux=aux, labels=labels,
                   integrals='fit' if fit else 'direct' if direct else 'packed',
                   values=values, published=PUBLISHED[name], f_velocity=x['f_velocity'][0],
                   delta=(np.asarray(values)-PUBLISHED[name]).tolist(),
                   solve_s=warm-start, transient_s=end-warm)
        del eris, es, a
        gc.collect()  # reclaim parent/EE cycles before the next solve
        cp.get_default_memory_pool().free_all_blocks()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names', nargs='*')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--conventional', action='store_true',
                      help='transform conventional AO integrals on the host, transfer packed pairs')
    mode.add_argument('--direct', action='store_true',
                      help='use direct conventional GPU integrals and the AO exchange ladder')
    parser.add_argument('--nroots', type=int, default=4)
    args = parser.parse_args()
    for name in args.names or PUBLISHED:
        if name not in PUBLISHED:
            parser.error(f'no published ISR-ADC(2) reference for {name}')
        for data in calculate(name, not (args.conventional or args.direct), args.nroots,
                              direct=args.direct):
            print(json.dumps(data, allow_nan=False), flush=True)
