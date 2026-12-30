"""Dense CPU RI-MP2 comparisons, documented in docs/M6_COSX_MP2.md.

    python -m benchmarks.cosx_mp2 response --gpu
    python -m benchmarks.cosx_mp2 archive --molecules h2o nh2
"""
import argparse
import json
from pathlib import Path

import numpy as np
from pyscf import df, gto
from pyscf.mp import dfmp2, dfump2

from electrolites.cosx import cosx
from electrolites.cosx_mp2 import cosx_mp2

AUX = 'def2-svp-ri'
J_AUX = 'def2-universal-jfit'


def reference(m, mode, level=1, gpu=False, field=None):
    mf = m.UHF() if m.spin else m.RHF()
    if gpu:
        mf = mf.to_gpu()
    if mode == 'exact':
        mf = mf.density_fit(J_AUX, only_dfj=True)
    else:
        mf = cosx(mf, J_AUX, level=0, final_level=level, tol=1e-13,
                  fit_ovlp=mode, relative_tol=True)
    if field is not None:
        h = mf.get_hcore() + field
        mf.get_hcore = lambda *args: h
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-8
    mf.max_cycle = 150
    mf.kernel()
    if not mf.converged:
        raise RuntimeError('unconverged SCF')
    return mf


def response(gpu):
    if gpu:
        import electrolites
        from gpu4pyscf.mp.dfmp2 import DFMP2
        from gpu4pyscf.mp.dfump2 import DFUMP2
        electrolites.enable('dfmp2_grad')
    for atom, spin in [('O .01 .02 .03; H .8 0 .6; H -.7 .01 .6', 0),
                       ('N 0 0 .14; H 0 .80 -.49; H .05 -.80 -.50', 1)]:
        mol = gto.M(atom=atom, basis='6-31g', spin=spin, verbose=0)
        x = mol.atom_coords()
        mode = 'variational'
        mf = reference(mol, mode)
        for frozen in (0, 1):
            pt = cosx_mp2(mf, AUX, frozen=frozen)
            cpu = (dfump2.DFUMP2 if spin else dfmp2.DFMP2)(
                mf.undo_cosx(), frozen=frozen)
            cpu.with_df = df.DF(mol, AUX)
            cpu.kernel()
            r = dict(spin=spin, frozen=frozen, e=pt.e_tot, e_os=pt.e_os, e_ss=pt.e_ss,
                     pyscf_os=pt.e_os - cpu.e_corr_os, pyscf_ss=pt.e_ss - cpu.e_corr_ss,
                     residual=pt.residual, condition=pt.condition, fd={},
                     translation=np.max(abs(pt.gradient.sum(axis=0))),
                     trace=np.max(abs(np.einsum('sij,ji->s', pt.dm1, mf.get_ovlp())
                                      - mol.nelec)))

            def value(m, field=None):
                ref = reference(m, mode, field=field)
                return cosx_mp2(ref, AUX, frozen=frozen, with_grad=False).e_tot

            if gpu:
                dev = reference(mol, mode, gpu=True)
                mp = (DFUMP2 if spin else DFMP2)(dev, frozen=frozen, auxbasis=AUX)
                mp.kernel()
                r.update(gpu_os=pt.e_os - float(mp.e_corr_os),
                         gpu_ss=pt.e_ss - float(mp.e_corr_ss),
                         gpu_grad=np.max(abs(pt.gradient - mp.Gradients().kernel())))
            for h in (1e-3, 5e-4):
                t = np.zeros_like(x)
                t[0, 2] = h
                slope = (value(mol.set_geom_(x + t, 'Bohr', inplace=False))
                         - value(mol.set_geom_(x - t, 'Bohr', inplace=False))) / (2 * h)
                r['fd'][h] = slope - pt.gradient[0, 2]
            w = mol.intor('int1e_r')[2]
            h = 2e-5
            r['field'] = ((value(mol, h * w) - value(mol, -h * w)) / (2 * h)
                          - np.sum(pt.dm1 * w))
            print(json.dumps(r), flush=True)


def archive(names):
    """Hold RI-J and the correlation fit fixed. Change only the exchange."""
    data = json.loads((Path(__file__).with_name('data') / 'cosx_orca7.json').read_text())
    runs = {(r['mol'], r['ri']): r for r in data['runs']
            if r['method'] == 'RI-MP2' and r['ok']}
    for name in names:
        charge, mult, atom = data['geometry'][name]
        mol = gto.M(atom=atom, charge=charge, spin=mult - 1, basis='def2-svp', verbose=0)
        exact = cosx_mp2(reference(mol, 'exact'), AUX)
        o0 = runs[name, 'RIJONX']
        for level in (2, 3):
            o = runs[name, 'RIJCOSX DEFGRID' + str(level)]
            r = dict(name=name, level=level, exact=exact.e_tot,
                     orca_ref=o0['e'], orca_dE=(o['e'] - o0['e']) * 1e6,
                     orca_dG=max(abs(np.array(o['grad']) - o0['grad'])) * 1e6)
            for mode in ('symmetric', 'variational'):
                pt = cosx_mp2(reference(mol, mode, level), AUX)
                r[mode] = dict(dE=(pt.e_tot - exact.e_tot) * 1e6,
                               dG=abs(pt.gradient - exact.gradient).max() * 1e6)
            print(json.dumps(r), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('mode', choices=('response', 'archive'))
    ap.add_argument('--gpu', action='store_true')
    ap.add_argument('--molecules', nargs='+', default=['h2o', 'nh2'])
    args = ap.parse_args()
    if args.mode == 'response':
        response(args.gpu)
    else:
        archive(args.molecules)
