"""Reproduce the two-root symmetry omission with explicit physical EE matrices.

The two-guess PySCF result is a diagnostic. The exact matrix spectra are
the acceptance criteria, irrespective of future changes in PySCF guesses.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pyscf
from pyscf import gto, lib, scf
from pyscf.cc import dfccsd, eom_rccsd
from scipy.linalg import eig

from electrolites import bt_eom as bt, local_eom as le
from electrolites import local_eom_pair as pair, local_ee_pair as ee
from electrolites.dlpno.reference_cpu import CPUDLPNO


DATA = Path(__file__).parent / 'data' / 'local_ee_pair_roots.json'
ATOM = 'O 0 0 0; H 0 -.757 .587; H 0 .757 .587'


def physical(eom, triplet, imds):
    """Project out redundant triplet diagonals and form every matrix column."""
    n = eom.vector_size()
    indices = np.arange(n)
    if triplet:
        ov = eom.nocc*(eom.nmo-eom.nocc)
        i = np.arange(ov)
        indices = np.delete(indices, n-ov*(ov+1)//2+i*(i+3)//2)
    a = np.empty((len(indices), len(indices)))
    for j, k in enumerate(indices):
        x = np.zeros(n)
        x[k] = 1.
        a[:, j] = eom.matvec(x, imds)[indices]
    return a, indices


def exact(eom, triplet, imds):
    a, indices = physical(eom, triplet, imds)
    w, c = eig(a)
    idx = np.argsort(w.real, kind='stable')[:6]
    if np.max(abs(w[idx].imag)) > 1e-10:
        raise RuntimeError('non-real EE spectrum')
    w, c = w[idx].real, c[:, idx].real
    err = np.linalg.norm(a @ c-c*w, axis=0)
    return w, c, err, indices


def _case(cc, ref, expanded, triplet):
    eom = (eom_rccsd.EOMEETriplet if triplet else eom_rccsd.EOMEESinglet)(cc)
    eom.conv_tol = 1e-13
    h = eom.make_imds()
    w, c, err, indices = exact(eom, triplet, h)
    p = ee.Problem(ref, triplet=triplet, mode='projected')
    space = p.full_space()
    rows = dict(size=len(indices), matrix=w.tolist(), residual=err.tolist())
    diag = eom_rccsd.eeccsd_diag(eom, h)[int(triplet)][indices]
    guess = np.argsort(diag)[:4]
    rows.update(low_diagonal=guess.tolist(), values=diag[guess].tolist(),
                largest_components=np.argmax(abs(c), axis=0).tolist(),
                max_two_guess_overlap=np.max(abs(c[guess[:2]]), axis=0).tolist())
    for n in (2, 3, 6):
        energy, x = eom.kernel(n, imds=h)
        y = np.array([eom.matvec(z, h) for z in x])
        native = p.solve(space, n, tol=1e-9, left=True)
        old = bt.kernel(expanded, n, triplet=triplet)
        for z in (native.energies, old.energies):
            np.testing.assert_allclose(z, w[:n], atol=1e-7, rtol=0.)
        rows[str(n)] = dict(pyscf=energy.tolist(), bt=old.energies.tolist(),
                            pair=native.energies.tolist(),
                            pyscf_residual=np.linalg.norm(y-energy[:, None]*x, axis=1).tolist())
        print(triplet, n, 'exact', w[:n], 'pyscf', energy, 'pair', native.energies, flush=True)
    if not triplet:
        # Isolate the previous F06 trial policy on the identical fixed T.
        old = eom_rccsd.EOMEESinglet(expanded.cc)
        h = old.make_imds()
        diag = eom_rccsd.eeccsd_diag(old, h)[0]
        action = old.gen_matvec(h, diag)[0]
        w0, x = le._davidson(action, None, diag, 2, 1e-8, 100, 30, cc.max_memory)
        y = np.asarray(action(x))
        rows['two_guess_bt'] = dict(energies=w0.tolist(),
                                     residual=np.linalg.norm(y-w0[:, None]*x, axis=1).tolist())
    return rows


def run():
    mf = scf.RHF(gto.M(atom=ATOM, basis='6-31g', verbose=0)).run(conv_tol=1e-13)
    cc = dfccsd.DFCCSD(mf, frozen=1)
    cc.with_df.auxbasis = 'def2-svp-ri'
    cc.run(conv_tol=1e-12, conv_tol_normt=1e-10)
    if not mf.converged or not cc.converged:
        raise RuntimeError('RHF or canonical CCSD failed')
    x = mf.mo_coeff[:, 1:5]
    s = CPUDLPNO(mf, c_lmo=x @ le.boys(mf.mol, x), triples=None, auxbasis='def2-svp-ri',
                 ORCA_COMPAT=True, T_CUT_DO=0., T_CUT_MKN=0., T_CUT_DO_IJ=0.,
                 T_CUT_DO_UV=0., T_CUT_DO_PRE=0., T_CUT_PAIRS=0., T_CUT_PNO=0., F_CUT=0.,
                 T_CUT_CLMO=0., T_CUT_CPAO=0., E_CONVERGENCE=1e-11, R_CONVERGENCE=1e-10)
    s.kernel()
    ref, expanded = pair.from_dlpno(s), le.back_transform(s)
    return dict(pyscf=pyscf.__version__, threads=lib.num_threads(), atom=ATOM,
                basis='6-31g', aux='def2-svp-ri', frozen=1,
                S=_case(cc, ref, expanded, False), T=_case(cc, ref, expanded, True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    data = run()
    if args.out:
        args.out.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    else:
        previous = json.loads(DATA.read_text())
        for spin in ('S', 'T'):
            np.testing.assert_allclose(data[spin]['matrix'], previous[spin]['matrix'],
                                       atol=1e-8, rtol=0.)
