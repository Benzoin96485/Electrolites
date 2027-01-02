"""One-electron RI-J electric response from the residual Coulomb functional."""
import argparse
import json

import numpy as np

from .efg_hfc_rij import solve, TightDIIS
from .polar_ri_odd import delta, mp, spectral


def modes(mf, correction):
    """Exact exchange cancels direct J on every one-electron density.

    Diagonalize the response of E = Tr(h D) + (D|delta|D)/2 instead.
    This uses no SCF virtual energies and no response kernel.
    """
    c = mf.mo_coeff[0]
    o, v = c[:, 0], c[:, 1:]
    f = mf.get_hcore() + np.einsum('ijkl,k,l->ij', correction, o, o)
    if abs(v.T @ f @ o).max() > 1.e-9:
        raise RuntimeError('reference is not stationary')
    minus = v.T @ f @ v - np.eye(v.shape[1]) * (o @ f @ o)
    plus = minus + 2*np.einsum('ia,j,ijkl,k,lb->ab', v, o, correction, o, v, optimize=True)
    chol = np.linalg.cholesky(minus)
    sq, x = np.linalg.eigh(chol.T @ plus @ chol)
    r = mf.mol.intor('int1e_r', comp=3)
    rr = mf.mol.intor('int1e_rr', comp=9)[[0, 4, 8, 1, 2, 5]]
    p = mf.mol.intor('int1e_ipovlp', comp=3)
    d = np.einsum('xij,ia,j->xa', np.vstack([r, rr]), v, o) @ chol @ x
    q = np.linalg.solve(chol, np.einsum('xij,ia,j->ax', p, v, o))
    return sq, d, q.T @ x, 2.


def reference(data, freq):
    sq, d, p, factor = data
    t = spectral((sq, d[:3], p, factor), freq)
    w = factor/(sq-(freq**2).real)
    t.update(dipole_quadrupole=(d[:3]*w) @ d[3:].T,
             quadrupole_dipole=(d[3:]*w) @ d[:3].T,
             quadrupole_quadrupole=(d[3:]*w) @ d[3:].T)
    return t


def finite(mf, h=.001):
    """Five-point electric field derivatives of reoptimized dipoles."""
    center = mp.moments(mf)['dipole']
    alpha, beta = [], []
    for direction in np.eye(3):
        d = {}
        for k in (-2, -1, 1, 2):
            obj = mp.with_field(mf, efield=k*h*direction)
            obj.DIIS, obj.conv_tol_grad = TightDIIS, 5.e-13
            obj.kernel(dm0=mf.make_rdm1())
            if not obj.converged:
                raise RuntimeError('finite-field SCF failed')
            d[k] = mp.moments(obj)['dipole'] - center
        alpha.append((8*(d[1]-d[-1]) - d[2]+d[-2]) / (12*h))
        beta.append((16*(d[1]+d[-1]) - d[2]-d[-2]) / (12*h*h))
    return np.array(alpha).T, np.array(beta).T


def check(*, gpu=False, label='uhf1', only=True):
    mf = solve(label, None, None, only=only)
    correction = (delta(mf, 0.) if only and label == 'uhf1'
                  else np.zeros((mf.mol.nao,)*4))
    data = modes(mf, correction)
    if gpu:
        from electrolites import fastdfj, xc_omega  # noqa: F401
        xc_omega.apply()
    if gpu and label == 'core':
        # The GPU backend provides ROHF.HF1e but no UHF.HF1e converter.
        from pyscf import scf
        obj = scf.RHF(mf.mol)
        if only is not None:
            obj = obj.density_fit(auxbasis=mf.with_df.auxbasis, only_dfj=only)
        obj.chkfile = None
        obj.kernel()
        obj = obj.to_gpu()
    else:
        obj = mf.to_gpu() if gpu else mf
    errors = {}
    for w in (0., .1, .12j):
        result = mp.polarizability(obj, w, velocity=True, tol=1.e-11)
        if w == 0.:
            static = result['dipole_dipole']
        for key, target in reference(data, w).items():
            errors[key] = max(errors.get(key, 0.), float(abs(result[key]-target).max()))
    row = dict(gpu=gpu, label=label, only_dfj=only, errors=errors, alpha_yy=float(static[1, 1]))
    if only and label == 'uhf1':
        alpha, beta = finite(mf)
        b = mp.hyperpolarizability(obj, tol=1.e-11)
        row.update(beta_zyy=float(b[2, 1, 1]), field_alpha=float(abs(static-alpha).max()),
                   field_beta=float(abs(b.diagonal(axis1=1, axis2=2)-beta).max()))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    for label, only in [('uhf1', True), ('core', True), ('uhf1', False), ('uhf1', None)]:
        print(json.dumps(check(gpu=args.gpu, label=label, only=only)), flush=True)


if __name__ == '__main__':
    main()
