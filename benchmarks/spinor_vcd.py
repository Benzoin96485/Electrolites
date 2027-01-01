"""Four independent SCFs around a nuclear displacement / field rectangle.

Taylor-expanded f-shell field determinants are solved in the full
primitive four-index representation. Their cross overlaps are evaluated
with the exact Gaussian phase. Neither step uses response integrals.
"""
import argparse
import json

import numpy as np
from scipy.linalg import block_diag

from electrolites import spinor_vcd as vcd, x2c_spinor as sp
from .spinor_doublet import _dots
from .spinor_london_finite import _reference, system


def _cross(left, right, b, center, gauge, balance):
    """Primitive Gaussian moments for a zero-field bra and a magnetic ket."""
    large = np.empty((left.nao, right.nao), dtype=complex)
    small = np.empty((2, left.nao, 2, right.nao), dtype=complex)
    sigma = _dots(np.eye(3))
    for i, x in enumerate(left.atom_coords()):
        p = left.bas_exp(i)[0]
        for j, y in enumerate(right.atom_coords()):
            q = right.bas_exp(j)[0]
            r = y-center
            wave = .5*np.cross(b, r) if gauge == 'london' else np.zeros(3)
            k = p+q
            mu = (p*x+q*y)/k
            phase = -.25*(wave @ wave)/k-1j*(wave @ (mu-y))
            norm = (2*np.sqrt(p*q)/k)**1.5
            val = norm*np.exp(-p*q*np.sum((x-y)**2)/k+phase)
            large[i, j] = val
            # Gaussian expectation of two linear factors. Separate the
            # product at the complex mean and the diagonal covariance.
            m = mu-.5j*wave/k
            grad = 2j*q*np.eye(3)
            offset = np.zeros(3)
            if balance == 'rmb':
                grad += .5*np.cross(b, np.eye(3))
                offset = .5*np.cross(b, r)-wave
            a = _dots(m-x) @ _dots((m-y) @ grad+offset)
            a += (sigma @ _dots(grad)).sum(axis=0)/(2*k)
            small[:, i, :, j] = (-2j*p)*val*a
    return block_diag(np.kron(np.eye(2), large), small.reshape(2*left.nao, -1))


def _occupied(d, n, rng):
    # Any nonsingular occupied basis gives the same phase ratio. Draw
    # unrelated complex gauges for every corner's two end points.
    a = rng.normal(size=(2, n, n))
    u = np.linalg.qr(a[0]+1j*a[1])[0]
    return np.linalg.eigh(d)[1][:, -n:] @ u


def check(label='HHeH', *, gauge='london', balance='rmb', speed=12., step=.004,
          gpu=False, seed=521):
    mol = system(label)
    state = sp.solve(mol, light_speed=speed, conv_tol=1.e-13, conv_tol_grad=1.e-10, gpu=gpu)
    origin = [.23, -.1, .42] if gauge == 'common' else None
    result = vcd.tensors(state, gauge=gauge, balance=balance, origin=origin)
    center = result['center']
    rng = np.random.default_rng(seed)
    displacement = rng.normal(size=(mol.natm, 3))
    displacement /= np.linalg.norm(displacement)
    b = rng.normal(size=3)
    b /= np.linalg.norm(b)
    # Compare just the electronic overlap in the actual field gauge.
    z, x = mol.atom_charges(), mol.atom_coords()
    total = np.einsum('axb,ax->b', result['aat'], displacement)
    dipole = np.einsum('axb,ax->b', result['apt'], displacement)
    nuclear = .25*(z @ np.cross(x-center, displacement))
    analytic = (total-.25*np.cross(center, dipole)-nuclear) @ b

    def driver(m):
        return _reference(m, speed, gauge, balance, center, 4.7, np.zeros(3))

    magnetic = driver(mol)

    def loop(h):
        kets, det = [], []
        for field in (h*b, -h*b):
            d = magnetic(field)[2]
            kets.append((field, _occupied(d, mol.nelectron, rng)))
        for sign in (1, -1):
            left = mol.set_geom_(x+sign*h*displacement, unit='Bohr', inplace=False)
            d = driver(left)(np.zeros(3))[2]
            bra = _occupied(d, mol.nelectron, rng).conj().T
            for field, ket in kets:
                s = _cross(left, mol, field, center, gauge, balance)
                det.append(np.linalg.det(bra @ s @ ket))
        return np.angle(det[0]*det[3]/(det[1]*det[2]))/(4*h*h)

    coarse, fine = loop(step), loop(.5*step)
    finite = (4*fine-coarse)/3
    return dict(label=label, speed=speed, gauge=gauge, balance=balance,
                backend=result['backend'], analytic=analytic, coarse=coarse,
                fine=fine, extrapolated=finite, error=abs(analytic-finite),
                projection=result['projection_error'])


def peroxide(*, gpu=False, mirror=False):
    """Finite-basis parity control at physical c. Geometry in angstrom."""
    from pyscf import gto, scf
    from electrolites import vibrations

    mol = gto.M(atom='O 0 0 0; O 0 0 1.45; H .97 0 -.1; H -.29 .91 1.56',
                basis='sto-3g', verbose=0)
    if mirror:
        mol.set_geom_(-mol.atom_coords(), unit='Bohr')
    state = sp.solve(mol, gpu=gpu, conv_tol=1.e-13, conv_tol_grad=1.e-10)
    data = state.vcd()
    mf = scf.RHF(mol).run(conv_tol=1.e-13, conv_tol_grad=1.e-9, max_cycle=150)
    if not mf.converged:
        start = mf.make_rdm1()
        mf = mf.newton().run(start, conv_tol=1.e-13, conv_tol_grad=1.e-9).undo_soscf()
    ref = vibrations.vcd(mf)
    return dict(backend=data['backend'], mirror=mirror, energy=state.e_tot,
                frequencies=data['all_frequencies'].tolist(),
                scalar_frequencies=ref['all_frequencies'].tolist(),
                strengths=data['rotatory_strength'].tolist(),
                scalar_strengths=ref['rotatory_strength'].tolist(),
                ir_intensity=data['ir_intensity'].tolist(),
                projection=data['projection_error'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--speed', type=float, default=12.)
    p.add_argument('--peroxide', action='store_true')
    args = p.parse_args()
    if args.peroxide:
        for mirror in (False, True):
            print(json.dumps(peroxide(gpu=args.gpu, mirror=mirror)))
        raise SystemExit
    for label in ('HeH', 'HHeH'):
        for gauge in ('london', 'common'):
            for balance in ('rmb', 'rkb'):
                print(json.dumps(check(label, gauge=gauge, balance=balance,
                                       speed=args.speed, gpu=args.gpu)))
