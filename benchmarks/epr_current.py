"""Finite UKS XC energy derivatives for a magnetic field and an odd density."""
import argparse
import json

import numpy as np
from pyscf import dft, gto

from electrolites._london_tau import LondonTau
from .epr_ri import AXIS, NH2


def energies(mf, odd):
    """Grid energy with full complex phases and the spin current of each channel."""
    m = mf.mol
    r, w = mf.grids.coords, mf.grids.weights
    ao = dft.numint.eval_ao(m, r, deriv=1)
    centers = m.atom_coords()[[label[0] for label in m.ao_labels(fmt=None)]]
    phase = -.5j*(np.cross(centers, r[:, None]) @ AXIS)
    vector = .5*np.cross(AXIS, r[:, None]-centers).transpose(2, 0, 1)
    dm0 = mf.make_rdm1()

    def energy(field, shift):
        factor = np.exp(phase*field)
        f = factor*ao[0]
        p = factor*(-1j*ao[1:]+field*vector*ao[0])
        channels = []
        for dm in dm0+1j*shift*odd:
            x, y = f @ dm, p @ dm
            rho = (x*f.conj()).sum(axis=1).real
            product = (x*p.conj()).sum(axis=2)
            kinetic = .5*(y*p.conj()).sum(axis=(0, 2)).real
            kinetic -= .5*(product.real**2).sum(axis=0)/np.maximum(rho, 1.e-30)
            channels.append(np.vstack((rho, 2*product.imag, kinetic)))
        values = np.array(channels)
        exc = mf._numint.eval_xc_eff(mf.xc, values, deriv=0, xctype='MGGA', spin=1)[0]
        return w @ (values[:, 0].sum(0)*exc)
    return energy


def check(xc='tpss', *, method='exact', step=.002):
    m = gto.M(atom=NH2, unit='bohr', basis='sto-3g', verbose=0, spin=1)
    mf = dft.UKS(m, xc=xc)
    mf.grids.atom_grid, mf.grids.prune = (20, 50), None
    if method != 'exact':
        mf = mf.density_fit(auxbasis='weigend', only_dfj=method == 'ri-j')
    mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-8)
    if not mf.converged:
        raise RuntimeError('unconverged UKS')
    # Real antisymmetric coefficient of the imaginary density with one
    # occupied-virtual perturbation in each spin channel.
    x = np.array([np.outer(c[:, n-1], c[:, n]) for c, n in zip(mf.mo_coeff, m.nelec)])
    d = x-x.transpose(0, 2, 1)
    energy = energies(mf, d)

    def differentiate(t):
        # E(b, u) = E(-b, -u) for real zero-field orbitals.
        cross = (energy(t, t)-energy(t, -t))/(2*t*t)
        induced = 2*(energy(0., t)-energy(0., 0.))/(t*t)
        return np.array([cross, induced])

    ref = (4*differentiate(step/2)-differentiate(step))/3
    tau = LondonTau(mf, np)
    source = np.einsum('sxij,sij,x->', tau.fock(), d, AXIS)
    kernel = np.einsum('sij,sij->', d, tau.response(d[:, None])[:, 0])
    return dict(xc=xc, method=method, step=step, source=float(source), kernel=float(kernel),
                source_error=float(abs(source-ref[0])), kernel_error=float(abs(kernel-ref[1])))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--method', choices=('exact', 'ri-j', 'ri-jk'), default='exact')
    cli.add_argument('--xc', default='tpss')
    cli.add_argument('--step', type=float, default=.002)
    print(json.dumps(check(**vars(cli.parse_args())), allow_nan=False))
