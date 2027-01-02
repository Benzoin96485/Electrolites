"""Local MP2 static response on spin-polarized Kohn-Sham orbitals."""
import argparse

import numpy as np
from pyscf import dft, gto

from benchmarks import dlpno_ump2_second as uhf
from electrolites import mp2_polar
from electrolites.dhdft import PARAMETERS
from electrolites.dlpno_ump2 import DLPNO_UMP2, exact_options, tighten


def complete(case, backend='numpy'):
    """B2PLYP on a closed shell, a radical or a scalar-core reference."""
    xc, os, ss = PARAMETERS['B2PLYP']
    if case == 'sih2':
        mol = gto.M(atom='Si .1 -.1 .2; H .02 .875 1.27; H -.09 -1.24 1.15',
                    basis={'H': '6-31g', 'Si': 'lanl2dz'}, ecp={'Si': 'lanl2dz'}, verbose=0)
    else:
        mol = gto.M(atom=uhf.RADICAL if case == 'nh2' else uhf.RADICAL.replace('N', 'O'),
                    spin=int(case == 'nh2'), basis='6-31g', verbose=0)
    mf = (dft.UKS if mol.spin else dft.RKS)(mol, xc=xc)
    mf.grids.level = 0
    mf.small_rho_cutoff = 0.
    mf.run(conv_tol=1.e-12, direct_scf_tol=1.e-15)
    if mol.spin:
        tighten(mf, tol=1.e-12)
    else:
        from benchmarks.triplet_grad import _polish
        _polish(mf)
    frozen = 0 if case == 'sih2' else 1
    mp = DLPNO_UMP2(mf, c_os=os, c_ss=ss, auxbasis=uhf.AUX, frozen_core=frozen or False,
                    **exact_options(), **uhf.TIGHT)
    mp.kernel()
    ref = mp2_polar.polarizability(mf, frozen=frozen, auxbasis=uhf.AUX, c_os=os, c_ss=ss)
    return float(abs(mp.analytic_polarizability(backend=backend)-ref['polarizability']).max()), \
        float(abs(mp.dipole()-ref['dipole']).max())


def spin_fields(*, xc='pbe0', fit='J', backend='numpy', step=2.e-4):
    """First and mixed derivatives against independent spin-selective AO potentials."""
    mp = uhf.solve(xc=xc, fit=fit, scaled=True, grid=0)
    v = np.einsum('x,xij->ij', uhf.PROBE, mp.mol.intor('int1e_r', comp=3))
    zero = np.zeros_like(v)
    probes = np.array([[v, zero], [zero, v]])
    z = mp.field_hessian(probes, backend=backend)

    def derivative(a):
        return np.einsum('xsij,sij->x', probes, a.make_rdm1())

    def shifted(op):
        mf = mp.mf.copy()
        h = mf.get_hcore()
        energy = mf.energy_elec
        mf.get_hcore = lambda *args: h+op

        def energy_elec(dm=None, h1e=None, vhf=None):
            # UKS normally adds the two spin densities before taking
            # the trace with a common one-electron Hamiltonian.
            if dm is None:
                dm = mf.make_rdm1()
            e, e2 = energy(dm, h, vhf)
            return e+np.sum(dm*op), e2

        mf.energy_elec = energy_elec
        mf.kernel(dm0=mp.mf.make_rdm1())
        if not mf.converged:
            raise RuntimeError('Field SCF failed')
        a = mp.copy_for(tighten(mf, tol=1.e-12))
        a.kernel()
        return derivative(a)

    def slope(v):
        return (8*(shifted(v)-shifted(-v))-shifted(2*v)+shifted(-2*v))/(12*step)

    ref = np.array([slope(step*p) for p in probes])
    return z, np.max(abs(z.gradient-derivative(mp))), np.max(abs(z.total-ref))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend', choices=('numpy', 'cupy'), default='numpy')
    p.add_argument('--scan', action='store_true')
    args = p.parse_args()
    for name in ('nh2', 'water', 'sih2'):
        print(name, complete(name, args.backend))
    print('spin', spin_fields(backend=args.backend)[1:])
    if args.scan:
        for grid in (0, 1):
            u = uhf.solve(xc='r2scan', grid=grid, scaled=True)
            for h in (.001, .0005, .00025, .000125, .0000625):
                _, delta, dip = uhf.check(u, step=h, backend=args.backend)
                print('r2scan', grid, h, delta.max(axis=0), dip)
