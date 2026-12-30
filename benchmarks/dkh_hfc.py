"""Independent RKB derivatives for the one-electron fpFW SOC and NOC terms.

Run python -m benchmarks.dkh_hfc. No production SOC or magnetic integrals
are used in the independent Hamiltonian. All controls use real, contracted
spherical functions and all three spatial components.
"""
import json

import numpy as np
from pyscf import gto, scf
from pyscf.data import nist
from pyscf.dft.LebedevGrid import MakeAngularGrid
from scipy import linalg
from scipy.special import gammainc

from electrolites import dkh_hfc
from electrolites.scalar_rel import scalar_relativistic


def molecule(charge_width=0.):
    mol = gto.M(atom='He .12 0 -.1; H -.4 .8 .5; H 1 -.3 .4', spin=1, charge=3, unit='Bohr',
                verbose=0, basis={'He': [[0, [2.8, .35], [.62, .83]], [1, [.78, 1.]]],
                                  'H': [[0, [1.9, .3], [.41, .8]]]})
    if charge_width:
        mol.set_nuc_mod(0, charge_width)
    return mol


def angular(mol, atom, width):
    """Integrate L/r^3 at a point or Gaussian source in radial coordinates."""
    x, w = np.polynomial.legendre.leggauss(96)
    r = (1+x)*6
    w *= 6
    if width:
        w *= gammainc(1.5, width*r**2)
    grid = MakeAngularGrid(770)
    xyz = mol.atom_coord(atom)+(r[:, None, None]*grid[:, :3]).reshape(-1, 3)
    ao = mol.eval_gto('GTOval_sph_deriv1', xyz)
    # The volume factor cancels the radial singularity in r_vec/r^3.
    grad = ao[1:].reshape(3, len(r), len(grid), -1).transpose(1, 2, 3, 0)
    ang = np.cross(grid[None, :, None, :3], grad, axis=-1)
    weighted = (4*np.pi*w[:, None]*grid[:, 3]).reshape(-1, 1)*ao[0]
    proj = weighted.T @ ang.reshape(-1, mol.nao*3)
    return -1j*proj.reshape(mol.nao, mol.nao, 3).transpose(2, 0, 1)


def effective(mf, width):
    """Generalized free Dirac eigenvectors with an explicit negative-energy sum."""
    helper = mf.with_x2c
    mol, coeff = helper.get_xmol()
    s, t, v, w = map(mol.intor_symmetric, ('int1e_ovlp', 'int1e_kin', 'int1e_nuc', 'int1e_pnucp'))
    c = helper.light_speed
    n, zero = mol.nao, np.zeros_like(t)
    metric = linalg.block_diag(s, t/(2*c*c))
    free = np.block([[zero, t], [t, -t]])
    energies, u = linalg.eigh(free, metric)
    pos, neg = u[:, n:], u[:, :n]
    # The polar factor selects the same large-component gauge, including
    # free-particle degeneracies. There is no diagonalization of T here.
    sqrt_s = linalg.sqrtm(s)
    back = linalg.polar(sqrt_s @ pos[:n])[0].T @ sqrt_s @ coeff
    scalar = linalg.block_diag(v, w/(4*c*c))
    soc = sum(mol.atom_charge(i)*angular(mol, i, mol._env[mol._atm[i, gto.PTR_ZETA]])
              for i in range(mol.natm))
    electric = np.array([linalg.block_diag(zero, z/(2*c*c)) for z in soc])
    magnetic = np.array([np.block([[zero, .5*j], [.5*j, zero]]) for j in angular(mol, 0, width)])

    def hamiltonian(spin, moment, order):
        interaction = scalar + np.einsum('a,aij->ij', spin, electric)
        interaction += np.einsum('a,aij->ij', moment, magnetic)
        h = np.diag(energies[n:])+pos.T @ interaction @ pos
        if order == 2:
            for energy, vec in zip(energies[:n], neg.T):
                coeffs = pos.T @ interaction @ vec
                inverse = 1/(energies[n:]-energy)
                h += .5*np.outer(coeffs, coeffs.conj())*(inverse[:, None]+inverse)
        return back.T @ h @ back

    return hamiltonian, soc


def printed_b5(mf, soc):
    """Insert the B7 definitions in B5, including both energy denominators.

    Evaluate the printed elementwise sums directly. 'half' is the result
    when the same prefactor 1/2 as in the parent A5 is retained.
    """
    mol, coeff = mf.with_x2c.get_xmol()
    c = mf.with_x2c.light_speed
    s, t, v, w = map(mol.intor_symmetric, ('int1e_ovlp', 'int1e_kin', 'int1e_nuc', 'int1e_pnucp'))
    t, u = linalg.eigh(t, s)
    p = np.sqrt(2*t)
    e = np.sqrt(c**4+c*c*p*p)
    a = np.sqrt((e+c*c)/(2*e))
    b = a*c/(e+c*c)
    so = u.T @ soc @ u
    o0 = b[:, None]*(u.T @ w @ u)*(a/p) - a[:, None]*(u.T @ v @ u)*(p*b)
    o1 = 2*b[:, None]*so*(a/p)
    first = 2*b[:, None]*so*b
    diff = np.zeros_like(first)
    for i, ei in enumerate(e):
        for j, ej in enumerate(e):
            scale = (2*e+ei+ej)/((ei+e)*(ej+e))
            diff[:, i, j] = (o1[:, i]*o0[j] - o0[i]*o1[:, j]) @ scale
    back = u.T @ s @ coeff
    return back.T @ (first+diff) @ back, back.T @ (first+.5*diff) @ back


def differences(h, order):
    """Signed differences are exact for this quadratic Hamiltonian."""
    axes, zero = np.eye(3), np.zeros(3)
    z = np.array([.5*(h(a, zero, order)-h(-a, zero, order)) for a in axes])
    j = np.array([.5*(h(zero, a, order)-h(zero, -a, order)) for a in axes])
    cross = np.array([[.25*(h(a, b, order)-h(a, -b, order)-h(-a, b, order)+h(-a, -b, order))
                       for b in axes] for a in axes])
    return z, j, cross


def _curvature(h, order, ovlp):
    """Lowest electronic energy, including orbital relaxation in the large block."""
    s, m = np.array([.51, -.67, .32]), np.array([-.25, -.41, .87])

    def energy(x, y):
        return linalg.eigvalsh(h(x*s, y*m, order), ovlp)[0]

    def mixed(d):
        return (energy(d, d)-energy(d, -d)-energy(-d, d)+energy(-d, -d))/(4*d*d)

    return s, m, (4*mixed(.005)-mixed(.010))/3


def maximum(x):
    return float(abs(x).max())


def check(order, charge_width, width, c=5.7):
    mol = molecule(charge_width)
    mf = scalar_relativistic(scf.UHF(mol), f'dkh{order}', light_speed=c).run()
    op = dkh_hfc.operators(mf.with_x2c, 0, magnetization=width or 'point')
    h, soc = effective(mf, width)
    z, j, cross = differences(h, order)
    printed, half = printed_b5(mf, soc) if order == 2 else (z, z)
    p = dkh_hfc.analyze(mf, [0], g_factors={0: 1.}, magnetization=width or 'point')
    s, m, exact = _curvature(h, order, mf.get_ovlp())
    unit = (nist.ALPHA**2*.5*nist.G_ELECTRON*.5*nist.E_MASS/nist.PROTON_MASS
            * nist.HARTREE2J/nist.PLANCK*1.e-6)
    predicted = s @ (p['A_orb'][0]+p['A_mixed'][0]) @ m/unit
    return dict(order=order, c=c, charge=charge_width, magnetization=width,
                core=maximum(h(np.zeros(3), np.zeros(3), order)-mf.get_hcore()),
                soc=maximum(op['soc']-z), noc=maximum(op['noc']-j),
                mixed=maximum(op['mixed']-cross), mixed_norm=maximum(cross),
                b5_as_printed=maximum(printed-z), b5_half=maximum(half-z),
                curvature_ref=float(exact), curvature_error=float(predicted-exact))


if __name__ == '__main__':
    for order in (1, 2):
        for c in (5.7, 137.0359895):
            for charge, width in ((0., 0.), (3.17, 3.17), (3.17, 1.9), (0., 1.9)):
                print(json.dumps(check(order, charge, width, c)))
