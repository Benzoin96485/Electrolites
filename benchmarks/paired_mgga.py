"""Closed-shell pair response from real and complex orbital energy differences."""
import numpy as np
from pyscf import dft
from scipy.linalg import eigh

from benchmarks.polar_ri_odd import delta
from electrolites import multipole as mp


def modes(mf, *, dobson, step=.003, velocity=None):
    """Build the even and odd orbital Hessians without any XC derivatives."""
    mol, ni = mf.mol, mf._numint
    omega, alpha, hyb = ni.rsh_and_hybrid_coeff(mf.xc, spin=0)
    assert not omega and np.count_nonzero(mf.mo_occ) == 1 and mol.nelectron == 2
    o, v = mf.mo_coeff[:, 0], mf.mo_coeff[:, 1:]
    h = mf.get_hcore()
    overlap = mf.get_ovlp()
    g = mol.intor('int2e')
    j = k = g
    if getattr(mf, 'with_df', None):
        j = g+delta(mf, 0.)
        if not mf.only_dfj:
            k = j
    jk = 2*j-hyb*k
    ao = dft.numint.eval_ao(mol, mf.grids.coords, deriv=1)
    w = mf.grids.weights

    def energy(c):
        phi = ao @ c
        n = 2*abs(phi[0])**2
        r = phi[0].conj()*phi[1:4]
        grad = 4*r.real
        tau = (abs(phi[1:4])**2).sum(axis=0)
        if dobson:
            tau -= np.divide(2*(r.imag**2).sum(axis=0), n, out=np.zeros_like(n), where=n > 0.)
        rho = np.vstack((n, grad, tau))
        ex = ni.eval_xc_eff(mf.xc, rho, deriv=0, xctype='MGGA', spin=0)[0]
        p = np.outer(c, c.conj()).real
        return 2*np.sum(h*p)+np.einsum('ijkl,ij,kl', jk, p, p)+w @ (n*ex)

    e = energy(o)
    np.testing.assert_allclose(e+mf.energy_nuc(), mf.e_tot, atol=2.e-10, rtol=0.)

    def derivative(direction):
        length = np.sqrt((direction.conj() @ overlap @ direction).real)

        def sample(x):
            return energy(np.cos(length*x)*o+np.sin(length*x)*direction/length)

        def second(t):
            return (sample(t)-2*e+sample(-t))/(4*t*t)

        return (4*second(step/2)-second(step))/3

    def matrix(phase):
        mat = np.diag([derivative(phase*c) for c in v.T])
        for i in range(len(mat)):
            for j in range(i):
                r = derivative(phase*(v[:, i]+v[:, j]))
                mat[i, j] = mat[j, i] = .5*(r-mat[i, i]-mat[j, j])
        return mat

    even, odd = matrix(1.), matrix(1j)
    chol = np.linalg.cholesky(odd)
    sq, vectors = eigh(chol.T @ even @ chol)
    length = v.T @ mp._operators(mol, np.zeros(3)) @ o
    if velocity is None:
        velocity = mol.intor('int1e_ipovlp')
    p = v.T @ velocity @ o
    return (sq, length @ chol @ vectors, np.linalg.solve(chol, p.T).T @ vectors, 4), even, odd


def right_limit(mf, *, step=.0015):
    """Range of canonical current curvatures at adjacent LibXC input values."""
    odd = [modes(mf, dobson=flag, step=step)[2] for flag in (False, True)]
    expected = odd[0]-odd[1]
    ao = dft.numint.eval_ao(mf.mol, mf.grids.coords, deriv=1)
    phi = ao @ mf.mo_coeff
    o = phi[:, :, 0]
    j = o[0, :, None]*phi[1:, :, 1:]-o[1:, :, None]*phi[0, :, 1:]
    rho = np.vstack((2*o[0]**2, 4*o[0]*o[1:], (o[1:]**2).sum(axis=0)))
    errors = {}
    for k in (0, 1, 2, 4, 8, 16, 32, 128, 65536):
        r = rho.copy()
        r[4] *= 1+k*np.finfo(float).eps
        v = mf._numint.eval_xc_eff(mf.xc, r, deriv=1, xctype='MGGA', spin=0)[1].reshape(5, -1)
        ratio = np.divide(v[4], r[0], out=np.zeros_like(v[4]), where=r[0] > 0.)
        current = np.einsum('xgi,g,xgj->ij', j, mf.grids.weights*ratio, j)
        errors[k] = float(abs(current-expected).max())
    return errors
