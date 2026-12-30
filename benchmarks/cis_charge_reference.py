"""Independent response to moving external charges in a fixed molecular basis."""
import numpy as np

from electrolites import _td_response, tda_response
from electrolites._population import host

from .triplet_grad import solve


def classical(mol, probes):
    """Nucleus–probe and distinct probe–probe energies and derivatives."""
    n = 3*len(probes)
    e, g, h = 0., np.zeros(n), np.zeros((n, n))
    charges = np.vstack((probes, np.column_stack((mol.atom_charges(), mol.atom_coords()))))
    for i, (q, *a) in enumerate(probes):
        ix = slice(3*i, 3*i+3)
        for j in range(i+1, len(charges)):
            z, *b = charges[j]
            d = np.subtract(a, b)
            r = np.linalg.norm(d)
            e += q*z/r
            f = -q*z*d/r**3
            k = q*z*(3*np.outer(d, d)/r**2 - np.eye(3))/r**3
            g[ix] += f
            h[ix, ix] += k
            if j < len(probes):
                iy = slice(3*j, 3*j+3)
                g[iy] -= f
                h[iy, iy] += k
                h[ix, iy] -= k
                h[iy, ix] -= k
    return e, g, h


def potential(mol, probes):
    """Bare AO potential, first and second derivatives in probe-major order."""
    n = 3*len(probes)
    v = np.zeros((mol.nao, mol.nao))
    dv = np.empty((n, *v.shape))
    d2v = np.zeros((n, n, *v.shape))
    for i, (q, *r) in enumerate(probes):
        ix = slice(3*i, 3*i+3)
        with mol.with_rinv_origin(r):
            v -= q*mol.intor_symmetric('int1e_rinv')
            a = mol.intor('int1e_iprinv')
            b = mol.intor('int1e_ipiprinv') + mol.intor('int1e_iprinvip')
        dv[ix] = -q*(a + a.swapaxes(-1, -2))
        d2v[ix, ix] = -q*(b + b.swapaxes(-1, -2)).reshape(3, 3, *v.shape)
    return v, dv, d2v


def orbitals(mf, fields):
    """Small direct RHF response from unscreened four-index AO integrals."""
    n = mf.mol.nelectron//2
    c, e = host(mf.mo_coeff), host(mf.mo_energy)
    o, v = c[:, :n], c[:, n:]
    eri = mf.mol.intor('int2e')
    jk = eri - .5*eri.transpose(0, 2, 1, 3)
    dim = n*v.shape[1]
    basis = v @ np.eye(dim).reshape(dim, -1, n) @ o.T
    dm = 2*(basis+basis.swapaxes(1, 2))
    kernel = np.einsum('pqrs,krs->kpq', jk, dm)
    charge = np.diag((e[n:, None]-e[:n]).ravel()) + (v.T @ kernel @ o).reshape(dim, dim).T
    u = np.linalg.solve(charge, -(v.T @ fields @ o).reshape(-1, dim).T).T
    f = fields + np.einsum('xk,kpq->xpq', u, kernel)
    u = u.reshape(-1, v.shape[1], n)
    np.testing.assert_allclose(v.T @ f @ o, -(e[n:, None]-e[:n])*u, rtol=0, atol=1.e-11)
    return u, f


def shift(z, u, vv, oo):
    """Hypothesis for the signed Freq minus total CIS curvature difference."""
    term = vv[:, None] @ u[None] - u[None] @ oo[:, None]
    a = -.25*np.einsum('ai,xyai->xy', z, term)
    return a + a.T


def tangent(mol, o, v, u, vv, oo, gap, omega, x):
    """Independent normalized CIS derivative in a parallel orbital frame."""
    eri = mol.intor('int2e')
    kernel = 2*eri - eri.transpose(0, 2, 1, 3)

    def contract(p):
        return np.einsum('pqrs,...rs->...pq', kernel, p)

    basis = np.eye(x.size).reshape(x.size, *x.shape)
    a = (basis*gap + v.T @ contract(v @ basis @ o.T) @ o).reshape(x.size, -1)
    np.testing.assert_allclose(a @ x.ravel(), omega*x.ravel(), rtol=0, atol=1.e-9)
    # At fixed AOs only the MO transforms and the Fock blocks change.
    o1, v1 = v @ u, -o @ u.swapaxes(1, 2)
    t = contract(v @ x @ o.T)
    p1 = v1 @ x @ o.T + v @ x @ o1.swapaxes(1, 2)
    rhs = (vv @ x - x @ oo + v1.swapaxes(1, 2) @ t @ o + v.T @ t @ o1
           + v.T @ contract(p1) @ o)
    domega = np.einsum('xai,ai->x', rhs, x)
    # The projector lifts the null root by one hartree.
    lhs = a - omega*np.eye(x.size) + np.outer(x, x)
    target = domega[:, None]*x.ravel() - rhs.reshape(len(u), -1)
    dx = np.linalg.solve(lhs, target.T).T
    np.testing.assert_allclose(dx @ x.ravel(), 0., rtol=0, atol=1.e-10)
    return dx.reshape(u.shape), domega


def fingerprint(z, u, vv, oo, gap, omega, x, dx, domega):
    """Trial signed Freq bias, fixed before evaluating the 6-31G systems.

    Real canonical MOs, virtual by occupied, spin-adapted X of norm one.
    gap = epsilon_virtual[:, None] - epsilon_occupied. dx is the normalized
    amplitude tangent in the parallel frame, with no intrablock rotations.
    No observed Hessian enters either term.
    """
    d = (gap-omega)*x
    scale = float(np.sum(d*x))
    if abs(scale) < 1.e-8:
        raise ValueError('small weighted CIS denominator')
    dv, do = vv*np.eye(x.shape[0]), oo*np.eye(x.shape[1])
    off = (vv-dv) @ x - x @ (oo-do)
    c = -(np.einsum('ai,xai->x', d, dx) + .5*np.einsum('ai,xai->x', x, off))/scale
    orbital = shift(z, u, dv, do)
    amplitude = np.outer(c, domega) + np.outer(domega, c)
    return dict(orbital=orbital, amplitude=amplitude, c=c, scale=scale,
                estimate=orbital+amplitude)


def reference(model, *, gpu=False):
    mol = model.molecule()
    charges = model.probes
    e, g, h = classical(mol, charges)
    potential0, fields, h2 = potential(mol, charges)
    td = solve(mol, 'rhf', True, gpu=gpu, perturbation=potential0, polish=True, singlet=True)
    mf = td._scf
    n = mol.nelectron//2
    s, c = host(mf.get_ovlp()), host(mf.mo_coeff)
    o, v = c[:, :n], c[:, n:]
    eps = host(mf.mo_energy)
    gap = eps[n:, None]-eps[:n]
    u, f = orbitals(mf, fields)
    vv, oo = v.T @ f @ v, o.T @ f @ o
    rows = {}
    for state in range(1, min(2, len(td.e))+1):
        a = tda_response.operators(td, fields, state)
        r = _td_response.solve(td, state, tol=1.e-12)
        ground = host(r.ground)
        diff = host(r.difference)
        z = 2*v.T @ s @ diff @ s @ o
        x = np.sqrt(2.)*host(td.xy[state-1][0]).T
        dx, domega = tangent(mol, o, v, u, vv, oo, gap, a['excitation'], x)
        np.testing.assert_allclose(domega, a['excitation_gradient'], rtol=0, atol=1.e-9)
        trial = fingerprint(z, u, vv, oo, gap, a['excitation'], x, dx, domega)
        if state == 1:
            rows[0] = dict(energy=float(mf.e_tot)+e, gradient=a['ground_gradient']+g,
                           hessian=a['ground_hessian']+h+np.einsum('xyij,ij->xy', h2, ground))
        rows[state] = dict(energy=a['energy']+e, gradient=a['gradient']+g,
                           hessian=a['hessian']+h+np.einsum('xyij,ij->xy', h2, ground+diff),
                           prediction=shift(z, u, vv, oo),
                           bare=shift(z, u, v.T @ fields @ v, o.T @ fields @ o),
                           gap=a['separation'], z=z, u=u, f=f, response=a['hessian'],
                           domega=domega, backend=a['backend'], **trial)
    return rows


def reoptimized(model, *, gpu=False):
    """Rebuild SCF/CIS on every displaced probe and compare first-order orbitals."""
    from .cis_charge_control import STEPS, samples
    from .tda_cpcm import overlap

    mol = model.molecule()
    s, n = mol.intor('int1e_ovlp'), mol.nelectron//2
    rows = {1: [], 2: []}
    minimum = 1.
    tangents = []
    for kind, q in samples(model.probes):
        pot, fields, _ = potential(mol, q)
        e, g, _ = classical(mol, q)
        td = solve(mol, 'rhf', True, gpu=gpu, perturbation=pot, polish=True, singlet=True)
        mf = td._scf
        c = host(mf.mo_coeff)
        if kind == 'g0':
            center = td
            o, v = c[:, :n], c[:, n:]
            u, f = orbitals(mf, fields)
        else:
            # Projector and AO Fock derivatives are insensitive to MO phases.
            proj = c[:, :n] @ c[:, :n].T
            fock = (s @ c * host(mf.mo_energy)) @ c.T @ s
            tangents.append((v.T @ s @ proj @ s @ o, fock))
        for i in rows:
            minimum = min(minimum, overlap(center, td, i))
            r = _td_response.solve(td, i, tol=1.e-12)
            gradient = g + np.einsum('xij,ij->x', fields, host(r.ground+r.difference))
            rows[i].append([float(mf.e_tot)+float(td.e[i-1])+e, *gradient])

    def errors(values, target):
        t = np.array(values).reshape(len(STEPS), len(target), 2, *target.shape[1:])
        a, b = [(t[i, :, 1]-t[i, :, 0])/(2*h) for i, h in enumerate(STEPS)]
        return [float(abs(x-target).max()) for x in (a, b, (4*b-a)/3)]

    du, df = zip(*tangents)
    return dict(samples=rows, min_overlap=minimum, u_errors=errors(du, u), f_errors=errors(df, f))
