"""UMP2 force constants from displaced PySCF energies and independent gradients."""
import argparse
from unittest.mock import patch
import numpy as np
from pyscf import gto, mp, scf
from pyscf.scf import ucphf

from benchmarks import dlpno_ump2_second as field
from benchmarks.dlpno_ump2_nuclear import DISPLACEMENT
from electrolites import dlpno_field, mp2_hessian
from electrolites.dlpno_ump2 import tighten


def reference(basis='sto-3g'):
    mol = gto.M(atom=field.RADICAL, spin=1, basis=basis, verbose=0)
    return tighten(scf.UHF(mol).run(conv_tol=1.e-12), tol=1.e-12)


def conventional(*, basis='sto-3g', frozen=1, step=.001, backend='numpy', scaled=False):
    """Re-solve UHF and conventional UMP2 for two signs of the field."""
    v, f = DISPLACEMENT, field.PROBE
    mf = reference(basis)
    co, cs = (1.2, 1/3) if scaled else (1., 1.)
    z = mp2_hessian.directional(mf, [v, 0*v], fields=[0*f, f], frozen=frozen,
                                c_os=co, c_ss=cs, backend=backend)

    def energy(t, sign):
        if t == 0:
            m = mf
        else:
            mol = mf.mol.copy().set_geom_(mf.mol.atom_coords()+t*v, unit='Bohr')
            m = scf.UHF(mol)
            h = m.get_hcore()+np.einsum('x,xij->ij', t*sign*f, mol.intor_symmetric('int1e_r', comp=3))
            m.get_hcore = lambda *args: h
            m.set(conv_tol=1.e-12, max_cycle=200).kernel(mf.make_rdm1())
            tighten(m, tol=1.e-12)
        u = mp.UMP2(m, frozen=frozen).run()
        hf = m.e_tot - t*sign*m.mol.atom_charges() @ m.mol.atom_coords() @ f
        return np.array([hf, co*u.e_corr_os, cs*u.e_corr_ss])

    g, h = z['gradients'], z['components']
    zero = energy(0, 1)
    values = []
    for sign in (1, -1):
        p, m, q, r = [energy(k*step, sign) for k in (1, -1, 2, -2)]
        slope = (8*(p-m)-q+r)/(12*step)
        curvature = (16*(p+m)-30*zero-q-r)/(12*step**2)
        vector = np.array([1., sign])
        dg = slope-np.array([g['reference'], g['ab'], g['aa']+g['bb']]) @ vector
        dh = curvature-np.array([vector @ a @ vector for a in
                                 (h['reference'], h['ab'], h['aa']+h['bb'])])
        values.append([abs(dg).max(), abs(dh[0]), abs(dh[1:]).max()])
    error = np.array(values).max(axis=0)
    print('PySCF energy', basis, backend, frozen, scaled, z['e_corr']-sum(zero[1:]),
          'slope, reference, correlation', error, flush=True)
    return error, abs(z['e_corr']-sum(zero[1:]))


def gradients(basis='sto-3g', step=.001):
    """Compare PySCF default and dense solutions of the same adjoint equations."""
    mf = reference(basis)
    v = DISPLACEMENT
    z = mp2_hessian.directional(mf, v, frozen=1)
    solver = ucphf.solve
    errors = []

    def dense(vind, energies, occ, h1, **kw):
        default, _ = solver(vind, energies, occ, h1, **kw)
        gap = [e[w == 0, None]-e[w > 0] for e, w in zip(energies, occ)]
        gap = np.concatenate([x.ravel() for x in gap])
        a = np.diag(gap)+np.column_stack([vind(row[None, :]).ravel() for row in np.eye(len(gap))])
        rhs = -np.concatenate([x.ravel() for x in h1])
        x = np.linalg.solve(a, rhs)
        y = np.concatenate([t.ravel() for t in default])
        errors.append((np.max(abs(a @ y-rhs)), np.max(abs(a @ x-rhs))))
        return (x[:h1[0].size].reshape(h1[0].shape), x[h1[0].size:].reshape(h1[1].shape)), None

    def value(t):
        if not t:
            m = mf
        else:
            mol = mf.mol.copy().set_geom_(mf.mol.atom_coords()+t*v, unit='Bohr')
            m = scf.UHF(mol)
            m.set(conv_tol=1.e-12).kernel(mf.make_rdm1())
            tighten(m, tol=1.e-12)
        u = mp.UMP2(m, frozen=1).run()
        return np.sum(v*u.nuc_grad_method().kernel())

    old = value(0.)
    with patch.object(ucphf, 'solve', dense):
        new = value(0.)
        p, m, q, r = [value(k*step) for k in (1, -1, 2, -2)]
    err = np.abs([old-z['gradient'][0], new-z['gradient'][0],
                  (8*(p-m)-q+r)/(12*step)-z['hessian'][0, 0]])
    print(basis, 'UCPHF residuals', errors[0], 'projected errors', err, flush=True)
    return err


def full(fit, backend='numpy'):
    """Compare all local pair equations without cuts with canonical spin tensors."""
    m = field.solve(fit=fit, full=True, scaled=True)
    v = np.array([DISPLACEMENT, DISPLACEMENT*0])
    f = np.array([field.PROBE*0, field.PROBE])
    a = mp2_hessian.directional(m.mf, v, fields=f, frozen=1, auxbasis=field.AUX,
                                c_os=m.c_os, c_ss=m.c_ss, backend=backend)
    b = dlpno_field.nuclear_hessian(m, v, fields=f)
    err = [abs(a['e_corr']-m.e_corr), np.max(abs(a['gradient']-b.gradient)),
           np.max(abs(a['hessian']-b.total))]
    for spin in ('aa', 'ab', 'bb'):
        ref = sum(h for k, h in b.components.items() if k.startswith(spin))
        err.append(np.max(abs(a['components'][spin]-ref)))
    print('local limit', fit, backend, np.array(err), flush=True)
    return max(err)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', default='numpy', choices=('numpy', 'cupy'))
    opt = parser.parse_args()
    for basis in ('sto-3g', '6-31g'):
        conventional(basis=basis, backend=opt.backend)
        conventional(basis=basis, backend=opt.backend, frozen=0, scaled=True)
        gradients(basis)
    for fit in (None, 'J', 'JK'):
        full(fit, opt.backend)
