"""Stationary RKB derivatives with the full Pauli structure of the Coulomb ERIs."""
import numpy as np
from pyscf.grad.rhf import grad_nuc

from ._population import host
from ._sf_dhf import adjoint, blocks
from ._spinor_eri import matrix
from ._x2c_gradient import _tiles, centers, core_derivatives
from .x2c_mean_field import Gradient


def _derivatives(system):
    mol, xp, n = system.mol, system.xp, system.n
    scalar = core_derivatives(system)
    extra = None
    if np.any(system.qfield):
        from ._spinor_qfield import first
        extra = first(system)
    z1 = mol.intor('int1e_ipspnucsp').reshape(3, 4, n, n)[:, :3]
    if np.any(system.field):
        # d/dx on the bra of F cross <grad i|j>.
        aa = mol.intor('int1e_ipipovlp', comp=9).reshape(3, 3, n, n)
        z1 += np.cross(system.field[None, :], aa, axis=1)
    ao = mol.aoslice_by_atom()[:, 2:]
    eye = xp.eye(2)
    zero = xp.zeros((2*n, 2*n))

    def one(ia):
        sl = slice(*ao[ia])
        # A point nucleus must not inherit an ambient Gaussian probe width.
        with mol.with_rinv_zeta(0.):
            ds, dt, dv, dw = scalar(ia)
            with mol.with_rinv_at_nucleus(ia):
                z = mol.intor('int1e_ipsprinvsp').reshape(3, 4, n, n)[:, :3]
        z *= -float(mol.atom_charge(ia))
        z[:, :, sl] -= z1[:, :, sl]
        z = z-z.swapaxes(-1, -2)
        c = system.c
        field = None if extra is None else extra(ia)
        for i in range(3):
            def repeat(a):
                return xp.kron(eye, xp.asarray(a[i]))
            t2 = 2*repeat(dt)
            metric = blocks(repeat(ds), zero, t2)
            w = repeat(dw)+matrix(system.q[1:], xp.asarray(z[i]))
            h = blocks(repeat(dv), c*t2, w-2.*c*c*t2)
            yield h if field is None else h+field[i], metric
    return one


def _interaction(state, atoms):
    """Differentiate the first bra and include the other three slots by symmetry."""
    system, d = state._system, state.rkb_density
    mol, xp, n, m = system.mol, system.xp, system.n, system.m
    comp = (slice(0, m), slice(m, 2*m))
    # libcint orders vector x,y,z followed by the scalar. Two-electron
    # components run with the first electron changing fastest.
    q = (system.q[:1], system.q[[1, 2, 3, 0]])

    def density(u, v):
        return d[comp[u], comp[v]].reshape(2, n, 2, n).transpose(1, 3, 0, 2)

    charge = [xp.einsum('aij,lkji->akl', q[u], density(u, u)) for u in range(2)]
    out = xp.zeros((len(atoms), 3))
    reserve = state.workspace_mb*1.e6
    for u, v, label in ((0, 0, 'int2e_ip1'), (0, 1, 'int2e_ip1spsp2'),
                        (1, 0, 'int2e_ipspsp1'), (1, 1, 'int2e_ipspsp1spsp2')):
        qa, qb = q[u], q[v]
        a, b = len(qa), len(qb)
        cross = density(u, v)
        for row, atom in enumerate(atoms):
            # The shared shell iterator budgets in units of triangular
            # pairs. Here the bra derivative has all n*n ket products.
            for si, sj, shells in _tiles(system, atom, 26*a*b, system.max_memory, reserve):
                raw = mol.intor(label, comp=3*a*b, shls_slice=shells)
                g = xp.asarray(raw).reshape(3, b, a, si.stop-si.start, sj.stop-sj.start, n, n)
                del raw
                # Tr[Q_a D_jk Q_b D_il^dagger]. Keep all spin coherences.
                p = xp.einsum('axy,jkyz,bzw->bajkxw', qa, cross[sj], qb, optimize=True)
                pair = xp.einsum('bajkxy,ilxy->baijkl', p, cross[si].conj())
                pair.real[...] -= xp.einsum('aij,bkl->baijkl', charge[u][:, si, sj],
                                             charge[v]).real
                # Each bra and ket enters, with the energy factor one half
                # and a minus from the derivative of a moving orbital.
                out[row] += 2.*xp.einsum('xbaijkl,baijkl->x', g, pair.real)
                del g, p, pair
    return host(out)


def gradient(state, atoms, components, translation):
    system = state._system
    system._check()
    mol, xp = system.mol, system.xp
    atoms = centers(mol, atoms, components)
    d = state.rkb_density
    r = xp.vstack((state.large, state.small))
    y = r @ (state.density @ state.fock @ state.density) @ adjoint(r)
    deriv = _derivatives(system)
    vals = xp.empty((2, len(atoms), 3))
    for row, k in enumerate(atoms):
        for i, (h, s) in enumerate(deriv(k)):
            vals[0, row, i] = xp.sum(h*d.T).real
            vals[1, row, i] = -xp.sum(s*y.T).real
    one, pulay = host(vals)
    if translation and len(atoms) == mol.natm:
        # The Coulomb interaction has no explicit center, including in
        # a homogeneous electric field. Avoid differentiating the largest
        # set of AO primitives. The Pulay and core terms remain untouched.
        weight = np.bincount([mol.bas_atom(i) for i in range(mol.nbas)],
                             [mol.bas_nprim(i)*mol.bas_nctr(i)*(2*mol.bas_angular(i)+1)
                              for i in range(mol.nbas)], minlength=mol.natm)
        idx = atoms.index(int(np.argmax(weight)))
        part = _interaction(state, atoms[:idx]+atoms[idx+1:])
        two = np.insert(part, idx, -part.sum(axis=0), axis=0)
    else:
        two = _interaction(state, atoms)
    pos = mol.atom_coords()[list(atoms)]-system.origin
    field = system.field+pos@system.field_gradient
    nuclear = grad_nuc(mol, list(atoms)) - mol.atom_charges()[list(atoms), None]*field
    result = Gradient(atoms, one, two, pulay, nuclear)
    if not np.isfinite(result.total).all():
        raise ArithmeticError('nonfinite spinor Dirac-Coulomb gradient')
    return result if components else result.total
