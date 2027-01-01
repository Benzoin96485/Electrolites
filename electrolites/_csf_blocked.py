"""Occupied-index CSF response with shell-sliced AO derivatives on host or GPU."""
import numpy as np
from pyscf.grad import rhf

from ._csf_response import Orbitals, _maxabs


def _batches(mol):
    """Keep an atom intact in the outer loop, split large AO ranges at shells."""
    m = mol.nao
    # Aim for at most 16 MiB per component at a time, with a one-shell minimum.
    limit = max(1, min(m//4, (2**21)//m**3))
    loc = mol.ao_loc_nr()
    for first, last in mol.aoslice_by_atom()[:, :2]:
        blocks = []
        while first < last:
            end = first+1
            while end < last and loc[end+1]-loc[first] <= limit:
                end += 1
            blocks.append(((first, end)+(0, mol.nbas)*3, slice(loc[first], loc[end])))
            first = end
        yield blocks


def memory(mol, nd, n, frozen):
    """Conservative additional footprint, MB, beyond the PT amplitudes."""
    m, no = mol.nao, nd+n
    b = max(row.stop-row.start for atom in _batches(mol) for _, row in atom)
    pairs = nd*(m-nd)+n*(m-no)+n*(n-1)//2
    ph = (m-nd)*(no-frozen)
    # AO ip1 (3 components), transform work arrays, the single occupied
    # leg tensor and its rotations, Hessian assembly, and external blocks.
    return 8.e-6*(10*m**3*b+5*m**3*no+14*pairs**2+8*ph**2+32*(n+2)*m**2)


def _first(a, c):
    """Transform just the first index, including rectangular coefficient sets."""
    return (c.T @ a.reshape(c.shape[0], -1)).reshape(c.shape[1], *a.shape[1:])


def _last(a, c):
    return (a.reshape(-1, c.shape[0]) @ c).reshape(*a.shape[:3], c.shape[1])


def _leg(a, c, i):
    return _first(a.swapaxes(0, i), c).swapaxes(0, i)


def _both(a):
    return a+a.swapaxes(-1, -2)


class BlockedOrbitals(Orbitals):
    """Store (pq|ri) only. Every intershell rotation has an occupied leg.

    The exact SCF Hessian and derivative fields use the same reference for
    exact and fitted perturbation energies. The PT block is (ai|bj) with
    a,b active or virtual and i,j active or correlated closed.
    """

    def __init__(self, mf, c, pattern, curvature_tol, frozen, exact):
        self._layout(mf, c, pattern)
        self.no = self.nd+self.n
        self.particle = slice(self.nd, None)
        self.hole = self.xp.asarray(np.r_[self.nd:self.no, frozen:self.nd])
        self.blocks = list(_batches(self.mol))
        self.exact = exact
        self.g = self._integrals(c[:, :self.no])
        self._factor(curvature_tol)

    def _integrals(self, last):
        c, xp = self.c, self.xp
        g = xp.empty((c.shape[1],)*3+(self.no,))
        for atom in self.blocks:
            for bounds, row in atom:
                ao = xp.asarray(self.mol.intor('int2e', shls_slice=bounds))
                t = _last(ao, last)
                g[row] = _leg(_leg(t, c, 2), c, 1)
        return _first(g, c)

    def _axis_error(self, generator):
        # Include the change from unrestricted rotations of the occupied
        # leg without ever constructing the all-virtual integrals.
        h = _both(self.h @ generator)
        d = self._integrals(self.c @ generator[:, :self.no])
        for i in range(3):
            d += _leg(self.g, generator, i)
        return max(_maxabs(h), _maxabs(d))

    def _explicit(self, eris, row, dm):
        """J/K and PT changes on moving just the first AO, then apply symmetry."""
        xp, c = self.xp, self.c
        j = xp.zeros_like(dm)
        k = xp.zeros_like(dm)
        j[:, row] = xp.einsum('ijkl,skl->sij', eris, dm)
        k[:, row] = xp.einsum('ijkl,sjl->sik', eris, dm)
        j = _both(j)+2*xp.einsum('ijkl,sij->skl', eris, dm[:, row])
        k += xp.einsum('ijkl,sil->sjk', eris, dm[:, row])
        k = _both(k)
        dg = None
        if self.exact:
            p, q = c[:, self.particle], c[:, self.hole]
            t = _leg(_last(eris, q), p, 2)
            # Place the moving AO in the first and second slots. The
            # other pair is generated after including orbital motion.
            dg = _first(_leg(t, q, 1), p[row])
            dg += _first(_first(t, q[row]).swapaxes(0, 1), p)
        return j, k, dg

    def _response(self, u, dh, dj, dk):
        """Full derivative including density response and both outer orbitals."""
        xp = self.xp
        j, k = dj.copy(), dk.copy()
        for i, s in enumerate(self.shells[:-1]):
            if s.start == s.stop:
                continue
            # g[p,q,r,i] u[r,i] and g[p,r,q,i] u[r,i].
            j[i] += 2*xp.einsum('pqri,ri->pq', self.g[:, :, :, s], u[:, s])
            k[i] += _both(xp.einsum('prqi,ri->pq', self.g[:, :, :, s], u[:, s]))
        f, heff = self._fields(dh, j, k)
        f += _both(self.fields @ u)
        heff += _both(self.heff @ u)
        return f, heff

    def external(self, dg, u):
        """Exact PT integral derivative after all semicanonical rotations."""
        p, q = self.particle, self.hole
        dg += _first(self.g[:, q, p, :][:, :, :, q], u[:, p])
        dg += _first(self.g[:, p, p, :][:, :, :, q], u[:, q]).swapaxes(0, 1)
        return dg+dg.transpose(2, 3, 0, 1)

    def derivatives(self, mf, atoms):
        mol, c, xp = self.mol, self.c, self.xp
        grad = rhf.Gradients(mf if xp is np else mf.to_cpu())
        hcore = grad.hcore_generator(mol)
        ds = xp.asarray(grad.get_ovlp(mol))
        dnuc = grad.grad_nuc(mol)
        dm = xp.stack([c[:, s] @ c[:, s].T for s in self.shells[:-1]])
        for atom in atoms:
            start, end = mol.aoslice_by_atom()[atom, 2:]
            dh = c.T @ xp.asarray(hcore(atom)) @ c
            dj = xp.zeros((3, *dm.shape))
            dk = xp.zeros_like(dj)
            dg = [None]*3
            for bounds, row in self.blocks[atom]:
                first = xp.asarray(-mol.intor('int2e_ip1', comp=3, shls_slice=bounds))
                for xyz, eris in enumerate(first):
                    j, k, t = self._explicit(eris, row, dm)
                    dj[xyz] += j
                    dk[xyz] += k
                    if t is not None:
                        if dg[xyz] is None:
                            dg[xyz] = t
                        else:
                            dg[xyz] += t
            dj, dk = c.T @ dj @ c, c.T @ dk @ c
            for xyz in range(3):
                left = c[start:end].T @ ds[xyz, start:end] @ c
                u = -.5*_both(left)
                for s in self.shells[1:-1]:
                    u[s, s] = -left.T[s, s]
                args = dh[xyz], dj[xyz], dk[xyz]
                u += self._solve(self._response(u, *args)[0])
                fields, heff = self._response(u, *args)
                error = _maxabs(self.gradient(fields))
                if not error < 1.e-7:
                    raise ValueError('inaccurate linearized CSF stationarity, tighten the reference')
                self.max_linearized = max(self.max_linearized, error)
                h = dh[xyz]+_both(self.h @ u)
                core, ref = self._energies(h, heff, fields, dnuc[atom, xyz])
                yield atom, xyz, u, .5*fields[0], heff, dg[xyz], core, ref
