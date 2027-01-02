"""Raw all-electron transitions and spin-orbit interaction of small FIC-CI states.

Wavefunctions are normalized separately. The transition convention is
creation index first. SOC integrals and all energies are in hartree.
"""
from dataclasses import dataclass, field
from math import comb

import numpy as np
from pyscf.fci import cistring

from electrolites import fic_nevpt_relax as det
from electrolites._population import host, real_array
from electrolites.fic_mrci import FICResult
from electrolites.mrpt2_ref import embed_ci
from electrolites.nonorthogonal import _same_basis

__all__ = ['Transition', 'transition', 'state_interaction']


def _validate_ci(r, first):
    if not isinstance(r, FICResult) or r.method not in ('mrci', 'ddci3'):
        raise ValueError('use FIC-MRCI or FIC-DDCI3 results')
    if not r.converged or not r.residual <= 1.e-6:
        raise ValueError('converge the FIC amplitudes to a residual of 1.e-6 or smaller')
    if first is not None and r.method != first.method:
        raise ValueError('state interaction requires one CI method')


def _counts(r):
    data = r._space.data
    nc = r.nfrozen+data.dims['c']
    return tuple(int(ne)+nc for ne in data.string.sp.nelec)


def _rotation(u, k):
    """Exterior power of the ket-to-bra orbital overlap in FCI string order."""
    if k == 0:
        return np.ones((1, 1))
    n = len(u)
    occupied = np.asarray(cistring.gen_occslst(range(n), k))
    size = len(occupied)
    out = np.empty((size, size))
    batch = max(1, 262144//(size*k*k))
    for i in range(0, size, batch):
        left = occupied[i:i+batch, None, :, None]
        out[i:i+batch] = np.linalg.det(u[left, occupied[None, :, None, :]])
    return out


def _vector(r, ne, u):
    """Restore frozen pairs before rotating both spin sectors into the common frame."""
    xp, f = r._space.data.xp, r.nfrozen
    rows = xp.stack((xp.zeros_like(r._x), r._x))
    psi = det._determinants(r, rows, None)[0]
    ci = np.sqrt(r.c0)*psi.sum(0)
    return _restore(xp, ci, ne, f, u)


def _restore(xp, ci, ne, f, u):
    """Embed frozen pairs and rotate a normalized correlated determinant vector."""
    n = len(u)
    shape = tuple(comb(n-f, k-f) for k in ne)
    if f:
        index = np.arange(1, ci.size+1).reshape(shape)
        ids, _ = embed_ci(index, f, n-f, tuple(k-f for k in ne), n)
        out = xp.zeros(ids.shape)
        addr = np.flatnonzero(ids)
        out.ravel()[xp.asarray(addr)] = ci[xp.asarray(ids.ravel()[addr]-1, dtype=int)]
        ci = out
    else:
        ci = ci.reshape(shape)
    if not np.allclose(u, np.eye(n), atol=1.e-13, rtol=0.):
        a = xp.asarray(_rotation(u, ne[0]))
        b = a if ne[0] == ne[1] else xp.asarray(_rotation(u, ne[1]))
        ci = a @ ci @ b.T
    det._check_close(xp.vdot(ci, ci), 1., 'normalized FIC transition vector')
    return ci


def _common_hamiltonian(a, b, u):
    """The supplied SOC joins states computed for a common spin-free Hamiltonian."""
    f = a.nfrozen
    if b.nfrozen != f or np.max(abs(u[:f, f:]), initial=0.) > 1.e-9:
        raise ValueError('state interaction requires a common frozen subspace')
    v = u[f:, f:]
    da, db = a._space.data, b._space.data
    _check_integrals(v, (da.tensors['h1'], da.eri, a.e_ref-a._projected_ref),
                     (db.tensors['h1'], db.eri, b.e_ref-b._projected_ref))


def _check_integrals(v, bra, ket):
    """Compare frozen-dressed Hamiltonians, including the constant term."""
    ha, ga, ea = bra
    hb, gb, eb = ket
    h = v @ host(hb) @ v.T
    g = np.einsum('ip,jq,kr,ls,pqrs->ijkl', v, v, v, v, host(gb), optimize=True)
    if (not np.allclose(h, host(ha), atol=1.e-8, rtol=0.)
            or not np.allclose(g, host(ga), atol=1.e-8, rtol=0.)
            or not abs(ea-eb) <= 1.e-8):
        raise ValueError('state interaction requires a common spin-free Hamiltonian')


def _vectors(results, max_memory, *, interaction=False, validate=_validate_ci):
    """Return the states in the first MO frame, with the energy array backend."""
    if not results:
        raise ValueError('at least one FIC result is required')
    if not np.isfinite(max_memory) or max_memory <= 0.:
        raise ValueError('max_memory must be positive and finite')
    first = results[0]
    for r in results:
        validate(r, first if interaction else None)
    numbers = [_counts(r) for r in results]
    orbitals = [(r._mol, r.mo_coeff, r._space.data.xp) for r in results]
    rotations, available = _frames(orbitals, numbers, max_memory, interaction)
    for r in results:
        det._check_size(r, available, pairs=False, nstates=2)
    states = []
    for r, ne, u in zip(results, numbers, rotations):
        if interaction and r is not first:
            _common_hamiltonian(first, r, u)
        ci = states[0][0] if states and r is first else _vector(r, ne, u)
        states.append((ci, ne))
    return states


def _frames(orbitals, numbers, max_memory, interaction):
    """Common MO frame and remaining memory after exterior-power workspaces."""
    mol, c, xp = orbitals[0]
    n = c.shape[1]
    if n >= 64:
        raise NotImplementedError('FIC transitions require fewer than 64 orbitals')
    s = mol.intor_symmetric('int1e_ovlp')
    eye = np.eye(n)
    words = 0
    rotations = []
    for (m, coeff, backend), ne in zip(orbitals, numbers):
        if sum(ne) != mol.nelectron or not _same_basis(mol, m):
            raise ValueError('the electron count, geometry and AO basis must match')
        if backend is not xp:
            raise ValueError('the FIC states must use a common backend')
        if coeff.shape != c.shape:
            raise ValueError('the MO dimensions must match')
        u = c.T @ s @ coeff
        if (not np.allclose(coeff.T @ s @ coeff, eye, atol=1.e-9, rtol=0.)
                or not np.allclose(u.T @ u, eye, atol=1.e-9, rtol=0.)):
            raise ValueError('the MO frames must span the same orthonormal space')
        rotations.append(u)
        na, nb = (comb(n, k) for k in ne)
        # Full vectors, annihilation images and exterior transforms.
        words += (6+6*n)*na*nb
        for k in ne:
            if k:
                words += 2*n*comb(n, k-1)*comb(n, sum(ne)-k)
        if not np.allclose(u, eye, atol=1.e-13, rtol=0.):
            words += 4*(na*na+nb*nb)
            # Batched determinant scratch in _rotation, at least one row.
            for size, k in zip((na, nb), ne):
                row = size*k*k
                words += 3*min(size*row, max(262144, row))
    if interaction:
        size = sum(abs(a-b)+1 for a, b in numbers)
        words += 32*size*size + 4*len(numbers)**2*n*n
    extra = words*8.e-6
    if extra >= max_memory:
        raise MemoryError('all-electron FIC transition vectors exceed max_memory')
    return rotations, max_memory-extra


def _annihilated(xp, ci, ne, n, spin):
    """Rows a_{p spin}|psi> in PySCF's alpha/beta determinant convention."""
    k = ne[spin]
    table = cistring.gen_des_str_index(range(n), k)
    _, p, dest, sign = (xp.asarray(x) for x in table.transpose(2, 0, 1))
    if spin and ne[0] % 2:
        sign = -sign
    v = ci.T if spin else ci
    out = xp.zeros((n, comb(n, k-1), v.shape[1]))
    out[p, dest] = sign[:, :, None]*v[:, None, :]
    if spin:
        out = out.transpose(0, 2, 1)
    return out.reshape(n, -1)


@dataclass
class Transition:
    """Raw matrix elements. No orthogonalization or mixing of the two roots."""
    overlap: float
    bra_ms: float
    ket_ms: float
    _blocks: np.ndarray = field(repr=False)
    _mo: np.ndarray = field(repr=False)
    _mol: object = field(repr=False)

    def spin_blocks(self, ao_repr=False):
        """T[s,t,p,q] = <bra|a†_ps a_qt|ket>, with alpha=0, beta=1."""
        return self._mo @ self._blocks @ self._mo.T if ao_repr else self._blocks.copy()

    def make_rdm1(self, ao_repr=False):
        """Spin-summed transition density in bra MO order or the AO basis."""
        g = self.spin_blocks(ao_repr)
        return g[0, 0]+g[1, 1]

    def spin_density(self, ao_repr=False):
        """Cartesian spin transition densities, with spin operators sigma/2."""
        g = self.spin_blocks(ao_repr)
        return .5*np.array([g[0, 1]+g[1, 0], -1j*(g[0, 1]-g[1, 0]), g[0, 0]-g[1, 1]])

    def one_body(self, integrals, *, ao_repr=False, spin=False):
        """Contract spin-free (..., n, n) or Cartesian spin (..., 3, n, n) operators."""
        op = host(integrals)
        g = self.spin_density(ao_repr) if spin else self.make_rdm1(ao_repr)
        if op.shape[-g.ndim:] != g.shape or not np.all(np.isfinite(op)):
            raise ValueError(f'expected finite operators with trailing shape {g.shape}')
        return np.tensordot(op, g, axes=g.ndim)

    def dipole(self, origin=(0., 0., 0.)):
        """Total dipole matrix element in e bohr, including the nuclear overlap term."""
        origin = real_array(np, host(origin), 'origin')
        if origin.shape != (3,):
            raise ValueError('origin must be a three-vector in bohr')
        mol = self._mol
        with mol.with_common_origin(origin):
            op = mol.intor_symmetric('int1e_r', comp=3)
        nuclear = mol.atom_charges() @ (mol.atom_coords()-origin)
        return self.overlap*nuclear-self.one_body(op, ao_repr=True)


def transition(bra, ket, *, max_memory=2000.):
    """Transition between normalized real FIC-CI states on one geometry."""
    (left, na), (right, nb) = _vectors((bra, ket), max_memory)
    return _elements(left, na, right, nb, bra._space.data.xp, bra.mo_coeff, bra._mol)


def _elements(left, na, right, nb, xp, c, mol):
    """One-body transition data in a shared MO frame."""
    n = c.shape[1]
    overlap = float(xp.vdot(left, right)) if na == nb else 0.
    blocks = np.zeros((2, 2, n, n))
    for s in (0, 1):
        for t in (0, 1):
            a = np.asarray(na)-(1-s, s)
            b = np.asarray(nb)-(1-t, t)
            if min(a) < 0 or not np.array_equal(a, b):
                continue
            db = _annihilated(xp, left, na, n, s)
            dk = _annihilated(xp, right, nb, n, t)
            blocks[s, t] = host(db @ dk.T)
    det._check_close(blocks[0, 0].trace()+blocks[1, 1].trace(), sum(na)*overlap, 'transition trace')
    return Transition(overlap, .5*(na[0]-na[1]), .5*(nb[0]-nb[1]), blocks, c.copy(), mol)


def state_interaction(results, somf_ao, *, shifts=None, max_memory=2000.):
    """Use supplied real antisymmetric AO SOMF integrals in Eh for Hso=i z.S.

    Requires highest-weight states with orthogonal same-spin roots. The
    spin-free energies are e_tot plus optional independent diagonal shifts.
    """
    from electrolites.isc.soc import SpinState
    results = tuple(results)
    vectors = _vectors(results, max_memory, interaction=True)
    first = results[0]
    c, n = first.mo_coeff, first.mo_coeff.shape[1]
    states = [SpinState(.5*(na-nb), host(ci), (na, nb), n, energy=r.e_tot,
                        label=f'FIC-{r.method.upper()} {i}')
              for i, (r, (ci, (na, nb))) in enumerate(zip(results, vectors))]
    return _interaction(states, c, first._mol, first.method, somf_ao, shifts)


def _interaction(states, c, mol, method, somf_ao, shifts):
    from electrolites import qdpt
    z = real_array(np, host(somf_ao), 'AO SOMF integrals')
    if z.shape != (3, len(c), len(c)) or np.max(abs(z+z.transpose(0, 2, 1))) > 1.e-10:
        raise ValueError('expected three real antisymmetric AO SOMF matrices')
    result = qdpt.state_interaction(states, c.T @ z @ c, shifts=shifts)
    result.core, result.active, result.mol = c[:, :0].copy(), c.copy(), mol
    result.metadata.update(method=method, somf='supplied', all_electron_vectors=True)
    return result
