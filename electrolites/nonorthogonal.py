"""Properties and configuration interaction of nonorthogonal SCF determinants.

A State is a real linear combination of UHF/UKS determinants in one AO
basis. All matrix elements use corresponding orbitals. The products of
singular values are never divided out, so that orthogonal and
rank-deficient pairs need no special treatment. See
docs/M3_NONORTHOGONAL_STATES.md for the equations, the origin
conventions and the scope.
"""
from dataclasses import dataclass, replace

import numpy as np
from pyscf import fci, scf
from pyscf.data.nist import HARTREE2EV

from ._population import array_module, host
from .ecd import gauge_origin

__all__ = ['State', 'from_orbitals', 'from_scf', 'singlet', 'pair_density', 'matrices',
           'orthogonalizer', 'transition', 'spectrum', 'noci', 'gmh', 'tda_dipoles',
           'casscf_dipoles', 'search']

# Pairs of corresponding orbitals below this overlap are summed one by one.
# This selects an algorithm. The result does not depend on it.
_SMALL = .1


@dataclass(frozen=True)
class State:
    """Sum of coeff[k] times the determinant of the orbitals (alpha, beta)[k].

    The orbital blocks are the occupied columns in the AO basis, on the
    host. energy is in Eh, or None.
    """

    mol: object
    orbitals: tuple
    coeff: np.ndarray
    energy: float | None = None

    @property
    def nelec(self):
        return tuple(c.shape[1] for c in self.orbitals[0])


def _same_basis(a, b):
    return a is b or (a.nao == b.nao and a.natm == b.natm
                      and np.array_equal(a.atom_charges(), b.atom_charges())
                      and np.allclose(a.atom_coords(), b.atom_coords(), atol=1e-10, rtol=0)
                      and a.cart == b.cart and np.array_equal(a._bas[:, 1:4], b._bas[:, 1:4])
                      and all(np.allclose(np.hstack((a.bas_exp(i)[:, None], a.bas_ctr_coeff(i))),
                                          np.hstack((b.bas_exp(i)[:, None], b.bas_ctr_coeff(i))),
                                          atol=1e-10, rtol=0) for i in range(a.nbas)))


def from_orbitals(mol, mo_coeff, mo_occ, energy=None, *, tol=1e-8):
    """A single determinant from R/RO/UHF or KS orbitals and occupations."""
    if hasattr(mol, 'lattice_vectors'):
        raise NotImplementedError('molecular states only')
    occ, c = host(mo_occ), host(mo_coeff)
    if np.iscomplexobj(c):
        raise NotImplementedError('real orbitals only')
    if not np.all(np.isin(occ, (0, 1, 2) if occ.ndim == 1 else (0, 1))):
        raise ValueError('integer occupations are required')
    if occ.ndim == 1 and c.ndim == 2:
        c, occ = np.array([c, c]), np.array([occ > 0, occ > 1], dtype=int)
    if occ.ndim != 2 or c.shape != (2, mol.nao, occ.shape[1]):
        raise ValueError('expected matching orbital coefficients and occupations')
    blocks = tuple(np.array(c[s][:, occ[s] > 0], dtype=float) for s in range(2))
    s = mol.intor_symmetric('int1e_ovlp')
    for b in blocks:
        if not np.allclose(b.T @ s @ b, np.eye(b.shape[1]), atol=tol, rtol=0):
            raise ValueError('occupied orbitals are not orthonormal')
    return State(mol, (blocks,), np.ones(1), None if energy is None else float(energy))


def from_scf(mf):
    """State of a converged molecular SCF object or of a delta_scf result."""
    if isinstance(mf, dict):
        mf = mf['mf']
    if not getattr(mf, 'converged', False):
        raise ValueError('converge the SCF first')
    if getattr(mf, 'with_solvent', None) is not None:
        raise NotImplementedError('solvent models are not supported')
    if mf.istype('GHF') or mf.istype('GKS'):
        raise NotImplementedError('R/RO/UHF or KS determinants only')
    return from_orbitals(mf.mol, mf.mo_coeff, mf.mo_occ, mf.e_tot)


def singlet(mixed, triplet_energy=None):
    """Open-shell singlet (|A> + |A'>)/norm from an M_s = 0 determinant.

    A' exchanges the alpha and beta orbitals. The sum removes all odd
    spins. With a triplet energy the state gets the purified energy
    2 E(mixed) - E(triplet). Otherwise the energy is None.
    """
    if len(mixed.coeff) != 1 or mixed.nelec[0] != mixed.nelec[1]:
        raise ValueError('expected one determinant with M_s = 0')
    pair = mixed.orbitals[0]
    out = State(mixed.mol, (pair, pair[::-1]), np.ones(2))
    norm = float(matrices([out], normalize=False)['overlap'][0, 0])
    if norm < 1e-8:
        raise ValueError('the determinant has no even-spin component')
    energy = None
    if triplet_energy is not None:
        if mixed.energy is None:
            raise ValueError('the mixed determinant needs an energy')
        energy = 2*mixed.energy - float(triplet_energy)
    return replace(out, coeff=out.coeff/np.sqrt(norm), energy=energy)


# ------------------------------------------------------ pairs of determinants
@dataclass
class _Channel:
    """One spin channel. Codensities are |ket><bra| in the AO basis."""

    overlap: float
    sign: float
    rest: float          # product of the singular values that are not small
    small: np.ndarray
    codensity: np.ndarray  # [sum over the rest of P_i/sigma_i, P_small...]

    def weights(self):
        """Coefficients of the transition density and of the pair sum."""
        n = len(self.small)

        def product(*skip):
            return np.prod(np.delete(self.small, skip))

        one = np.array([product(), *(product(i) for i in range(n))])
        two = np.zeros((n+1, n+1))
        two[0] = two[:, 0] = one
        for i in range(n):
            for j in range(i):
                two[i+1, j+1] = two[j+1, i+1] = product(i, j)
        return self.sign*self.rest*one, self.sign*self.rest*two


def _channel(bra, ket, s, small):
    """Corresponding orbitals of the occupied blocks of one spin."""
    n = bra.shape[1]
    if not n:
        return _Channel(1., 1., 1., np.zeros(0), np.zeros((1, len(s), len(s))))
    u, w, vt = np.linalg.svd(bra.T @ s @ ket)
    sign = np.sign(np.linalg.det(u)*np.linalg.det(vt))
    a, b = bra @ u, ket @ vt.T
    low = w < small
    p = [(b[:, ~low]/w[~low]) @ a[:, ~low].T]
    p += [np.outer(b[:, i], a[:, i]) for i in np.flatnonzero(low)]
    return _Channel(sign*np.prod(w), sign, np.prod(w[~low]), w[low], np.array(p))


def _pair(bra, ket, s, small=_SMALL):
    """Overlap, spin transition densities (including the overlap of the other
    spin) and the raw densities of each spin for one pair of determinants."""
    ch = [_channel(bra[x], ket[x], s, small) for x in range(2)]
    raw = [np.tensordot(c.weights()[0], c.codensity, 1) for c in ch]
    d = np.array([ch[1].overlap*raw[0], ch[0].overlap*raw[1]])
    return ch[0].overlap*ch[1].overlap, d, raw, ch


def _spin_square(ovlp, raw, nelec, s):
    m = .5*(nelec[0]-nelec[1])
    return ovlp*(m*m + .5*sum(nelec)) - np.einsum('ij,ji', raw[0] @ s, raw[1] @ s)


def _two_electron(ch, jk):
    """<A|sum 1/r12|B> from the exact pair expansion of both channels."""
    n = [len(c.codensity) for c in ch]
    p = np.concatenate([c.codensity for c in ch])
    vj, vk = jk(p)
    j = np.einsum('aij,bji->ab', vj, p)
    k = np.einsum('aij,bji->ab', vk, p)
    parts = (slice(0, n[0]), slice(n[0], None))
    one, two = zip(*(c.weights() for c in ch))
    e = one[0] @ j[parts[0], parts[1]] @ one[1]
    for x in range(2):
        e += .5*ch[1-x].overlap*np.sum(two[x]*(j-k)[parts[x], parts[x]])
    return float(e)


def _hf(mf, mol):
    """Core Hamiltonian, nuclear repulsion and a J/K builder of an HF object."""
    if (hasattr(mf, 'xc') or mf.istype('KohnShamDFT') or mf.istype('GHF')
            or getattr(mf, 'with_solvent', None) is not None or hasattr(mf, 'lattice_vectors')
            or getattr(mf, 'disp', None) or getattr(mf, 'with_x2c', None)):
        raise ValueError('the Hamiltonian must come from a plain molecular HF object')
    if not _same_basis(mf.mol, mol):
        raise ValueError('the Hamiltonian and the states need the same molecule and basis')
    h = mf.get_hcore()
    xp = array_module(h)

    def jk(p):
        vj, vk = mf.get_jk(mf.mol, xp.asarray(p), hermi=0)
        return host(vj).reshape(p.shape), host(vk).reshape(p.shape)

    return host(h), float(mf.energy_nuc()), jk


def _check(states):
    if not states:
        raise ValueError('at least one state is required')
    n = sum(states[0].nelec)
    for st in states:
        if not _same_basis(st.mol, states[0].mol):
            raise ValueError('all states need the same geometry and basis')
        if sum(st.nelec) != n or any(sum(c.shape[1] for c in o) != n for o in st.orbitals):
            raise ValueError('all states need the same number of electrons')
        if len(st.orbitals) != len(st.coeff):
            raise ValueError('one coefficient per determinant is required')
    return states[0].mol


def pair_density(bra, ket):
    """Overlap and spin-resolved D with <bra|O|ket> = sum_pq O_pq D_qp."""
    s = _check([bra, ket]).intor_symmetric('int1e_ovlp')
    total, dm = 0., np.zeros((2, *s.shape))
    for ca, a in zip(bra.coeff, bra.orbitals):
        for cb, b in zip(ket.coeff, ket.orbitals):
            if a[0].shape == b[0].shape:
                o, d, _, _ = _pair(a, b, s)
                total += ca*cb*o
                dm += ca*cb*d
    return total, dm


def _dipole_integrals(mol, origin):
    """Total dipole of the nuclei, electronic -r and the gradient <p|d/dx q>."""
    point = gauge_origin(mol, origin)
    with mol.with_common_origin(point):
        r = mol.intor_symmetric('int1e_r', comp=3)
    nuc = mol.atom_charges() @ (mol.atom_coords()-point)
    return nuc, -r, -mol.intor('int1e_ipovlp', comp=3)


def matrices(states, mf=None, *, origin='charge', normalize=True):
    """Matrices over nonorthogonal states: overlap (n, n), dipole and gradient
    (3, n, n) and s2 (n, n). An HF object mf adds the hamiltonian (n, n).

    dipole is the total operator, including the nuclei, in e a0. It depends
    on origin by Q <A|B>. gradient is <A|sum_i nabla_i|B>, antisymmetric.
    The states must be normalized unless normalize is False.
    """
    states = list(states)
    mol = _check(states)
    s = mol.intor_symmetric('int1e_ovlp')
    nuc, r, nabla = _dipole_integrals(mol, origin)
    if mf is not None:
        h, enuc, jk = _hf(mf, mol)
    det = [(i, c, o) for i, st in enumerate(states) for c, o in zip(st.coeff, st.orbitals)]
    n = len(states)
    out = dict(overlap=np.zeros((n, n)), dipole=np.zeros((3, n, n)),
               gradient=np.zeros((3, n, n)), s2=np.zeros((n, n)))
    if mf is not None:
        out['hamiltonian'] = np.zeros((n, n))
    for k, (i, ci, a) in enumerate(det):
        for m, (j, cj, b) in enumerate(det[:k+1]):
            if a[0].shape != b[0].shape:
                continue
            o, d, raw, ch = _pair(a, b, s)
            total = d.sum(axis=0)
            val = dict(overlap=o, s2=_spin_square(o, raw, [c.shape[1] for c in a], s),
                       dipole=o*nuc + np.einsum('xpq,qp->x', r, total),
                       gradient=np.einsum('xpq,qp->x', nabla, total))
            if mf is not None:
                val['hamiltonian'] = (o*enuc + np.einsum('pq,qp', h, total)
                                      + _two_electron(ch, jk))
            for key, v in val.items():
                v = ci*cj*v
                out[key][..., i, j] += v
                if m != k:
                    out[key][..., j, i] += -v if key == 'gradient' else v
    if normalize and not np.allclose(np.diag(out['overlap']), 1., atol=1e-7, rtol=0):
        raise ValueError('the states are not normalized')
    return out


# --------------------------------------------- orthogonal states and spectra
def orthogonalizer(overlap, method='symmetric', lindep=1e-8):
    """X with X^T S X = 1. 'symmetric' is S^(-1/2). 'schmidt' keeps the first
    state and removes the preceding ones from each later state."""
    s = np.asarray(overlap, dtype=float)
    e, v = np.linalg.eigh(s)
    if e[0] < lindep:
        raise ValueError('linearly dependent states')
    if method == 'symmetric':
        return (v/np.sqrt(e)) @ v.T
    if method == 'schmidt':
        return np.linalg.inv(np.linalg.cholesky(s)).T
    raise ValueError("orthogonalize: 'symmetric', 'schmidt' or None")


def _strengths(gap, dipole, gradient):
    length = 2/3*gap*np.sum(dipole**2)
    velocity = 2/3*np.sum(gradient**2)/gap if abs(gap) > 1e-10 else np.nan
    return length, velocity


def transition(bra, ket, *, orthogonalize='symmetric', origin='charge'):
    """Transition between two states with energies.

    The two states are orthogonalized first, which makes the dipole
    independent of the origin. None keeps the raw states. density is
    the spin-resolved AO density in the convention of pair_density. dipole
    includes the nuclear term, which only matters for the raw states.
    f_length and f_velocity have the sign of energy(ket) - energy(bra).
    """
    if bra.energy is None or ket.energy is None:
        raise ValueError('both states need energies')
    m = matrices([bra, ket], origin=origin)
    x = np.eye(2) if orthogonalize is None else orthogonalizer(m['overlap'], orthogonalize)
    d01 = pair_density(bra, ket)[1]
    dens = [[pair_density(bra, bra)[1], d01], [d01.transpose(0, 2, 1), pair_density(ket, ket)[1]]]
    density = sum(x[i, 0]*x[j, 1]*dens[i][j] for i in range(2) for j in range(2))
    dipole = np.einsum('i,xij,j->x', x[:, 0], m['dipole'], x[:, 1])
    gradient = np.einsum('i,xij,j->x', x[:, 0], m['gradient'], x[:, 1])
    gap = ket.energy-bra.energy
    f_length, f_velocity = _strengths(gap, dipole, gradient)
    return dict(energy=gap, energy_ev=gap*HARTREE2EV, overlap=m['overlap'][0, 1], density=density,
                dipole=dipole, gradient=gradient, raw_dipole=m['dipole'][:, 0, 1],
                state_dipoles=np.einsum('ik,xij,jk->kx', x, m['dipole'], x),
                f_length=f_length, f_velocity=f_velocity)


def spectrum(states, **kwargs):
    """Transitions from the first state, each orthogonalized pairwise."""
    lines = [transition(states[0], st, **kwargs) for st in states[1:]]
    return {k: np.array([line[k] for line in lines])
            for k in ('energy', 'energy_ev', 'overlap', 'dipole', 'gradient', 'f_length',
                      'f_velocity')}


def noci(states, mf, *, lindep=1e-8, origin='charge'):
    """Diagonalize the HF Hamiltonian in the space of the given states.

    mf supplies the one- and two-electron integrals. Combinations with an
    overlap eigenvalue below lindep are removed. Returns the energies, the
    coefficients over the input states, <S^2>, the dipole and gradient
    matrices of the orthonormal roots, and the roots as State objects.
    """
    states = list(states)
    m = matrices(states, mf, origin=origin)
    e, v = np.linalg.eigh(m['overlap'])
    keep = e > lindep
    x = v[:, keep]/np.sqrt(e[keep])
    energy, c = np.linalg.eigh(x.T @ m['hamiltonian'] @ x)
    c = x @ c
    roots = []
    for k in range(len(energy)):
        orbitals = tuple(o for st in states for o in st.orbitals)
        coeff = np.concatenate([c[i, k]*st.coeff for i, st in enumerate(states)])
        roots.append(State(states[0].mol, orbitals, coeff, float(energy[k])))

    def rotate(a):
        return np.einsum('ik,...ij,jl->...kl', c, a, c)

    return dict(energy=energy, coeff=c, states=roots, s2=np.diag(rotate(m['s2'])).copy(),
                dipole=rotate(m['dipole']), gradient=rotate(m['gradient']), matrices=m,
                overlap_eigenvalues=e, rank=int(keep.sum()))


# -------------------------------------------------- generalized Mulliken-Hush
def gmh(energy, dipole, *, direction=(0, 1), blocks=None, tol=1e-10):
    """Diabats that diagonalize the dipole along one axis.

    energy (n,) and dipole (3, n, n) belong to orthonormal adiabatic
    states. direction is a pair of states, whose dipole difference sets the
    axis, or a Cartesian vector. If the pair has equal dipoles, two states
    use their transition dipole. blocks lists diabats, counted in the order
    of increasing projected dipole, that share a site. The Hamiltonian is
    diagonalized again within each block. Returns the diabatic hamiltonian,
    the orthogonal transformation (adiabats in rows), the projected dipoles
    and, for two states, the coupling and coupling_norm, the variant with
    vector norms instead of projections.
    """
    e, d = np.array(host(energy), dtype=float), np.array(host(dipole), dtype=float)
    n = len(e)
    if n < 2 or e.shape != (n,) or d.shape != (3, n, n) or not (
            np.isfinite(e).all() and np.isfinite(d).all()):
        raise ValueError('expected finite energies (n,) and dipoles (3, n, n)')
    if not np.allclose(d, d.transpose(0, 2, 1), atol=1e-6, rtol=0):
        raise ValueError('the dipole matrices must be symmetric')
    direction = np.asarray(direction)
    if direction.shape == (2,):
        i, j = (int(x) for x in direction)
        if i == j or not (0 <= i < n and 0 <= j < n):
            raise ValueError('direction must name two different states')
        axis = d[:, j, j]-d[:, i, i]
        if np.linalg.norm(axis) < tol and n == 2:
            axis = d[:, 0, 1]
    elif direction.shape == (3,):
        axis = direction.astype(float)
    else:
        raise ValueError('direction must be a pair of states or a Cartesian vector')
    if not np.linalg.norm(axis) > tol:
        raise ValueError('the dipole difference vanishes; supply a direction')
    axis = axis/np.linalg.norm(axis)
    mu, u = np.linalg.eigh(np.tensordot(axis, d, 1))
    if blocks is None:
        blocks = [[i] for i in range(n)]
    if sorted(i for b in blocks for i in b) != list(range(n)):
        raise ValueError('blocks must contain every diabat once')
    for b in blocks:
        w = u[:, b]
        u[:, b] = w @ np.linalg.eigh((w.T*e) @ w)[1]
    u = u*np.where(u[abs(u).argmax(axis=0), range(n)] < 0, -1., 1.)
    h = (u.T*e) @ u
    out = dict(hamiltonian=h, transformation=u, direction=axis,
               dipole=np.einsum('ik,x,xij,jk->k', u, axis, d, u),
               dipole_matrix=np.einsum('ik,xij,jl->xkl', u, d, u))
    if n == 2:
        t, delta = np.linalg.norm(d[:, 0, 1]), np.linalg.norm(d[:, 1, 1]-d[:, 0, 0])
        size = np.hypot(delta, 2*t)
        out.update(coupling=abs(h[0, 1]), coupling_norm=abs(e[1]-e[0])*t/size if size else 0.)
    return out


def tda_dipoles(td, *, origin='charge'):
    """Energies and unrelaxed dipole matrices of CIS/TDA roots, for gmh.

    The SCF state is the first state of singlet or spin-conserving
    unrestricted roots. It is absent for restricted triplet roots.
    """
    mf = td._scf
    if getattr(td, 'frozen', None) is not None or not np.all(host(td.converged)):
        raise ValueError('converged all-orbital roots are required')
    occ, c = host(mf.mo_occ), host(mf.mo_coeff)
    restricted = occ.ndim == 1
    if restricted and np.any(occ == 1):
        raise ValueError('ROHF references are not supported')

    def blocks(a):
        return [host(b) for b in a] if isinstance(a, (tuple, list)) else [host(a)]*2

    if any(np.any(b != 0) for _, y in td.xy for b in blocks(y)):
        raise ValueError('CIS/TDA roots only; TDDFT roots have no wave function here')
    x = [blocks(a) for a, _ in td.xy]
    if restricted:
        c, occ = [c, c], [occ, occ]
    n, triplet = len(x), restricted and not td.singlet
    for i, v in enumerate(x):
        if any(b.shape != ((o > 0).sum(), (o == 0).sum()) for b, o in zip(v, occ)):
            raise ValueError('spin-conserving amplitudes are required')
        x[i] = [b/np.sqrt(sum(np.sum(q*q) for q in v)) for b in v]
    nuc, r, _ = _dipole_integrals(mf.mol, origin)
    d = np.einsum('x,ij->xij', nuc, np.eye(n+1))
    for s in range(2):
        o, v = c[s][:, occ[s] > 0], c[s][:, occ[s] == 0]
        roo, rov, rvv = (a.T @ r @ b for a, b in ((o, o), (o, v), (v, v)))
        d += np.einsum('xpp,ij->xij', roo, np.eye(n+1))
        for i in range(n):
            d[:, 0, i+1] += np.sum(rov*x[i][s], axis=(1, 2))
            d[:, i+1, 0] = d[:, 0, i+1]
            for j in range(n):
                d[:, i+1, j+1] += (np.sum(rvv*(x[i][s].T @ x[j][s]), axis=(1, 2))
                                   - np.sum(roo*(x[i][s] @ x[j][s].T), axis=(1, 2)))
    e = float(mf.e_tot)+np.append(0., host(td.e))
    return (e[1:], d[:, 1:, 1:]) if triplet else (e, d)


def casscf_dipoles(mc, *, origin='charge'):
    """Energies and dipole matrices of CASCI or state-averaged CASSCF roots
    with one set of orbitals and one number of alpha and beta electrons."""
    energy = np.atleast_1d(host(mc.e_states if hasattr(mc, 'e_states') else mc.e_tot))
    ci = [host(c) for c in mc.ci] if isinstance(mc.ci, (tuple, list)) else [host(mc.ci)]
    shape = tuple(fci.cistring.num_strings(mc.ncas, k) for k in mc.nelecas)
    if len(ci) != len(energy) or any(c.size != shape[0]*shape[1] for c in ci):
        raise ValueError('determinant CI vectors of one spin projection are required')
    ci = [c.reshape(shape) for c in ci]
    n, mo = len(ci), host(mc.mo_coeff)
    if not np.allclose([[np.vdot(a, b) for b in ci] for a in ci], np.eye(n), atol=1e-6, rtol=0):
        raise ValueError('orthonormal CI vectors are required')
    nuc, r, _ = _dipole_integrals(mc.mol, origin)
    core, act = mo[:, :mc.ncore], mo[:, mc.ncore:mc.ncore+mc.ncas]
    d = np.einsum('x,ij->xij', nuc+2*np.einsum('pi,xpq,qi->x', core, r, core), np.eye(n))
    ract = act.T @ r @ act
    for i in range(n):
        for j in range(i+1):
            dm = fci.direct_spin1.trans_rdm1(ci[i], ci[j], mc.ncas, mc.nelecas)
            d[:, i, j] += np.sum(ract*dm, axis=(1, 2))
            d[:, j, i] = d[:, i, j]
    return energy, d


# ----------------------------------------------------- low-lying singlet states
def _host_dscf(ref, mo, occ, conv_tol, conv_tol_grad, max_cycle):
    """One IMOM calculation with PySCF from the ground-state orbitals."""
    mf = ref.copy().reset()
    mf.nelec = tuple(int(n) for n in occ.sum(axis=1))
    mf = scf.addons.mom_occ_(mf, mo, occ)
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = conv_tol, conv_tol_grad, max_cycle
    # The last iterate already has a gradient below conv_tol_grad. An extra
    # diagonalization without DIIS can step away from a saddle point.
    mf.conv_check = False
    mf.kernel(mf.make_rdm1(mo, occ))
    return mf


def search(mf, ncandidates=3, *, conv_tol=1e-10, conv_tol_grad=1e-6, max_cycle=100,
           same=.9):
    """Purified singlets of the lowest orbital-energy gaps of a closed shell.

    Each of the ncandidates occupied-virtual pairs with the smallest gaps
    starts one mixed and one triplet IMOM calculation from the ground-state
    orbitals. A candidate is rejected if either is not converged, if the
    mixed determinant overlaps by more than same with the ground state
    (collapsed) or with an accepted one (duplicate). Returns the ground
    state followed by the accepted singlets in order of energy, and a list
    of records for all candidates with both determinants. This is not a complete state search.
    """
    occ, energy = host(mf.mo_occ), host(mf.mo_energy)
    if occ.ndim != 1 or np.any(occ == 1) or mf.mol.spin:
        raise ValueError('a closed-shell RHF or RKS ground state is required')
    ground = from_scf(mf)
    o, v = np.flatnonzero(occ > 0), np.flatnonzero(occ == 0)
    if not 0 < ncandidates <= len(o)*len(v):
        raise ValueError('ncandidates exceeds the number of orbital pairs')
    gap = energy[v][None]-energy[o][:, None]
    order = np.argsort(gap, axis=None, kind='stable')[:ncandidates]
    gpu = array_module(mf.mo_coeff) is not np
    if not gpu:
        mo = np.array([mf.mo_coeff]*2)
        ref = mf.to_uks() if hasattr(mf, 'xc') else mf.to_uhf()
    states, mixed_states, records = [], [], []
    for k in order:
        i, a = int(o[k//len(v)]), int(v[k % len(v)])
        if gpu:
            from . import delta_scf
            res = delta_scf.singlet(mf, i, a, conv_tol=conv_tol, conv_tol_grad=conv_tol_grad,
                                    max_cycle=max_cycle)
            pair = [res['mixed']['mf'], res['triplet']['mf']]
        else:
            pair = []
            for spin in (0, 1):
                new = np.array([occ > 0, occ > 0], dtype=float)
                new[spin, i], new[0, a] = 0., 1.
                pair.append(_host_dscf(ref, mo, new, conv_tol, conv_tol_grad, max_cycle))
        rec = dict(pair=(i, a), gap=float(gap.flat[k]), status='accepted',
                   e_mixed=float(pair[0].e_tot), e_triplet=float(pair[1].e_tot))
        records.append(rec)
        if not all(m.converged for m in pair):
            rec['status'] = 'not converged'
            continue
        mixed = from_scf(pair[0])
        rec.update(mixed=mixed, triplet=from_scf(pair[1]))
        if abs(pair_density(ground, mixed)[0]) > same:
            rec['status'] = 'collapsed'
        elif any(abs(pair_density(m, mixed)[0]) > same for m in mixed_states):
            rec['status'] = 'duplicate'
        else:
            mixed_states.append(mixed)
            states.append(singlet(mixed, pair[1].e_tot))
            rec['energy'] = states[-1].energy
    return [ground, *sorted(states, key=lambda s: s.energy)], records
