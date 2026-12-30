"""Couplings between separated restricted TD manifolds and local overlap transport."""
from numbers import Integral

import numpy as np
from pyscf import gto

from . import _vibronic as vib
from ._population import array_module, host
from .vibrations import _positive


def _indices(roots, n):
    if isinstance(roots, Integral):
        roots = (roots,)
    if not isinstance(roots, (tuple, list, np.ndarray)) or np.ndim(roots) != 1 or not len(roots):
        raise ValueError('expected a nonempty sequence of one-based root indices')
    if any(not isinstance(r, Integral) or isinstance(r, bool) or not 1 <= r <= n for r in roots):
        raise ValueError('choose computed one-based roots')
    return tuple(map(int, roots))


def _subspaces(td, groups, etf, min_gap):
    """Check each supplied subspace against the other computed roots."""
    from . import _td_response, soc_td

    if not isinstance(etf, (bool, np.bool_)):
        raise ValueError('etf must be boolean')
    limit = max(1.e-9, vib._nonnegative(min_gap, 'min_gap')/vib._WN)
    _, occ, no = soc_td._reference(td._scf)
    nv = len(occ)-no
    xp = array_module(td._scf.mo_coeff)
    energies, _, _, tda = soc_td._read(td, no, nv, xp)
    groups = tuple(_indices(s, len(energies)) for s in groups)
    selected = sum(groups, ())
    if len(set(selected)) != len(selected):
        if len(groups) == 1:
            raise ValueError('choose distinct roots for the electronic subspace')
        raise ValueError('initial and final groups require distinct, disjoint roots')
    if len(energies) < no*nv and energies[np.asarray(selected)-1].max() == energies.max():
        raise ValueError('compute at least one higher root to check the upper group boundary')
    separation = np.inf
    amplitudes = []
    for roots in groups:
        index = np.asarray(roots)-1
        outside = np.delete(energies, index)
        gap = abs(energies[index, None]-outside).min(initial=np.inf)
        if gap < limit:
            raise ValueError(f'group {roots} is not isolated from other roots '
                             f'(minimum gap {gap*vib._WN:.6g} cm^-1)')
        separation = min(separation, gap)
        for state in roots:
            a = _td_response._amplitudes(td, state, manifold=roots)
            if a[-1] != tda:
                raise ValueError('all roots must use the same response type')
            amplitudes.append(a)
    return groups, amplitudes, separation*vib._WN


def _groups(td, initial, final, etf, min_gap):
    """Allow degeneracy inside each set only. Check both boundaries before division."""
    groups, amplitudes, separation = _subspaces(td, (initial, final), etf, min_gap)
    return *groups, amplitudes, separation


def _gradients(td, amplitudes, etf):
    """Differentiate a whole projected Hamiltonian without an internal gap division."""
    from ._td_nac import excited_gradient

    n = len(amplitudes)
    gradients = np.empty((n, n, td._scf.mol.natm, 3))
    residual = 0.
    for f, i in zip(*np.tril_indices(n)):
        g, err = excited_gradient(td, amplitudes[i], amplitudes[f], etf)
        gradients[f, i] = gradients[i, f] = g
        residual = max(residual, err)
    return gradients, residual


def ic_blocks(td, initial, final, *, etf=True, min_gap=0.):
    """Projected Hamiltonian gradients and <F|dI> for two isolated groups.

    Pass disjoint one-based root lists in one spin block. min_gap (cm^-1)
    tests each group against every computed root outside it. In a truncated
    calculation include at least one higher root. Gradients are in Eh/bohr,
    couplings in bohr^-1 and energy arrays in cm^-1. Cross blocks use
    (final, initial, atom, xyz) order. No within-group gap is inverted.
    """
    initial, final, amplitudes, separation = _groups(td, initial, final, etf, min_gap)
    m = len(initial)
    gradients, residual = _gradients(td, amplitudes, etf)
    energy = np.array([a[2] for a in amplitudes])
    ei, ef = energy[:m], energy[m:]
    gap = ei[None, :]-ef[:, None]
    # In the TD eigenbasis this is the elementwise solution of
    # D H_I - H_F D = G_FI. No eigenvector derivative within I or F.
    cross = gradients[m:, :m]
    return dict(initial=initial, final=final, etf=bool(etf), separation=separation,
                initial_energies=ei*vib._WN, final_energies=ef*vib._WN,
                initial_gradient_matrix=gradients[:m, :m], final_gradient_matrix=gradients[m:, m:],
                transition_gradient=cross, coupling_gap=gap*vib._WN,
                cartesian_nac=cross/gap[:, :, None, None], response_residual=residual,
                backend='cpu' if amplitudes[0][0] is np else 'gpu',
                spin='singlet' if td.singlet else 'triplet',
                coupling_model='tda' if amplitudes[0][-1] else 'td_metric')


def _singles(s, n, singlet):
    """Spin-adapted determinant minors for a batch of singles amplitudes."""
    xp = array_module(s)
    a = s[:n, :n]
    if xp.linalg.svd(a, compute_uv=False)[-1] < 1e-10:
        raise ValueError('singular occupied overlap between geometries')
    inv = xp.linalg.inv(a)
    col = inv @ s[:n, n:]
    row = s[n:, :n] @ inv
    schur = s[n:, n:]-row @ s[:n, n:]
    factor = 2*xp.linalg.det(a)**2

    def project(x):
        d = inv.T @ x @ schur.T
        if singlet:
            d += 2*row.T*xp.einsum('ia,...ia->...', col, x)[..., None, None]
        return factor*d

    return project


def _overlap(td, other, a, b, etf):
    left, right = td._scf, other._scf
    mol, moved = left.mol, right.mol
    if (mol.nelectron != moved.nelectron or not np.array_equal(mol.atom_charges(), moved.atom_charges())
            or mol.ao_labels() != moved.ao_labels() or mol._basis != moved._basis):
        raise ValueError('use the same atoms, ordering and AO basis for local transport')
    if td.singlet != other.singlet or a[0][-1] != b[0][-1]:
        raise ValueError('match spin and response type at both geometries')
    # The endpoint mean retains the symmetric metric derivative (ETF).
    s = (.5*(host(left.get_ovlp())+host(right.get_ovlp())) if etf
         else gto.intor_cross('int1e_ovlp', mol, moved))
    s = host(left.mo_coeff).T @ s @ host(right.mo_coeff)
    project = _singles(s, int((a[0][1] > 0).sum()), td.singlet)

    def vectors(group):
        # The restricted response metric X.X - Y.Y in the X+Y, X-Y basis.
        return [np.stack([host(r[j]).T for r in group]) for j in (3, 4)]

    plus, minus = vectors(a)
    p, m = vectors(b)
    return .5*(np.einsum('sia,tia->st', plus, project(m))
               + np.einsum('sia,tia->st', minus, project(p)))


def ic_transport(td, other, initial, final, *, other_initial=None, other_final=None,
                 etf=True, min_gap=0., min_overlap=.5):
    """Locally align two displaced TD groups to their reference by polar decomposition.

    The two rotations right-multiply columns of the displaced states.
    transported_overlap has reference rows and aligned displaced columns
    in initial-then-final order. Its lower left block gives <F|I(displaced)>.
    This is a local diagnostic, with explicit root sets at both geometries.
    """
    threshold = _positive(min_overlap, 'min_overlap')
    if threshold > 1.:
        raise ValueError('min_overlap must not exceed one')
    initial, final, a, _ = _groups(td, initial, final, etf, min_gap)
    oi = initial if other_initial is None else other_initial
    of = final if other_final is None else other_final
    oi, of, b, _ = _groups(other, oi, of, etf, min_gap)
    if len(oi) != len(initial) or len(of) != len(final):
        raise ValueError('match group dimensions at both geometries')
    overlap = _overlap(td, other, a, b, etf)
    aligned = np.empty_like(overlap)
    result = dict(overlap=overlap, initial=initial, final=final, other_initial=oi, other_final=of,
                  etf=bool(etf))
    for name, block in (('initial', slice(0, len(initial))), ('final', slice(len(initial), None))):
        u, s, vt = np.linalg.svd(overlap[block, block])
        if s.min() < threshold-1.e-12:
            raise ValueError(f'{name} subspace lost overlap (smallest singular value {s.min():.6g})')
        rotation = vt.T @ u.T
        aligned[:, block] = overlap[:, block] @ rotation
        result[name+'_rotation'] = rotation
        result[name+'_singular_values'] = s
    result['transported_overlap'] = aligned
    return result
