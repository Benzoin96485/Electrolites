"""Spin-adapted ROCIS on one reference CSF with any spin coupling (GS-ROCIS).

The reference is a result of ``csf_rohf.scf``, for example two open shells
coupled antiferromagnetically.  See docs/M3_ROCIS_GENERAL.md.
"""
from numbers import Integral

import numpy as np

from . import _rocis_dft, ops, rocis, rohf_cis
from ._gs_rocis_space import CLASSES, SPACES, space
from ._population import array_module, host, real_array
from ._rocis_matrix import interactions, transition_densities
from .csf_rohf import _signs, spin_correlation
from .ecd import gauge_origin

__all__ = ['analyze', 'matrices', 'spectrum', 'CLASSES', 'SPACES']
spectrum = ops.spectrum


def _reference(mf, reference, tol):
    """Signs, orbitals and number of closed orbitals of a checked reference."""
    if isinstance(reference, dict):
        if 'csf' not in reference:
            raise ValueError('pass a result of csf_rohf.scf. An averaged reference has '
                             'no wave function')
        if not reference['grad'] <= tol:
            raise ValueError(f"nonstationary orbitals, gradient {reference['grad']:.1e}")
        csf, c = reference['csf'], reference['mo_coeff']
    elif isinstance(reference, (tuple, list)) and len(reference) == 2:
        csf, c = reference
    else:
        raise ValueError('reference is a result of csf_rohf.scf or a pair (csf, mo_coeff)')
    signs, full = _signs(csf) if len(csf) else ([], [])
    if len(full) != len(signs):
        raise ValueError('use only singly occupied orbitals in the CSF')
    mol = mf.mol
    if (hasattr(mf, 'xc') or mol.cart or mol.has_ecp() or getattr(mol, 'pseudo', None)
            or hasattr(mol, 'lattice_vectors') or np.any(mol.atom_charges() == 0)
            or getattr(mf, 'only_dfj', False)
            or any(getattr(mf, k, None) is not None
                   for k in ('with_solvent', 'with_x2c', 'mm_mol'))):
        raise NotImplementedError('requires Hartree-Fock for a real spherical all-electron '
                                  'molecule in vacuum, with the same integrals for J and K')
    closed = mol.nelectron-len(signs)
    xp = array_module(c)
    c = real_array(xp, c, 'orbitals')
    if (closed < 0 or closed % 2 or c.ndim != 2 or len(c) != mol.nao
            or c.shape[1] < closed//2+len(signs)):
        raise ValueError('the CSF does not fit the electrons or orbitals')
    if not xp.allclose(c.T @ mf.get_ovlp() @ c, xp.eye(c.shape[1]), rtol=0., atol=1.e-8):
        raise ValueError('nonorthonormal orbitals')
    return tuple(signs), c, closed//2


def _prepare(mf, reference, requests, orbwin, classes, kind, block_size, tol, max_memory,
             interaction=False):
    limit = mf.max_memory if max_memory is None else max_memory
    rohf_cis._positive(block_size, 'block_size', True)
    rohf_cis._positive(tol, 'stationarity_tol')
    rohf_cis._positive(limit, 'max_memory')
    signs, c, closed = _reference(mf, reference, tol)
    nmo, no = c.shape[1], closed+len(signs)
    xp = array_module(c)
    specs, work = {}, 0.
    for change, count in requests.items():
        spec = space(signs, closed, nmo, orbwin, classes, change, limit, kind)
        available = spec['ncsf']-int(change == 0)
        if count is not None and count > available:
            raise ValueError(f"only {available} roots for multiplicity {spec['spin']+1}")
        spec['roots'] = available if count is None else count
        work += rocis._workspace(spec, mf.mol.nao, block_size)
        specs[change] = spec
    work += rocis._root_workspace(specs, interaction)
    if work > limit:
        raise MemoryError(f'ROCIS workspace estimate {work:.1f} MB exceeds max_memory')
    # Matrix elements are counted from the high-spin determinant of the same orbitals.
    k = xp.arange(nmo)
    spin = xp.asarray([k < no, k < closed], dtype=float)
    f = _rocis_dft.hf_focks(mf, c, spin)
    h = xp.diagonal(c.T @ xp.asarray(mf.get_hcore()) @ c)
    vacuum = .5*float((spin*(h+xp.diagonal(f, axis1=1, axis2=2))).sum())+float(mf.energy_nuc())
    active = xp.asarray(spec['active'])
    c = c[:, active]
    eri = interactions(mf, c, int(sum(x > 0 for x in spec['occupation'])), block_size)
    f = f[:, active[:, None], active]
    shift = _shift(f, eri, signs, spec['occupation'].count(2))
    checks = dict(workspace_mb=work, csf=''.join('+' if x > 0 else '-' for x in signs),
                  high_spin_energy=vacuum, reference_energy=vacuum+shift)
    return c, f, eri, specs, checks


def _shift(f, eri, signs, d):
    """E(CSF)-E(high-spin determinant), from the exchange integrals of the SOMOs."""
    s = len(signs)
    if not s:
        return 0.
    xp = array_module(f)
    t = xp.arange(d, d+s)
    exchange = eri(t[:, None], t[None], t[:, None], t[None])
    # E contains -sum_{t<u} (1/2 + 2 <s_t.s_u>) (tu|ut), and 1/2 + 2/4 = 1 for parallel spins.
    weight = .5-2*spin_correlation(signs)
    np.fill_diagonal(weight, 0.)
    return .5*float((xp.asarray(weight)*exchange).sum())


def matrices(mf, reference, *, spin_change=0, space='published', orbwin=None, classes=None,
             block_size=32, stationarity_tol=1.e-5, max_memory=None):
    """Hamiltonian relative to the reference CSF in the orthonormal CSF basis.

    Returns ``hamiltonian`` and ``transform`` (determinants by CSFs, M=S') on the
    device of the orbitals, ``determinants`` as in ``rocis.matrices``, ``labels``
    (class and orbital indices) and ``couplings``, the occupation and spin
    coupling of the active orbitals in the notation of csf_rohf.
    """
    if isinstance(spin_change, bool) or spin_change not in (-1, 0, 1):
        raise ValueError('spin_change must be -1, 0 or 1')
    _, f, eri, specs, checks = _prepare(mf, reference, {int(spin_change): 0}, orbwin, classes,
                                        space, block_size, stationarity_tol, max_memory)
    spec = specs[spin_change]
    h, u, dets, _, info = rocis._project(f, eri, spec)
    shift = checks['reference_energy']-checks['high_spin_energy']
    h -= shift*array_module(f).eye(len(h))
    info.pop('lower_space', None)
    return dict(hamiltonian=h, transform=u, determinants=dets, couplings=spec['couplings'],
                space=space, **info, **checks)


def analyze(mf, reference, nroots=None, *, higher=0, lower=0, space='published', orbwin=None,
            classes=None, block_size=32, stationarity_tol=1.e-5, max_memory=None, origin='charge',
            multipoles=False, semiclassical=False, angular_points=110):
    """Diagonalize ROCIS on a reference CSF and compute absorption from its lowest root.

    ``reference`` is the result of ``csf_rohf.scf(mf, csf)`` or a pair
    (csf, mo_coeff) for given orbitals, without a check that they are
    stationary.  An empty csf is a closed shell.  Arguments and results follow
    ``rocis.analyze``, with MO indices in the order closed, CSF, virtual.

    space='published' takes the spin couplings that a replacement operator
    reaches from the reference, and all couplings for S+1 and S-1.
    'couplings' takes all couplings of the same configurations.  'complete'
    takes all occupations of the open orbitals with at most one hole in the
    donors and one electron in the virtual window, which does not change
    under rotations of the open orbitals.
    classes selects 'is', 'sa', 'ia' and 'ista' ('ista' only for the spin S).

    The initial state is the lowest root of spin S.  Check
    ``reference_weight``: with 'complete' this can be another state than the
    reference CSF.
    """
    requests = rocis._requests(nroots, higher, lower)
    if not all(isinstance(k, (bool, np.bool_)) for k in (multipoles, semiclassical)):
        raise ValueError('multipoles and semiclassical must be booleans')
    if not isinstance(angular_points, Integral):
        raise ValueError('angular_points must be an integer')
    point = gauge_origin(mf.mol, origin)
    c, f, eri, specs, checks = _prepare(mf, reference, requests, orbwin, classes, space, block_size,
                                        stationarity_tol, max_memory)
    w, x, u, links, info = rocis._solve(f, eri, specs[0])
    e = w[1:]-w[0]
    if min(e) < 1.e-8:
        raise ValueError('degenerate ROCIS initial state, use matrices for the full subspace')
    coeff = u @ x
    density = transition_densities(coeff[:, 0], coeff[:, 1:], links, c.shape[1])
    result = rocis._properties(mf.mol, c, density, e, point, multipoles, semiclassical,
                               angular_points)
    k = specs[0]['couplings'].index(_reference_pattern(specs[0], checks['csf']))
    energy = checks['high_spin_energy']+w[0]
    result.update(**info, **checks, space=space, couplings=specs[0]['couplings'],
                  ground_shift=energy-checks['reference_energy'], ground_energy=energy,
                  reference_weight=float(x[k, 0]**2), ground_coeff=host(x[:, 0]),
                  coeff=host(x[:, 1:].T), transition_density=host(density))
    for change, name in ((1, 'higher'), (-1, 'lower')):
        if change in specs:
            energies, vectors, _, _, details = rocis._solve(f, eri, specs[change])
            details.pop('lower_space', None)
            gap = energies-w[0]
            result[name] = dict(energy=gap, energy_ev=gap*ops.HARTREE2EV, coeff=host(vectors.T),
                                couplings=specs[change]['couplings'], **details)
    return result


def _reference_pattern(spec, csf):
    occ = spec['occupation']
    return '2'*occ.count(2)+csf+'0'*occ.count(0)
