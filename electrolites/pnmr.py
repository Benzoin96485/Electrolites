"""Paramagnetic NMR shieldings of a spin multiplet with zero-field splitting.

The tensors g, A and D of H = S.D.S + mu_B B.g.S + S.A.I come from a UHF or UKS
reference (:func:`shielding`) or from the user (:func:`from_tensors`), for example
from a CAS calculation. :func:`state_shielding` takes a list of states instead of a
spin Hamiltonian and :func:`cas_shielding` the spin-orbit states of a CAS calculation.
Equations and validation: docs/M3_PNMR.md.
"""
from dataclasses import dataclass, field

import numpy as np
from pyscf.data import nist

from . import nmr

__all__ = ['shielding', 'from_tensors', 'state_shielding', 'cas_shielding', 'thermal_response',
           'spin_dyadic', 'susceptibility', 'point_dipole', 'cas_hyperfine', 'PNMR']

KT_CM = nist.BOLTZMANN/(nist.PLANCK*nist.LIGHT_SPEED_SI*100)        # cm^-1 per K
MU0 = 1/(8.8541878128e-12*nist.LIGHT_SPEED_SI**2)


@dataclass
class PNMR:
    """Shielding tensors in ppm, sigma[B, m]; T, N count temperatures and nuclei.

    ``spin[T, N]`` is the temperature-dependent part. It is divided twice:
    ``contact`` + ``pseudocontact`` (isotropic and anisotropic part of A) and
    ``terms``, a dict over (part of g, part of A).
    """
    atoms: list
    temperature: np.ndarray
    S: float
    g: np.ndarray
    D_cm: np.ndarray
    A_MHz: np.ndarray
    g_N: np.ndarray
    orbital: np.ndarray
    spin: np.ndarray
    contact: np.ndarray
    pseudocontact: np.ndarray
    dyadic: np.ndarray
    terms: dict = field(default_factory=dict)

    @property
    def total(self):
        return self.orbital+self.spin

    @property
    def isotropic(self):
        """Isotropic total shielding [T, N]."""
        return np.trace(self.total, axis1=2, axis2=3)/3


def _tensor(a, name, count=None):
    a = np.asarray(a, dtype=float)
    shape = (3, 3) if count is None else (count, 3, 3)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f'{name} must be a finite array of shape {shape}')
    return a


def _temperatures(t):
    t = np.asarray(t, dtype=float)
    if t.ndim > 1 or not t.size or not np.isfinite(t).all() or (t <= 0).any():
        raise ValueError('temperatures must be positive')
    return t


def _temperature(t):
    values = _temperatures(t)
    if values.size != 1:
        raise ValueError('expected a single temperature')
    return values.item()



def spin_matrices(spin):
    """S_x, S_y, S_z in the basis m = S, S-1, ... -S."""
    if not np.isfinite(spin) or spin <= 0 or 2*spin != int(2*spin):
        raise ValueError('spin must be a positive half-integer or integer')
    m = spin-np.arange(int(2*spin)+1)
    up = np.diag(np.sqrt(spin*(spin+1)-m[1:]*(m[1:]+1)), 1)
    return np.array([(up+up.T)/2, (up-up.T)/2j, np.diag(m)])


def thermal_response(energies, left, right, temperature):
    """Second derivative of -F/kT of H = E + b.L + k.R at b = k = 0, times (kT)^2.

    energies in cm^-1; left[i] and right[j] are Hermitian matrices over the
    states with zero thermal averages, as for magnetic operators without a field.
    Degenerate and nearly degenerate states need no separate treatment. For
    kT >> E this is the average <L_i R_j> of equally populated states.
    """
    e = np.asarray(energies, dtype=float)
    left, right = np.asarray(left), np.asarray(right)
    if (e.ndim != 1 or not e.size or not np.isfinite(e).all()
            or any(x.ndim != 3 or not len(x) or x.shape[1:] != 2*e.shape
                   or not np.isfinite(x).all() for x in (left, right))):
        raise ValueError('expected finite energies and operator matrices over the given states')
    for x in (left, right):
        if abs(x-x.conj().swapaxes(1, 2)).max() > 1e-6*max(abs(x).max(), 1e-300):
            raise ValueError('operators must be Hermitian')
    x = (e-e.min())/(KT_CM*_temperature(temperature))
    p = np.exp(-x)
    gap = abs(x[:, None]-x)
    # (exp(-x_a) - exp(-x_b)) / (x_b - x_a)
    quotient = np.divide(-np.expm1(-gap), gap, out=np.ones_like(gap), where=gap != 0)
    w = np.maximum(p[:, None], p)*quotient
    q = p.sum()
    for op in (left, right):
        mean = np.einsum('iaa,a->i', op, p).real/q
        if abs(mean).max() > 1e-6*max(abs(op).max(), 1e-300):
            raise ValueError('a thermal average differs from zero: include all '
                             'components of each multiplet and no field')
    return np.einsum('iab,jba,ab->ij', left, right, w).real/q


def spin_dyadic(spin, d, temperature):
    """Z = 3 <<S; S>> / S(S+1), the unit matrix without zero-field splitting."""
    s = spin_matrices(spin)
    d = _tensor(d, 'D')
    if abs(d-d.T).max() > 1e-4*max(abs(d).max(), 1e-300):
        raise ValueError('D must be symmetric')
    e, c = np.linalg.eigh(np.einsum('ij,iab,jbc->ac', (d+d.T)/2, s, s))
    s = c.conj().T @ s @ c
    return 3/(spin*(spin+1))*thermal_response(e, s, s, temperature)


def state_shielding(energies, moment, hyperfine, nuclear_g, temperature):
    """Spin shielding in ppm from many-electron states, sigma[B, m].

    H = E + mu_B B.moment + hyperfine.I with energies in cm^-1, moment[B]
    (L + g_e S for a CAS wave function) and hyperfine[m] in MHz as matrices over
    the states. Second-order terms of the operators themselves are not included.
    """
    if not np.isfinite(nuclear_g) or nuclear_g == 0:
        raise ValueError('use a nonzero nuclear g factor')
    t = _temperature(temperature)
    k = thermal_response(energies, moment, hyperfine, t)
    return -k*nist.BOHR_MAGNETON*nist.PLANCK*1e12/(
        nist.BOLTZMANN*t*nuclear_g*nist.NUC_MAGNETON)


def cas_hyperfine(interaction, atom, nuclear_g):
    """Electronic operators multiplying I_x,I_y,I_z, in cyclic MHz.

    Return shape (3, N, N) in the full spin-orbit eigenbasis. This is the
    same one-electron hyperfine approximation used by cas_shielding.
    """
    from .kramers import hyperfine_integrals, spin_operator

    mol, act = interaction.mol, interaction.active
    if mol is None or act is None:
        raise ValueError('the interaction has no orbital information')
    if (not isinstance(atom, (int, np.integer)) or isinstance(atom, bool)
            or not 0 <= atom < mol.natm):
        raise ValueError('atom index out of range')
    if mol.atom_nelec_core(atom):
        raise NotImplementedError('hyperfine coupling of a nucleus with an ECP')
    if (not np.isscalar(nuclear_g) or not np.isrealobj(nuclear_g)
            or not np.isfinite(nuclear_g) or not nuclear_g):
        raise ValueError('use a nonzero nuclear g factor')
    pso, dip, contact = hyperfine_integrals(mol, atom, act)
    field = dip+np.einsum('kl,pq->klpq', np.eye(3), contact)*(8*np.pi/3)
    c = interaction.vectors
    spin = c.conj().T @ spin_operator(interaction, field) @ c
    unit = nist.ALPHA**2*.5*nist.E_MASS/nist.PROTON_MASS*nist.HARTREE2J/nist.PLANCK*1e-6
    return (unit*nuclear_g)*(interaction.one_body(-1j*pso)+.5*nist.G_ELECTRON*spin)


def cas_shielding(interaction, atoms, temperature, *, origin=None):
    """Shieldings in ppm [T, N, B, m] from the spin-orbit states of a CAS interaction.

    interaction is a :class:`electrolites.qdpt.Interaction`. All its states enter with
    their Boltzmann weights and couplings, so the result has no spin Hamiltonian in it.
    It contains the paramagnetic orbital term between the CAS roots, but not the
    diamagnetic one. origin (bohr) is the gauge origin, by default the center of
    nuclear charge.
    """
    mol, act = interaction.mol, interaction.active
    if mol is None or act is None:
        raise ValueError('the interaction has no orbital information')
    atoms = [int(a) for a in atoms]
    if any(not 0 <= a < mol.natm for a in atoms):
        raise ValueError('atom index out of range')
    if any(mol.atom_nelec_core(a) for a in atoms):
        raise NotImplementedError('hyperfine coupling of a nucleus with an ECP')
    energies = interaction.relative_energies*nist.HARTREE2WAVENUMBER
    c = interaction.vectors
    with mol.with_common_orig(interaction._origin(origin)):
        ang = mol.intor('int1e_cg_irxp', comp=3, hermi=2)
    moment = (interaction.one_body(-1j*(act.T @ ang @ act))
              + nist.G_ELECTRON*(c.conj().T @ interaction.spin @ c))
    t = np.atleast_1d(_temperatures(temperature))
    out = np.empty((len(t), len(atoms), 3, 3))
    for k, a in enumerate(atoms):
        # The nuclear g factor cancels from the shielding.
        op = cas_hyperfine(interaction, a, 1.)
        for i, x in enumerate(t):
            out[i, k] = state_shielding(energies, moment, op, 1., x)
    return out


def susceptibility(spin, temperature, g=None, d=None):
    """Spin susceptibility tensor per molecule in m^3 (SI)."""
    g = nist.G_ELECTRON*np.eye(3) if g is None else _tensor(g, 'g')
    t = _temperature(temperature)
    z = spin_dyadic(spin, np.zeros((3, 3)) if d is None else d, t)
    return MU0*nist.BOHR_MAGNETON**2*spin*(spin+1)/(3*nist.BOLTZMANN*t)*(g @ z @ g.T)


def point_dipole(chi, vectors):
    """Shieldings in ppm at vectors (bohr) from a point with susceptibility chi (m^3)."""
    chi, r = _tensor(chi, 'chi'), np.atleast_2d(np.asarray(vectors, dtype=float))
    n = np.linalg.norm(r, axis=1)
    if r.shape[1:] != (3,) or not np.isfinite(n).all() or not (n > 0).all():
        raise ValueError('vectors must be nonzero and three-dimensional')
    f = 3*np.einsum('ki,kj->kij', r, r)/n[:, None, None]**2-np.eye(3)
    return -1e6/(4*np.pi)*(chi @ f)/(n[:, None, None]*nist.BOHR_SI)**3


def from_tensors(hyperfine, nuclear_g, temperature, spin, *, g=None, d=None, orbital=None,
                 atoms=None):
    """Paramagnetic shieldings of one isolated spin multiplet.

    hyperfine[N, electron, nucleus] in MHz, or a dict of named parts of it;
    nuclear_g[N]; g[field, electron], or a dict of parts, by default the free
    electron; d in cm^-1, by default zero; orbital[N, B, m] in ppm, by default zero.
    """
    parts_a = hyperfine if isinstance(hyperfine, dict) else {'A': hyperfine}
    parts_a = {k: np.asarray(v, dtype=float) for k, v in parts_a.items()}
    if not parts_a or any(v.ndim != 3 or not len(v) for v in parts_a.values()):
        raise ValueError('hyperfine must have the shape (nuclei, 3, 3)')
    count = len(next(iter(parts_a.values())))
    parts_a = {k: _tensor(v, 'hyperfine', count) for k, v in parts_a.items()}
    if g is None:
        g = nist.G_ELECTRON*np.eye(3)
    parts_g = {k: _tensor(v, 'g') for k, v in (g if isinstance(g, dict) else {'g': g}).items()}
    if not parts_g:
        raise ValueError('g requires at least one part')
    gn = np.broadcast_to(np.asarray(nuclear_g, dtype=float), (count,))
    d = np.zeros((3, 3)) if d is None else _tensor(d, 'D')
    orbital = np.zeros((count, 3, 3)) if orbital is None else _tensor(orbital, 'orbital', count)
    t = np.atleast_1d(_temperatures(temperature))
    z = np.array([spin_dyadic(spin, d, x) for x in t])

    def tensors(gx, ax):
        return np.array([[nmr.paramagnetic_shielding(zt @ a, n, x, spin=spin, g=gx)
                          for a, n in zip(ax, gn)] for zt, x in zip(z, t)])
    a, g = sum(parts_a.values()), sum(parts_g.values())
    iso = np.trace(a, axis1=1, axis2=2)[:, None, None]/3*np.eye(3)
    contact, pseudo = tensors(g, iso), tensors(g, a-iso)
    terms = {(i, j): tensors(x, y) for i, x in parts_g.items() for j, y in parts_a.items()}
    atoms = list(range(count)) if atoms is None else list(atoms)
    if len(atoms) != count:
        raise ValueError('one atom index per hyperfine tensor is required')
    return PNMR(atoms, t, float(spin), g, d, a, np.array(gn), orbital, contact+pseudo,
                contact, pseudo, z, terms)


def shielding(mf, atoms=None, temperature=298.15, *, g=None, d=None, hyperfine=None,
              origin='giao', soc='exact', gauge=True, zfs_options=None, g_factors=None,
              tol=1e-9, max_cycle=80):
    """Total shieldings of a converged UHF or UKS reference in its spin ground state.

    Tensors that are not given are calculated: the orbital shielding with
    London orbitals, g and the hyperfine tensors to first order in the
    spin-orbit coupling and, for S >= 1, D (``zfs_options`` go to
    :func:`electrolites.epr_response.zfs`). ``hyperfine[N]`` in MHz refers to
    the nuclear g factors of :func:`electrolites.efg_hfc.hfc` or ``g_factors``.
    ``gauge=False`` leaves out the gauge correction of A, as an ECP requires.
    """
    from . import epr_response as epr
    from .efg_hfc import hfc

    _temperatures(temperature)
    if mf.mol.spin < 1:
        raise ValueError('a closed-shell reference has the orbital shielding only')
    orbital = nmr.shielding(mf, atoms, tol=tol, max_cycle=max_cycle)
    atoms, spin = orbital['atoms'], .5*mf.mol.spin
    options = dict(soc=soc, conv_tol=tol, max_cycle=max_cycle)
    first = hfc(mf, atoms, g_factors=g_factors)
    gn = np.array([x['g_N'] for x in first])
    if hyperfine is None:
        hyperfine = dict(fc=np.array([x['A_iso']*np.eye(3) for x in first]),
                         sd=np.array([x['A_dip'] for x in first]),
                         soc=epr.hyperfine_soc(mf, atoms, g_factors=g_factors, **options).A)
        if gauge:
            hyperfine['gauge'] = epr.hyperfine_gauge(mf, atoms, g_factors=g_factors, **options).A
    if g is None:
        g = epr.g_tensor(mf, origin, **options).g
        free = nist.G_ELECTRON*np.eye(3)
        g = dict(free=free, shift=g-free)
    if d is None and spin > .5:
        d = epr.zfs(mf, **(options | (zfs_options or {}))).tensor_cm
    return from_tensors(hyperfine, gn, temperature, spin, g=g, d=d, orbital=orbital['total'],
                        atoms=atoms)
