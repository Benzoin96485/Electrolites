"""Exact electron–nuclear spin systems for continuous-wave magnetic resonance.

Energies and D in cm^-1, A and Q in MHz. See docs/M3_ANISO_HYPERFINE_EPR.md
for isotope signs, tensor order and probes.
"""
from dataclasses import dataclass
from math import prod

import numpy as np
from pyscf.data import nist

from . import aniso
from .aniso_cw_epr import GHZ_PER_CM
from .aniso_zeem import _check_real
from .efg_hfc import AU_BARN_TO_MHZ

MHZ_PER_CM = 1000*GHZ_PER_CM
MU_N_OVER_MU_B = nist.NUC_MAGNETON/nist.BOHR_MAGNETON


@dataclass(frozen=True)
class Nucleus:
    """One site. Supply the signed g_n in nuclear magnetons.

    a_mhz multiplies I on the right. In from_tensors this is the
    electron-by-nuclear tensor, in from_states three electronic matrices.
    q_mhz is the tensor in I.Q.I, e.g. from quadrupole().
    """
    spin: float
    g_n: float
    a_mhz: float | np.ndarray
    q_mhz: np.ndarray | None = None


@dataclass(frozen=True)
class System:
    """Static model and Zeeman coefficients (mu_B) in its zero-field basis.

    Pass model to aniso_cw_epr. The default drive is the coherent sum
    of electron and all nuclear terms. For a separate probe pass
    drive=electron or drive=nuclear[k].
    """
    model: aniso.SpinOrbitModel
    electron: np.ndarray
    nuclear: np.ndarray


def _dimension(spin):
    _check_real(spin)
    if spin <= 0:
        raise ValueError('spin must be positive')
    return aniso._length(spin)


def _tensor(t, name, symmetric=False):
    x = np.asarray(t)
    if x.dtype.kind not in 'fiu' or not np.isfinite(x).all():
        raise ValueError(f'{name} must be real and finite')
    if x.ndim == 0 and not symmetric:
        x = x*np.eye(3)
    if x.shape == (3,):
        x = np.diag(x)
    if x.shape != (3, 3):
        raise ValueError(f'{name} must have three diagonal entries or shape (3, 3)')
    x = x.astype(float)
    if symmetric:
        if not np.allclose(x, x.T, atol=1.e-7, rtol=0.):
            raise ValueError(f'{name} must be symmetric')
        x = .5*(x+x.T)
        x -= np.eye(3)*np.trace(x)/3
    return x


def _quadrupole_scale(spin):
    if _dimension(spin) < 3:
        raise ValueError('quadrupole coupling requires spin >= 1')
    return 1./(4*spin*(2*spin-1))


def quadrupole(spin, cq_mhz, eta=0., *, axes=None):
    """I.Q.I tensor in MHz from signed e^2 q Q/h and principal axes (columns)."""
    _check_real(cq_mhz)
    _check_real(eta)
    if not 0 <= eta <= 1:
        raise ValueError('eta must be between 0 and 1')
    if np.iscomplexobj(axes):
        raise ValueError('axes must be real')
    r = np.eye(3) if axes is None else aniso._rotation(axes, improper=True)
    return cq_mhz*_quadrupole_scale(spin)*(r @ np.diag([eta-1., -1.-eta, 2.]) @ r.T)


def quadrupole_from_efg(spin, v_au, q_barn):
    """I.Q.I tensor in MHz from the Cartesian EFG (a.u.) and signed moment (barn)."""
    _check_real(q_barn)
    v = _tensor(v_au, 'EFG', symmetric=True)
    return 2*_quadrupole_scale(spin)*q_barn*AU_BARN_TO_MHZ*v


def _dimensions(ne, nuclei, max_states):
    if not nuclei:
        raise ValueError('supply at least one nucleus')
    dims = [ne] + [_dimension(n.spin) for n in nuclei]
    if (not isinstance(max_states, (int, np.integer)) or isinstance(max_states, bool)
            or prod(dims) > max_states):
        raise ValueError(f'product of {prod(dims)} states exceeds max_states or invalid limit')
    return dims


def _quadratic(s, tensor, name):
    if tensor is None:
        return np.zeros_like(s[0])
    t = _tensor(tensor, name, symmetric=True)
    if len(s[0]) < 3 and np.any(t):
        raise ValueError(f'{name} requires spin >= 1')
    return np.einsum('xy,xij,yjk->ik', t, s, s)


def _joint(h0, spin, electron, nuclei, dims, operators):
    """Embed first in descending electronic and then nuclear spin order."""
    h = aniso._embed(h0, [0], dims).astype(complex)
    local = []
    for k, (site, a) in enumerate(zip(nuclei, operators, strict=True), 1):
        _check_real(site.g_n)
        s = aniso._spin(site.spin)
        q = _quadratic(s, site.q_mhz, 'Q')
        h += aniso._embed(q, [k], dims)/MHZ_PER_CM
        pair = np.einsum('aij,akl->ikjl', a, s).reshape(dims[0]*dims[k], -1)
        h += aniso._embed(pair, [0, k], dims)/MHZ_PER_CM
        local.append(-site.g_n*MU_N_OVER_MU_B*s)
    e, u = np.linalg.eigh(h)

    def transform(vector, site):
        return np.array([u.conj().T @ aniso._embed(x, [site], dims) @ u for x in vector])

    spin = transform(spin, 0)
    electron = transform(electron, 0)
    nuclear = np.array([transform(op, k) for k, op in enumerate(local, 1)])
    total = electron+nuclear.sum(axis=0)
    model = aniso.SpinOrbitModel(e, spin, total-aniso.GE*spin)
    return System(model, electron, nuclear)


def from_tensors(spin, nuclei, *, g=aniso.GE, d_cm=None, max_states=512):
    """One electronic spin S and one or more nuclei. No secular projection.

    H = S.D.S + sum(S.A.I + I.Q.I) plus electron and nuclear Zeeman terms.
    g[field, electron] and A[electron, nucleus] may be scalar, diagonal
    or general real 3x3. D and Q are diagonal or symmetric 3x3, with
    unobservable traces removed.
    """
    nuclei = tuple(nuclei)
    dims = _dimensions(_dimension(spin), nuclei, max_states)
    s = aniso._spin(spin)
    h = _quadratic(s, d_cm, 'D')
    electron = np.einsum('ab,bij->aij', _tensor(g, 'g'), s)
    operators = (np.einsum('ab,aij->bij', _tensor(x.a_mhz, 'A'), s) for x in nuclei)
    return _joint(h, s, electron, nuclei, dims, operators)


def from_states(model, nuclei, *, max_states=512):
    """Couple nuclei to one electronic spin-orbit manifold.

    Each a_mhz contains the three Hermitian electronic operators coupling
    to Ix, Iy, Iz in MHz, shape (3, n, n), in the same basis as model.
    """
    if len(model.parts) != 1 or model.parts[0][0] != 1:
        raise ValueError('supply a single electronic manifold')
    nuclei = tuple(nuclei)
    dims = _dimensions(len(model.energies_cm), nuclei, max_states)
    operators = (aniso._vector(x.a_mhz, dims[0], 'A') for x in nuclei)
    return _joint(np.diag(model.energies_cm), model.spin, model.moment, nuclei, dims, operators)


def from_doublet(doublet, sites, *, efg=None, max_states=512):
    """Build a coupled EPR model from an isotope-resolved Dirac doublet.

    Pass the same atom-to-Isotope mapping to the doublet's g_factors.
    Nuclear probes follow the insertion order of sites, omitting spin-zero
    nuclei. To include quadrupole interactions, pass a list of EFG records
    with a Cartesian V for each selected site of spin one or higher.
    """
    from collections.abc import Mapping
    from .nuclear_isotopes import Isotope
    from .spinor_doublet import Doublet

    if not isinstance(doublet, Doublet):
        raise TypeError('expected a spinor_doublet.Doublet')
    if not isinstance(sites, Mapping):
        raise TypeError('sites must map atom indices to Isotope records')
    fields = {}
    if efg is not None:
        for row in efg:
            if row['atom'] in fields:
                raise ValueError('duplicate atom in EFG records')
            fields[row['atom']] = row['V']
    by_atom = {h.atom: h for h in doublet.hyperfine}
    nuclei = []
    for k, site in sites.items():
        if not isinstance(site, Isotope):
            raise TypeError('expected Isotope records')
        if not isinstance(k, (int, np.integer)) or isinstance(k, bool) or k not in by_atom:
            raise ValueError(f'no hyperfine record for site {k}')
        h = by_atom[k]
        if h.isotope != site.A or h.g_n != site.g_N:
            raise ValueError(f'inconsistent isotope at site {k}. Pass sites to g_factors.')
        if site.I == 0:
            continue
        q = None
        if efg is not None and site.I >= 1.:
            if site.Q is None or k not in fields:
                raise ValueError(f'need a signed Q and field gradient for site {k}')
            q = quadrupole_from_efg(site.I, fields[k], site.Q)
        nuclei.append(Nucleus(site.I, site.g_N, h.A, q))
    return from_tensors(.5, nuclei, g=doublet.g, max_states=max_states)


@dataclass(frozen=True)
class KramersSite:
    """Inputs for a hyperfine operator computed from a Kramers doublet.

    Supply the isotope spin, its signed nuclear g factor and optionally
    the I.Q.I tensor in MHz in the same Cartesian frame as the molecule.
    """
    spin: float
    g_n: float
    q_mhz: np.ndarray | None = None


def from_kramers(interaction, isotopes, *, first=0, max_states=512, **options):
    """Build an electron-nuclear system directly from a CAS/RAS interaction.

    isotopes maps zero-based atom numbers to a nuclear_isotopes.Isotope
    or KramersSite. Only the latter supplies a quadrupole tensor. Operators
    follow mapping iteration order. Additional options (origin, gauge,
    gauge_2e, etc.) are passed to kramers_tensors.
    """
    from collections.abc import Mapping

    from .kramers import kramers_tensors
    from .nuclear_isotopes import Isotope, _check_site

    if not isinstance(isotopes, Mapping):
        raise TypeError('supply a mapping of atom indices to Isotope or KramersSite')
    if any(not isinstance(i, (int, np.integer)) or isinstance(i, bool) or i < 0 for i in isotopes):
        raise ValueError('atom indices must be nonnegative integers')
    magnetic = {}
    for atom, site in isotopes.items():
        if isinstance(site, Isotope):
            if atom >= interaction.mol.natm:
                raise ValueError('atom index out of range')
            _check_site(interaction.mol, atom, site)
            if not site.I:
                continue
            site = KramersSite(site.I, site.g_N)
        elif not isinstance(site, KramersSite):
            raise TypeError('expected Isotope or KramersSite records')
        magnetic[atom] = site
    isotopes = magnetic
    _dimensions(2, list(isotopes.values()), max_states)
    for site in isotopes.values():
        _check_real(site.g_n)
    moments = {i: site.g_n for i, site in isotopes.items()}
    tensors = kramers_tensors(interaction, first, atoms=list(isotopes), g_factors=moments,
                              **options)
    # kramers_tensors uses I.A.S. Both g and A must keep the same
    # pseudospin frame, including in a degenerate principal subspace.
    nuclei = [Nucleus(site.spin, site.g_n, tensors.hyperfine[i].matrix.T, site.q_mhz)
              for i, site in isotopes.items()]
    return from_tensors(.5, nuclei, g=tensors.g.matrix, max_states=max_states)
