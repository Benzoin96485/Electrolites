"""Valence CIS, electric transition moments and canonical MP2 for NDO.

Dense MO blocks or matrix-free CIS and orbital response use the selected
SCF backend. Results are host arrays in atomic units. See docs/M6_NDO.md
and docs/M6_NDO_DAVIDSON.md for conventions and validation.
"""
from dataclasses import dataclass
from math import factorial, sqrt
from numbers import Integral

import numpy as np
from pyscf import gto
from scipy.linalg import expm

from ._ndo_integrals import _density, _QUAD
from ._population import host
from .ndo_davidson import DavidsonInfo, solve as _davidson


@dataclass(frozen=True)
class CISResult:
    """Real roots, spin-block amplitudes, electronic dipoles and length strengths.

    Each amplitude block has axes (root, occupied, virtual). RHF returns
    one normalized spin-adapted block. UHF returns alpha and beta blocks
    normalized jointly. Multiplicity is undefined for UHF.
    """
    energies: np.ndarray
    amplitudes: tuple
    transition_dipoles: np.ndarray
    oscillator_strengths: np.ndarray
    multiplicity: int | None
    spin_square: np.ndarray
    diagnostics: DavidsonInfo | None = None


@dataclass(frozen=True)
class MP2Result:
    e_tot: float
    e_corr: float
    e_corr_os: float
    e_corr_ss: float


@dataclass(frozen=True)
class StabilityResult:
    """Lowest real orbital Hessian mode for fixed spin populations.

    Curvature is the second derivative along the reported, jointly
    normalized occupied-virtual rotations. For a restricted reference
    there is one rotation, applied to both spins with the same sign for
    internal stability or with opposite signs for spin breaking.
    """
    curvature: float
    rotations: tuple
    spin_breaking: bool
    diagnostics: DavidsonInfo | None = None

    @property
    def stable(self):
        return self.curvature >= -1.e-7

    def perturbed_density(self, mf, angle=.1):
        """Determinant seed along the mode. Spin breaking returns UHF blocks."""
        mf._check_state()
        if (not mf.converged or len(self.rotations) != len(mf._occupied)
                or not np.isfinite(angle) or np.iscomplexobj(angle)):
            raise ValueError('expected the original converged reference and a real angle')
        densities = []
        for spin, nocc in enumerate(mf.nelec):
            x = self.rotations[spin if mf.unrestricted else 0]
            if x.shape != (nocc, mf.nao-nocc):
                raise ValueError('reference does not match the stability mode')
            c = mf.mo_coeff[spin] if mf.unrestricted else mf.mo_coeff
            generator = np.zeros((mf.nao, mf.nao))
            generator[nocc:, :nocc] = x.T
            generator[:nocc, nocc:] = -x
            step = -angle if self.spin_breaking and spin else angle
            occ = host(c) @ expm(step*generator)[:, :nocc]
            densities.append(occ @ occ.T)
        if self.spin_breaking or mf.unrestricted:
            return np.stack(densities)
        return sum(densities)


# Stewart's STO-3G fits to individual unit-exponent Slater orbitals.
# Exponents for each principal/angular quantum number and coefficients
# multiplying normalized primitives. JCP 52, 431 (1970), 10.1063/1.1672702.
_STO3G = {
    (1, 0): ((2.227660584, .4057711562, .1098175104), (.1543289673, .5353281423, .4446345422)),
    (2, 0): ((2.581578398, .1567622104, .06018332272), (-.05994474934, .5960385398, .4581786291)),
    (3, 0): ((.5641487709, .06924421391, .03269529097), (-.1782577972, .8612761663, .2261841969)),
    (4, 0): ((.2267938753, .04448178019, .02195294664), (-.3349048323, 1.056744667, .1256661680)),
    (5, 0): ((.1080198458, .04408119382, .02610811810), (-.6617401158, .7467595004, .7146490945)),
    (2, 1): ((.9192379002, .2359194503, .08009805746), (.1623948553, .5661708862, .4223071752)),
    (3, 1): ((2.692880368, .1489359592, .0573958504), (-.01061945788, .5218564264, .5450015143)),
    (4, 1): ((.4859692220, .07430216918, .03653340923), (-.06147823411, .6604172234, .3932639495)),
    (5, 1): ((.2127482317, .04729648620, .02604865324), (-.1389529695, .8076691064, .2726029342)),
    (3, 2): ((.5229112225, .1639595876, .06386630021), (.1686596060, .5847984817, .4056779523)),
    (4, 2): ((.1777717219, .08040647350, .03949855551), (.2308552718, .6042409177, .2595768926)),
}


def _gaussian(shell, ang):
    """Match the contraction's mean radius before fitting three Gaussians."""
    if (shell[0], ang) not in _STO3G:
        raise NotImplementedError('no three-Gaussian dipole fit for this shell, use dipole="ndo"')
    exps, cs = _STO3G[shell[0], ang]
    zeta = .5/sum(w/z for z, w in _density(shell))
    return [ang, *[[x*zeta**2, c] for x, c in zip(exps, cs)]]


def _radial_dipole(left, right):
    n, m = left[0], right[0]
    fac = factorial(n+m+1)/sqrt(factorial(2*n)*factorial(2*m))
    return fac*sum(c*d*(2*a)**(n+.5)*(2*b)**(m+.5)/(a+b)**(n+m+2)
                   for a, c in zip(left[1::2], left[2::2])
                   for b, d in zip(right[1::2], right[2::2]))


def _one_atom_dipole(atom):
    # <s|u_i|p_j> = delta_ij / sqrt(3).
    # <p_i|u_j|d_k> = sqrt(2/5) Q_kij, Tr(Q_k Q_l) = delta_kl.
    r = np.zeros((3, atom.nbf, atom.nbf))
    sh = atom.shells
    if len(sh) > 1:
        r[:, 0, 1:4] = np.eye(3)*_radial_dipole(sh[0], sh[1])/sqrt(3)
    if len(sh) > 2:
        r[:, 1:4, 4:9] = _QUAD.transpose(1, 2, 0)*sqrt(.4)*_radial_dipole(sh[1], sh[2])
    return r+r.transpose(0, 2, 1)


def _position(mf, dipole):
    """Position integrals about the centre of mass, in bohr."""
    center = np.average(mf._coords, weights=mf.mol.atom_mass_list(isotope_avg=True), axis=0)
    xyz = mf._coords-center
    if dipole == 'ndo':
        out = np.zeros((3, mf.nao, mf.nao))
        start = 0
        for atom, offset in zip(mf._atoms, xyz):
            block = slice(start, start+atom.nbf)
            out[:, block, block] = _one_atom_dipole(atom)+offset[:, None, None]*np.eye(atom.nbf)
            start = block.stop
        return out
    if dipole not in ('gaussian', 'lowdin'):
        raise ValueError('choose gaussian, lowdin or ndo dipole integrals')
    basis = {a.symbol: [_gaussian(s, ang) for ang, s in enumerate(a.shells)]
             for a in mf._atoms}
    aux = gto.M(atom=[(a.symbol, p) for a, p in zip(mf._atoms, xyz)], basis=basis,
                charge=mf.mol.charge, spin=mf.mol.spin, unit='Bohr', verbose=0)
    r = aux.intor_symmetric('int1e_r', comp=3)
    if dipole == 'lowdin':
        e, c = np.linalg.eigh(aux.intor_symmetric('int1e_ovlp'))
        if e[0] < 1.e-10:
            raise ValueError('singular Gaussian dipole basis')
        x = (c*e**-.5) @ c.T
        return x @ r @ x
    return r


def _integer(value, low, high, label):
    if (not isinstance(value, Integral) or isinstance(value, bool)
            or not low <= value <= high):
        raise ValueError(f'{label} must be an integer in [{low}, {high}]')
    return int(value)


def _spaces(mf, frozen, nvir, *, spin_windows=False):
    mf._check_state()
    if not mf.converged:
        raise ValueError('converge the NDO reference first')

    def spin_value(value, index, name):
        if isinstance(value, tuple) and spin_windows:
            if not mf.unrestricted or len(value) != 2:
                raise ValueError(f'{name} pairs require unrestricted alpha and beta counts')
            return value[index]
        return value

    blocks = []
    for spin, n in enumerate(mf._occupied):
        start = _integer(spin_value(frozen, spin, 'frozen'), 0, n, 'frozen')
        count = spin_value(nvir, spin, 'nvir')
        if count is not None:
            count = _integer(count, 1, mf.nao-n, 'nvir')
        c = mf.mo_coeff[spin] if mf.unrestricted else mf.mo_coeff
        e = mf.mo_energy[spin] if mf.unrestricted else mf.mo_energy
        v = slice(n, n+count if count is not None else mf.nao)
        o = slice(start, n)
        blocks.append((c[:, o], c[:, v], e[v][None, :]-e[o][:, None]))
    return blocks


def _check_memory(mf, size):
    if 8.e-6*(10*size**2+12*mf.nao**2) > mf.max_memory:
        raise MemoryError('dense valence excitation space exceeds max_memory')


def _response(mf, blocks, mult, *, static=False):
    """CIS A or the real orbital response A+B in the same ordering."""
    xp = mf._xp
    h = xp.diag(xp.concatenate([gap.ravel() for _, _, gap in blocks]))
    offset = 0
    for spin, (o, v, gap) in enumerate(blocks):
        if gap.size == 0:
            continue
        here = slice(offset, offset+gap.size)
        if mult != 3 or static:
            j = mf._mo_eri(o, v, o, v)
            if mult != 3:
                fac = (1 if mf.unrestricted else 2)*(2 if static else 1)
                h[here, here] += fac*j.reshape((gap.size,)*2)
            if static:
                h[here, here] -= j.swapaxes(1, 3).reshape((gap.size,)*2)
        k = mf._mo_eri(o, o, v, v).transpose(0, 2, 1, 3)
        h[here, here] -= k.reshape((gap.size,)*2)
        if spin and offset:
            oa, va = blocks[0][:2]
            cross = mf._mo_eri(oa, va, o, v).reshape(offset, gap.size)
            h[:offset, here] = cross*(2 if static else 1)
            h[here, :offset] = h[:offset, here].T
        offset = here.stop
    return (h+h.T)*.5


def _eigenpairs(mf, blocks, mult, nroots, solver, options, *, static=False):
    if solver == 'davidson':
        return _davidson(mf, blocks, mult, nroots, static=static, **options)
    if solver != 'dense':
        raise ValueError("choose solver='dense' or solver='davidson'")
    if options:
        raise ValueError('iterative solver controls require solver="davidson"')
    _check_memory(mf, sum(gap.size for _, _, gap in blocks))
    e, v = mf._xp.linalg.eigh(_response(mf, blocks, mult, static=static))
    return e[:nroots], v[:, :nroots], None


def stability(mf, *, spin_breaking=False, solver='dense', **solver_options):
    """Lowest real RHF/UHF curvature. No complex or spin-flip rotations.

    solver='davidson' accepts the CIS iteration options. Its diagnostics
    refer to A+B, before multiplication by 4 for RHF or 2 for UHF.
    """
    if not isinstance(spin_breaking, (bool, np.bool_)) or (mf.unrestricted and spin_breaking):
        raise ValueError('spin_breaking=True requires a restricted reference')
    blocks = _spaces(mf, 0, None)
    size = sum(gap.size for _, _, gap in blocks)
    if not size:
        raise ValueError('no occupied-virtual rotations')
    mult = None if mf.unrestricted else (3 if spin_breaking else 1)
    e, modes, info = _eigenpairs(mf, blocks, mult, 1, solver, solver_options, static=True)
    rotations = []
    start = 0
    for _, _, gap in blocks:
        rotations.append(host(modes[start:start+gap.size, 0]).reshape(gap.shape).copy())
        start += gap.size
    return StabilityResult(2*mf._fac*float(e[0]), tuple(rotations), bool(spin_breaking), info)


def _spin_square(mf, amplitudes, frozen):
    """S_z(S_z+1) + ||S_+ psi||² for spin-conserving unrestricted CIS.

    With X,Y the alpha and beta excitation operators, the commutator
    [S_+,X+Y] creates a spin-flip single. Applying X+Y to S_+|ref>
    gives two orthogonal double sectors, antisymmetric in the two alpha
    particles or the two beta holes. Evaluate their squared norms via
    Gram identities without constructing a determinant basis.
    """
    na, nb = mf.nelec
    sz = .5*(na-nb)
    ca, cb = host(mf.mo_coeff)
    ov = ca.T @ cb
    vo = ov[na:, :nb]
    oo = ov[frozen:na, :nb]
    xa, xb = amplitudes
    vv = ov[na:, nb:nb+xb.shape[2]]
    out = np.empty(len(xa))
    for k, (x, y) in enumerate(zip(xa, xb)):
        single = np.zeros_like(vo)
        single[:, frozen:] = vv @ y.T
        single[:x.shape[1]] -= x.T @ oo
        aa = x @ vo[:x.shape[1]]
        bb = vo[:, frozen:] @ y
        raised = (np.sum(single**2) + np.sum(vo**2)*(np.sum(x*x)+np.sum(y*y))
                  - np.sum(aa**2) - np.sum(bb**2))
        out[k] = sz*(sz+1)+max(0., raised)
    return out


def cis(mf, nroots=None, *, singlet=None, dipole='gaussian', frozen=0, nvir=None,
        solver='dense', **solver_options):
    """Valence singles from an RHF or UHF reference.

    Request RHF triplets with singlet=False. Triplet transition moments
    from a singlet vanish in this spin-free model. A negative eigenvalue
    is retained as a reference-instability diagnostic. It has no absorption
    strength. Frozen counts are per spin in the valence basis.

    solver='dense' returns the requested roots or the entire spectrum.
    solver='davidson' requires nroots and accepts tol (residual in Eh),
    max_cycle, max_space, block_size, nguess, guard_roots and seed.
    Only the iterative path returns diagnostics, including guard residuals.
    See docs/M6_NDO_DAVIDSON.md for defaults and root coverage limits.
    """
    if dipole not in ('gaussian', 'lowdin', 'ndo'):
        raise ValueError('choose gaussian, lowdin or ndo dipole integrals')
    if singlet is not None:
        if mf.unrestricted:
            raise ValueError('UHF CIS is spin conserving, use singlet=None')
        if not isinstance(singlet, (bool, np.bool_)):
            raise ValueError('singlet must be a boolean')
    mult = None if mf.unrestricted else (1 if singlet is None or singlet else 3)
    blocks = _spaces(mf, frozen, nvir)
    size = sum(gap.size for _, _, gap in blocks)
    if not size:
        raise ValueError('no occupied-to-virtual excitations in this space')
    if nroots is None and solver == 'davidson':
        raise ValueError('specify nroots for matrix-free CIS')
    nroots = size if nroots is None else _integer(nroots, 1, size, 'nroots')
    xp = mf._xp
    energies, vec, info = _eigenpairs(mf, blocks, mult, nroots, solver, solver_options)
    e = host(energies[:nroots])
    amplitudes = []
    mu = np.zeros((nroots, 3))
    if mult != 3:
        position = xp.asarray(_position(mf, dipole))
    offset = 0
    for o, v, gap in blocks:
        x = vec[offset:offset+gap.size, :nroots].T
        if mult != 3 and gap.size:
            mu -= host(x @ (o.T @ position @ v).reshape(3, -1).T)
        amplitudes.append(host(x.reshape(nroots, *gap.shape)).copy())
        offset += gap.size
    if mult == 1:
        mu *= sqrt(2)
    f = (2./3)*np.maximum(e, 0.)*(mu**2).sum(axis=1)
    ss = (_spin_square(mf, amplitudes, frozen) if mf.unrestricted
          else np.full(nroots, (mult**2-1)/4))
    return CISResult(e, tuple(amplitudes), mu, f, mult, ss, info)


def mp2(mf, *, frozen=0, nvir=None):
    """Unscaled canonical MP2 for a valence Hamiltonian, energy only.

    Freeze the lowest frozen occupied orbitals and retain the lowest nvir
    virtual orbitals per spin (None keeps all). UHF also accepts separate
    (alpha, beta) counts for either keyword.
    """
    blocks = _spaces(mf, frozen, nvir, spin_windows=True)
    _check_memory(mf, max(gap.size for _, _, gap in blocks))
    if any(gap.size and float(gap.min()) <= 1.e-10 for _, _, gap in blocks):
        raise ValueError('MP2 requires a positive occupied-virtual gap')
    ss = os = 0.
    for spin, (o, v, gap) in enumerate(blocks):
        if not gap.size:
            continue
        eri = mf._mo_eri(o, v, o, v)
        denom = gap[:, :, None, None]+gap[None, None, :, :]
        ss -= .25*float(((eri-eri.transpose(0, 3, 2, 1))**2/denom).sum())
        if not mf.unrestricted:
            os = -float((eri**2/denom).sum())
            ss *= 2
        elif spin and blocks[0][2].size:
            oa, va, da = blocks[0]
            cross = mf._mo_eri(oa, va, o, v)
            os = -float((cross**2/(da[:, :, None, None]+gap[None, None, :, :])).sum())
    return MP2Result(mf.e_tot+ss+os, ss+os, os, ss)
