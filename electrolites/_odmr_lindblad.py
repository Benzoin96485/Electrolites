"""Block Lindblad construction and periodic drive in a triplet optical cycle."""
from dataclasses import dataclass

import numpy as np

from . import aniso, aniso_hyperfine_epr as hf
from .aniso_endor import MUB_MHZ_T, _scalar


@dataclass(frozen=True)
class Triplet:
    """Spin-one tensors in laboratory Cartesian axes (D in cm^-1)."""
    d_cm: object
    g: object = aniso.GE
    nuclei: tuple = ()


@dataclass(frozen=True)
class Rates:
    """Optical decay rates per microsecond, with each ±1 branch counted separately."""
    radiative: float
    isc_zero: float
    isc_one: float
    return_zero: float
    return_one: float

    def __post_init__(self):
        _scalar(self.radiative, 'radiative rate', positive=True)
        for x in (self.isc_zero, self.isc_one, self.return_zero, self.return_one):
            _scalar(x, 'nonradiative rate', nonnegative=True)
        if self.return_zero+self.return_one == 0:
            raise ValueError('shelving state requires a return channel')


def _triplet(level, field, n, dims):
    """In the uncoupled basis for the optical transition operators."""
    spin = aniso._spin(1.)
    electron = np.einsum('ij,jab->iab', hf._tensor(level.g, 'g'), spin)
    zeeman = MUB_MHZ_T*np.kron(electron, np.eye(n))
    zfs = hf.MHZ_PER_CM*hf._quadratic(spin, level.d_cm, 'D')
    h = np.kron(zfs, np.eye(n))+np.einsum('i,ijk->jk', field, zeeman)
    nuc = np.zeros((n, n), complex)
    for k, site in enumerate(level.nuclei):
        s = aniso._spin(site.spin)
        gn = _scalar(site.g_n, 'nuclear g factor')
        local = hf._quadratic(s, site.q_mhz, 'nuclear quadrupole')
        local -= gn*hf.MU_N_OVER_MU_B*MUB_MHZ_T*np.einsum('i,ijk->jk', field, s)
        nuc += aniso._embed(local, [k], dims)
        a = hf._tensor(site.a_mhz, 'hyperfine')
        pair = np.einsum('ij,iab,jcd->acbd', a, spin, s)
        h += aniso._embed(pair.reshape(3*dims[k], -1), [0, k+1], [3]+dims)
    return h+np.kron(np.eye(3), nuc), zeeman, nuc


def commutator(h):
    eye = np.eye(len(h))
    return -2j*np.pi*(np.kron(h, eye)-np.kron(eye, h.T))


def _loss(k):
    eye = np.eye(len(k))
    return .5*(np.kron(k, eye)+np.kron(eye, k.T))


def _reset(m, n):
    # Tr_N(rho) tensor 1/n minus rho, using row-major vectorization.
    op = np.eye(m*m).reshape(m, m, m, m)
    trace = np.eye(n)
    p = np.einsum('abcd,ij,kl->aibjckdl', op, trace, trace)
    return p.reshape((m*n)**2, -1)/n-np.eye((m*n)**2)


def _jump(matrix, src, dst, op, rate):
    matrix[dst, src] += rate*np.kron(op, op.conj())
    matrix[src, src] -= rate*_loss(op.conj().T @ op)


def generator(ground, excited, field, axis, rates, dims, reset, dephasing):
    n = int(np.prod(dims))
    d = 3*n
    levels = [d, d, n]
    ends = np.cumsum([0]+[x*x for x in levels])
    blocks = [slice(a, b) for a, b in zip(ends[:-1], ends[1:], strict=True)]
    g, e, shelf = blocks
    dark = np.zeros((ends[-1], ends[-1]), complex)
    pump = np.zeros_like(dark)
    hg, drive, hs = _triplet(ground, field, n, dims)
    he, _, _ = _triplet(excited, field, n, dims)
    for block, h in zip(blocks, [hg, he, hs], strict=True):
        dark[block, block] = commutator(h)
        if reset:
            dark[block, block] += reset*_reset(len(h)//n, n)
    sz = np.einsum('i,ijk->jk', axis, aniso._spin(1.))
    _, v = np.linalg.eigh(sz)
    for k in range(3):
        projector = np.kron(np.outer(v[:, k], v[:, k].conj()), np.eye(n))
        ket = np.kron(v[:, k, None], np.eye(n))
        _jump(pump, g, e, projector, 1.)
        _jump(dark, e, g, projector, rates.radiative)
        _jump(dark, e, shelf, ket.conj().T, rates.isc_zero if k == 1 else rates.isc_one)
        _jump(dark, shelf, g, ket, rates.return_zero if k == 1 else rates.return_one)
    if dephasing:
        _jump(dark, g, g, np.kron(sz, np.eye(n)), 2.*dephasing)
    trace = np.concatenate([np.eye(m).ravel() for m in levels])
    return dark, pump, drive, blocks, trace, hg


def fixed_point(matrix, trace):
    a = matrix.copy()
    a[0] = trace
    s = np.linalg.svd(a, compute_uv=False)
    if s[-1] <= 16*len(a)*np.finfo(float).eps*s[0]:
        raise ValueError('stationary state is not uniquely resolved, check disconnected spin sectors')
    rhs = np.zeros(len(trace))
    rhs[0] = 1.
    return np.linalg.solve(a, rhs)


def harmonics(base, coupling, freq, trace, order, xp):
    """Eliminate positive harmonics downwards. Obtain negative ones by conjugation.

    For R(t) = sum R_q exp(i q w t), write R_q = -K_q R_(q-1).
    Only the ground density is driven, so only its columns need solving.
    """
    n = len(base)
    size = len(coupling)
    d = round(np.sqrt(size))
    swap = xp.asarray(np.arange(size).reshape(d, d).T.ravel())
    b = xp.asarray(coupling)
    source = xp.zeros((len(freq), n, size), dtype=complex)
    source[:, :size] = b
    shift = 2j*np.pi*xp.asarray(freq)[:, None]
    edges = xp.arange(n)
    k = None
    propagators = []
    for q in range(order, 0, -1):
        a = xp.broadcast_to(xp.asarray(base), (len(freq), n, n)).copy()
        a[:, edges, edges] -= q*shift
        if k is not None:
            a[:, :size, :size] -= b @ k
        k = xp.linalg.solve(a, source)[:, :size].copy()
        propagators.append(k)
    dc = xp.broadcast_to(xp.asarray(base), (len(freq), n, n)).copy()
    dc[:, :size, :size] -= b @ (k+k[:, swap][:, :, swap].conj())
    dc[:, 0] = xp.asarray(trace)
    rhs = xp.zeros((len(freq), n, 1), complex)
    rhs[:, 0] = 1.
    density = xp.linalg.solve(dc, rhs)
    last = density[:, :size]
    for mat in reversed(propagators):
        last = -mat @ last
    # Frobenius norm of the forcing left at harmonic q=order+1.
    leak = xp.linalg.norm((b @ last)[:, :, 0], axis=1)
    if xp is np:
        return density[:, :, 0], leak
    return xp.asnumpy(density[:, :, 0]), xp.asnumpy(leak)
