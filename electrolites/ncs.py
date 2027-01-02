"""Natural chemical shielding analysis of GIAO shielding tensors (roadmap J02).

Written from the published definition: J. A. Bohmann, F. Weinhold, T. C. Farrar,
J. Chem. Phys. 107, 1173 (1997). Shielding tensors of HF and KS determinants are
divided into contributions of NBOs, their delocalization tails, NLMOs and canonical
MOs. It uses the response of nmr.py and the orbitals of nbo.py, on the CPU or the GPU
according to the reference. See docs/M3_NCS.md.
"""
from numbers import Integral
from types import SimpleNamespace

import numpy as np

from .nbo import _same_density, nbo
from .nmr import PPM, _london_response, _magnetic_reference, _probes, _site_operators, analyze
from ._population import host

__all__ = ['ncs', 'NCS']

PARTS = ('total', 'unperturbed', 'induced')


def charge_center(mol):
    z = mol.atom_charges()
    return z @ mol.atom_coords() / z.sum()


def _shifted(mol, origin, s, s1, u, co, cv):
    """First-order orbitals [B, p, k] for coordinates that count from origin, and the
    diagonal AO phases that change the operators in the same way.

    The London phase exp(-i/2 (B x R_p).r) of AO p contains the coordinate r. Moving
    its zero multiplies each AO by a constant phase. The occupied block of the
    first-order orbitals stays -S1/2.
    """
    slices = mol.aoslice_by_atom()[:, 2:]
    centers = np.repeat(mol.atom_coords(), slices[:, 1]-slices[:, 0], axis=0)
    phase = .5*np.cross(origin, centers).T                          # [B, p]
    left = phase[:, :, None]*s
    s1 = s1 + left - left.swapaxes(1, 2)
    mix = cv.T @ left.swapaxes(1, 2) @ co
    return cv @ (u+mix) - .5*co @ (co.T @ s1 @ co), phase


class Contributions:
    """Contributions of one spin block (or of the doubly occupied orbitals) in ppm.

    pairs[part] is [center, B, m, n, j]: NBO n in NLMO j, where j < nlewis also numbers
    the parent NBO. mo[part] is [center, k, B, m] for the occupied canonical orbitals.
    """

    def __init__(self, orbitals, pairs, mo):
        self.orbitals, self.pairs, self.mo = orbitals, pairs, mo

    def lewis(self, part='total'):
        """Parent NBOs, [center, j, B, m]."""
        return np.einsum('cxyjj->cjxy', self.pairs[part][:, :, :, :self.orbitals.nlewis])

    def nlmo(self, part='total'):
        """NLMOs, i.e. the parent with its tail, [center, j, B, m]."""
        return np.einsum('cxynj->cjxy', self.pairs[part])

    def non_lewis(self, part='total'):
        """Delocalization tails, [center, j, B, m]."""
        return self.nlmo(part) - self.lewis(part)


class NCS:
    """Natural chemical shielding analysis.

    atoms, coords, origin, nbo; total, unperturbed, induced [center, B, m]; orbitals with
    one entry of Contributions, or alpha and beta. Index a result for a spin block.
    """

    def __init__(self, atoms, coords, origin, result, orbitals, residual, backend,
                 nlmo_method='polar', magnetization_exponents=None):
        self.atoms, self.coords, self.origin, self.nbo = atoms, coords, origin, result
        self.orbitals, self.residual, self.backend = orbitals, residual, backend
        self.nlmo_method = nlmo_method
        self.magnetization_exponents = magnetization_exponents
        for part in PARTS:
            setattr(self, part, sum(x.nlmo(part).sum(axis=1) for x in orbitals))

    def __getitem__(self, spin):
        return self.orbitals[spin]

    def lewis(self, part='total'):
        """Sum over all parent NBOs, [center, B, m]."""
        return sum(x.lewis(part).sum(axis=1) for x in self.orbitals)

    def non_lewis(self, part='total'):
        """Sum over all delocalization tails, [center, B, m]."""
        return sum(x.non_lewis(part).sum(axis=1) for x in self.orbitals)

    def axes(self, center):
        """Principal axes (columns) of the symmetric part of the total tensor."""
        return analyze(self.total[center])['axes']

    def principal(self, center, tensors):
        """Tensors [..., B, m] of a center in its principal axis frame s11 <= s22 <= s33.

        Returns the diagonal (s11, s22, s33), the antisymmetric elements (12, 13, 23), the
        anisotropy s33 - (s11 + s22)/2 and the isotropic part. All are additive.
        """
        r = self.axes(center)
        t = r.T @ np.asarray(tensors) @ r
        d = np.einsum('...ii->...i', t)
        anti = np.stack([(t[..., i, k]-t[..., k, i])/2 for i, k in ((0, 1), (0, 2), (1, 2))], -1)
        return SimpleNamespace(diagonal=d, antisymmetric=anti,
                               anisotropy=d[..., 2]-(d[..., 0]+d[..., 1])/2,
                               isotropic=d.mean(axis=-1))

    def delocalizations(self, center, threshold=.1, part='total', spin=0):
        """NBOs n in the tail of NLMO j with an isotropic or principal component above
        threshold (ppm), as dicts with donor, acceptor, tensor, isotropic and diagonal.
        """
        x = self.orbitals[spin]
        t = np.moveaxis(x.pairs[part][center], (2, 3), (1, 0))       # [j, n, B, m]
        p = self.principal(center, t)
        size = np.maximum(abs(p.isotropic), abs(p.diagonal).max(axis=-1))
        return [dict(donor=int(j), acceptor=int(n), tensor=t[j, n],
                     isotropic=float(p.isotropic[j, n]), diagonal=p.diagonal[j, n])
                for j, n in np.argwhere(size > threshold) if j != n]

    def _names(self):
        mol = self.nbo.npa.mol
        if self.atoms is None:
            return [f'point {i}' for i in range(len(self.coords))]
        return [f'{mol.atom_symbol(a)}{a}' for a in self.atoms]

    def report(self, part='total'):
        """Isotropic parent (L) and tail (NL) contributions of every NBO and center."""
        def iso(t):
            return np.trace(t, axis1=-2, axis2=-1)/3

        def line(name, kind, values):
            return f'{name:22s} {kind:2s} ' + ' '.join(f'{v:9.2f}' for v in values)

        lines = [f'Natural chemical shielding, {part}, isotropic (ppm)',
                 ' '*26 + ' '.join(f'{x:>9s}' for x in self._names())]
        for s, x in enumerate(self.orbitals):
            if len(self.orbitals) == 2:
                lines.append(('alpha', 'beta')[s])
            lewis, tail = iso(x.lewis(part)), iso(x.non_lewis(part))
            for j in range(x.orbitals.nlewis):
                lines.append(line(f'{j:3d} {x.orbitals.label(j)}', 'L', lewis[:, j]))
                lines.append(line('', 'NL', tail[:, j]))
        lines += [line('Lewis', '', iso(self.lewis(part))),
                  line('non-Lewis', '', iso(self.non_lewis(part))),
                  line('Total', '', iso(getattr(self, part)))]
        return '\n'.join(lines)


def ncs(mf, atoms=None, *, points=None, result=None, origin=None, nlmo_method='polar',
        magnetization='point', tol=1e-10, max_cycle=80, block_size=4096, **kwargs):
    """Divide the GIAO shielding tensors of an SCF object into NBO contributions.

    atoms, points and magnetization follow nmr.shielding. result is an NBO analysis of the same
    SCF density; without it one is made with the keywords of nbo.nbo. origin (bohr) is
    the zero of the coordinates in the London phases, by default the center of
    nuclear charge. The total does not depend on it, but the contributions do.
    nlmo_method selects the 'polar' or 'jacobi' rotations of Orbitals.nlmo.
    """
    if not isinstance(block_size, Integral) or isinstance(block_size, bool) or block_size < 1:
        raise ValueError('block_size must be a positive integer')
    ref = _magnetic_reference(mf, tol, max_cycle, london=True)
    mf, xp = ref.mf, ref.xp
    if result is not None and kwargs:
        raise ValueError('give either an NBO result or options for the search')
    mol = mf.mol
    atoms, coords, zeta = _probes(mol, atoms, points, magnetization)
    origin = charge_center(mol) if origin is None else np.array(origin, dtype=float)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError('origin must be one Cartesian point in bohr')
    if result is None:
        if ref.fock is not None and kwargs.get('fock') is None:
            kwargs['fock'] = ref.fock
        result = nbo(mf, **kwargs)
        s = result.npa.s
    else:
        s = _same_density(mf, result)
    nlmos = [o.nlmo(nlmo_method) for o in result.orbitals]
    coeff, occ = host(mf.mo_coeff), host(mf.mo_occ)
    if coeff.ndim == 2:
        coeff, occ = coeff[None], occ[None]
    fac = 2. if len(coeff) == 1 else 1.
    if len(result.orbitals) != len(coeff):
        raise ValueError('the NBO result and the SCF object need the same spin blocks')

    first = _london_response(mf, xp, ref.kind, ref.rsh, tol, max_cycle, block_size, ref.f1)
    s1 = host(first.s1)
    blocks = []
    for c, w, u, o, nlmo in zip(coeff, occ, first.u, result.orbitals, nlmos):
        co, cv = c[:, w > 0], c[:, w == 0]
        a, d = (nlmo[k][:, :o.nlewis] for k in ('nbo_coeff', 'coeff'))
        t = d.T @ s @ co                                            # NLMO <- MO
        if t.shape[0] != t.shape[1] or abs(t @ t.T-np.eye(len(t))).max(initial=0) > 1e-6:
            raise ValueError('the NBO result does not belong to this SCF density')
        c1, phase = _shifted(mol, origin, s, s1, host(u), co, cv)
        blocks.append(SimpleNamespace(a=a, d=d, b=o.coeff, co=co, c1=c1, d1=c1 @ t.T))

    pairs = [{p: [] for p in PARTS} for _ in blocks]
    mos = [{p: [] for p in PARTS} for _ in blocks]
    for h2, h1 in _site_operators(mol, coords, zeta):
        left = phase[:, None, :, None]*h1[None]
        h2 = .5*(h2+h2.swapaxes(-1, -2)) + left + left.swapaxes(-1, -2)
        for x, pair, mo in zip(blocks, pairs, mos):
            q = fac*PPM
            bh = x.b.T @ h1
            low = q*x.a*(x.b.T @ h2 @ x.d)
            ind = 2*q*x.a*(bh[None] @ x.d1[:, None])
            for p, v in zip(PARTS, (low+ind, low, ind)):
                pair[p].append(v)
            low = q*np.einsum('pk,xypk->kxy', x.co, h2 @ x.co)
            ind = 2*q*np.einsum('pk,xypk->kxy', x.co, h1[None] @ x.c1[:, None])
            for p, v in zip(PARTS, (low+ind, low, ind)):
                mo[p].append(v)
    orbitals = [Contributions(o, {p: np.array(v) for p, v in a.items()},
                              {p: np.array(v) for p, v in b.items()})
                for o, a, b in zip(result.orbitals, pairs, mos)]
    return NCS(atoms, coords, origin, result, orbitals, first.residual,
               'cpu' if xp is np else 'gpu', nlmo_method, zeta)
