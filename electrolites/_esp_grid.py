"""Blocked Coulomb potentials and the ORCA 7 CHELPG lattice."""
from math import prod
from numbers import Integral, Real

import numpy as np
from pyscf.gto import charge
from scipy.spatial.distance import cdist

from ._population import host, real_array, spin_dm
from .moist_radii import RadiiSet

try:
    from math import fma
except ImportError:  # Python 3.10–3.12
    from fractions import Fraction

    def fma(x, y, z):
        return float(Fraction(float(x))*Fraction(float(y))+Fraction(float(z)))


BOHR = .5291772083  # ORCA 7 conversion for lengths in angstrom


def length(x, name):
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, Real) or not 0 < x < np.inf:
        raise ValueError(f'{name} must be a positive finite number')
    return float(x)


def block_count(n):
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, Integral) or n < 1:
        raise ValueError('block_size must be a positive integer')
    return int(n)


def centers_of(mol):
    a = np.asarray(mol.atom_coords())
    if not len(a) or a.shape != (mol.natm, 3) or not np.isfinite(a).all():
        raise ValueError('expected nonempty molecular coordinates')
    charges = mol.atom_charges()
    if np.any(charges <= 0) or np.any(charges != np.rint(charges)):
        raise NotImplementedError('ghost centers and fractional nuclei are unsupported')
    return a


def radii_of(mol, radii):
    """Resolve hard exclusions in angstrom using atomic numbers even for ECPs."""
    if isinstance(radii, str):
        if radii.lower() == 'cosmo':
            # The CHELPG keyword COSMO matches the *CPCM* table.
            return RadiiSet('cpcm_radii').resolve(mol, unit='Angstrom')
        if radii.lower() == 'bw':
            z = np.array([charge(s) for s in mol.elements])
            if z.min() < 1 or z.max() > 18:
                raise ValueError('BW radii are defined only for H through Ar. Supply explicit radii.')
            return np.select([z <= 2, z <= 6, z <= 10], [1.45, 1.5, 1.7], 2.)
        raise ValueError("radii must be 'cosmo', 'bw' or one radius per atom in angstrom")
    if isinstance(radii, RadiiSet):
        return radii.resolve(mol, unit='Angstrom')
    r = host(radii)
    if r.dtype.kind not in 'iuf' or r.shape != (mol.natm,) or not np.all((r > 0.) & np.isfinite(r)):
        raise ValueError('expected a finite positive radius in angstrom per atom')
    return r.astype(float)


def _distances(p, a, inner, outer):
    d = cdist(p, a)
    # Only a few grid points can be exactly on the open/closed boundary.
    # Re-evaluate near ties with the same fused operations on every platform.
    near = (abs(d-outer) <= 8*np.spacing(outer)) | (abs(d-inner) <= 8*np.spacing(inner))
    for i, j in zip(*np.nonzero(near)):
        x, y, z = p[i]-a[j]
        d[i, j] = np.sqrt(fma(z, z, fma(y, y, x*x)))
    return d


def lattice(mol, spacing, rmax, radii, block_size):
    """Yield accepted coordinates in bohr, z varying fastest."""
    from math import floor

    a = centers_of(mol)
    inner = radii_of(mol, radii)*(1./BOHR)
    h = length(spacing, 'spacing')*(1./BOHR)
    outer = length(rmax, 'rmax')*(1./BOHR)
    size = block_count(block_size)
    lower = a.min(0)-outer
    ratio = (a.max(0)+outer-lower)/h
    if not np.isfinite(ratio).all() or np.any(ratio > np.iinfo(np.intp).max):
        raise ValueError('invalid lattice size')
    shape = tuple(floor(t+4*np.spacing(t)) for t in ratio)
    n = prod(shape)
    if n < 1 or n > np.iinfo(np.intp).max:
        raise ValueError('empty or oversized lattice, check spacing and rmax')
    if np.all(inner >= outer):
        raise ValueError('rmax does not reach beyond any exclusion radius')
    # Construct each axis once. Unlike a dense mesh this costs O(nx+ny+nz).
    axes = [np.fromiter((fma(h, i, x) for i in range(k)), float, k)
            for x, k in zip(lower, shape)]
    for start in range(0, n, size):
        ind = np.unravel_index(np.arange(start, min(start+size, n)), shape)
        p = np.column_stack([axis[i] for axis, i in zip(axes, ind)])
        d = _distances(p, a, inner, outer)
        keep = (d.min(1) < outer) & (d >= inner).all(1)
        if np.any(keep):
            yield p[keep]


def xyz(xp, x, name):
    r = real_array(xp, x, name)
    if r.ndim != 2 or r.shape[1] != 3 or not len(r):
        raise ValueError(f'{name} must have shape (n, 3) with n > 0')
    return r


def inverse(xp, p, a):
    r = xp.linalg.norm(p[:, None, :]-a[None, :, :], axis=2)
    if bool((r == 0.).any()):
        raise ValueError('a potential point coincides with a charge site')
    return 1./r


class ESP:
    """Total nuclear and electronic electrostatic potential for a fixed AO density."""

    def __init__(self, mf, dm, block_size):
        self.mol = mol = mf.mol
        if mol.omega != 0:
            raise ValueError('expected a full-range Coulomb operator')
        self.xp, d = spin_dm(mf, dm)
        xp = self.xp
        self.dm = d.sum(axis=0)
        self.centers = xp.asarray(centers_of(mol))
        self.z = xp.asarray(mol.atom_charges(), dtype=float)
        self.size = size = block_count(block_size)
        if xp is np:
            # Bound the uncontracted int1e_grids output to about 64 MiB.
            self.size = min(size, max(1, (8*1024**2)//mol.nao**2))
        else:
            from gpu4pyscf.gto.int3c1e import VHFOpt
            self.opt = VHFOpt(mol)
            self.opt.build(1.e-14, aosym=True)

    def moments(self):
        xp = self.xp
        a = self.centers
        center = a.mean(0)
        s = xp.asarray(self.mol.intor_symmetric('int1e_ovlp'))
        n = float(xp.einsum('pq,qp->', self.dm, s))
        q = float(self.z.sum())-n
        with self.mol.with_common_orig(host(center)):
            r = xp.asarray(self.mol.intor_symmetric('int1e_r', comp=3))
        dip = self.z @ (a-center)-xp.einsum('xpq,qp->x', r, self.dm)
        return q, host(dip), host(center)

    def __call__(self, p):
        xp = self.xp
        p = xp.ascontiguousarray(p)
        inv = inverse(xp, p, self.centers)
        if xp is np:
            r = self.mol.intor('int1e_grids', grids=p)
            electronic = np.einsum('ipq,qp->i', r, self.dm)
        else:
            from gpu4pyscf.gto.int3c1e import int1e_grids
            electronic = int1e_grids(self.mol, p, dm=self.dm, intopt=self.opt)
        return inv, inv @ self.z-electronic
