"""Shell-quartet orbits and the Coulomb and exchange operators (A02).

See docs/M4_SYMMETRY.md for the weights, AO transformations and cost.  The
integrals are real and used without imposing a symmetry on the density.
"""

from functools import lru_cache

import numpy as np
from pyscf import gto, lib, symm
from scipy.linalg import block_diag

from electrolites._population import array_module


def _powers(ell):
    return [(i, j, ell-i-j) for i in range(ell, -1, -1) for j in range(ell-i, -1, -1)]


def _ao_rotation(mol, axes):
    """Columns are rotated functions expressed in the original AO basis.

    Substitute x' = axes @ x in Cartesian monomials. This avoids extracting
    Euler angles near a pole. The recurrence raises one Cartesian power at
    a time. For solid harmonics solve C U_sph = U_cart C within each shell.
    """
    if np.array_equal(axes, np.eye(3)):
        return np.eye(mol.nao_nr())
    cart = np.ones((1, 1))
    blocks = [cart]
    for ell in range(1, mol._bas[:, gto.ANG_OF].max()+1):
        powers = _powers(ell)
        lower = _powers(ell-1)
        indices = {a: i for i, a in enumerate(powers)}
        prev = {a: i for i, a in enumerate(lower)}
        raised = [[indices[tuple(np.add(b, v))] for b in lower] for v in np.eye(3, dtype=int)]
        out = np.zeros((len(powers), len(powers)))
        for j, a in enumerate(powers):
            q = np.argmax(a)
            b = list(a)
            b[q] -= 1
            col = cart[:, prev[tuple(b)]]
            for c, rows in zip(axes[q], raised):
                out[rows, j] += c * col
        cart = out
        if mol.cart or ell == 1:
            blocks.append(cart)
        else:
            c = gto.cart2sph(ell)
            blocks.append(np.linalg.lstsq(c, cart @ c, rcond=None)[0])
    return block_diag(*(blocks[mol.bas_angular(b)] for b in range(mol.nbas)
                        for _ in range(mol.bas_nctr(b))))


def _operations(mol):
    """Shell permutations and AO coefficient representations in the input frame."""
    from electrolites.symmetry import _OPS, _atom_keys, _check_mol, _match

    _check_mol(mol)
    if hasattr(mol, 'lattice_vectors') or mol.groupname == 'C1':
        raise ValueError('a finite molecule with a nontrivial D2h subgroup is required')
    if not mol.nbas or np.any(mol._bas[:, gto.KAPPA_OF]):
        raise NotImplementedError('real scalar AO basis required')
    axes = np.asarray(mol._symm_axes)
    x = (mol.atom_coords() - mol._symm_orig) @ axes.T
    if (not np.allclose(axes @ axes.T, np.eye(3), atol=1e-12, rtol=0)
            or not np.isfinite(x).all()):
        raise ValueError('invalid symmetry frame')
    if np.linalg.det(axes) < 0:
        axes = -axes
        x = -x
    keys = _atom_keys(mol)
    shells = [np.flatnonzero(mol._bas[:, gto.ATOM_OF] == a) for a in range(mol.natm)]
    loc = mol.ao_loc_nr()
    parity = []
    for b in range(mol.nbas):
        ell = mol.bas_angular(b)
        if mol.cart:
            odd = np.asarray(_powers(ell)) % 2
        else:
            odd = symm.param.SPHERIC_GTO_PARITY_ODD[ell]
        parity.extend(list(odd) * mol.bas_nctr(b))
    # Cartesian shells need the inverse, not the transpose.
    u = _ao_rotation(mol, axes)
    ui = np.linalg.inv(u) if mol.cart else u.T
    permutations, matrices = [], []
    for label in symm.param.OPERATOR_TABLE[mol.groupname]:
        op = _OPS[label]
        other = _match(x @ op, x, keys)
        if other is None or np.max(abs(x @ op - x[other])) > 1e-10:
            raise ValueError('inexact symmetry or inequivalent atoms, call symmetrize first')
        perm = np.empty(mol.nbas, dtype=np.int32)
        for atom, partner in enumerate(other):
            src, dst = shells[atom], shells[partner]
            if (len(src) != len(dst) or not np.array_equal(
                    mol._bas[src, 1:5], mol._bas[dst, 1:5])):
                raise ValueError('incompatible shells on symmetry partners')
            perm[src] = dst
        for i, j in enumerate(perm):
            if i < j and (not np.array_equal(mol.bas_exp(i), mol.bas_exp(j))
                          or not np.array_equal(mol._libcint_ctr_coeff(i),
                                                mol._libcint_ctr_coeff(j))):
                raise ValueError('incompatible exponents or coefficients on symmetry partners')
        indices = np.concatenate([np.arange(loc[b], loc[b+1]) for b in perm])
        sign = 1 - 2 * ((np.asarray(parity) @ (np.diag(op) < 0)) % 2)
        permutations.append(perm)
        matrices.append((u[:, indices] * sign) @ ui)
    return np.array(permutations), np.array(matrices)


def _pair(i, j):
    high = np.maximum(i, j)
    return high * (high + 1) // 2 + np.minimum(i, j)


def _representatives(ops):
    """Choose the smallest pair-of-pairs index of each point-group orbit."""
    i, j = np.tril_indices(ops.shape[1])
    mapped = _pair(ops[:, i].astype(np.int64), ops[:, j].astype(np.int64))
    start = np.arange(len(i) + 1, dtype=np.int64)
    start = start * (start + 1) // 2
    groups, multiplicities = [], []
    for first in range(0, start[-1], 131072):
        ids = np.arange(first, min(first + 131072, start[-1]))
        a = np.searchsorted(start, ids, side='right') - 1
        b = ids - start[a]
        keep = np.ones(len(ids), dtype=bool)
        stabilizer = np.ones(len(ids), dtype=np.int8)
        for image in mapped[1:]:
            index = _pair(image[a], image[b])
            keep &= ids <= index
            stabilizer += ids == index
        a, b = a[keep], b[keep]
        groups.append(np.column_stack((i[a], j[a], i[b], j[b])).astype(np.int32))
        multiplicities.append(len(ops) // stabilizer[keep])
    return np.concatenate(groups), np.concatenate(multiplicities), int(start[-1])


def _ao_indices(quartets, loc, offsets):
    """Build four packed index arrays without a full AO pair matrix."""
    indices = np.empty((4, offsets[-1]), dtype=np.int32)
    for start in range(0, offsets[-1], 131072):
        ids = np.arange(start, min(start + 131072, offsets[-1]))
        rep = np.searchsorted(offsets, ids, side='right') - 1
        r = ids - offsets[rep]
        for axis in range(3, -1, -1):
            b = quartets[rep, axis]
            r, digit = np.divmod(r, loc[b+1] - loc[b])
            indices[axis, start:start+len(ids)] = loc[b] + digit
    return indices


def _cpu(values, indices, dm, with_j, with_k):
    """Sum the eight integral permutations into an unsymmetrized skeleton."""
    n = dm.shape[-1]
    out = [np.zeros_like(dm) if flag else None for flag in (with_j, with_k)]
    for start in range(0, len(values), 131072):
        i, j, k, last = indices[:, start:start+131072]
        v = values[start:start+131072]
        for m, d in enumerate(dm):
            if with_j:
                f = out[0][m].ravel()
                for a, b, c, e in ((i, j, k, last), (k, last, i, j)):
                    f += np.bincount(a*n + b, v * (d[c, e] + d[e, c]), minlength=n*n)
            if with_k:
                f = out[1][m].ravel()
                for a, b, c, e in ((i, j, k, last), (i, j, last, k),
                                    (j, i, k, last), (j, i, last, k)):
                    f += np.bincount(a*n + e, v * d[b, c], minlength=n*n)
                    f += np.bincount(e*n + a, v * d[c, b], minlength=n*n)
    if with_j:
        out[0] = out[0] + out[0].transpose(0, 2, 1)
    return out


@lru_cache(None)
def _kernel():
    import cupy as cp

    return cp.RawKernel(r'''
    extern "C" __global__ void petite_jk(
        const double *v, const int *index, const double *dm,
        double *out_j, double *out_k, const int n, const long long count,
        const int with_j, const int with_k) {
        long long t = blockIdx.x * (long long)blockDim.x + threadIdx.x;
        if (t >= count) return;
        long long off = (long long)blockIdx.y * n * n;
        const double *d = dm + off;
        int i = index[t], j = index[t+count], k = index[t+2*count], last = index[t+3*count];
        double w = v[t];
        if (with_j) {
            double *a = out_j + off;
            double x = w*(d[k*n+last]+d[last*n+k]), y = w*(d[i*n+j]+d[j*n+i]);
            atomicAdd(a+i*n+j, x);
            atomicAdd(a+j*n+i, x);
            atomicAdd(a+k*n+last, y);
            atomicAdd(a+last*n+k, y);
        }
        if (with_k) {
            double *a = out_k + off;
            atomicAdd(a+i*n+last, w*d[j*n+k]);
            atomicAdd(a+i*n+k, w*d[j*n+last]);
            atomicAdd(a+j*n+last, w*d[i*n+k]);
            atomicAdd(a+j*n+k, w*d[i*n+last]);
            atomicAdd(a+last*n+i, w*d[k*n+j]);
            atomicAdd(a+k*n+i, w*d[last*n+j]);
            atomicAdd(a+last*n+j, w*d[k*n+i]);
            atomicAdd(a+k*n+j, w*d[last*n+i]);
        }
    }''', 'petite_jk')


def _gpu(values, indices, dm, with_j, with_k):
    """One device thread per representative AO integral and transformed density."""
    import cupy as cp

    kernel = _kernel()
    j = cp.zeros_like(dm) if with_j else cp.empty(0)
    k = cp.zeros_like(dm) if with_k else cp.empty(0)
    kernel(((len(values) + 255) // 256, len(dm)), (256,),
           (values, indices, dm, j, k, np.int32(dm.shape[-1]), np.int64(len(values)),
            np.int32(with_j), np.int32(with_k)))
    return (j if with_j else None, k if with_k else None)


def _signature(mol):
    """Reject use of representatives after an in-place geometry or basis change."""
    return (mol.symmetry, mol.groupname, mol.cart, mol._atm.tobytes(), mol._bas.tobytes(),
            mol._env[gto.PTR_ENV_START:].tobytes(), np.asarray(mol._symm_axes).tobytes(),
            np.asarray(mol._symm_orig).tobytes())


class PetiteList:
    """Unique shell quartets for exact molecular J and K in a D2h subgroup.

    Construct with the molecule from `symmetry.symmetrize`.  `quartets` is an
    array of four shell indices per representative.  `multiplicity` counts
    distinct images under the point group after integral permutation.  It
    sums to `nquartets`.  `nvalues` counts the AO integrals stored before
    the group sum.  The in-core storage guard `max_memory` is in MB.

    The first `get_jk` call for a Coulomb operator evaluates the unique
    shells with libcint on the CPU. NumPy or CuPy densities select CPU or
    GPU contraction, respectively. Up to two operators are cached per
    backend for range-separated hybrids if the storage limit permits it.
    No density fitting or numerical screening is applied.
    """

    def __init__(self, mol, max_memory=None):
        self.mol = mol
        if max_memory is None:
            max_memory = min(mol.max_memory, 512)
        if not np.isfinite(max_memory) or max_memory <= 0:
            raise ValueError('max_memory must be positive and finite in MB')
        limit = max_memory * 1e6
        npair = mol.nbas * (mol.nbas + 1) // 2
        # A lower bound on the number of stored doubles and four AO indices
        # before building even the shell list. The largest subgroup has order 8.
        n = mol.nao_nr()
        if max(24 * n**4 / 64, 24 * npair * (npair+1) // 16) > limit:
            raise MemoryError('petite-list ERIs exceed max_memory')
        ops, self._rotations = _operations(mol)
        self._signature = _signature(mol)
        self.quartets, self.multiplicity, self.nquartets = _representatives(ops)
        self.quartets.setflags(write=False)
        self.multiplicity.setflags(write=False)
        loc = mol.ao_loc_nr()
        sizes = np.prod(np.diff(loc)[self.quartets], axis=1)
        self.nvalues = int(sizes.sum())
        self.cache_bytes = (24 * self.nvalues + self._rotations.nbytes + 8
                            + len(sizes) * (4*4 + 1 + 8 + 8))
        if self.cache_bytes > limit:
            raise MemoryError(f'petite-list ERIs require {self.cache_bytes/1e6:.2f} MB')
        self._offsets = np.cumsum(np.r_[0, sizes])
        self._indices = _ao_indices(self.quartets, loc, self._offsets)
        i, j, k, last = self.quartets.T
        stabilizer = ((1 + (i == j)) * (1 + (k == last)) * (1 + ((i == k) & (j == last))))
        self._weight = self.multiplicity / (len(ops) * stabilizer)
        self._capacity = 2 if self.cache_bytes + 8*self.nvalues <= limit else 1
        self._cache = {}
        self._device = None

    def _evict(self, cache):
        if len(cache) == self._capacity:
            del cache[next(iter(cache))]

    def _values(self, omega):
        if omega not in self._cache:
            self._evict(self._cache)
            values = np.empty(self.nvalues)
            with self.mol.with_range_coulomb(omega):
                for p, quartet in enumerate(self.quartets):
                    a, b = self._offsets[p:p+2]
                    eri = self.mol.intor_by_shell('int2e', quartet)
                    values[a:b] = eri.ravel() * self._weight[p]
            self._cache[omega] = values
        return self._cache[omega]

    def _arrays(self, xp, omega):
        if xp is np:
            return self._values(omega), self._indices, self._rotations
        device = xp.cuda.runtime.getDevice()
        if self._device is None or self._device[0] != device:
            self._device = (device, {}, xp.asarray(self._indices), xp.asarray(self._rotations))
        _, cache, indices, rotations = self._device
        if omega not in cache:
            self._evict(cache)
            cache[omega] = xp.asarray(self._values(omega))
        return cache[omega], indices, rotations

    def get_jk(self, dm, *, with_j=True, with_k=True, omega=None):
        """Return (J, K) in the input AO frame. Omitted outputs are None.

        `dm` has shape (..., nao, nao). Non-Hermitian and complex densities
        are allowed. A positive (negative) omega selects long (short) range
        and zero selects the full Coulomb interaction, as for PySCF.
        """
        if self._signature != _signature(self.mol):
            raise ValueError('molecule changed, rebuild the petite list')
        omega = float(self.mol.omega if omega is None else omega)
        if not np.isfinite(omega):
            raise ValueError('omega must be finite')
        if not (with_j or with_k):
            raise ValueError('request at least one of J and K')
        xp = array_module(dm[0] if isinstance(dm, (tuple, list)) and len(dm) else dm)
        dm = xp.asarray(dm)
        n = self.mol.nao_nr()
        if dm.shape[-2:] != (n, n) or dm.size == 0:
            raise ValueError('density must have shape (..., nao, nao)')
        if dm.dtype.kind not in 'fcui' or not bool(xp.isfinite(dm).all()):
            raise ValueError('finite numeric density required')
        if dm.dtype.kind == 'c':
            jr, kr = self.get_jk(dm.real, with_j=with_j, with_k=with_k, omega=omega)
            ji, ki = self.get_jk(dm.imag, with_j=with_j, with_k=with_k, omega=omega)
            return (jr+1j*ji if with_j else None, kr+1j*ki if with_k else None)
        shape = dm.shape
        dm = xp.asarray(dm, dtype=xp.float64).reshape(-1, n, n)
        values, indices, rot = self._arrays(xp, omega)
        rt = rot.transpose(0, 2, 1)
        contract = _cpu if xp is np else _gpu
        # Pull back every density, including symmetry-breaking components.
        # The result is a sum over images, never a projection of the density.
        outputs = [xp.empty_like(dm) if flag else None for flag in (with_j, with_k)]
        for start in range(0, len(dm), 32):
            sub = dm[start:start+32]
            d = rot @ sub[:, None] @ rt
            d = xp.ascontiguousarray(d.reshape(-1, n, n))
            for out, f in zip(outputs, contract(values, indices, d, with_j, with_k)):
                if f is not None:
                    image = rt @ f.reshape(len(sub), len(rot), n, n) @ rot
                    out[start:start+len(sub)] = image.sum(axis=1)
        return tuple(f.reshape(shape) if f is not None else None for f in outputs)



class PetiteSCF:
    """Optional conventional J/K builder on top of SymmetrySCF."""
    __name_mixin__ = 'Petite'
    _keys = {'petite_list'}

    def reset(self, mol=None):
        if mol is None:
            mol = self.mol
        plan = PetiteList(mol, self.max_memory)
        super().reset(mol)
        self._sym_x = None
        self.converged = False
        if self.petite_list._rotations.shape[-1] != mol.nao_nr():
            # A guess from a different AO dimension cannot be used as is.
            self.mo_coeff = self.mo_occ = self.mo_energy = None
        self.symmetry_leak = None
        self.petite_list = plan
        return self

    def density_fit(self, *args, **kwargs):
        raise ValueError('petite lists require conventional, not fitted, J/K')

    def undo_symmetry(self):
        obj = super().undo_symmetry()
        plain = lib.view(obj, lib.drop_class(obj.__class__, PetiteSCF))
        plain.__dict__.pop('petite_list', None)
        return plain

    def get_jk(self, mol=None, dm=None, hermi=1, with_j=True, with_k=True, omega=None):
        if ((mol is not None and mol is not self.mol) or self.petite_list.mol is not self.mol):
            raise ValueError('use reset(mol) to rebuild the petite list')
        if dm is None:
            dm = self.make_rdm1()
        return self.petite_list.get_jk(dm, with_j=with_j, with_k=with_k, omega=omega)

    def get_j(self, mol=None, dm=None, hermi=1, omega=None):
        return self.get_jk(mol, dm, hermi, with_k=False, omega=omega)[0]

    def get_k(self, mol=None, dm=None, hermi=1, omega=None, lr_factor=None, sr_factor=None):
        if lr_factor is None and sr_factor is None:
            return self.get_jk(mol, dm, hermi, with_j=False, omega=omega)[1]
        # GPU4PySCF 1.8.1 combines the long- and short-range exchange here.
        omega = self.mol.omega if omega is None else omega
        if not all(np.isfinite(x) for x in (omega, lr_factor, sr_factor) if x is not None):
            raise ValueError('omega and exchange coefficients must be finite')
        if omega == 0:
            if lr_factor is not None and sr_factor is not None and lr_factor != sr_factor:
                raise ValueError('inconsistent exchange coefficients at zero range separation')
            factor = lr_factor if lr_factor is not None else sr_factor
            return factor * self.get_k(mol, dm, hermi, 0.)
        lr_factor = 0. if lr_factor is None else lr_factor
        sr_factor = 0. if sr_factor is None else sr_factor
        if lr_factor == sr_factor:
            return lr_factor * self.get_k(mol, dm, hermi, 0.)
        if not lr_factor:
            return sr_factor * self.get_k(mol, dm, hermi, -abs(omega))
        if not sr_factor:
            return lr_factor * self.get_k(mol, dm, hermi, abs(omega))
        return (sr_factor * self.get_k(mol, dm, hermi, 0.)
                + (lr_factor - sr_factor) * self.get_k(mol, dm, hermi, abs(omega)))
