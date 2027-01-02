"""Orbital, active-density and explicit geometry derivatives of a ct grid."""
import numpy as np
from pyscf.dft import gen_grid, numint, radi
from pyscf.grad import rks

from electrolites._ct_partials import partials
from electrolites._ecp_grid import response_grid
from electrolites._population import array_module
from electrolites.ct_mcpdft import CUTOFF


def pair_factor(ladder, nelec, ci):
    """A real square root of the active on-top pair density.

    At a point, contract both annihilators of opposite spin against
    orbital values. The squared norm gives Pi_a without cancellation
    between positive and negative parts of a 2-RDM contraction.
    """
    n = ladder.norb
    if not all(nelec):
        return np.zeros((1, n*n))
    low = nelec[0]-1, nelec[1]
    out = []
    for p in range(n):
        x = ladder.apply(-1, 0, p, ci, nelec)
        out.extend(ladder.apply(-1, 1, q, x, low).ravel() for q in range(n))
    f = np.array(out).reshape(n, n, -1)
    f = (.5 * (f + f.swapaxes(0, 1))).reshape(n*n, -1).T
    return np.linalg.qr(f, mode='r') if len(f) > n*n else f


def _configuration(mol, grids):
    if grids is None:
        grids = gen_grid.Grids(mol)
        grids.level, grids.verbose = 4, 0
    if type(grids) is not gen_grid.Grids or grids.mol is not mol:
        raise ValueError('use a PySCF Grids object for this molecule')
    schemes = (gen_grid.original_becke, gen_grid.stratmann)
    adjusts = (None, radi.treutler_atomic_radii_adjust, radi.becke_atomic_radii_adjust)
    if (grids.becke_scheme not in schemes or grids.radii_adjust not in adjusts
            or grids.atomic_radii is None and grids.radii_adjust is not None
            or grids.symmetry):
        raise NotImplementedError('requires a supported atom-centered grid and radii adjustment')
    return grids


def _verify(grids, generated):
    """Reject stale, pruned or externally edited coordinates and weights."""
    def ordered(coords, weights):
        data = np.column_stack((coords, weights))
        # PySCF appends zero-weight padding after sorting.
        if len(data) > size:
            if np.any(data[size:, -1] != 0.):
                raise ValueError('unexpected extra quadrature points')
            data = data[:size]
        return data[np.lexsort(data.T[::-1])]

    c, w = (np.concatenate(v) for v in zip(*generated))
    size = len(w)
    a = ordered(c, w)
    b = ordered(grids.coords, grids.weights)
    if a.shape != b.shape or not np.allclose(a, b, atol=1.e-10, rtol=1.e-10):
        raise ValueError('grid coordinates and weights must match the atom-centered quadrature')


def _ao(mol, coords, deriv, xp):
    if xp is np:
        return numint.eval_ao(mol, coords, deriv=deriv).transpose(0, 2, 1)
    from gpu4pyscf.dft import numint as gpu
    return gpu.eval_ao(mol, xp.asarray(coords), deriv=deriv, transpose=False)


# PySCF orders derivatives as 1, x, y, z, xx, xy, xz, yy, yz, zz.
_DERIV = ((1, 4, 5, 6), (2, 5, 7, 8), (3, 6, 8, 9))


class Grid:
    """Accumulate the derivatives of scale_x E_x + scale_c E_c."""
    def __init__(self, mol, grids, mo, ncore, dm, factor, xc, scale_x, scale_c, block_size):
        self.xp = xp = array_module(mo)
        self.mo, self.dm = mo, dm
        self.core = ncore
        self.cas = len(dm) - ncore
        self.occ = mo[:, :len(dm)]
        self.factor = xp.asarray(factor)
        self.xc, self.sx, self.sc = xc, scale_x, scale_c
        self.u = xp.zeros((self.cas, self.cas))
        self.w = xp.zeros((self.cas**2, self.cas**2))
        self.field = xp.zeros_like(mo)
        self.basis = xp.zeros((len(mo), 3))
        self.moving = xp.zeros((mol.natm, 3))
        self.weight = xp.zeros_like(self.moving)
        self.totals = xp.zeros(4)
        grids = _configuration(mol, grids)
        generated = []
        for atom, (coords, weights, dw) in enumerate(rks.grids_response_cc(response_grid(grids))):
            if grids.coords is not None:
                generated.append((coords, weights))
            for start in range(0, len(weights), block_size):
                sl = slice(start, start + block_size)
                ao = _ao(mol, coords[sl], 2 if xc == 'PBE' else 1, xp)
                self._block(atom, ao, xp.asarray(weights[sl]), xp.asarray(dw[:, :, sl]))
        if grids.coords is not None:
            _verify(grids, generated)
        self.w = self.w.reshape((self.cas,)*4)
        self.basis = xp.stack([self.basis[i:j].sum(axis=0)
                               for i, j in mol.aoslice_by_atom()[:, 2:]])
        self.direct = self.basis + self.moving + self.weight
        if (not bool(xp.isfinite(self.totals).all()) or not float(self.totals[2]) > 0.
                or not bool(xp.isfinite(self.direct).all())):
            raise ValueError('empty or nonfinite ct-MC-PDFT quadrature')

    def _block(self, atom, ao, weights, dw):
        xp, core = self.xp, self.core
        gga = self.xc == 'PBE'
        mo = self.occ.T @ ao[0]
        d = self.dm @ mo
        n = (d * mo).sum(axis=0)
        ok = n > CUTOFF
        if not bool(ok.any()):
            return
        n, mo, d = n[ok], mo[:, ok], d[:, ok]
        ao = xp.ascontiguousarray(ao[:, :, ok])
        nc = (d[:core] * mo[:core]).sum(axis=0)
        a = mo[core:]
        pair = (a[:, None] * a[None]).reshape(self.cas**2, -1)
        amp = self.factor @ pair
        pi = .25*nc*(2*n - nc) + (amp*amp).sum(axis=0)
        r = 4*pi / n**2
        sigma = None
        if gga:
            psi = self.occ.T @ ao[1:4]
            grad = 2 * (d * psi).sum(axis=1)
            sigma = (grad*grad).sum(axis=0)
        ex, ec = partials(n, sigma, r, self.xc)
        w = weights[ok]
        self.totals += xp.stack([(w*t).sum() for t in (ex[0], ec[0], n, n*(r > 1.))])
        # The movement of the Becke boundaries multiplies the unweighted
        # energy density. The remaining derivatives carry the quadrature weight.
        e = self.sx*ex[0] + self.sc*ec[0]
        self.weight += dw[:, :, ok] @ e
        vn, vs, vr = (None if x is None else w*(self.sx*x + self.sc*c)
                      for x, c in zip(ex[1:], ec[1:]))
        vp = 4 * vr / n**2
        va = vn - 2*r*vr/n + .5*nc*vp
        # Coefficients of dphi and d(grad phi) at fixed density matrices.
        delta = 2 * va * d
        delta[:core] += (n-nc) * vp * d[:core]
        pair_bar = (self.factor.T @ amp).reshape(self.cas, self.cas, -1)
        delta[core:] += 4 * vp * (pair_bar * a[None]).sum(axis=1)
        # Active-space potentials for dD and dGamma/2 at fixed orbitals.
        half = .5 * va * a
        variations = [delta]
        if gga:
            vec = (grad[:, None] * psi).sum(axis=0)
            delta += 4 * vs * (self.dm @ vec)
            half += 2 * vs * vec[core:]
            variations.extend(4 * vs * g * d for g in grad)
        self.u += half @ a.T + a @ half.T
        self.w += (pair * vp) @ pair.T
        self._orbital_motion(atom, ao, variations)

    def _orbital_motion(self, atom, ao, variations):
        # Motion of the grid center and the opposite motion of every AO
        # center. The unprojected coefficient derivative is needed for Pulay.
        for k, v in enumerate(variations):
            self.field[:, :len(self.dm)] += self.mo.T @ (ao[k] @ v.T)
            bar = self.occ @ v
            for xyz, idx in enumerate(_DERIV):
                s = (bar * ao[idx[k]]).sum(axis=1)
                self.basis[:, xyz] -= s
                self.moving[atom, xyz] += s.sum()
