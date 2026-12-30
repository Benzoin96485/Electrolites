"""Spin-projected unrestricted TDA operators and selected-space HF energies.

All projectors are normalized matrix units in SU(2). See
docs/M3_SOC_PROJECTION.md for conventions, quadrature and validation.
"""
from dataclasses import dataclass, field, replace
from math import comb
from numbers import Integral, Real

import numpy as np
from pyscf.data import nist

from . import _soc_multiplets as sm
from ._population import array_module, host
from ._rocis_soc import _expand
from .qdpt import _cross_spin, _spin


def _flat(x):
    return x.reshape(len(x), -1)


def _join(blocks, xp):
    a, b, c, d = blocks
    return xp.concatenate((xp.concatenate((a, b), axis=-1), xp.concatenate((c, d), axis=-1)), axis=-2)


class _Rotation:
    """Reference and arbitrary CIS columns under one spin rotation.

    F = [[A,B],[C,D]], Q = inv(A), L=CQ, R=QB, V=D-LB.
    No inverse involves an excited determinant. A has positive symmetric
    part cos(beta/2) I at every interior integration point.
    """

    def __init__(self, c0, x, f):
        xp = self.xp = array_module(x)
        self.x = x
        self.o = o = x.shape[1]
        a, b = f[:o, :o], f[:o, o:]
        self.det = xp.linalg.det(a)
        self.q = q = xp.linalg.inv(a)
        self.left = left = f[o:, :o] @ q
        self.v = v = f[o:, o:]-left @ b
        self.bra = c0+_flat(x) @ left.T.ravel()
        self.ket = c0+_flat(x) @ (q @ b).ravel()
        self.t = q.T @ x @ v.T
        self.gram = self.det*(self.bra[:, None]*self.ket+_flat(x) @ _flat(self.t).T)

    def one(self, op, *, transition=False):
        """Derivative under F -> (I+t op) F.

        Subtract the reference trace. For transition=True subtract
        the full rotated transition trace, as used by the HF kernel.
        """
        o, left, x, t = self.o, self.left, self.x, self.t
        oo, ov = op[:o, :o], op[:o, o:]
        vo, vv = op[o:, :o], op[o:, o:]
        p = oo+ov @ left
        dl = vo+vv @ left-left @ p
        dr = self.q @ ov @ self.v
        dt = t @ (vv-left @ ov).T-p.T @ t
        a, b = _flat(x) @ dl.T.ravel(), _flat(x) @ dr.ravel()
        result = self.det*(a[:, None]*self.ket+self.bra[:, None]*b+_flat(x) @ _flat(dt).T)
        if not transition:
            result += (p.trace()-oo.trace())*self.gram
        return result


def _spinor_coeff(coeff, nelec, xp):
    """Map packed occupied then virtual columns to alpha then beta AO rows."""
    ca, cb = coeff
    i, j = nelec
    n = ca.shape[1]
    zero = xp.zeros_like(ca)
    order = np.r_[:i, n:n+j, i:n, n+j:2*n]
    return _join((ca, zero, zero, cb), xp)[:, order]


# A pair of dense spatial AO transformations for small conventional models.
# Larger jobs use the backend's direct, nonsymmetric JK builder.
_ERI_BYTES = 128 << 20


class _Hamiltonian:
    """Spin-independent all-electron UHF Hamiltonian on the projected span."""

    def __init__(self, space):
        from pyscf import scf
        info = space.metadata
        if info.get('reference_model') != 'uhf' or info.get('density_fit'):
            raise NotImplementedError('projected_hf requires conventional all-electron UHF')
        mol = space._mol
        xp = array_module(space._coeff[0])
        self.n = n = mol.nao
        self.c = _spinor_coeff(space._coeff, mol.nelec, xp)
        self.mf = scf.UHF(mol)
        if xp is not np:
            self.mf = self.mf.to_gpu()
        budget = min(_ERI_BYTES, mol.max_memory*1.e5)  # at most 10% of max_memory in MB
        if xp is not np:
            budget = min(budget, .1*xp.cuda.runtime.memGetInfo()[0])
        self.eri = None
        if 2*n**4*8 <= budget:
            eri = xp.asarray(mol.intor('int2e', aosym='s1'))
            self.eri = (eri.reshape(n*n, n*n), eri.transpose(0, 3, 1, 2).reshape(n*n, n*n))
        core = xp.asarray(self.mf.get_hcore())
        self.h = self.c.T @ xp.kron(xp.eye(2), core) @ self.c
        self.shift = mol.energy_nuc()-info['scf_energy']
        # A different underlying Hamiltonian would invalidate the energy zero.
        d = xp.zeros_like(self.h)
        d[:mol.nelectron, :mol.nelectron] = xp.eye(mol.nelectron)
        e0 = self.shift+((self.h+.5*self.potential(d[None])[0])*d.T).sum()
        if not bool(xp.isfinite(e0)) or abs(float(e0)) > 1.e-6:
            raise ValueError('the reference energy is inconsistent with the molecular Hamiltonian')

    def potential(self, dm):
        """J[aa+bb] delta(spin) - K[spin pair] for real nonsymmetric densities."""
        c, n = self.c, self.n
        d = (c @ dm @ c.T).reshape(-1, 2, n, 2, n).transpose(0, 1, 3, 2, 4)
        if self.eri is not None:
            # J_ps = (ps|qr) D_qr, K_ps = (pq|rs) D_qr. D is not symmetric.
            j_op, k_op = self.eri
            trace = d[:, 0, 0]+d[:, 1, 1]
            total = (trace.reshape(-1, n*n) @ j_op.T).reshape(-1, n, n)
            k = -(d.reshape(-1, n*n) @ k_op.T).reshape(d.shape)
        else:
            j, k = self.mf.get_jk(self.mf.mol, d.reshape(-1, n, n), hermi=0)
            j, k = j.reshape(d.shape), -k.reshape(d.shape)
            total = j[:, 0, 0]+j[:, 1, 1]
        k[:, 0, 0] += total
        k[:, 1, 1] += total
        return c.T @ k.transpose(0, 1, 3, 2, 4).reshape(-1, 2*n, 2*n) @ c

    def kernel(self, rot):
        """Mixed bra/ket derivative of determinant overlap times HF energy."""
        xp, o, left = rot.xp, rot.o, rot.left
        dm = xp.zeros((1+len(rot.x),)+self.h.shape)
        dm[0, :o, :o] = xp.eye(o)
        dm[0, o:, :o] = left
        dm[1:, o:, :o] = rot.t.transpose(0, 2, 1)
        g = self.potential(dm)
        energy = self.shift+((self.h+.5*g[0])*dm[0].T).sum()
        # Mixed derivative of the two-electron functional. The bra
        # variation is [I; L] X [-L, I] in the spin-orbital MO basis.
        response = g[1:, :, :o]+g[1:, :, o:] @ left
        tr = response[:, o:]-left @ response[:, :o]
        mixed = _flat(rot.x) @ _flat(tr.transpose(0, 2, 1)).T
        return energy*rot.gram+rot.one(self.h+g[0], transition=True)+rot.det*mixed


def _dimension(n, nelec, spin):
    """Number of distinct spin-S multiplets in this spatial orbital space."""
    a = int(.5*nelec+spin)
    b = nelec-a
    return comb(n, a)*comb(n, b)-(comb(n, a+1)*comb(n, b-1) if b else 0)


def _order(n, nelec, spins):
    # At fixed M each weighted integrand is a polynomial in cos(beta).
    smax = .5*min(nelec, 2*n-nelec)
    return 1+int((smax+max(spins))//2)


@dataclass
class ProjectedMultiplets(sm.Multiplets):
    """Projected result and the map back to the input generators.

    gram is the overlap of projected highest weights. The columns of
    transform turn these into the orthonormal spin-free output roots.
    projected_h is the optional raw projected Hamiltonian in Eh relative
    to the input SCF energy. Its overlap metric is gram. soc and the
    optional dipolar ssc are fixed operators in the spin-free sublevel
    basis. The selected interactions determine the eigensystem.
    """
    input_roots: tuple
    input_energy: np.ndarray
    input_s2: np.ndarray
    gram: np.ndarray
    transform: np.ndarray
    projected_h: np.ndarray | None
    ssc: np.ndarray | None = field(default=None, kw_only=True)

    @property
    def _starts(self):
        return np.array([i for i, (_, s, m) in enumerate(self.labels) if m == s])

    @property
    def hamiltonian(self):
        """Selected zero-field Hamiltonian in the spin-free sublevel basis, Eh."""
        mode = self.metadata.get('interactions', 'soc')
        h = np.diag(self.spin_free.astype(complex))
        if mode in ('soc', 'both'):
            h += self.soc
        if mode in ('ssc', 'both'):
            h += self.ssc
        return h

    def with_interactions(self, interactions):
        """Rediagonalize with 'soc', 'ssc' or 'both', retaining both operators."""
        if interactions not in ('soc', 'ssc', 'both'):
            raise ValueError("interactions must be 'soc', 'ssc' or 'both'")
        if interactions != 'soc' and self.ssc is None:
            raise ValueError('request spin_spin during projection to include SSC')
        result = replace(self, metadata=dict(self.metadata, interactions=interactions))
        result.energies, u = np.linalg.eigh(result.hamiltonian)
        result.vectors = u
        result.dipoles = u.conj().T @ result.unmixed_dipoles @ u
        return result

    def spin_spin_zfs(self, parent=0, *, tol=1.e-9):
        """First-order SSC tensor (cm^-1) of one spin-free output root, zero-based."""
        from .qdpt import _fit_zfs
        sm._positive(tol, 'tol')
        if self.ssc is None:
            raise ValueError('request spin_spin during projection to include SSC')
        if (not isinstance(parent, Integral) or isinstance(parent, bool)
                or not 0 <= parent < len(self.roots)):
            raise ValueError('parent must index a spin-free output root')
        starts = self._starts
        a = starts[parent]
        s = self.labels[a][1]
        if s < 1:
            raise ValueError('quadratic ZFS requires S >= 1')
        for i in starts:
            if i != a and self.labels[i][1] == s and abs(self.spin_free[i]-self.spin_free[a]) <= tol:
                raise ValueError('spin-free parent belongs to a degenerate group')
        sl = slice(a, a+int(2*s+1))
        return _fit_zfs(_spin(s), self.ssc[sl, sl]*nist.HARTREE2WAVENUMBER, 1.)

    def lines(self, temperature=0., *, tol=1.e-10, polarization=None):
        """Group length E1 sticks at temperature in K. tol groups adjacent levels in Eh.

        f_length includes stimulated emission. f_absorption retains only
        forward absorption. All retained magnetic sublevels enter the
        partition function, including nominally dark sublevels. The
        default is isotropic. A unit polarization e in the molecular
        frame uses e dot <final|mu|initial> and may be complex.
        """
        if (not isinstance(temperature, Real) or isinstance(temperature, bool)
                or not np.isfinite(temperature) or temperature < 0):
            raise ValueError('temperature must be finite and nonnegative')
        sm._positive(tol, 'tol')
        e = self.energies
        first = np.r_[0, 1+np.flatnonzero(np.diff(e) > tol)]
        count = np.diff(np.r_[first, len(e)])
        avg = np.add.reduceat(e, first)/count
        i, j = np.triu_indices(len(avg), k=1)
        gap = avg[j]-avg[i]
        kt = temperature*(nist.BOLTZMANN/nist.HARTREE2J)
        if kt:
            p = np.exp(-(avg-avg[0])/kt)
        else:
            p = (avg == avg[0]).astype(float)
        p /= count @ p
        if polarization is None:
            strengths = (abs(self.dipoles)**2).sum(axis=0)
        else:
            pol = host(polarization)
            if (pol.shape != (3,) or pol.dtype.kind not in 'iufc' or not np.isfinite(pol).all()
                    or abs(np.linalg.norm(pol)-1.) > 1.e-8):
                raise ValueError('polarization must be a finite unit vector with three components')
            strengths = 3.*abs(np.einsum('a,aji->ij', pol, self.dipoles))**2
        strengths = np.add.reduceat(np.add.reduceat(strengths, first, axis=0), first, axis=1)
        order = np.argsort(gap, kind='stable')
        gap, i, j = gap[order], i[order], j[order]
        f = (2./3.)*gap*strengths[i, j]
        absorption = p[i]*f
        net = absorption*(-np.expm1(-gap/kt)) if kt else absorption.copy()
        return dict(initial=first[i], final=first[j], initial_count=count[i], final_count=count[j],
                    energy_ev=gap*nist.HARTREE2EV, energy=gap, populations=np.repeat(p, count),
                    f_absorption=absorption, f_stimulated=p[j]*f, f_length=net)

    def spectrum(self, grid_ev, *, fwhm_ev=.1, temperature=0., tol=1.e-10,
                 polarization=None, device='auto'):
        """Gaussian net oscillator-strength density per eV, returned on the host.

        device='auto' follows the electronic backend. 'cpu' and 'gpu'
        select the broadening backend independently of the projection.
        """
        grid = host(grid_ev)
        if (grid.ndim != 1 or not grid.size or grid.dtype.kind not in 'iuf'
                or not np.isfinite(grid).all()):
            raise ValueError('grid_ev must be a finite nonempty real vector')
        sm._positive(fwhm_ev, 'fwhm_ev')
        if device == 'auto':
            device = self.metadata.get('backend', 'cpu')
        if device == 'gpu':
            import cupy as xp
        elif device == 'cpu':
            xp = np
        else:
            raise ValueError("device must be 'auto', 'cpu' or 'gpu'")
        sticks = self.lines(temperature, tol=tol, polarization=polarization)
        keep = sticks['f_length'] > 0.
        energy, f = (xp.asarray(sticks[key][keep]) for key in ('energy_ev', 'f_length'))
        grid = xp.asarray(grid, dtype=xp.float64)
        density = xp.zeros_like(grid)
        sigma = fwhm_ev/np.sqrt(8.*np.log(2.))
        # Bound scratch for the quadratic number of thermally allowed pairs.
        block = max(1, (1 << 20)//len(grid))
        for start in range(0, len(energy), block):
            sl = slice(start, start+block)
            u = (grid[:, None]-energy[sl])/sigma
            density += xp.exp(-.5*u*u) @ f[sl]
        return host(density/(np.sqrt(2.*np.pi)*sigma))


def _inputs(space, states, lower, higher, tol, model, *, allow_reference=False):
    mol = space._mol
    n = space._coeff[0].shape[1]
    xp = array_module(space._coeff[0])
    keys, energy, s2 = [(0, 0)], [0.], [space.reference_s2]
    c = xp.zeros((1, mol.nelectron, 2*n-mol.nelectron))
    columns = [c]
    spans = {}
    for k, selection in ((0, states), (-1, lower), (1, higher)):
        start = 0 if not k else len(keys)
        if np.size(selection):
            if k not in space.sectors:
                raise ValueError(f'change {k} was not solved')
            sec = space.sectors[k]
            idx = sm._indices(selection, sec.energy, tol)
            if not k and model == 'tda' and sec.energy[idx].min() <= 0:
                raise ValueError('spin-conserving roots must have positive TDA energies')
            keys.extend((k, int(j+1)) for j in idx)
            energy.extend(sec.energy[idx])
            s2.extend(sec.s2[idx])
            columns.append(sm._pack(sec._x[idx], k, mol.nelec, n))
        if len(keys) > start:
            spans[k] = slice(start, len(keys))
    if len(keys) < 2 and not allow_reference:
        raise ValueError('select at least one excited or spin-flip root')
    x = xp.concatenate(columns)
    c0 = xp.zeros(len(keys))
    c0[0] = 1.
    metric = _flat(x) @ _flat(x).T+c0[:, None]*c0
    if not bool(xp.allclose(metric, xp.eye(len(keys)), atol=1.e-8, rtol=0.)):
        raise ValueError('the input generators must be orthonormal before projection')
    return tuple(keys), np.array(energy), np.array(s2), spans, c0, x


def _checked(matrix, sign, name, tol=1.e-8):
    other = sign*matrix.swapaxes(-1, -2)
    if not np.isfinite(matrix).all() or not np.allclose(matrix, other, rtol=0., atol=tol):
        raise ValueError(f'nonfinite or asymmetric projected {name}')
    return .5*(matrix+other)


def _rotations(space, x, c0, spins, points):
    xp = array_module(x)
    up = _join(space._plus, xp)[0]
    unit = xp.eye(len(up))
    nodes, weights = np.polynomial.legendre.leggauss(points)
    for node, weight in zip(nodes, weights):
        c, s = np.sqrt(.5*(1+node)), np.sqrt(.5*(1-node))
        rot = _Rotation(c0, x, c*unit+s*(up.T-up))
        yield rot, s/c, xp.asarray(.5*weight*(2*spins+1)*c**(2*spins))


def _integrate(space, x, c0, spins, points, z, r, hamiltonian, magnetic=None):
    xp = array_module(x)
    ca, cb = space._coeff
    nelec = space._mol.nelec
    # Tensor components Z=alpha-alpha minus beta-beta, U=alpha-beta.
    az = _join(sm._operator(ca.T @ z @ ca, -cb.T @ z @ cb, None, nelec), xp)
    au = _join(sm._operator(None, None, ca.T @ z @ cb, nelec), xp)
    ad = _join(sm._operator(-ca.T @ r @ ca, -cb.T @ r @ cb, None, nelec), xp)
    gram = xp.zeros((len(x), len(x)))
    h = xp.zeros_like(gram) if hamiltonian else None
    dip = xp.zeros((3, len(x), len(x)))
    same_z, adjacent = xp.zeros_like(dip), xp.zeros_like(dip)
    same = xp.asarray(spins[:, None] == spins)
    higher = xp.asarray(spins[:, None] == spins+1)
    for rot, ratio, w in _rotations(space, x, c0, spins, points):
        factor = same*w
        gram += factor*rot.gram
        if hamiltonian:
            h += factor*hamiltonian.kernel(rot)
        if magnetic is not None:
            magnetic.accumulate(rot, factor)
        for axis in range(3):
            dip[axis] += factor*rot.one(ad[axis])
            flip = rot.one(au[axis])
            # The second term supplies the bra projection for rank one.
            same_z[axis] += factor*(rot.one(az[axis])+2*ratio*flip)
            adjacent[axis] += higher*w*flip
    same_z *= xp.asarray(spins/(spins+1.))
    return (_checked(host(gram), 1, 'Gram matrix'),
            _checked(host(h), 1, 'Hamiltonian') if hamiltonian else None,
            _checked(host(dip), 1, 'dipoles'), _checked(host(same_z), -1, 'spin vector'),
            host(adjacent))


def _orthogonalize(space, keys, energy, spans, spins, gram, h, cutoff, reduce):
    n = space._coeff[0].shape[1]
    windows, roots, energies, transforms, diagnostics = {}, [], [], [], {}
    for k, span in spans.items():
        spin = spins[span.start]
        physical = _dimension(n, space._mol.nelectron, spin)
        metric = gram[span, span]
        weights, u = np.linalg.eigh(metric)
        if weights[0] < -1.e-8 or weights[-1] > 1.+1.e-8:
            raise ValueError('spin projector must have weights between zero and one')
        keep = weights >= cutoff
        rank = int(keep.sum())
        if not rank or (not reduce and not keep.all()):
            raise ValueError(f'insufficient spin weight or linear dependence in change {k}: '
                             f'minimum {weights[0]:.6g}, rank {rank}/{len(weights)}')
        if rank > physical:
            raise ValueError('projected rank exceeds the spin-space dimension')
        b = u[:, keep]/np.sqrt(weights[keep])
        if h is None:
            # Symmetric orthogonalization preserves the input root labels.
            b = b @ u.T
            levels = energy[span]
            labels = keys[span]
        else:
            levels, rotation = np.linalg.eigh(_checked(b.T @ h[span, span] @ b, 1, 'HF block'))
            b = b @ rotation
            labels = [(k, i+int(k != 0)) for i in range(rank)]
        if not np.allclose(b.T @ metric @ b, np.eye(rank), atol=1.e-7, rtol=0.):
            raise ValueError('projected metric is ill-conditioned, increase weight_tol')
        start = len(roots)
        roots.extend(labels)
        energies.extend(levels)
        transforms.append(b)
        windows[k] = slice(start, len(roots))
        diagnostics[k] = dict(weights=weights, retained=rank, discarded=len(weights)-rank,
                              dimension=physical, complete=rank == physical)
    transform = np.zeros((len(keys), len(roots)))
    for k, b in zip(spans, transforms):
        transform[spans[k], windows[k]] = b
    return tuple(roots), np.array(energies), transform, windows, diagnostics


def _expand_operators(roots, energies, windows, reference_spin, dip, same, adjacent):
    labels, free, s2, spans = [], [], [], {}
    for k, win in windows.items():
        spin = reference_spin+k
        start = len(labels)
        for (_, i), e in zip(roots[win], energies[win]):
            s2.append(spin*(spin+1))
            for m in range(int(2*spin+1)):
                labels.append((i, spin, spin-m))
                free.append(e)
        spans[k] = slice(start, len(labels))
    so = np.zeros((len(free), len(free)), complex)
    mu = np.zeros((3, len(free), len(free)))
    for k, win in windows.items():
        spin, a = reference_spin+k, spans[k]
        mu[:, a, a] = np.kron(dip[:, win, win], np.eye(int(2*spin+1)))
        if spin:
            so[a, a] = _expand(same[:, win, win], 1j*_spin(spin)/(2*spin))
        if k-1 in windows:
            b = spans[k-1]
            tensor = np.array([_cross_spin(spin-1, axis) for axis in np.eye(3)])
            block = _expand(adjacent[:, win, windows[k-1]], tensor)
            so[a, b], so[b, a] = block, block.conj().T
    return tuple(labels), np.array(free), np.array(s2), so, mu


def project(space, states=(), *, lower=(), higher=(), energy_model='tda', weight_tol=None,
            drop_linear=False, points=None, method='exact', auxbasis='def2-universal-jfit',
            zeff=None, somf_device='auto', degeneracy_tol=1.e-7, magnetic=False,
            spin_spin=None, g_factor=nist.G_ELECTRON, ssc_memory_mb=256.):
    """Project generators from a previously solved MultipletSpace."""
    if not isinstance(magnetic, bool):
        raise ValueError('magnetic must be a boolean')
    if spin_spin is not None and (not isinstance(spin_spin, str)
                                  or spin_spin not in ('full', 'same_spin')):
        raise ValueError("spin_spin must be None, 'full' or 'same_spin'")
    sm._positive(g_factor, 'g_factor')
    sm._positive(ssc_memory_mb, 'ssc_memory_mb')
    if energy_model not in ('tda', 'projected_hf'):
        raise ValueError("energy_model must be 'tda' or 'projected_hf'")
    hf = energy_model == 'projected_hf'
    if weight_tol is None:
        weight_tol = 1.e-8 if hf else .5
    sm._positive(weight_tol, 'weight_tol')
    sm._positive(degeneracy_tol, 'degeneracy_tol')
    if not 1.e-10 <= weight_tol < 1.:
        raise ValueError('weight_tol must be in [1e-10,1)')
    if not isinstance(drop_linear, bool) or (drop_linear and not hf):
        raise ValueError('drop_linear is available only with projected_hf')
    if method not in sm.somf.PRESETS:
        raise ValueError('unknown SOMF method')
    keys, e0, original, spans, c0, x = _inputs(
        space, states, lower, higher, degeneracy_tol, energy_model, allow_reference=spin_spin is not None)
    ref = space.metadata['reference_spin']
    spins = np.asarray([ref+k for k, _ in keys])
    minimum = _order(space._coeff[0].shape[1], space._mol.nelectron, spins)
    if points is None:
        points = minimum
    if not isinstance(points, Integral) or isinstance(points, bool) or points < minimum:
        raise ValueError(f'need at least {minimum} integer quadrature points')
    engine = _Hamiltonian(space) if hf else None
    jk = ('incore' if engine.eri is not None else 'direct') if hf else None
    z, r, device = sm._integrals(space, method, auxbasis, zeff, somf_device)
    angular = None
    if magnetic:
        from .soc_magnetism import _Angular
        angular = _Angular(space, len(x))
    gram, h, dip, same, adjacent = _integrate(space, x, c0, spins, points, z, r, engine, angular)
    roots, levels, b, windows, diagnostics = _orthogonalize(
        space, keys, e0, spans, spins, gram, h, weight_tol, drop_linear)
    labels, free, s2, so, mu = _expand_operators(
        roots, levels-levels[0], windows, ref, *(b.T @ a @ b for a in (dip, same, adjacent)))
    if not np.isfinite(so).all() or not np.allclose(so, so.conj().T, atol=1.e-9, rtol=0.):
        raise ValueError('invalid projected SOC')
    info = dict(space.metadata, method=method, somf_device=device, degeneracy_tol=degeneracy_tol,
                energy_model=energy_model, jk=jk, points=points, minimum_points=minimum, weight_tol=weight_tol,
                sectors=diagnostics, reference_shift=levels[0], drop_linear=drop_linear)
    ssc = None
    if spin_spin is not None:
        from ._soc_projected_ssc import matrix
        ssc, options = matrix(space, x, c0, spins, points, b, labels, spin_spin, g_factor, ssc_memory_mb)
        info.update(options, interactions='both')
    total = np.diag(free)+so
    if ssc is not None:
        total += ssc
    e, u = np.linalg.eigh(total)
    result = ProjectedMultiplets(roots, labels, s2, free, so, e, u, mu, u.conj().T @ mu @ u,
                                 info, keys, e0, original, gram, b, h, ssc=ssc)
    return angular.attach(result) if magnetic else result


def projected_multiplets(mf, states=(), *, lower=(), higher=(), collinear='col', samples=20,
                         root_tol=1.e-7, canonical_tol=1.e-5, **options):
    """Exact spin projection of selected unrestricted TDA roots and operators.

    energy_model='tda' keeps input energies on a symmetrically orthogonalized
    projected basis. 'projected_hf' solves the physical Hamiltonian on the
    projected span for conventional UHF. Only that model supports explicit
    rank reduction with drop_linear=True. magnetic=True also projects
    the orbital Zeeman and momentum operators for magnetic observables.
    spin_spin='full' adds the two-electron dipolar interaction. 'same_spin'
    restricts this term to equal total spin. g_factor enters only this term.
    With spin_spin enabled and no excited states, project the reference
    determinant alone, skipping TDA. ssc_memory_mb sets the approximate
    contraction workspace budget in MB.
    See docs/M3_SOC_PROJECTION.md, docs/M3_SOC_PROJECTED_MAGNETISM.md and
    docs/M3_SOC_PROJECTED_SSC.md.
    """
    changes = [k for k, sel in ((0, states), (-1, lower), (1, higher)) if np.size(sel)]
    if not changes and options.get('spin_spin') is None:
        raise ValueError('select at least one excited or spin-flip root')
    space = sm._snapshot(mf, changes, collinear, samples, root_tol, canonical_tol)
    return project(space, states, lower=lower, higher=higher, **options)
