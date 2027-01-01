"""Highest-weight state interaction from one open-shell TDA reference.

See docs/M3_SOC_MULTIPLETS.md. Each spin-orbital determinant is defined by
a†_a a_i |0>, with one common reference phase in all three sectors.
"""
from dataclasses import dataclass, field
from numbers import Integral, Real

import numpy as np
from pyscf.data import nist

from . import _utd, soc_td, somf
from ._population import array_module, host
from ._rocis_soc import _expand
from .qdpt import _cross_spin, _spin


@dataclass(frozen=True)
class Sector:
    """Dense TDA spectrum at M = spin. Energies and residual norms in Eh.

    The one-based roots follow increasing signed energy from the SCF
    determinant. The reference itself is outside these arrays.
    """
    spin: float
    energy: np.ndarray
    s2: np.ndarray
    residual: np.ndarray
    _x: object = field(repr=False)


@dataclass
class Multiplets:
    """Spin-orbit eigenstates, with energies relative to the SCF reference.

    roots contains (change in M, one-based root) or (0, 0) for the reference.
    labels contains (root, S, M) for each sublevel in the same order.
    s2 has one value per root. The unmixed and mixed electronic dipoles
    are relative to the reference. Energies and operators in atomic units.
    """
    roots: tuple
    labels: tuple
    s2: np.ndarray
    spin_free: np.ndarray
    soc: np.ndarray
    energies: np.ndarray
    vectors: np.ndarray
    unmixed_dipoles: np.ndarray
    dipoles: np.ndarray
    metadata: dict

    @property
    def levels_cm(self):
        """SOC levels above the lowest eigenvalue, in inverse centimetres."""
        return (self.energies-self.energies[0])*nist.HARTREE2WAVENUMBER

    @property
    def socc_cm(self):
        """Frobenius norm across all M,M' for each root pair, in cm^-1."""
        counts = [int(self.metadata['reference_spin']*2+2*d+1) for d, _ in self.roots]
        start = np.cumsum([0]+counts[:-1])
        norms = np.add.reduceat(abs(self.soc)**2, start, axis=0)
        return np.sqrt(np.add.reduceat(norms, start, axis=1))*nist.HARTREE2WAVENUMBER

    def oscillator_strengths(self, ground=None):
        """Length strengths averaged over the lowest ground levels.

        Default to all levels degenerate with the lowest, irrespective of
        the SCF multiplicity. Return one entry for each remaining level.
        Sum over complete degenerate final groups for invariant strengths.
        """
        tol = self.metadata['degeneracy_tol']
        e = self.energies
        if ground is None:
            gaps = np.flatnonzero(np.diff(e) > tol)
            ground = int(gaps[0]+1) if len(gaps) else len(e)
        if (isinstance(ground, bool) or not isinstance(ground, Integral)
                or not 1 <= ground <= len(e)):
            raise ValueError('ground must be a positive count of the lowest levels')
        if ground < len(e) and e[ground]-e[ground-1] <= tol:
            raise ValueError('ground splits a degenerate group')
        gap = e[ground:]-e[:ground, None]
        return (2./3.)*(gap*np.sum(abs(self.dipoles[:, :ground, ground:])**2, axis=0)).mean(0)


def _positive(value, name):
    if not isinstance(value, Real) or isinstance(value, bool) or not np.isfinite(value) or value <= 0:
        raise ValueError(f'{name} must be finite and positive')


def _transverse(mf, samples):
    """CPU multicollinear kernel, twice the transverse spin Hessian.

    At fixed total density, d/dm=(d/da-d/db)/2. Include density gradients
    both in this transformation and in the scale of the magnetization.
    """
    ni, mol, grids = mf._numint, mf.mol, mf.grids
    kind = ni._xc_type(mf.xc)
    nodes, weights = np.polynomial.legendre.leggauss(samples)
    blocks = []
    for ao, mask, _, _ in ni.block_loop(mol, grids, mol.nao, int(kind == 'GGA')):
        a, b = [ni.eval_rho2(mol, ao, c, occ, mask, kind, with_lapl=False)
                for c, occ in zip(mf.mo_coeff, mf.mo_occ)]
        n, m = .5*(a+b), .5*(a-b)
        val = 0.
        for t, w in zip(.5*(nodes+1.), weights):
            rho = np.array([n+t*m, n-t*m])
            f = ni.eval_xc_eff(mf.xc, rho, deriv=2, xctype=kind, spin=1)[2]
            val += .25*w*(f[0, :, 0]+f[1, :, 1]-f[0, :, 1]-f[1, :, 0])
        blocks.append(val)
    return np.concatenate(blocks, axis=-1)


def _flip_action(mf, change, collinear, samples, xp):
    """A x on occupied-donor, virtual-acceptor pairs."""
    if xp is not np:
        from gpu4pyscf.tdscf.uhf import SpinFlipTDA
        td = SpinFlipTDA(mf)
        td.extype = int(change < 0)
        td.collinear, td.collinear_samples = collinear, samples
        return td.gen_vind()

    i, a = (0, 1) if change < 0 else (1, 0)
    o, v = mf.mol.nelec[i], mf.mol.nelec[a]
    ci, ca = mf.mo_coeff[i][:, :o], mf.mo_coeff[a][:, v:]
    gap = mf.mo_energy[a][v:]-mf.mo_energy[i][:o, None]
    omega, alpha, hyb = 0., 1., 1.
    f = None
    if hasattr(mf, 'xc'):
        ni = mf._numint
        omega, alpha, hyb = ni.rsh_and_hybrid_coeff(mf.xc, spin=mf.mol.spin)
        if collinear == 'mcol' and ni._xc_type(mf.xc) != 'HF':
            f = _transverse(mf, samples)

    def action(x):
        z = x.reshape(-1, *gap.shape)
        out = z*gap
        dm = ca @ z.transpose(0, 2, 1) @ ci.T
        if hyb:
            out -= hyb*(ci.T @ mf.get_k(mf.mol, dm, hermi=0).transpose(0, 2, 1) @ ca)
        if omega and alpha != hyb:
            k = mf.get_k(mf.mol, dm, hermi=0, omega=omega)
            out -= (alpha-hyb)*(ci.T @ k.transpose(0, 2, 1) @ ca)
        if f is not None:
            vxc = ni.nr_rks_fxc(mf.mol, mf.grids, mf.xc, None, dm, hermi=0, fxc=f)
            out += ci.T @ vxc.transpose(0, 2, 1) @ ca
        return out.reshape(x.shape)

    return action, gap.ravel()


def _slices(nelec, nmo):
    a, b = nelec
    return ((slice(0, a), slice(a, a+b)),
            (slice(0, nmo-a), slice(nmo-a, 2*nmo-a-b)))


def _pack(x, change, nelec, nmo):
    """Spin-blocked singles X[i,a]. Use (alpha,beta) on each axis."""
    xp = array_module(x)
    o, v = _slices(nelec, nmo)
    occ = sum(nelec)
    out = xp.zeros((len(x), occ, 2*nmo-occ))
    start = 0
    for i in range(2):
        a = i-change
        if 0 <= a < 2:
            block = out[:, o[i], v[a]]
            size = block.shape[1]*block.shape[2]
            block[:] = x[:, start:start+size].reshape(block.shape)
            start += size
    return out


def _operator(a, b, cross, nelec):
    """An MO one-body operator, split into OO, OV, VO and VV.

    Set a,b for a diagonal spin tensor or cross for its alpha/beta part.
    All MO indices in a given spin are in the original SCF order.
    """
    op = cross if cross is not None else a
    size, nmo, _ = op.shape
    xp = array_module(op)
    occ = sum(nelec)
    out = xp.zeros((size, 2*nmo, 2*nmo))
    idx = [xp.asarray(np.r_[o, slice(occ+v.start, occ+v.stop)]) for o, v in zip(*_slices(nelec, nmo))]
    i, j = idx
    if cross is not None:
        out[:, i[:, None], j] = cross
    else:
        out[:, i[:, None], i] = a
        out[:, j[:, None], j] = b
    return out[:, :occ, :occ], out[:, :occ, occ:], out[:, occ:, :occ], out[:, occ:, occ:]


def _overlap(x, y, diagonal):
    a, b = x.reshape(len(x), -1), y.reshape(len(y), -1)
    return (a*b).sum(axis=1) if diagonal else a @ b.T


def _ladder(x, c0, plus, diagonal=False):
    """Gram matrix of S+ acting on arbitrary real CIS columns, or diagonal.

    The doubles term is the product of two singles antisymmetrized
    independently over particles and holes, contracted without forming it.
    """
    oo, ov, vo, vv = (block[0] for block in plus)
    ref = (x*ov).sum(axis=(1, 2))[:, None]
    u = vo.T
    y = x @ vv.T-oo.T @ x + c0[:, None, None]*u
    d = x*(u*u).sum() - (u @ u.T) @ x - (x @ u.T) @ u
    d += (x*u).sum(axis=(1, 2))[:, None, None]*u
    return _overlap(ref, ref, diagonal)+_overlap(y, y, diagonal)+_overlap(x, d, diagonal)


def _elements(bra, ket, op):
    """Normal-ordered one-body operator between two sectors, bra rows."""
    c, x = bra
    d, y = ket
    xp = array_module(x)
    a = x.reshape(len(x), -1)
    vals = []
    for oo, ov, vo, vv in zip(*op):
        v = y @ vv.T-oo.T @ y+d[:, None, None]*vo.T
        row = (y*ov).sum(axis=(1, 2))
        vals.append(a @ v.reshape(len(y), -1).T+c[:, None]*row)
    return xp.stack(vals)


def _sector(mf, td, change, collinear, samples, plus, root_tol):
    xp = array_module(mf.mo_coeff[0])
    action, diag = (td.gen_vind() if not change else
                    _flip_action(mf, change, collinear, samples, xp))
    n = diag.size
    a, _ = soc_td._action_ab(action, n, True, xp)
    if not bool(xp.allclose(a, a.T, atol=1e-9, rtol=0)):
        raise ValueError('asymmetric TDA action')
    energy, vectors = xp.linalg.eigh(a)
    e = host(energy)
    if not np.isfinite(e).all():
        raise ValueError('nonfinite TDA eigenvalue')
    spin = .5*mf.mol.spin+change
    s2, res = np.empty(n), np.empty(n)
    for i in range(0, n, 64):
        rows = slice(i, i+64)
        v = vectors[:, rows]
        res[rows] = host(xp.linalg.norm(a @ v - v*energy[rows], axis=0))
        x = _pack(v.T, change, mf.mol.nelec, mf.mo_coeff[0].shape[1])
        s2[rows] = spin*(spin+1)+host(_ladder(x, xp.zeros(len(x)), plus, True))
    if not np.isfinite(res).all() or res.max() > root_tol:
        raise ValueError('TDA eigenvector residual exceeds root_tol')
    if not np.isfinite(s2).all() or np.min(s2-spin*(spin+1)) < -1.e-9:
        raise ValueError('invalid spin diagnostic')
    return Sector(spin, e, s2, res, vectors.T)


def _indices(roots, energy, tol):
    r = np.atleast_1d(np.asarray(roots))
    if not r.size and r.ndim == 1:
        return np.array([], int)
    if (r.dtype.kind not in 'iu' or r.ndim != 1 or len(set(r.tolist())) != len(r)
            or r.min() < 1 or r.max() > len(energy)):
        raise ValueError('select distinct one-based roots within each sector')
    idx = r.astype(int)-1
    mask = np.zeros(len(energy), bool)
    mask[idx] = True
    if np.any((mask[1:] != mask[:-1]) & (np.diff(energy) <= tol)):
        raise ValueError('selection splits a degenerate root group')
    return idx


def _assemble(groups, z, r, nelec, spins):
    """Expand same-spin and adjacent-spin elements in all M components."""
    xp = array_module(z[0])
    size = sum(len(x)*int(2*spins[k]+1) for k, (_, x) in groups.items())
    sx = xp.zeros((size, size), complex)
    mu = xp.zeros((3, size, size))
    dz = _operator(z[0], -z[1], None, nelec)
    up = _operator(None, None, z[2], nelec)
    position = _operator(r[0], r[1], None, nelec)
    start, windows = 0, {}
    for k, state in groups.items():
        s = spins[k]
        m = int(2*s+1)
        win = slice(start, start+len(state[0])*m)
        start = win.stop
        windows[k] = win
        if s:
            sx[win, win] = _expand(_elements(state, state, dz), 1j*_spin(s)/(2*s))
        mu[:, win, win] = xp.kron(-_elements(state, state, position), xp.eye(m))
    for k, high in groups.items():
        if k-1 in groups:
            a, b = windows[k], windows[k-1]
            tensor = np.array([_cross_spin(spins[k-1], axis) for axis in np.eye(3)])
            block = _expand(_elements(high, groups[k-1], up), tensor)
            sx[a, b], sx[b, a] = block, block.conj().T
    return host(sx), host(mu)


def _integrals(space, method, auxbasis, zeff, somf_device):
    mol, (ca, cb) = space._mol, space._coeff
    xp, nelec = array_module(ca), mol.nelec
    device = somf.resolve_device(mol, somf_device) if method == 'exact' else 'cpu'
    oa, ob = ca[:, :nelec[0]], cb[:, :nelec[1]]
    dm = host(oa @ oa.T+ob @ ob.T)
    z = xp.asarray(somf.somf_integrals(mol, dm, method, auxbasis, device=device, zeff=zeff))
    charge = mol.atom_charges()
    with mol.with_common_orig(charge @ mol.atom_coords()/charge.sum()):
        r = xp.asarray(mol.intor_symmetric('int1e_r', comp=3))
    return z, r, device


@dataclass(frozen=True)
class MultipletSpace:
    """Reusable dense spectra and orbital snapshot for a single reference."""
    sectors: dict
    reference_s2: float
    metadata: dict
    _mol: object = field(repr=False)
    _coeff: tuple = field(repr=False)
    _plus: tuple = field(repr=False)

    def project(self, states=(), *, lower=(), higher=(), **options):
        """Project selected states to exact spin. See soc_response.projected_multiplets."""
        from ._soc_projection import project
        return project(self, states, lower=lower, higher=higher, **options)

    def mix(self, states=(), *, lower=(), higher=(), method='exact',
            auxbasis='def2-universal-jfit', zeff=None, somf_device='auto',
            s2_tol=.05, degeneracy_tol=1.e-7):
        """Run state interaction for chosen complete groups in each sector.

        states, lower and higher use one-based sector-local root numbers.
        The reference is included exactly once. Reject if any normalized
        combination of selected states has ||S+ psi||² above s2_tol.
        degeneracy_tol is in hartree.
        """
        _positive(s2_tol, 's2_tol')
        _positive(degeneracy_tol, 'degeneracy_tol')
        if s2_tol > .05:
            raise ValueError('s2_tol cannot exceed 0.05')
        if self.reference_s2-self._mol.spin*(self._mol.spin+2)/4 > s2_tol:
            raise ValueError('reference spin contamination above s2_tol')
        if method not in somf.PRESETS:
            raise ValueError('unknown SOMF method')
        mol, (ca, cb) = self._mol, self._coeff
        xp = array_module(ca)
        nelec, nmo = mol.nelec, ca.shape[1]
        roots, labels, s2, levels = [], [], [], []
        groups, spins, worst = {}, {}, {}
        for k, selected in ((0, states), (-1, lower), (1, higher)):
            if np.size(selected) and k not in self.sectors:
                raise ValueError(f'change {k} was not solved')
            if not np.size(selected) and k:
                continue
            spin = spins[k] = .5*mol.spin+k
            sec = self.sectors.get(k)
            idx = _indices(selected, sec.energy if sec else [], degeneracy_tol)
            if not k and len(idx) and np.min(sec.energy[idx]) <= 0:
                raise ValueError('spin-conserving roots must have positive energy')
            count = int(2*spin+1)
            c0 = xp.zeros(len(idx)+int(k == 0))
            x = xp.zeros((len(c0), sum(nelec), 2*nmo-sum(nelec)))
            if not k:
                c0[0] = 1.
                roots.append((0, 0))
                s2.append(self.reference_s2)
                levels.extend([0.]*count)
                labels.extend((0, spin, spin-m) for m in range(count))
            if len(idx):
                x[-len(idx):] = _pack(sec._x[idx], k, nelec, nmo)
                for i in idx:
                    roots.append((k, int(i+1)))
                    s2.append(sec.s2[i])
                    levels.extend([sec.energy[i]]*count)
                    labels.extend((int(i+1), spin, spin-m) for m in range(count))
            gram = host(_ladder(x, c0, self._plus))
            worst[k] = float(np.linalg.eigvalsh(gram)[-1])
            if not np.isfinite(worst[k]) or worst[k] > s2_tol:
                raise ValueError(f'spin contamination in change {k}, roots {idx+1}: '
                                 f'largest squared raising norm {worst[k]:.6g} exceeds {s2_tol}')
            groups[k] = c0, x
        if len(roots) == 1:
            raise ValueError('select at least one excited or spin-flip root')

        z, r, device = _integrals(self, method, auxbasis, zeff, somf_device)
        so, mu = _assemble(groups, (ca.T @ z @ ca, cb.T @ z @ cb, ca.T @ z @ cb),
                           (ca.T @ r @ ca, cb.T @ r @ cb), nelec, spins)
        if (not np.allclose(so, so.conj().T, atol=1e-10, rtol=0)
                or not np.allclose(mu, mu.transpose(0, 2, 1), atol=1e-10, rtol=0)):
            raise ValueError('non-Hermitian operators')
        e, c = np.linalg.eigh(np.diag(levels)+so)
        info = dict(self.metadata, method=method, somf_device=device, max_raising_norm2=worst,
                    degeneracy_tol=degeneracy_tol, s2_tol=s2_tol)
        return Multiplets(tuple(roots), tuple(labels), np.array(s2), np.array(levels), so,
                          e, c, mu, c.conj().T @ mu @ c, info)


def multiplet_space(mf, changes=None, *, collinear='col', samples=20, root_tol=1.e-7,
                    canonical_tol=1.e-5):
    """Compute full signed spectra at M=S_ref + change for real UHF/UKS.

    changes includes any subset of 0, -1 and +1 for which M >= 0.
    Default to all available sectors. 'col' uses exact exchange only
    in the spin-flip kernel. 'mcol' adds the multicollinear XC kernel.
    Use .sectors[change].energy and .s2 to choose roots, then call .mix().
    """
    if changes is not None:
        changes = tuple(changes)
        if not changes:
            raise ValueError('choose distinct changes 0, +1 or -1 with nonnegative final M')
    return _snapshot(mf, changes, collinear, samples, root_tol, canonical_tol)


def _snapshot(mf, changes, collinear, samples, root_tol, canonical_tol):
    """Validate the reference, solving only the requested TDA sectors."""
    _positive(root_tol, 'root_tol')
    _positive(canonical_tol, 'canonical_tol')
    if (not isinstance(samples, Integral) or isinstance(samples, bool) or samples < 1
            or collinear not in ('col', 'mcol')):
        raise ValueError("use 'col' or 'mcol' and a positive integer number of samples")
    mol = mf.mol
    if mol.spin < 1:
        raise ValueError('use the restricted SOC functions for a singlet reference')
    allowed = (0, -1, 1) if mol.spin >= 2 else (0, 1)
    changes = allowed if changes is None else tuple(changes)
    if (any(not isinstance(k, Integral) or isinstance(k, bool) or k not in allowed for k in changes)
            or len(set(changes)) != len(changes)):
        raise ValueError('choose distinct changes 0, +1 or -1 with nonnegative final M')
    td = mf.TDA()
    nelec, nmo, _ = _utd.reference(td)
    if hasattr(mf, 'xc') and (mf.do_nlc() or mf._numint._xc_type(mf.xc) not in ('HF', 'LDA', 'GGA')):
        raise NotImplementedError('use HF, LDA, GGA or their hybrids without nonlocal correlation')
    energy = host(mf.mo_energy)
    if (energy.shape != (2, nmo) or energy.dtype.kind != 'f' or not np.isfinite(energy).all()
            or not np.isfinite(float(mf.e_tot))):
        raise ValueError('expected finite real reference and orbital energies')
    ca, cb = (c.copy() for c in mf.mo_coeff)
    xp = array_module(ca)
    overlap = xp.asarray(mf.get_ovlp())
    cross = ca.T @ overlap @ cb
    for metric in (ca.T @ overlap @ ca, cb.T @ overlap @ cb, cross @ cross.T):
        if not bool(xp.allclose(metric, xp.eye(nmo), atol=1.e-7, rtol=0)):
            raise ValueError('alpha and beta orbitals must be orthonormal and span one spatial space')
    fock = mf.get_fock()
    residuals = [float(abs(c.T @ f @ c-xp.diag(xp.asarray(e))).max())
                 for c, f, e in zip((ca, cb), fock, mf.mo_energy)]
    if not np.isfinite(residuals).all() or max(residuals) > canonical_tol:
        raise ValueError('canonical UHF/UKS orbitals required within canonical_tol')
    plus = _operator(None, None, cross[None], nelec)
    ref = mol.spin*(mol.spin+2)/4+float((plus[2]**2).sum())
    sectors = {k: _sector(mf, td, k, collinear, samples, plus, root_tol) for k in changes}
    info = dict(reference_spin=.5*mol.spin, backend='cpu' if xp is np else 'gpu',
                collinear=collinear, samples=samples, root_tol=root_tol,
                canonical_residual=max(residuals), scf_energy=float(mf.e_tot),
                reference_model='uks' if hasattr(mf, 'xc') else 'uhf',
                density_fit=getattr(mf, 'with_df', None) is not None)
    return MultipletSpace(sectors, ref, info, mol.copy(), (ca, cb), plus)


def multiplets(mf, states=(), *, lower=(), higher=(), collinear='col', samples=20,
               root_tol=1.e-7, canonical_tol=1.e-5, **mix_options):
    """Solve and mix only requested sectors. See multiplet_space and MultipletSpace.mix."""
    changes = [k for k, r in ((0, states), (-1, lower), (1, higher)) if np.size(r)]
    if not changes:
        raise ValueError('select at least one excited or spin-flip root')
    data = multiplet_space(mf, changes, collinear=collinear, samples=samples, root_tol=root_tol,
                           canonical_tol=canonical_tol)
    return data.mix(states, lower=lower, higher=higher, **mix_options)
