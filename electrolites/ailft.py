"""One-shell ab initio ligand-field theory (AILFT) for d and f shells.

The complete CASCI Hamiltonian of n electrons in the metal d or f orbitals is
fitted, by linear least squares over all matrix elements, to a ligand-field
Hamiltonian: a symmetric one-electron matrix V plus the Slater-Condon
repulsion F2, F4 (F6) of a spherical shell. F0 is taken from the active
integrals. Energies are in hartree. The orbital order is that of PySCF's
real spherical harmonics. See docs/M4_AILFT.md.
"""
from dataclasses import dataclass, field
from functools import lru_cache
from math import comb

import numpy as np
import scipy.linalg
from pyscf import ao2mo, fci, gto, mcscf
from pyscf.data import elements

from electrolites import somf
from electrolites._population import host, real_array
from electrolites.isc.active import avas, counts_for
from electrolites.isc.soc import SpinState

SHELLS = {'d': 2, 'f': 3}


# ---------------------------------------------------------------------------
# The spherical shell
# ---------------------------------------------------------------------------

def _angular_grid(ell):
    """Product quadrature, exact for four functions of angular momentum ell."""
    x, w = np.polynomial.legendre.leggauss(2*ell + 2)
    n = 4*ell + 2
    phi = 2*np.pi*np.arange(n) / n
    s = np.sqrt(1 - x**2)
    xyz = np.stack([np.outer(s, np.cos(phi)), np.outer(s, np.sin(phi)),
                    np.outer(x, np.ones(n))], axis=-1).reshape(-1, 3)
    return xyz, np.repeat(w, n) * 2*np.pi/n


def _ylm(xyz, ell):
    """Orthonormal real harmonics (npoint, 2l+1) in PySCF's AO order."""
    if ell < 2:                               # cart2sph drops these factors
        return ((4*np.pi)**-.5 * np.ones((len(xyz), 1)) if ell == 0
                else (3/(4*np.pi))**.5 * xyz)
    return gto.mole.cart2sph(ell, normalized='sp').T.dot(np.array(
        [xyz[:, 0]**i * xyz[:, 1]**j * xyz[:, 2]**(ell-i-j)
         for i in range(ell, -1, -1) for j in range(ell-i, -1, -1)])).T


@lru_cache(None)
def slater_tensors(ell):
    """{k: c} with (pq|rs) = sum_k F^k c_k[p,q,r,s] for a spherical shell."""
    xyz, w = _angular_grid(ell)
    y = _ylm(xyz, ell)
    out = {}
    for k in range(0, 2*ell + 1, 2):
        yk = _ylm(xyz, k)
        g = np.einsum('x,xp,xq,xm->mpq', w, y, y, yk, optimize=True)
        out[k] = 4*np.pi/(2*k + 1) * np.einsum('mpq,mrs->pqrs', g, g)
    return out


@lru_cache(None)
def angular_momentum(ell):
    """Real antisymmetric a (3, 2l+1, 2l+1) with L_k = i a_k."""
    mol = gto.M(atom='He 0 0 0', basis={'He': [[ell, [1., 1.]]]}, verbose=0)
    a = mol.intor('int1e_cg_irxp', comp=3)
    # The commutator [L_x, L_y] = i L_z fixes the sign of a
    return a * np.sign(np.vdot(a[0] @ a[1] - a[1] @ a[0], a[2]))


def racah(slater):
    """Racah parameters of {k: F^k}: A, B, C for d and E0 ... E3 for f."""
    f = slater
    if max(f) == 4:
        return {'A': f[0] - f[4]/9, 'B': f[2]/49 - 5*f[4]/441, 'C': 5*f[4]/63}
    f0, f2, f4, f6 = f[0], f[2]/225, f[4]/1089, 25*f[6]/184041
    return {'E0': f0 - 10*f2 - 33*f4 - 286*f6,
            'E1': (70*f2 + 231*f4 + 2002*f6)/9,
            'E2': (f2 - 3*f4 + 7*f6)/9,
            'E3': (5*f2 + 6*f4 - 91*f6)/3}


# ---------------------------------------------------------------------------
# Many-electron matrices
# ---------------------------------------------------------------------------

def _shell(shell):
    if shell not in SHELLS:
        raise ValueError("shell must be 'd' or 'f'")
    return SHELLS[shell]


def _strings(norb, nelec, s):
    if (not isinstance(nelec, (int, np.integer)) or not 0 < nelec < 2*norb):
        raise ValueError(f'the shell needs 1 to {2*norb-1} electrons')
    if not np.isfinite(s) or s < 0 or (nelec - 2*s) % 2:
        raise ValueError(f'S={s} is impossible for {nelec} electrons')
    na = round(nelec/2 + s)
    if na > min(norb, nelec):
        raise ValueError(f'S={s} is impossible for {nelec} electrons in {norb} orbitals')
    return na, int(nelec) - na


def multiplicities(norb, nelec):
    """All spins S of the shell, highest first."""
    top = min(nelec, 2*norb - nelec) / 2
    return tuple(np.arange(top, -.1, -1.))


def _dimension(norb, ne):
    na, nb = ne
    dim = comb(norb, na) * comb(norb, nb)
    return dim - comb(norb, na+1) * comb(norb, nb-1) if nb else dim


@lru_cache(8)
def _spin_basis(norb, ne):
    """Orthonormal M = S determinant combinations of pure spin S, in columns."""
    shape = [comb(norb, k) for k in ne]
    dim = shape[0] * shape[1]
    unit = np.eye(dim).reshape(dim, *shape)
    ss = np.array([fci.spin_op.contract_ss(c, norb, ne).ravel() for c in unit])
    s = (ne[0] - ne[1]) / 2
    e, u = np.linalg.eigh((ss + ss.T) / 2)
    u = u[:, abs(e - s*(s + 1)) < .5]
    if u.shape[1] != _dimension(norb, ne):
        raise RuntimeError('wrong dimension of the spin-adapted space')
    return u


def _matrix(h1, h2, norb, ne):
    """The complete many-electron matrix in the basis of :func:`_spin_basis`."""
    dim = comb(norb, ne[0]) * comb(norb, ne[1])
    _, h = fci.direct_spin1.pspace(h1, h2, norb, ne, np=dim)
    u = _spin_basis(norb, ne)
    h = u.T @ h @ u
    return (h + h.T) / 2


def ligand_field_matrix(v, slater, nelec, s):
    """Ligand-field Hamiltonian of spin S for V and {k: F^k} (missing k: 0)."""
    v = real_array(np, host(v), 'V')
    if v.shape not in ((5, 5), (7, 7)) or not np.allclose(v, v.T, atol=1e-10, rtol=0):
        raise ValueError('V must be a symmetric 5x5 or 7x7 matrix')
    ell = len(v) // 2
    tensors = slater_tensors(ell)
    if not set(slater) <= set(tensors):
        raise ValueError(f'Slater-Condon parameters must be among {sorted(tensors)}')
    if any(not np.isscalar(f) or np.iscomplexobj(f) or not np.isfinite(f)
           for f in slater.values()):
        raise ValueError('Slater-Condon parameters must be finite and real')
    h2 = np.zeros((2*ell + 1,)*4) + sum(f * tensors[k] for k, f in slater.items())
    return _matrix(v, h2, len(v), _strings(len(v), nelec, s))


# ---------------------------------------------------------------------------
# The fit
# ---------------------------------------------------------------------------

@dataclass
class LigandField:
    """Fitted parameters in hartree. NaN marks what the states leave open."""
    v: np.ndarray               # one-electron matrix, PySCF order
    slater: dict                # {0: F0 (fixed), 2: F2, 4: F4, 6: F6}
    racah: dict
    orbital_energies: np.ndarray    # eigenvalues of the traceless part of V
    orbital_vectors: np.ndarray
    energies: dict              # {S: ab initio energies}, core not included
    fitted_energies: dict       # {S: eigenvalues of the fitted Hamiltonian}
    residual: float             # Frobenius norm of the matrix error / Frobenius norm
    matrix_rms: float           # RMS error of all matrix elements
    energy_rms: float           # RMS error relative to the lowest root of each model
    rank: int                   # independent combinations determined by the fit
    nparameter: int
    undetermined: tuple         # names of the parameters that are not fixed


def fit(hamiltonians, nelec, f0, *, shell='d'):
    """Fit {S: H} in the basis of :func:`ligand_field_matrix` with F0 fixed.

    Every element of every spin block has equal weight, one block per S (not
    per M_S). This sum is independent of the many-electron basis. With a fixed
    electron number F0 only shifts the trace of V.
    """
    ell = _shell(shell)
    norb = 2*ell + 1
    if not hamiltonians or np.iscomplexobj(f0) or not np.isscalar(f0) or not np.isfinite(f0):
        raise ValueError('give at least one spin block and a finite F0')
    hamiltonians = {s: real_array(np, host(h), f'S={s} block') for s, h in hamiltonians.items()}
    tensors, tri = slater_tensors(ell), np.tril_indices(norb)
    ks = [k for k in tensors if k]
    zero1, zero2 = np.zeros((norb, norb)), np.zeros((norb,)*4)
    units = []
    for p, q in zip(*tri):
        h1 = zero1.copy()
        h1[p, q] = h1[q, p] = 1
        units.append((h1, zero2))
    units += [(zero1, tensors[k]) for k in ks]
    design, target, basis = [], [], {}
    for s, h in hamiltonians.items():
        ne = _strings(norb, nelec, s)
        if (h.shape != (_dimension(norb, ne),)*2
                or not np.allclose(h, h.T, atol=1e-9, rtol=0)):
            raise ValueError(f'the S={s} block needs the complete symmetric matrix')
        basis[s] = np.array([_matrix(a, b, norb, ne) for a, b in units])
        design.append(basis[s].reshape(len(units), -1).T)
        target.append((h - f0*nelec*(nelec - 1)/2*np.eye(len(h))).ravel())
    # QR first: a small triangular system carries rank and solution
    q, r = scipy.linalg.qr(np.vstack(design), mode='economic')
    b = q.T @ np.concatenate(target)
    u, sv, vt = np.linalg.svd(r)
    rank = int((sv > 1e-9*sv[0]).sum())
    x = vt[:rank].T @ ((u.T @ b)[:rank] / sv[:rank])
    null = vt[rank:]

    names = [f'V[{p},{q}]' for p, q in zip(*tri)] + [f'F{k}' for k in ks]
    known = np.linalg.norm(null, axis=0) < 1e-8
    value = np.where(known, x, np.nan)
    nv = len(tri[0])

    def matrix(a):
        m = np.zeros((norb, norb))
        m[tri] = m.T[tri] = a[:nv]
        return m
    v = matrix(value)
    slater = {0: float(f0)} | {k: float(value[nv+i]) for i, k in enumerate(ks)}
    # Racah parameters can be fixed when the individual F^k are not
    free = {0: float(f0)} | dict(zip(ks, x[nv:]))
    rac = {k: float(e) for k, e in racah(free).items()}
    for z in null:
        for k, e in racah({0: 0.} | dict(zip(ks, z[nv:]))).items():
            if abs(e) > 1e-9:
                rac[k] = np.nan
    traceless = np.eye(norb)/norb
    vx = matrix(x)
    split = vx - np.trace(vx)*traceless
    if all(np.linalg.norm(m - np.trace(m)*traceless) < 1e-8 for m in map(matrix, null)):
        eps, vec = np.linalg.eigh(split)
        vec *= np.sign(vec[abs(vec).argmax(0), range(norb)])
    else:
        eps, vec = np.full(norb, np.nan), np.full((norb, norb), np.nan)

    e_ab, e_lf, err2, ref2, count = {}, {}, 0., 0., 0
    for s, h in hamiltonians.items():
        shift = f0*nelec*(nelec - 1)/2*np.eye(len(h))
        model = np.tensordot(x, basis[s], 1) + shift
        err2 += np.linalg.norm(h - model)**2
        ref2 += np.linalg.norm(h - shift)**2
        count += h.size
        e_ab[s], e_lf[s] = np.linalg.eigvalsh(h), np.linalg.eigvalsh(model)
    low = [min(e[0] for e in es.values()) for es in (e_ab, e_lf)]
    delta = np.concatenate([(e_ab[s] - low[0]) - (e_lf[s] - low[1]) for s in e_ab])
    return LigandField(
        v, slater, rac, eps, vec, e_ab, e_lf, float(np.sqrt(err2/ref2)) if ref2 else 0.,
        float(np.sqrt(err2/count)),
        float(np.linalg.norm(delta)/np.sqrt(max(len(delta) - 1, 1))), rank, len(x),
        tuple(n for n, k in zip(names, known) if not k))


# ---------------------------------------------------------------------------
# Orbitals
# ---------------------------------------------------------------------------

class ManifoldSolver:
    """FCI-solver interface for the average over all states of given spins.

    Such an average is invariant to rotations of the active orbitals, so
        dm1 = (n/m) 1,   dm2[pqrs] = a d_pq d_rs + b d_ps d_qr
    for m orbitals. The traces n(n-1) and -n(n-4)/2 - 2S(S+1) fix a and b.
    No CI vectors are needed. weights gives one weight per spin block.
    """
    def __init__(self, norb, nelec, spins, weights):
        ss = float(np.dot(weights, [s*(s + 1) for s in spins]))
        self.nelec, self.norb = nelec, norb
        t1, t2 = nelec*(nelec - 1), -nelec*(nelec - 4)/2 - 2*ss
        a, b = np.linalg.solve([[norb**2, norb], [norb, norb**2]], [t1, t2])
        one = np.eye(norb)
        self.dm1 = one * nelec/norb
        self.dm2 = (a*np.einsum('pq,rs->pqrs', one, one)
                    + b*np.einsum('ps,qr->pqrs', one, one))
        self.converged, self.nroots, self.verbose = True, 1, 0

    def kernel(self, h1, h2, norb, nelec, ci0=None, ecore=0, **kwargs):
        h2 = ao2mo.restore(1, np.asarray(h2), norb)
        return ecore + np.vdot(h1, self.dm1) + .5*np.vdot(h2, self.dm2), True

    approx_kernel = kernel
    contract_2e = None          # no CI step in the orbital optimizers

    def make_rdm1(self, ci, norb, nelec, **kwargs):
        return self.dm1.copy()

    def make_rdm12(self, ci, norb, nelec, **kwargs):
        return self.dm1.copy(), self.dm2.copy()


def shell_orbitals(mol, active, atom, shell='d'):
    """Rotate active orbitals onto the real functions of a shell of one atom.

    shell is 'd' or 'f', or any angular momentum as an integer.

    One radial combination of the atom's AO shells is chosen to maximize the
    summed squared overlap with the active space. The orthogonal rotation is
    the polar factor of the overlap with its 2l+1 components, which fixes the
    order (that of the AOs) and all phases. Returns the orbitals and the
    singular values of the overlap (1 = pure metal function).
    """
    ell = shell if isinstance(shell, int) else _shell(shell)
    norb = 2*ell + 1
    if mol.cart:
        raise ValueError('AILFT needs spherical basis functions')
    active = real_array(np, host(active), 'active orbitals')
    if active.shape != (mol.nao, norb):
        raise ValueError(f'expected {norb} active orbitals')
    loc = mol.ao_loc_nr()
    first = [loc[b] + c*norb for b in range(mol.nbas)
             if mol.bas_atom(b) == atom and mol.bas_angular(b) == ell
             for c in range(mol.bas_nctr(b))]
    if not first:
        raise ValueError(f'atom {atom} has no functions with l={ell}')
    first = np.array(first)
    ovlp = mol.intor_symmetric('int1e_ovlp')
    if not np.allclose(active.T @ ovlp @ active, np.eye(norb), atol=1e-8, rtol=0):
        raise ValueError('the active orbitals must be S-orthonormal')
    t = (ovlp @ active)[first[:, None] + np.arange(norb)]
    _, w = scipy.linalg.eigh(np.einsum('amp,bmp->ab', t, t), ovlp[np.ix_(first, first)])
    w = w[:, -1] * np.sign(w[abs(w[:, -1]).argmax(), -1])
    u, sv, vt = np.linalg.svd(np.einsum('a,amp->mp', w, t))
    return active @ (u @ vt).T, sv


def _guess(mf, atom, shell, nelec):
    """AVAS core and active orbitals with the electron count of the shell."""
    mo, occ = host(mf.mo_coeff), host(mf.mo_occ)
    if mo.ndim != 2 or not np.isin(occ, (0, 1, 2)).all():
        raise ValueError('give mo_coeff for a reference that is not RHF or ROHF')
    z = elements.charge(mf.mol.atom_symbol(atom))
    rows = ((21, 30, 3), (39, 48, 4), (72, 80, 5)) if shell == 'd' else (
        (57, 71, 4), (89, 103, 5))
    n = [n for a, b, n in rows if a <= z <= b]
    if not n:
        raise ValueError('give mo_coeff for this element and shell')
    counts = counts_for(nelec, 2*_shell(shell) + 1, int((occ == 1).sum()))
    label = f'{atom} {mf.mol.atom_symbol(atom)} {n[0]}{shell}'
    # MINAO has no lanthanides
    minao = 'minao' if shell == 'd' else 'ano'
    return avas(mf.mol, mo, occ, [label], n_occ=counts[0], n_vir=counts[1],
                minao=minao)['mo']


def _cas(kind, mf, norb, ne, ncore, backend):
    if backend == 'gpu':
        from electrolites import casscf_gpu
        return getattr(casscf_gpu, kind)(mf, norb, ne, ncore=ncore)
    ref = mf.to_cpu() if getattr(mf, 'device', 'cpu') == 'gpu' else mf
    return getattr(mcscf, kind)(ref, norb, ne, ncore=ncore)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

@dataclass
class AILFT:
    """Fits and orbitals of one metal shell. Energies in hartree."""
    casscf: LigandField
    nevpt2: LigandField = None
    zeta: float = None          # SOC constant
    zeta_rms: float = None      # RMS error of the reduced SOMF matrix
    somf: np.ndarray = None     # real antisymmetric (3, 2l+1, 2l+1)
    labels: tuple = ()
    active: np.ndarray = None
    core: np.ndarray = None
    metal_overlap: np.ndarray = None
    h1: np.ndarray = None       # active integrals behind the fit
    h2: np.ndarray = None
    ecore: float = None
    e_average: float = None
    shifts: dict = field(default_factory=dict)      # {S: SC-NEVPT2 shifts}

    def ligand_field_orbitals(self, level='casscf'):
        """AO coefficients of the eigenvectors of V."""
        lf = getattr(self, level)
        return self.active @ lf.orbital_vectors


def fit_zeta(z, shell='d'):
    """(zeta, RMS error) of z ~ zeta a, where i z.s is the SOC operator.

    shell is 'd' or 'f', or a positive angular momentum as an integer.
    """
    ell = shell if isinstance(shell, (int, np.integer)) else _shell(shell)
    if ell <= 0:
        raise ValueError('zeta needs positive angular momentum')
    a = angular_momentum(ell)
    z = real_array(np, host(z), 'reduced SOC matrices')
    if z.shape != a.shape or not np.allclose(z, -z.transpose(0, 2, 1), atol=1e-10, rtol=0):
        raise ValueError('expected three real antisymmetric matrices')
    zeta = np.vdot(a, z) / np.vdot(a, a)
    return float(zeta), float(np.sqrt(np.mean((z - zeta*a)**2)))


def _check_pt2(pt2, cutoff):
    if pt2 not in (None, 'sc-nevpt2'):
        raise ValueError("pt2 must be None or 'sc-nevpt2'")
    if cutoff is not None and (pt2 is None or not np.isscalar(cutoff)
                               or np.iscomplexobj(cutoff) or not np.isfinite(cutoff)
                               or cutoff < 0):
        raise ValueError('pt2_single_cutoff requires PT2 and a nonnegative finite cutoff')


def ailft(mf, nelec, *, atom=0, shell='d', spins=None, weights=None, mo_coeff=None,
          optimize=True, pt2=None, pt2_single_cutoff=None, soc=None, backend='cpu',
          min_overlap=.5, conv_tol=1e-9, conv_tol_grad=1e-5, max_cycle=100):
    """AILFT of n electrons in the d or f shell of one atom.

    spins: the included S values, default all. Each includes its complete set
        of roots. weights: one per spin block, default equal, for the
        orbital optimization and the SOMF density.
    mo_coeff: core | active | virtual starting orbitals. The default selects
        them by AVAS from a converged RHF or ROHF reference. optimize=False
        keeps them, apart from the rotation inside the active space.
    pt2: 'sc-nevpt2' also fits the Hamiltonian with state-specific SC-NEVPT2
        energies on the diagonal of the CASCI eigenbasis.
    soc: a SOMF method ('exact', 'ri1x', '1e') to extract the constant zeta.
    min_overlap: smallest accepted overlap of an active with a metal orbital.
    conv_tol, conv_tol_grad: energy and orbital gradient of the CASSCF.
        Very steep basis functions can require a larger gradient threshold.
    """
    mol, ell = mf.mol, _shell(shell)
    norb = 2*ell + 1
    _strings(norb, nelec, (nelec % 2)/2)
    if mol.cart or mol.symmetry:
        raise ValueError('use spherical functions and no point-group symmetry')
    if backend not in ('cpu', 'gpu'):
        raise ValueError("backend must be 'cpu' or 'gpu'")
    if not isinstance(atom, (int, np.integer)) or not 0 <= atom < mol.natm:
        raise ValueError('atom must be an atom index')
    if (mol.nelectron - nelec) % 2 or mol.nelectron < nelec:
        raise ValueError('the inactive core must be closed-shell')
    if mol.has_ecp() and soc:
        raise NotImplementedError('zeta with an effective core potential')
    if getattr(mf, 'with_x2c', None) is not None and (soc or pt2):
        raise NotImplementedError('X2C is supported only for the CASSCF fit')
    _check_pt2(pt2, pt2_single_cutoff)
    if pt2 and getattr(mf, 'with_df', None) is not None:
        raise NotImplementedError('SC-NEVPT2 requires exact integrals')
    if soc not in (None, 'exact', 'ri1x', '1e'):
        raise ValueError('soc must be None, exact, ri1x or 1e')
    spins = multiplicities(norb, nelec) if spins is None else tuple(map(float, spins))
    if not spins or len(set(spins)) != len(spins):
        raise ValueError('give distinct spins')
    sectors = {s: _strings(norb, nelec, s) for s in spins}
    weights = np.full(len(spins), 1/len(spins)) if weights is None else np.asarray(weights, float)
    if (weights.shape != (len(spins),) or not np.isfinite(weights).all()
            or np.any(weights < 0) or abs(weights.sum() - 1) > 1e-12):
        raise ValueError('need one nonnegative weight per spin, with sum one')
    ncore = (mol.nelectron - nelec) // 2
    if mo_coeff is None:
        if not mf.converged:
            raise ValueError('converge the reference or give mo_coeff')
        mo_coeff = _guess(mf, atom, shell, nelec)
    mo = real_array(np, host(mo_coeff), 'mo_coeff').copy()
    if mo.ndim != 2 or mo.shape[0] != mol.nao or mo.shape[1] < ncore + norb:
        raise ValueError('mo_coeff needs core, active and virtual columns')
    if (optimize or pt2) and mo.shape[1] != mol.nao:
        raise ValueError('orbital optimization and SC-NEVPT2 need all virtual orbitals')
    ne = sectors[spins[0]]
    solver = ManifoldSolver(norb, nelec, spins, weights)
    e_average = None
    if optimize:
        mc = _cas('CASSCF', mf, norb, ne, ncore, backend)
        mc.fcisolver, mc.verbose = solver, 0
        mc.conv_tol, mc.conv_tol_grad = conv_tol, conv_tol_grad
        mc.max_cycle_macro = max_cycle
        mc.kernel(mo)
        if not mc.converged:
            raise RuntimeError('the state-averaged CASSCF did not converge; check the '
                               'starting orbitals and conv_tol_grad')
        mo, e_average = np.array(host(mc.mo_coeff)), float(mc.e_tot)
    cut = slice(ncore, ncore + norb)
    mo[:, cut], sv = shell_orbitals(mol, mo[:, cut], atom, shell)
    if sv[-1] < min_overlap:
        raise ValueError(f'the active space is not a metal {shell} shell: smallest '
                         f'overlap {sv[-1]:.3f}')
    mc = _cas('CASCI', mf, norb, ne, ncore, backend)
    h1, ecore = mc.get_h1eff(mo)
    h1 = np.asarray(host(h1))
    if backend == 'gpu' and getattr(mf, 'with_df', None) is None:
        from electrolites.qdpt import _active_eri_gpu
        h2 = _active_eri_gpu(mc, mo[:, cut])
    else:
        h2 = host(mc.get_h2eff(mo))
    h2 = ao2mo.restore(1, h2, norb)
    f0 = np.einsum('ppqq->', h2) / norb**2
    ham = {s: _matrix(h1, h2, norb, sec) for s, sec in sectors.items()}
    out = AILFT(fit(ham, nelec, f0, shell=shell), active=mo[:, cut], core=mo[:, :ncore],
                metal_overlap=sv, h1=h1, h2=h2, ecore=float(ecore), e_average=e_average,
                labels=tuple(f'{shell}{x}' for x in gto.param.REAL_SPHERIC[ell]))
    if e_average is None:
        out.e_average = float(solver.kernel(h1, h2, norb, ne, ecore=ecore)[0])
    if pt2:
        from electrolites.qdpt import _sc_nevpt2
        states, vecs = [], {}
        for s, sec in sectors.items():
            e, vecs[s] = np.linalg.eigh(ham[s])
            states += [SpinState(s, c, sec, norb, float(x + ecore), f'S={s} root {i}')
                       for i, (x, c) in enumerate(zip(e, (_spin_basis(norb, sec) @ vecs[s]).T))]
        shifts = _sc_nevpt2(mf, mo, states, backend, pt2_single_cutoff)
        corrected, i = {}, 0
        for s, c in vecs.items():
            d = shifts[i:i+c.shape[1]]
            i += len(d)
            out.shifts[s] = d
            corrected[s] = ham[s] + (c*d) @ c.T
        out.nevpt2 = fit(corrected, nelec, f0, shell=shell)
    if soc:
        dm = 2*out.core @ out.core.T + out.active @ solver.dm1 @ out.active.T
        device = 'auto' if backend == 'gpu' and soc == 'exact' else 'cpu'
        z = somf.somf_integrals(mol, dm, soc, device=device)
        out.somf = out.active.T @ z @ out.active
        out.zeta, out.zeta_rms = fit_zeta(out.somf, shell)
    return out
