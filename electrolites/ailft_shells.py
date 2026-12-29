"""Two-shell AILFT and AILFT from extended active spaces (roadmap H14).

``two_shell`` fits the CASCI Hamiltonian of two atomic shells, for example
2p3d, 3d4s or 4f5d, to a one-electron matrix over both shells and the
Slater-Condon parameters F, G and R. The occupation of the shells can be
limited as in ``electrolites.ormas``, and ``from_manifold`` takes the
core-hole states of ``electrolites.cas_xray``. ``esailft`` folds an extended
active space into the space of one shell with an effective Hamiltonian.
Energies are in hartree. See docs/M4_AILFT_SHELLS.md.
"""
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from pyscf import ao2mo, fci, lib
from pyscf.fci import cistring
from scipy import sparse

from electrolites import ailft, cas_xray, ormas, qdpt, somf
from electrolites._population import host, real_array
from electrolites.isc.soc import SpinState

LETTERS = 'spdf'


# ---------------------------------------------------------------------------
# The ligand-field model of several shells
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Shell:
    """One atomic shell and its place among the active orbitals."""
    label: str
    ell: int
    start: int

    @property
    def size(self):
        return 2*self.ell + 1

    @property
    def cut(self):
        return slice(self.start, self.start + self.size)


def layout(labels):
    """Shells of labels such as ('2p', '3d'), ordered by l, then n."""
    labels = (labels,) if isinstance(labels, str) else tuple(labels)
    for x in labels:
        if (not isinstance(x, str) or len(x) != 2 or not x[0].isdigit()
                or x[1] not in LETTERS or int(x[0]) <= LETTERS.index(x[1])):
            raise ValueError(f'{x!r} is not a shell label such as 3d')
    if len(set(labels)) != len(labels) or len(labels) not in (1, 2):
        raise ValueError('give one or two different shells')
    out, n = [], 0
    for x in sorted(labels, key=lambda x: (LETTERS.index(x[1]), x[0])):
        out.append(Shell(x, LETTERS.index(x[1]), n))
        n += out[-1].size
    return tuple(out)


def _norb(shells):
    return shells[-1].start + shells[-1].size


@lru_cache(None)
def slater_operators(shells):
    """{name: tensor} with (pq|rs) = sum R^k tensor for spherical shells.

    Names follow F2dd, F0pd, G1pd and R2sddd = R^2(sd,dd). Two shells with
    the same l use the full labels, for example G03d4d.
    """
    top, norb = max(s.ell for s in shells), _norb(shells)
    xyz, w = ailft._angular_grid(top)
    y = [ailft._ylm(xyz, s.ell) for s in shells]
    letters = [s.label[1] for s in shells]
    if len(set(letters)) < len(letters):
        letters = [s.label for s in shells]
    gaunt = {}
    pairs = [(i, j) for i in range(len(shells)) for j in range(i, len(shells))]
    for i, j in pairs:
        a, b = shells[i], shells[j]
        for k in range(abs(a.ell - b.ell), a.ell + b.ell + 1, 2):
            g = np.zeros((2*k + 1, norb, norb))
            x = np.einsum('x,xp,xq,xm->mpq', w, y[i], y[j], ailft._ylm(xyz, k), optimize=True)
            g[:, a.cut, b.cut] = x
            g[:, b.cut, a.cut] = x.transpose(0, 2, 1)
            gaunt[i, j, k] = g * np.sqrt(4*np.pi/(2*k + 1))
    out = {}
    for x, (i, j) in enumerate(pairs):
        for m, n in pairs[x:]:
            kind = 'F' if i == j and m == n else 'G' if (i, j) == (m, n) else 'R'
            names = (i, m) if kind == 'F' else (i, j) if kind == 'G' else (i, j, m, n)
            for k in range(2*top + 1):
                if (i, j, k) in gaunt and (m, n, k) in gaunt:
                    t = np.einsum('mpq,mrs->pqrs', gaunt[i, j, k], gaunt[m, n, k])
                    if (i, j) != (m, n):
                        t = t + t.transpose(2, 3, 0, 1)
                    out[f'{kind}{k}' + ''.join(letters[z] for z in names)] = t
    return out


def slater_integrals(h2, shells):
    """Projection of active integrals on the spherical form, {name: value}.

    These are the exact radial integrals if the orbitals are atomic shells.
    """
    ops = slater_operators(shells)
    a = np.array([t.ravel() for t in ops.values()])
    x = np.linalg.solve(a @ a.T, a @ np.ravel(h2))
    return dict(zip(ops, map(float, x)))


def _monopoles(shells, inside=False):
    """Names of all F0, or only of those inside one shell."""
    names = [n for n in slater_operators(shells) if n.startswith('F0')]
    return tuple(n for n in names if not inside or n[2:len(n)//2 + 1] == n[len(n)//2 + 1:])


def model_integrals(v, slater, labels):
    """(h1, h2) of the ligand-field Hamiltonian, for any CI solver."""
    shells = layout(labels)
    ops, n = slater_operators(shells), _norb(shells)
    v = real_array(np, host(v), 'V')
    if v.shape != (n, n) or not np.allclose(v, v.T, atol=1e-10, rtol=0):
        raise ValueError(f'V must be a symmetric {n}x{n} matrix')
    if not set(slater) <= set(ops):
        raise ValueError(f'Slater-Condon parameters must be among {sorted(ops)}')
    return v.copy(), np.zeros((n,)*4) + sum(f*ops[k] for k, f in slater.items())


# ---------------------------------------------------------------------------
# Many-electron spaces
# ---------------------------------------------------------------------------

def _limits(shells, limits):
    """Tuple of uncoupled blocks, each a tuple of ORMAS subspaces."""
    blocks = [limits] if limits is None or isinstance(limits, dict) else list(limits)
    out = []
    for b in blocks:
        b = dict(b or {})
        if not set(b) <= {s.label for s in shells}:
            raise ValueError('limits must map shell labels to (min, max) electrons')
        out.append(ormas.subspaces([(s.size, *b.get(s.label, (0, 2*s.size))) for s in shells]))
    if not out:
        raise ValueError('no block of configurations')
    for i, a in enumerate(out):
        for b in out[:i]:
            if all(max(x[1], y[1]) <= min(x[2], y[2]) for x, y in zip(a, b)):
                raise ValueError('the blocks of configurations overlap')
    return tuple(out)


def _space(spaces, nelec, m, dense_limit=None):
    """ORMAS space with projection M, or None if it is empty."""
    na, nb = round(nelec/2 + m), round(nelec/2 - m)
    norb = sum(s[0] for s in spaces)
    if nb < 0 or na > norb:
        return None
    try:
        sp = ormas._space(spaces, (na, nb))
    except ValueError:
        return None
    if dense_limit and sp.ndet > dense_limit:
        raise ValueError(f'{sp.ndet} determinants exceed dense_limit; limit the shells')
    return sp


def _operator(sp, h1, h2):
    """Matrix of h1 and h2 in all determinants of the space."""
    h = ormas._dense(h1, h2, *sp.strs(np.arange(sp.ndet)), sp.norb)
    h[np.diag_indices(sp.ndet)] = ormas.ORMASSolver(sp.spaces).make_hdiag(
        h1, h2, sp.norb, sp.nelec)
    return h


def _spins(shells, blocks, nelec, spins):
    norb = _norb(shells)
    if not isinstance(nelec, (int, np.integer)) or not 0 < nelec < 2*norb:
        raise ValueError(f'the shells need 1 to {2*norb - 1} electrons')
    if spins is None:
        spins = [s for s in ailft.multiplicities(norb, nelec)
                 if any(_dimension(b, nelec, s) for b in blocks)]
    spins = tuple(map(float, spins))
    if not spins or len(set(spins)) != len(spins):
        raise ValueError('give distinct spins')
    for s in spins:
        if (s < 0 or (nelec - 2*s) % 2
                or not any(_dimension(b, nelec, s) for b in blocks)):
            raise ValueError(f'no states with S={s} in this space')
    return spins


def _dimension(spaces, nelec, s):
    """Number of spin functions of spin S."""
    n = [getattr(_space(spaces, nelec, m), 'ndet', 0) for m in (s, s + 1)]
    return n[0] - n[1]


def _projections(spins):
    """{M: c} so that sum_S tr_S(X) = sum_M c_M tr_M(X), one M per multiplet.

    The determinants of projection M hold every multiplet with S >= M once,
    so the trace over spin S is the difference of the traces of M = S, S+1.
    """
    c = {}
    for s in spins:
        c[s] = c.get(s, 0) + 1
        c[s + 1] = c.get(s + 1, 0) - 1
    return {m: x for m, x in c.items() if x}


# ---------------------------------------------------------------------------
# The fit
# ---------------------------------------------------------------------------

@dataclass
class ShellField:
    """Fitted parameters in hartree. NaN marks what the states leave open."""
    shells: tuple
    v: np.ndarray               # one-electron matrix over all shells
    slater: dict                # {'F2dd': ...}
    integrals: dict             # the same names, projected from the orbitals
    levels: dict                # {label: eigenvalues of the traceless block of V}
    energies: dict              # {S: energies of the input Hamiltonian}, no core
    fitted_energies: dict
    residual: float             # Frobenius norm of the error / that of H without F0
    matrix_rms: float
    energy_rms: float
    rank: int
    nparameter: int
    undetermined: tuple
    fixed: tuple
    nelec: int = None
    blocks: tuple = field(repr=False, default=None)     # ORMAS subspaces

    @property
    def labels(self):
        """Names of the orbitals, for example 3dxy."""
        return tuple(s.label + x for s in self.shells for x in _components(s.ell))

    def block(self, a, b=None):
        """V between the shells with the labels a and b."""
        cut = {s.label: s.cut for s in self.shells}
        return self.v[cut[a], cut[b or a]]


def _components(ell):
    from pyscf.gto.param import REAL_SPHERIC
    return ('x', 'y', 'z') if ell == 1 else REAL_SPHERIC[ell]


def fit(h1, h2, nelec, labels, *, spins=None, limits=None, fixed=None,
        corrections=None, energies=True, dense_limit=6000):
    """Fit the CI matrix of h1 and h2 (without core) to the ligand field.

    limits: {label: (min, max) electrons}, or a list of such blocks that do
        not couple. The same blocks are used for the model.
    fixed: names of parameters kept at the value of the integrals, or a
        dictionary of values. Names are those of slater and 'V[p,q]', p >= q.
        The default fixes every F0.
    corrections: {S: [matrix per block]} added to the CI matrix, in the
        determinants with M = S.
    Every matrix element of every spin block has the same weight, and every
    multiplet counts once.
    """
    shells = layout(labels)
    norb, blocks = _norb(shells), _limits(shells, limits)
    h1 = real_array(np, host(h1), 'h1')
    h2 = ao2mo.restore(1, real_array(np, host(h2), 'h2'), norb)
    if h1.shape != (norb, norb) or not np.allclose(h1, h1.T, atol=1e-9, rtol=0):
        raise ValueError(f'h1 must be a symmetric {norb}x{norb} matrix')
    spins = _spins(shells, blocks, nelec, spins)
    corrections = {s: [real_array(np, host(z), 'correction') for z in matrices]
                   for s, matrices in (corrections or {}).items()}
    for s, matrices in corrections.items():
        if s not in spins or len(matrices) != len(blocks):
            raise ValueError('corrections need one matrix per block of an included spin')
        for block, z in zip(blocks, matrices):
            n = getattr(_space(block, nelec, s, dense_limit), 'ndet', 0)
            if z.shape != (n, n) or not np.allclose(z, z.T, atol=1e-9, rtol=0):
                raise ValueError(f'correction for S={s} must be a symmetric {n}x{n} matrix')

    ops, tri = slater_operators(shells), np.tril_indices(norb)
    projected = slater_integrals(h2, shells)
    names = [f'V[{p},{q}]' for p, q in zip(*tri)] + list(ops)
    start = dict(zip(names, h1[tri])) | projected
    if fixed is None:
        fixed = _monopoles(shells)
    if not isinstance(fixed, dict):
        fixed = {k: start.get(k) for k in fixed}
    if not set(fixed) <= set(names):
        raise ValueError(f'fixed parameters must be among {names}')
    start |= {k: float(x) for k, x in fixed.items()}
    x0 = np.array([start[k] for k in names])
    if not np.isfinite(x0).all():
        raise ValueError('fixed parameters must be finite')
    free = np.array([k not in fixed for k in names])
    nv = len(tri[0])

    def matrix(x):
        m = np.zeros((norb, norb))
        m[tri] = m.T[tri] = x[:nv]
        return m

    def integrals(x):
        return matrix(x), np.tensordot(x[nv:], np.array(list(ops.values())), 1)

    # Only the difference from the starting values is fitted, which keeps the
    # normal equations accurate for core shells
    m1, m2 = integrals(x0)
    units = [integrals(e) for e in np.eye(len(names))[free]]
    gram, rhs = np.zeros((len(units),)*2), np.zeros(len(units))
    sign = _projections(spins)
    for s in corrections:           # needs M = S even if the traces cancel
        sign.setdefault(s, 0)
    for m in sorted(sign):
        for i, b in enumerate(blocks):
            sp = _space(b, nelec, m, dense_limit)
            if sp is None or not units:
                continue
            a = sparse.hstack([sparse.csc_matrix(_operator(sp, *u).reshape(-1, 1))
                               for u in units], format='csc')
            gram += sign[m] * (a.T @ a).toarray()
            rhs += sign[m] * (a.T @ _operator(sp, h1 - m1, h2 - m2).ravel())
            if m in corrections:
                rhs += a.T @ corrections[m][i].ravel()
    scale = np.sqrt(np.maximum(np.diag(gram), 0))
    scale[scale < 1e-10] = 1.
    w, u = np.linalg.eigh(gram / np.outer(scale, scale))
    keep = w > 1e-10*w.max(initial=0)
    dx = np.zeros(len(names))
    dx[free] = u[:, keep] @ ((u[:, keep].T @ (rhs/scale)) / w[keep]) / scale
    x = x0 + dx
    null = np.zeros((int((~keep).sum()), len(names)))
    null[:, free] = (u[:, ~keep] / scale[:, None]).T
    known = np.linalg.norm(null, axis=0) < 1e-6
    value = np.where(known, x, np.nan)

    levels = {}
    for s in shells:
        def split(z):
            z = matrix(z)[s.cut, s.cut]
            return z - np.trace(z)/s.size*np.eye(s.size)
        ok = all(np.linalg.norm(split(z)) < 1e-6 for z in null)
        levels[s.label] = np.linalg.eigvalsh(split(x)) if ok else np.full(s.size, np.nan)

    m1, m2 = integrals(x)
    f0 = np.where([k.startswith('F0') for k in names], x0, 0)
    f1, f2 = integrals(f0)
    err, ref = 0., 0.
    count = sum(_dimension(b, nelec, z)**2 for b in blocks for z in spins)
    e_ci, e_lf = {}, {}
    for m, c in sign.items():
        for i, b in enumerate(blocks):
            sp = _space(b, nelec, m)
            if sp is None:
                continue
            d, r = (_operator(sp, h1 - a1, h2 - a2) for a1, a2 in ((m1, m2), (f1, f2)))
            err, ref = err + c*np.sum(d*d), ref + c*np.sum(r*r)
            if m in corrections:
                z = corrections[m][i]
                err += np.sum(z*(z + 2*d))
                ref += np.sum(z*(z + 2*r))
    for s in spins if energies else ():
        parts = []
        for i, b in enumerate(blocks):
            sp = _space(b, nelec, s)
            if sp is None or not _dimension(b, nelec, s):
                continue
            t = cas_xray._spin_basis(sp, s)
            h, model = _operator(sp, h1, h2), _operator(sp, m1, m2)
            if s in corrections:
                h = h + corrections[s][i]
            parts.append([np.linalg.eigvalsh(t.T @ (t.T @ z).T) for z in (h, model)])
        # Levels are paired by energy inside each block
        e_ci[s], e_lf[s] = (np.concatenate([p[k] for p in parts]) for k in (0, 1))
        order = np.argsort(e_ci[s], kind='stable')
        e_ci[s], e_lf[s] = e_ci[s][order], e_lf[s][order]
    rms = np.nan
    if energies:
        low = [min(e.min() for e in es.values()) for es in (e_ci, e_lf)]
        d = np.concatenate([(e_ci[s] - low[0]) - (e_lf[s] - low[1]) for s in spins])
        rms = float(np.linalg.norm(d)/np.sqrt(max(len(d) - 1, 1)))
    err = max(err, 0.)
    return ShellField(
        shells, matrix(value), dict(zip(ops, map(float, value[nv:]))), projected, levels,
        e_ci, e_lf, float(np.sqrt(err/ref)) if ref > 0 else 0., float(np.sqrt(err/count)),
        rms, int(keep.sum()), len(units),
        tuple(n for n, k in zip(names, known) if not k), tuple(fixed), int(nelec), blocks)


# ---------------------------------------------------------------------------
# Orbitals
# ---------------------------------------------------------------------------

def _fock(mf, dm):
    """Closed-shell Fock matrix of a spin-averaged density."""
    ref = mf.to_cpu() if getattr(mf, 'device', 'cpu') == 'gpu' else mf
    vj, vk = ref.get_jk(ref.mol, dm)
    return ref.get_hcore() + vj - .5*vk


def _canonical(fock, c):
    e, u = np.linalg.eigh(c.T @ fock @ c)
    return e, c @ u


def _reference_density(r, nelec):
    return 2*r.core @ r.core.T + nelec/r.active.shape[1] * r.active @ r.active.T


def _weights(mol, s, z, atom, ell):
    """Weight of each orbital of z in the functions l of one atom."""
    loc = mol.ao_loc_nr()
    ao = [i for b in range(mol.nbas) if mol.bas_atom(b) == atom and mol.bas_angular(b) == ell
          for i in range(loc[b], loc[b+1])]
    if not ao:
        raise ValueError(f'atom {atom} has no functions with l={ell}')
    t = s[ao] @ z
    return np.einsum('pi,pi->i', t, np.linalg.solve(s[np.ix_(ao, ao)], t))


def _active_label(mol, s, core, atom, ell):
    """Label of the shell above the closed shells of the core."""
    if mol.has_ecp():
        raise NotImplementedError('shell labels with an effective core potential')
    below = _weights(mol, s, core, atom, ell).sum()/(2*ell + 1)
    return f'{ell + 1 + round(below)}{LETTERS[ell]}'


def add_shell(mf, r, label, *, atom=0, min_weight=.5):
    """Orbitals for a second shell next to a one-shell result r of ``ailft``.

    The core and the virtual space of r are diagonalized with the Fock matrix
    of its averaged density. Orbitals with more than min_weight in the
    functions of the angular momentum of ``label`` on the atom are counted in
    order of energy to find the shell. Returns (mo_coeff, {label: columns},
    electrons) for ``two_shell``. A core shell adds its electrons.
    """
    mol = mf.mol
    new, = layout(label)
    ell = r.active.shape[1]//2
    s = mol.intor_symmetric('int1e_ovlp')
    e, c = np.linalg.eigh(s)
    half = (c/np.sqrt(e)) @ c.T
    occ = np.hstack([r.core, r.active])
    rest = half @ np.linalg.svd(half @ s @ occ)[0][:, occ.shape[1]:]
    nelec = mol.nelectron - 2*r.core.shape[1]
    fock = _fock(mf, _reference_density(r, nelec))
    core, vir = (_canonical(fock, z)[1] for z in (r.core, rest))
    columns = np.arange(core.shape[1], occ.shape[1])
    old = _active_label(mol, s, core, atom, ell)
    if old == label:
        raise ValueError(f'{label} is the active shell')

    def pick(z, index):
        i = np.flatnonzero(_weights(mol, s, z, atom, new.ell) > min_weight)
        return i[index*new.size:(index + 1)*new.size], len(i)//new.size
    index = int(label[0]) - new.ell - 1
    found, ncore = pick(core, index)
    if index < ncore:
        nelec += 2*new.size
    else:
        found = pick(vir, index - ncore - (new.ell == ell))[0] + occ.shape[1]
    if len(found) != new.size:
        raise ValueError(f'no {label} shell was found; give the columns')
    return np.hstack([core, r.active, vir]), {label: found, old: columns}, nelec


def _align(mol, mo, columns, atom, min_overlap):
    """(shells, active orbitals, overlaps) with each shell along the AOs."""
    shells = layout(tuple(columns))
    act, overlap = [], {}
    for s in shells:
        c = np.asarray(columns[s.label])
        if (c.shape != (s.size,) or c.dtype.kind not in 'iu' or c.min() < 0
                or c.max() >= mo.shape[1]):
            raise ValueError(f'{s.label} needs {s.size} orbital columns')
        x, overlap[s.label] = ailft.shell_orbitals(mol, mo[:, c], atom, s.ell)
        if overlap[s.label][-1] < min_overlap:
            raise ValueError(f'the {s.label} orbitals are no shell of the atom: smallest '
                             f'overlap {overlap[s.label][-1]:.3f}')
        act.append(x)
    return shells, np.hstack(act), overlap


# ---------------------------------------------------------------------------
# Two shells
# ---------------------------------------------------------------------------

@dataclass
class TwoShell:
    """Fits, orbitals and integrals of two shells. Energies in hartree."""
    casci: ShellField
    nevpt2: ShellField = None
    zeta: dict = None               # {label: SOC constant}, no s shells
    zeta_rms: dict = None
    somf: np.ndarray = None         # real antisymmetric (3, norb, norb)
    occupations: dict = None        # electrons per shell of the SOMF density
    active: np.ndarray = None
    core: np.ndarray = None
    metal_overlap: dict = None
    h1: np.ndarray = None
    h2: np.ndarray = None
    ecore: float = None
    shifts: dict = None             # {S: SC-NEVPT2 shifts}


def average_occupations(shells, nelec, spins, limits=None):
    """Electrons per shell, averaged over the states and then over the spins."""
    blocks, out = _limits(shells, limits), np.zeros(len(shells))
    for s in spins:
        total, count = np.zeros(len(shells)), 0
        for c, m in ((1, s), (-1, s + 1)):
            for b in blocks:
                sp = _space(b, nelec, m)
                if sp is None:
                    continue
                count += c*sp.ndet
                for (x, y), (i, j, _) in sp.blocks.items():
                    total += c*(j - i)*(np.array(x) + np.array(y))
        out += total / count / len(spins)
    return dict(zip([s.label for s in shells], map(float, out)))


def _check(mf, atom, backend, pt2, cutoff, soc):
    mol = mf.mol
    if mol.cart or mol.symmetry:
        raise ValueError('use spherical functions and no point-group symmetry')
    if not isinstance(atom, (int, np.integer)) or not 0 <= atom < mol.natm:
        raise ValueError('atom must be an atom index')
    if backend not in ('cpu', 'gpu'):
        raise ValueError("backend must be 'cpu' or 'gpu'")
    ailft._check_pt2(pt2, cutoff)
    if soc not in (None, 'exact', 'ri1x', '1e'):
        raise ValueError('soc must be None, exact, ri1x or 1e')
    if soc and mol.has_ecp():
        raise NotImplementedError('zeta with an effective core potential')
    if (soc or pt2) and getattr(mf, 'with_x2c', None) is not None:
        raise NotImplementedError('X2C is supported only for the CASCI fit')
    if pt2 and getattr(mf, 'with_df', None) is not None:
        raise NotImplementedError('SC-NEVPT2 requires exact integrals')


def _orbitals(mol, mo_coeff, nelec, active):
    """(mo, number of core orbitals), checked."""
    mo = real_array(np, host(mo_coeff), 'mo_coeff').copy()
    if mo.ndim != 2 or mo.shape[0] != mol.nao:
        raise ValueError('mo_coeff must be a real matrix with one row per AO')
    if len(set(active)) != len(active):
        raise ValueError('the shells share orbital columns')
    ncore = (mol.nelectron - nelec)//2
    if (mol.nelectron - nelec) % 2 or not 0 <= ncore <= mo.shape[1] - len(active):
        raise ValueError('the inactive core must be closed-shell')
    return mo, ncore


def two_shell(mf, mo_coeff, columns, nelec, *, atom=0, spins=None, limits=None, fixed=None,
              pt2=None, pt2_single_cutoff=None, average_shifts=True, soc=None,
              occupations=None, backend='cpu', min_overlap=.5, dense_limit=6000):
    """Two-shell AILFT in given orbitals.

    columns: {'2p': [...], '3d': [...]} columns of mo_coeff. The other columns
        keep their order, and the first of them are the inactive core.
        ``add_shell`` prepares both from a one-shell calculation.
    nelec: electrons in both shells together.
    spins: the included S values, default all.
    limits: {label: (min, max) electrons}, for example {'2p': (5, 6)}. A list
        of such dictionaries defines blocks that do not couple.
    fixed: see ``fit``. The default takes every F0 from the integrals. The
        NEVPT2 fit then optimizes the F0 between the shells.
    pt2: 'sc-nevpt2' also fits with state-specific SC-NEVPT2 energies, by
        default averaged over degenerate levels. It needs the complete space.
    soc: a SOMF method ('exact', 'ri1x', '1e') for one constant per shell.
    occupations: {label: electrons} of the SOMF density, default the average
        over all included states.
    """
    mol = mf.mol
    _check(mf, atom, backend, pt2, pt2_single_cutoff, soc)
    if pt2 and limits is not None:
        raise ValueError('SC-NEVPT2 needs the complete space of both shells')
    columns = {k: list(v) for k, v in columns.items()}
    used = [i for v in columns.values() for i in v]
    mo, ncore = _orbitals(mol, mo_coeff, nelec, used)
    if pt2 and mo.shape[1] != mol.nao:
        raise ValueError('SC-NEVPT2 needs all virtual orbitals')
    shells, act, overlap = _align(mol, mo, columns, atom, min_overlap)
    norb, labels = _norb(shells), tuple(s.label for s in shells)
    spins = _spins(shells, _limits(shells, limits), nelec, spins)
    rest = [i for i in range(mo.shape[1]) if i not in used]
    mo = np.hstack([mo[:, rest[:ncore]], act, mo[:, rest[ncore:]]])
    ne = (nelec + nelec % 2)//2, nelec//2
    h1, h2, ecore, _ = qdpt._hamiltonian(mf, mo, ncore, norb, ne, backend,
                                         getattr(mf, 'with_df', None) is not None)
    h1, h2 = np.asarray(host(h1)), ao2mo.restore(1, np.asarray(host(h2)), norb)
    options = dict(spins=spins, limits=limits, fixed=fixed, dense_limit=dense_limit)
    out = TwoShell(fit(h1, h2, nelec, labels, **options), active=act, core=mo[:, :ncore],
                   metal_overlap=overlap, h1=h1, h2=h2, ecore=float(ecore))
    if pt2:
        spaces, = _limits(shells, None)
        states, vectors = [], {}
        for s in spins:
            sp = _space(spaces, nelec, s)
            t = cas_xray._spin_basis(sp, s)
            e, u = np.linalg.eigh(t.T @ (t.T @ _operator(sp, h1, h2)).T)
            c = t @ u
            full = np.zeros((len(e), sp.ndet))
            full[:, sp.fci_address()] = c.T
            vectors[s] = e, c
            states += [SpinState(s, x, sp.nelec, norb, float(y + ecore))
                       for x, y in zip(full, e)]
        shifts = qdpt._sc_nevpt2(mf, mo, states, backend, pt2_single_cutoff)
        out.shifts, corrections, i = {}, {}, 0
        for s, (e, c) in vectors.items():
            d = shifts[i:i + len(e)]
            i += len(e)
            out.shifts[s] = d = cas_xray._group_mean(e, d) if average_shifts else d
            corrections[s] = [(c*d) @ c.T]
        if fixed is None:
            options['fixed'] = _monopoles(shells, inside=True)
        out.nevpt2 = fit(h1, h2, nelec, labels, corrections=corrections, **options)
    if soc:
        if occupations is None:
            occupations = average_occupations(shells, nelec, spins, limits)
        if (set(occupations) != set(labels)
                or not all(0 <= occupations[s.label] <= 2*s.size for s in shells)):
            raise ValueError('occupations must give the electrons of each shell')
        dm = 2*out.core @ out.core.T
        for s in shells:
            dm += occupations[s.label]/s.size * act[:, s.cut] @ act[:, s.cut].T
        z = somf.somf_integrals(mol, dm, soc,
                                device='auto' if backend == 'gpu' and soc == 'exact' else 'cpu')
        out.somf, out.occupations = act.T @ z @ act, dict(occupations)
        fits = {s.label: ailft.fit_zeta(out.somf[:, s.cut, s.cut], s.ell)
                for s in shells if s.ell}
        out.zeta, out.zeta_rms = ({k: x[i] for k, x in fits.items()} for i in (0, 1))
    return out


def from_manifold(m, core, valence, *, atom=0, fixed=None, min_overlap=.5, dense_limit=6000):
    """Fit the states of ``cas_xray.states`` with the shells core and valence.

    m needs all roots of its spins, no donor orbitals, and cores and valence
    orbitals that are one shell each, for example '2p' and '3d'. The
    configurations and their coupling are those of m.space. NEVPT2 shifts of
    m are included. Returns (ShellField, active orbitals).
    """
    ninact, nc, nd, nv = m.sizes
    if nd:
        raise NotImplementedError('manifolds with donor orbitals')
    columns = {core: np.arange(nc), valence: np.arange(nc, nc + nv)}
    shells, act, _ = _align(m.mol, m.active, columns, atom, min_overlap)
    u = m.active.T @ m.mol.intor_symmetric('int1e_ovlp') @ act
    h1, h2, _ = m.integrals
    h1 = u.T @ h1 @ u
    h2 = lib.einsum('pqrs,pi,qj,rk,sl->ijkl', h2, u, u, u, u)
    nelec = sum(next(iter(m.sectors.values()))['nelec'])
    if m.space == 'cas':
        raise ValueError("space='cas' drops states with two core holes; use two_shell")
    limits = []
    for block in cas_xray._limits(m.space, m.sizes, nelec).values():
        b = {core: block[0][1:], valence: block[-1][1:]}
        limits.append(b)
    blocks = _limits(shells, limits)
    corrections = {}
    for s, sec in m.sectors.items():
        if len(sec['energy']) != sum(_dimension(b, nelec, s) for b in blocks):
            raise ValueError(f'the manifold does not have all states with S={s}')
        if not np.any(sec['shift']):
            continue
        shape = [cistring.num_strings(len(u), n) for n in sec['nelec']]
        c = np.array([fci.addons.transform_ci(x.reshape(shape), sec['nelec'], u).ravel()
                      for x in sec['ci']])
        corrections[s] = []
        for b in blocks:
            sp = _space(b, nelec, s)
            z = c[:, sp.fci_address()] if sp else np.zeros((len(c), 0))
            corrections[s].append((z.T*sec['shift']) @ z)
    return fit(h1, h2, nelec, (core, valence), spins=tuple(m.sectors), limits=limits,
               fixed=fixed, corrections=corrections, dense_limit=dense_limit), act


# ---------------------------------------------------------------------------
# Extended active spaces
# ---------------------------------------------------------------------------

@dataclass
class Extended:
    """Effective Hamiltonian of one shell from an extended active space."""
    field: ShellField               # fit of the effective Hamiltonian
    bare: ShellField                # fit without the outer space
    active: np.ndarray              # internal, shell, external
    core: np.ndarray
    h1: np.ndarray                  # integrals of the extended space
    h2: np.ndarray
    ecore: float                    # with the filled internal orbitals
    hamiltonians: dict              # {S: effective matrix in the model eigenbasis}
    outer_weight: dict              # {S: |first-order outer part|^2 per model state}
    metal_overlap: np.ndarray


class _Outer:
    """H_BA and (H_BB - E)^-1 for model states of one shell and M = S.

    The orbitals are ordered internal (filled in the model space), shell,
    external (empty in the model space).
    """
    def __init__(self, h1, h2, nint, norb, nshell, ne):
        self.norb = norb
        self.ne = ne[0] + nint, ne[1] + nint
        self.h2e = fci.direct_spin1.absorb_h1e(h1, h2, norb, self.ne, .5)
        self.shape = [cistring.num_strings(norb, n) for n in self.ne]
        fill = (1 << nint) - 1
        self.addr = [cistring.strs2addr(norb, n + nint, (cistring.make_strings(
            range(nshell), n) << nint) | fill) for n in ne]
        self.diag = fci.direct_spin1.make_hdiag(h1, h2, norb, self.ne)
        self.mask = np.ones(self.shape, bool)
        self.mask[np.ix_(*self.addr)] = False
        self.mask = self.mask.ravel()

    def apply(self, c):
        return fci.direct_spin1.contract_2e(self.h2e, c.reshape(self.shape), self.norb,
                                            self.ne).ravel()

    def couple(self, c):
        """(H_AA c, H_BA c) for a model vector over (alpha, beta) strings."""
        full = np.zeros(self.shape)
        full[np.ix_(*self.addr)] = c.reshape(len(self.addr[0]), -1)
        y = self.apply(full)
        return y.reshape(self.shape)[np.ix_(*self.addr)].ravel(), y*self.mask

    def solve(self, b, energy, tol=1e-9, max_cycle=200):
        """(H_BB - energy)^-1 b by preconditioned conjugate gradients."""
        d = self.diag - energy
        if d[self.mask].min(initial=np.inf) <= 0:
            raise RuntimeError('an outer configuration lies below the model states')
        x = b/np.where(self.mask, d, 1.)
        r = b - self.mask*(self.apply(x) - energy*x)
        z = r/np.where(self.mask, d, 1.)
        p, rz = z, r @ z
        for _ in range(max_cycle):
            if np.linalg.norm(r) < tol:
                return x
            q = self.mask*(self.apply(p) - energy*p)
            pq = p @ q
            if pq <= 0:
                raise RuntimeError('an outer state lies below a model state (intruder)')
            a = rz/pq
            x, r = x + a*p, r - a*q
            z = r/np.where(self.mask, d, 1.)
            rz, old = r @ z, rz
            p = z + rz/old*p
        raise RuntimeError('the linear equations of the outer space did not converge')


def effective_hamiltonian(h1, h2, nint, nelec, s, *, method='van-vleck', nshell=5):
    """(energies, H_eff, model vectors, outer weights) of one shell for spin S.

    H_eff is given in the basis of the model eigenvectors, the columns over
    determinants with M = S. See ``esailft`` for the options.
    """
    if method not in ('van-vleck', 'partition'):
        raise ValueError("method must be 'van-vleck' or 'partition'")
    h1 = real_array(np, host(h1), 'h1')
    if h1.ndim != 2 or h1.shape[0] != h1.shape[1] or not np.allclose(h1, h1.T, atol=1e-9, rtol=0):
        raise ValueError('h1 must be a symmetric matrix')
    if not isinstance(nint, (int, np.integer)) or not 0 <= nint <= len(h1) - nshell:
        raise ValueError('internal does not fit into the extended space')
    norb, ne = len(h1), ailft._strings(nshell, nelec, s)
    h2 = ao2mo.restore(1, real_array(np, host(h2), 'h2'), norb)
    outer = _Outer(h1, h2, nint, norb, nshell, ne)
    sp = ormas._space(((nshell, 0, 2*nshell),), ne)
    t = cas_xray._spin_basis(sp, s).toarray()
    address = sp.fci_address()

    def couple(c):
        x = np.zeros(sp.ndet)
        x[address] = c
        y, z = outer.couple(x)
        return y[address], z
    ha, hb = (np.array(x) for x in zip(*(couple(c) for c in t.T)))
    e, u = np.linalg.eigh(ha @ t)
    hb = u.T @ hb
    # Keep each model eigenvalue. Averaging consecutive small gaps can
    # join distinct levels and change H_AA even for a decoupled outer space.
    van_vleck = method == 'van-vleck'
    x = np.array([outer.solve(b, y if van_vleck else e[0]) for b, y in zip(hb, e)])
    h = -hb @ x.T
    if not van_vleck:
        h -= (e - e[0])[:, None] * (x @ x.T)
    h = np.diag(e) + (h + h.T)/2
    weight = np.einsum('ij,ij->i', x, x)
    return e, h, t @ u, weight


def esailft(mf, r, mo_coeff, norb, *, internal, atom=0, spins=None, method='van-vleck',
            fixed=None, backend='cpu', min_overlap=.5):
    """One-shell AILFT from an extended active space.

    r: the one-shell result of ``ailft``. Its active orbitals define the
        shell inside the extended space.
    mo_coeff: core | extended active | virtual orbitals, for example of a
        CASSCF in the extended space.
    norb, internal: number of extended active orbitals, and how many of them
        are doubly occupied in the model space, for example 4 for 3s3p. The
        others, besides the shell, are empty in the model space.
    method: 'van-vleck', the symmetric second-order effective Hamiltonian, or
        'partition', its expansion to first order around the lowest model
        energy of each spin.
    The Hamiltonian of the outer space is not approximated.
    """
    mol = mf.mol
    _check(mf, atom, backend, None, None, None)
    if method not in ('van-vleck', 'partition'):
        raise ValueError("method must be 'van-vleck' or 'partition'")
    m = r.active.shape[1]
    nelec = mol.nelectron - 2*r.core.shape[1]
    if not 0 <= internal <= norb - m or norb == m and internal:
        raise ValueError('internal does not fit into the extended space')
    total = nelec + 2*internal
    mo, ncore = _orbitals(mol, mo_coeff, total, range(norb))
    act = mo[:, ncore:ncore + norb]
    s = mol.intor_symmetric('int1e_ovlp')
    if not np.allclose(act.T @ s @ act, np.eye(norb), atol=1e-7, rtol=0):
        raise ValueError('the active orbitals must be S-orthonormal')
    _, sv, vt = np.linalg.svd(r.active.T @ s @ act)
    if sv[-1] < min_overlap:
        raise ValueError(f'the extended space lacks the shell of r: overlap {sv[-1]:.3f}')
    shell, overlap = ailft.shell_orbitals(mol, act @ vt[:m].T, atom, m//2)
    rest = _canonical(_fock(mf, _reference_density(r, nelec)), act @ vt[m:].T)[1]
    act = np.hstack([rest[:, :internal], shell, rest[:, internal:]])
    mo[:, ncore:ncore + norb] = act
    ne = (total + total % 2)//2, total//2
    h1, h2, ecore, _ = qdpt._hamiltonian(mf, mo, ncore, norb, ne, backend,
                                         getattr(mf, 'with_df', None) is not None)
    h1, h2 = np.asarray(host(h1)), ao2mo.restore(1, np.asarray(host(h2)), norb)
    # Bare Hamiltonian of the shell in the field of the filled internal orbitals
    i, a = slice(0, internal), slice(internal, internal + m)
    f1 = (h1 + 2*np.einsum('pqii->pq', h2[:, :, i, i])
          - np.einsum('piiq->pq', h2[:, i, i]))[a, a]
    filled = 2*np.trace(h1[i, i]) + 2*np.einsum('iijj', h2[i, i, i, i]) - np.einsum(
        'ijji', h2[i, i, i, i])
    f2 = h2[a, a, a, a]
    label = _active_label(mol, s, r.core, atom, m//2)
    shells = layout(label)
    spins = _spins(shells, _limits(shells, None), nelec, spins)
    bare = fit(f1, f2, nelec, label, spins=spins, fixed=fixed)
    ham, weight, corrections = {}, {}, {}
    for x in spins:
        e, ham[x], c, weight[x] = effective_hamiltonian(
            h1, h2, internal, nelec, x, method=method, nshell=m)
        corrections[x] = [c @ (ham[x] - np.diag(e)) @ c.T]
        ham[x] -= filled*np.eye(len(e))
    return Extended(fit(f1, f2, nelec, label, spins=spins, corrections=corrections, fixed=fixed),
                    bare, act, mo[:, :ncore], h1, h2, float(ecore + filled), ham, weight, overlap)
