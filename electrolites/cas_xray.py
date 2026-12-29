"""Core-level absorption, emission and RIXS from CASCI or RASCI manifolds (H15).

Valence and core-hole states of several multiplicities share one set of
orbitals and one Hamiltonian. The occupation limits come from
``electrolites.ormas``. SOC mixing, thermal populations, core-hole widths
and the Kramers-Heisenberg map are those of the ROCIS modules.

    from electrolites import cas_xray
    m = cas_xray.states(mf, core=(2, 3, 4), valence=range(9, 14), nelec=9,
                        roots={.5: None}, mo_coeff=mc.mo_coeff)
    r = cas_xray.couple(m)
    y = cas_xray.spectrum(r, grid_ev, fwhm_ev=.5)

See docs/M4_CAS_XRAY.md for equations, tests and limits.
"""
from dataclasses import dataclass, field
from numbers import Integral, Real
from types import SimpleNamespace
import warnings

import numpy as np
from pyscf import ao2mo, fci
from pyscf.data import nist
from pyscf.fci import cistring
from scipy import sparse

from . import _cas_xray_electric as electric
from . import _cas_xray_scattering as scattering
from . import _core_levels, ops, ormas, qdpt, rocis_rixs, rocis_soc, somf
from ._population import array_module, host
from ._rocis_soc import _expand, hole_operators
from .ecd import gauge_origin
from .isc.soc import SpinState

__all__ = ['Manifold', 'states', 'couple', 'emission', 'polarized', 'rixs', 'spectrum']
polarized = electric.polarized
spectrum = electric.spectrum

_DEGENERATE = 1.e-8  # Hartree, spin-free multiplets
_BLOCKS = ('valence', 'core', 'donor')


@dataclass
class Manifold:
    """Spin-free roots in one active space ordered (core, donor, valence).

    sectors maps each spin S to energy (total, Hartree, with shifts),
    ci (roots, full-CI matrix at M = S), nelec, kind ('valence', 'core'
    or 'donor' per root), holes (core, donor hole counts per root) and
    shift. cas_residual is |(H-E)c| in the complete active space.
    """
    mol: object
    mf: object
    mo: np.ndarray          # inactive, core, donor, valence, external
    sizes: tuple            # inactive, core, donor, valence
    sectors: dict
    space: str
    backend: str
    core_level: dict
    integrals: tuple = field(repr=False, default=None)

    @property
    def norb(self):
        return sum(self.sizes[1:])

    @property
    def active(self):
        return self.mo[:, self.sizes[0]:self.sizes[0]+self.norb]


# -- configuration interaction ------------------------------------------------

def _limits(space, sizes, nelec):
    """Occupation restricted spaces as {name: ORMAS subspaces}."""
    _, nc, nd, nv = sizes
    n = nc+nd
    if space == 'cas':
        return {'all': [(n+nv, 0, 2*(n+nv))]}
    if space == 'ras':
        return {'all': [(n, 2*n-1, 2*n), (nv, 0, 2*nv)]}
    out = {}
    for name, hc, hd in (('valence', 0, 0), ('core', 1, 0), ('donor', 0, 1)):
        left = nelec-(2*n-hc-hd)
        if 0 <= left <= 2*nv and (hd == 0 or nd):
            out[name] = [(nc, 2*nc-hc, 2*nc-hc), (nd, 2*nd-hd, 2*nd-hd), (nv, left, left)]
    return out


def _spin_basis(sp, s):
    """Orthonormal S eigenvectors at M = S as a sparse matrix (ndet, ncsf).

    S^2 couples only determinants with the same doubly and singly
    occupied orbitals. One probe vector per position in these groups
    therefore gives all of its blocks.
    """
    sa, sb = sp.strs(np.arange(sp.ndet))
    _, group, count = np.unique(np.stack([sa & sb, sa ^ sb]), axis=1,
                                return_inverse=True, return_counts=True)
    order = np.argsort(np.ravel(group), kind='stable')
    first = np.r_[0, np.cumsum(count)[:-1]]
    rows, cols, vals, n = [], [], [], 0
    blocks = {c: np.empty((int(np.sum(count == c)), c, c)) for c in np.unique(count)}
    for k in range(count.max()):
        x = np.zeros(sp.ndet)
        x[order[first[count > k]+k]] = 1.
        y = ormas.contract_ss(sp, x)[order]
        for c in blocks:
            if c > k:
                blocks[c][:, :, k] = y[first[count == c][:, None]+np.arange(c)]
    for c, b in blocks.items():
        w, u = np.linalg.eigh(b)
        det = order[first[count == c][:, None]+np.arange(c)]
        g, k = np.nonzero(abs(w-s*(s+1)) < 1.e-6)
        rows.append(det[g].ravel())
        vals.append(u[g, :, k].ravel())
        cols.append(np.repeat(np.arange(n, n+len(g)), c))
        n += len(g)
    return sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                             shape=(sp.ndet, n))


def _dense(sp, s, h1, eri, solver, xp):
    """All spin-adapted eigenpairs of the active Hamiltonian."""
    basis = _spin_basis(sp, s)
    if basis.shape[1] == 0:
        return np.empty(0), np.empty((sp.ndet, 0))
    h = ormas._dense(h1, eri, *sp.strs(np.arange(sp.ndet)), sp.norb)
    h[np.diag_indices(sp.ndet)] = solver.make_hdiag(h1, eri, sp.norb, sp.nelec)
    h = basis.T @ (basis.T @ h).T
    e, u = xp.linalg.eigh(xp.asarray(.5*(h+h.T)))
    return host(e), basis @ host(u)


def _davidson(sp, s, h1, eri, solver, count, conv_tol):
    solver.nroots, solver.conv_tol, solver.max_cycle = count, conv_tol, 200
    solver.conv_tol_residual = min(1.e-8, np.sqrt(conv_tol))
    solver.max_space = max(40, min(128, sp.ndet))
    solver = fci.addons.fix_spin_(solver, shift=1., ss=s*(s+1))
    e, c = solver.kernel(h1, eri, sp.norb, sp.nelec)
    e, c = np.atleast_1d(e), np.reshape(c, (count, -1))
    ss = np.array([x @ ormas.contract_ss(sp, x) for x in c])
    if not np.all(solver.converged) or abs(ss-s*(s+1)).max() > 1.e-7:
        raise RuntimeError(f'the CI did not converge {count} roots with S={s}')
    return e, c.T


def _hole_counts(sp, sizes, c):
    """Expected core and donor holes of each root (columns of c)."""
    sa, sb = sp.strs(np.arange(sp.ndet))
    out = []
    for start, n in ((0, sizes[1]), (sizes[1], sizes[2])):
        mask = np.int64(((1 << n)-1) << start)
        holes = 2*n-ormas._popcount(sa & mask)-ormas._popcount(sb & mask)
        out.append(holes @ (c*c))
    return np.array(out)


def _cut(e, count, label):
    """Number of roots to keep, without splitting a multiplet."""
    if count is None:
        return len(e)
    if count > len(e):
        raise ValueError(f'only {len(e)} {label} roots exist')
    if 0 < count < len(e) and e[count]-e[count-1] < _DEGENERATE:
        end = count
        while end < len(e) and e[end]-e[end-1] < _DEGENERATE:
            end += 1
        raise ValueError(f'{count} {label} roots split a degenerate level, use {end}')
    return count


def _counts(spec):
    """Requested numbers of valence, core and donor roots (None for all)."""
    if spec is None or isinstance(spec, Integral):
        spec = (spec,)*3
    spec = tuple(spec)
    if len(spec) == 2:
        spec += (None,)
    if (len(spec) != 3 or isinstance(spec[0], bool) or
            any(x is not None and (not isinstance(x, Integral) or x < 0) for x in spec)):
        raise ValueError('roots must map S to None, a count or (valence, core[, donor]) counts')
    return dict(zip(_BLOCKS, spec))


def _solve_spin(s, nelec, spec, spaces, sizes, h1, eri, xp, dense_limit, conv_tol):
    ne = int(round(nelec/2+s)), int(round(nelec/2-s))
    norb = sum(sizes[1:])
    counts = _counts(spec)
    parts = []
    for name, limits in spaces.items():
        solver = ormas.ORMASSolver(limits)
        try:
            sp = solver.space(norb, ne)
        except ValueError:      # no determinant has this spin
            continue
        if sp.ndet <= dense_limit:
            e, c = _dense(sp, s, h1, eri, solver, xp)
        elif name == 'all' or counts[name] is None:
            raise ValueError(f"{sp.ndet} determinants exceed dense_limit; use space='cvs' "
                             'with explicit root numbers or raise dense_limit')
        elif counts[name] == 0:
            continue
        else:
            e, c = _davidson(sp, s, h1, eri, solver, counts[name], conv_tol)
        if not len(e):
            continue
        holes = _hole_counts(sp, sizes, c)
        number = np.rint(holes).astype(int)
        if abs(holes-number).max() > .4:
            raise ValueError('roots without a definite number of core holes')
        for kind, pattern in (('valence', (0, 0)), ('core', (1, 0)), ('donor', (0, 1))):
            if name not in ('all', kind):
                continue
            idx = np.flatnonzero((number.T == pattern).all(axis=1))
            idx = idx[:_cut(e[idx], counts[kind], f'{kind} S={s}')]
            if len(idx):
                full = np.zeros((len(idx), cistring.num_strings(norb, ne[0])
                                 * cistring.num_strings(norb, ne[1])))
                full[:, sp.fci_address()] = c[:, idx].T
                parts.append((e[idx], full, [kind]*len(idx), holes[:, idx]))
    if not parts:
        raise ValueError(f'no states with S={s} in this space')
    found = np.concatenate([p[2] for p in parts])
    for kind, count in counts.items():
        if count and not np.any(found == kind) and (kind != 'donor' or sizes[2]):
            raise ValueError(f'no {kind} roots with S={s} exist')
    e, c, kind, holes = zip(*parts)
    return dict(energy=np.concatenate(e), ci=np.concatenate(c), nelec=ne,
                kind=np.concatenate(kind), holes=np.concatenate(holes, axis=1))


def _residual(sector, h1, eri, norb):
    """|(H-E)c| with H in the complete active space."""
    solver = fci.direct_spin1.FCI()
    h2 = solver.absorb_h1e(h1, eri, norb, sector['nelec'], .5)
    shape = [cistring.num_strings(norb, n) for n in sector['nelec']]
    return np.array([np.linalg.norm(
        solver.contract_2e(h2, c.reshape(shape), norb, sector['nelec']).ravel()-e*c)
        for e, c in zip(sector['energy'], sector['ci'])])


def _group_mean(e, x):
    """Average x over groups of degenerate energies."""
    order = np.argsort(e, kind='stable')
    cut = np.r_[0, 1+np.flatnonzero(np.diff(e[order]) > _DEGENERATE), len(e)]
    out = np.empty(len(x))
    for a, b in zip(cut, cut[1:]):
        out[order[a:b]] = np.mean(x[order[a:b]])
    return out


def _indices(values, nmo, name):
    a = np.atleast_1d(np.asarray(list(values) if not np.isscalar(values) else values))
    if a.size == 0 and name == 'donor':
        return []
    if (a.ndim != 1 or a.dtype.kind not in 'iu' or a.size == 0 or a.min() < 0
            or a.max() >= nmo or len(set(a.tolist())) != a.size):
        raise ValueError(f'{name} must be distinct zero-based orbital indices')
    return a.tolist()


def states(mf, core, valence, nelec, roots, *, donor=(), ionized=False, space='cvs',
           mo_coeff=None, pt2=None, pt2_single_cutoff=None, average_shifts=True,
           backend='cpu', density_fit=None, dense_limit=6000, conv_tol=1.e-11):
    """Solve for valence and core-hole states in common real orbitals.

    core, donor and valence are zero-based columns of mo_coeff (default:
    the SCF orbitals). core holds the orbitals of the absorption or
    ionization edge, donor optional second core orbitals that fill the
    hole (2p or 3p for a 1s hole). nelec counts electrons in the valence
    orbitals when core and donor are full, for the electron number of
    mf.mol. ionized=True removes one electron. The remaining electrons
    fill the lowest other columns.

    roots maps each spin S to None (all states), or to the numbers of
    (valence, core-hole[, donor-hole]) states, lowest first.
    space='cvs' solves each hole class separately (core-valence
    separation), 'ras' couples all determinants with at most one hole
    in core and donor together, 'cas' uses the complete active space and
    drops states with two or more holes. Up to dense_limit determinants
    all roots come from a dense spin-adapted diagonalization. Larger
    'cvs' blocks use the ORMAS solver and need explicit numbers.

    pt2='sc-nevpt2' adds diagonal state-specific all-electron SC-NEVPT2
    shifts, by default averaged over degenerate spin-free levels. It
    assumes eigenstates of the complete active space. Use space='cas',
    or check cas_residual. Small denominators can spoil the shifts of
    core-hole states, whose perturbers include lower (Auger) states.
    """
    mol = mf.mol
    if not getattr(mf, 'converged', True) and mo_coeff is None:
        raise ValueError('converge the reference or provide mo_coeff')
    if getattr(mf, 'with_x2c', None) is not None:
        raise NotImplementedError('X2C property picture change is not implemented')
    if space not in ('cvs', 'ras', 'cas'):
        raise ValueError("space must be 'cvs', 'ras' or 'cas'")
    if backend not in ('cpu', 'gpu'):
        raise ValueError("backend must be 'cpu' or 'gpu'")
    if pt2 not in (None, 'sc-nevpt2'):
        raise ValueError("pt2 must be None or 'sc-nevpt2'")
    if density_fit is None:
        density_fit = getattr(mf, 'with_df', None) is not None
    if pt2 and density_fit:
        raise NotImplementedError('SC-NEVPT2 requires density_fit=False')
    mo = host(mf.mo_coeff if mo_coeff is None else mo_coeff)
    if mo.ndim != 2 or np.iscomplexobj(mo) or mo.shape[0] != mol.nao:
        raise ValueError('provide one common real spatial MO matrix')
    ovlp = mol.intor_symmetric('int1e_ovlp')
    if abs(mo.T @ ovlp @ mo-np.eye(mo.shape[1])).max() > 1.e-7:
        raise ValueError('orbitals must be S-orthonormal')
    core, donor, valence = (_indices(x, mo.shape[1], k) for x, k in
                            ((core, 'core'), (donor, 'donor'), (valence, 'valence')))
    act = core+donor+valence
    if len(set(act)) != len(act):
        raise ValueError('core, donor and valence orbitals must not overlap')
    if (not isinstance(nelec, Integral) or not 0 <= nelec <= 2*len(valence)
            or (nelec == 2*len(valence) and not ionized)):
        raise ValueError('nelec must leave room in the valence orbitals')
    if ionized and nelec == 0:
        raise ValueError('an ionized manifold needs valence electrons')
    left = mol.nelectron-nelec-2*(len(core)+len(donor))
    if left < 0 or left % 2:
        raise ValueError('the inactive orbitals cannot be doubly occupied')
    rest = [i for i in range(mo.shape[1]) if i not in act]
    inactive, external = rest[:left//2], rest[left//2:]
    if len(inactive) != left//2:
        raise ValueError('not enough inactive orbitals')
    sizes = len(inactive), len(core), len(donor), len(valence)
    try:
        shell = _shell(mol, mo, inactive, core)
    except ValueError as err:
        shell = dict(error=str(err))
    mo = mo[:, inactive+act+external]
    total = 2*(len(core)+len(donor))+nelec-bool(ionized)
    if not isinstance(roots, dict) or not roots:
        raise ValueError('roots must map spins S to root numbers')
    for s in roots:
        if (not isinstance(s, Real) or isinstance(s, bool) or s < 0 or (total-2*s) % 2
                or total/2+s > len(act) or total/2-s < 0):
            raise ValueError(f'impossible spin S={s} for {total} active electrons')
    ne = (total+total % 2)//2, (total-total % 2)//2
    h1, h2, ecore, _ = qdpt._hamiltonian(mf, mo, len(inactive), len(act), ne, backend,
                                         density_fit)
    h1, eri = host(h1), ao2mo.restore(1, host(h2), len(act))
    if backend == 'gpu':
        import cupy as xp
    else:
        xp = np
    spaces = _limits(space, sizes, total)
    sectors = {}
    for s in sorted((float(x) for x in roots), reverse=True):
        spec = next(v for k, v in roots.items() if float(k) == s)
        sec = _solve_spin(s, total, spec, spaces, sizes, h1, eri, xp, dense_limit, conv_tol)
        sec['cas_residual'] = _residual(sec, h1, eri, len(act))
        sec['ci_energy'] = sec['energy']+float(ecore)
        sec['shift'] = np.zeros(len(sec['energy']))
        if pt2:
            sts = [SpinState(s, c, sec['nelec'], len(act), float(e))
                   for c, e in zip(sec['ci'], sec['ci_energy'])]
            sec['shift'] = qdpt._sc_nevpt2(mf, mo, sts, backend, pt2_single_cutoff)
            if max(sec['shift']) > 0:
                warnings.warn(f'positive SC-NEVPT2 shifts for S={s}: intruder perturbers')
            if average_shifts:
                sec['shift'] = _group_mean(sec['ci_energy'], sec['shift'])
        sec['energy'] = sec['ci_energy']+sec['shift']
        sectors[s] = sec
    return Manifold(mol, mf, mo, sizes, sectors, space, backend, shell, (h1, eri, float(ecore)))


def _shell(mol, mo, inactive, core):
    """Element and level names of the core orbitals from a compact window."""
    below = [i for i in inactive if i < min(core)]
    c = mo[:, below+core]
    ref = SimpleNamespace(mol=mol, mo_coeff=c, mo_occ=np.full(c.shape[1], 2))
    return _core_levels.identify(ref, len(below), c.shape[1]-1)


# -- state interaction --------------------------------------------------------

def _removed(xp, c, norb, nelec, spin):
    """<K| a_p |I> as an array (p, I, K) for all roots I of one sector."""
    na, nb = (cistring.num_strings(norb, n) for n in nelec)
    n = nelec[spin]
    table = cistring.gen_des_str_index(range(norb), n)      # (string, removed, 4)
    k = np.broadcast_to(np.arange(len(table))[:, None], table.shape[:2]).ravel()
    p, new, sign = table[:, :, 1].ravel(), table[:, :, 2].ravel(), table[:, :, 3].ravel()
    if spin and nelec[0] % 2:
        sign = -sign
    nk = cistring.num_strings(norb, n-1)
    c = xp.asarray(c).reshape(-1, na, nb)
    c = c if spin == 0 else c.transpose(0, 2, 1)
    out = xp.zeros((norb, nk, len(c), c.shape[2]))
    out[p, new] = c.transpose(1, 0, 2)[k]*xp.asarray(sign, dtype=float)[:, None, None]
    # Keep one order of the remaining (alpha, beta) strings.
    axes = (0, 2, 1, 3) if spin == 0 else (0, 2, 3, 1)
    return out.transpose(axes).reshape(norb, len(c), -1)


def _contract(xp, o, left, right):
    """sum_pq o[k,p,q] <I|p^+ q|J> from the removed-electron vectors."""
    out = xp.zeros((len(o), left.shape[1], right.shape[1]))
    for p in range(len(left)):
        use = np.flatnonzero(host(abs(o[:, p]).max(axis=0)))
        if len(use):
            x = xp.tensordot(o[:, p, use], right[use], axes=1)
            out += left[p] @ x.transpose(0, 2, 1)
    return out


def _sector_vectors(xp, m):
    """Sectors with their vectors after removal of one alpha or beta electron."""
    out = {}
    for s, sec in m.sectors.items():
        size = sum(cistring.num_strings(m.norb, sec['nelec'][0]-(i == 0))
                   * cistring.num_strings(m.norb, sec['nelec'][1]-(i == 1))
                   for i in (0, 1) if sec['nelec'][i])
        need = size*m.norb*len(sec['energy'])*8.e-6
        if need > m.mol.max_memory:
            raise MemoryError(f'the transition densities need {need:.0f} MB')
        d = [_removed(xp, sec['ci'], m.norb, sec['nelec'], i) if sec['nelec'][i] else None
             for i in (0, 1)]
        out[s] = dict(spin=s, energy=sec['energy'], removed=d)
    return out


def _operators(filled):
    """Operator builder with the signature of _rocis_soc.operators.

    Dipoles are electronic and relative to filled core and donor
    orbitals with an empty valence space.
    """
    def build(sectors, z, r):
        xp = array_module(z)
        labels, slices, offset = [], {}, 0
        for s, sec in sectors.items():
            start, n = len(labels), len(sec['energy'])
            labels.extend((offset+i, s, m) for i in range(n) for m in np.arange(s, -s-.5, -1.))
            offset += n
            slices[s] = slice(start, len(labels))
        size = len(labels)
        soc, dip = xp.zeros((size, size), dtype=complex), xp.zeros((3, size, size))
        base = 2*xp.trace(r[:, :filled, :filled], axis1=1, axis2=2)
        for s, sec in sectors.items():
            a, n = slices[s], len(sec['energy'])
            parts = [None if d is None else (_contract(xp, r, d, d), _contract(xp, z, d, d))
                     for d in sec['removed']]
            moment = sum(p[0] for p in parts if p is not None)
            moment = base[:, None, None]*xp.eye(n)-.5*(moment+moment.transpose(0, 2, 1))
            identity = xp.eye(int(2*s+1))
            for k in range(3):
                dip[k, a, a] = xp.kron(moment[k], identity)
            if s:
                xyz = sum(sign*p[1] for sign, p in zip((1, -1), parts) if p is not None)
                xyz = .5*(xyz-xyz.transpose(0, 2, 1))
                soc[a, a] = _expand(xyz, 1j*qdpt._spin(s)/(2*s))
            if s-1 in sectors:
                b, low = slices[s-1], sectors[s-1]
                xyz = _contract(xp, z, sec['removed'][0], low['removed'][1])
                tensor = np.array([qdpt._cross_spin(s-1, axis) for axis in np.eye(3)])
                soc[a, b] = _expand(xyz, tensor)
                soc[b, a] = soc[a, b].conj().T
        return tuple(labels), soc, dip
    return build


def _density(m, vectors, density):
    """AO density of the SOC mean field."""
    if not isinstance(density, str):
        dm = somf.total_density(m.mol, density)
        ovlp = m.mol.intor_symmetric('int1e_ovlp')
        if not np.isfinite(dm).all() or abs(np.sum(dm*ovlp)-m.mol.nelectron) > 1.01:
            raise ValueError('wrong electron count in the SOC density')
        return dm
    if density == 'scf':
        return somf.total_density(m.mol, host(m.mf.make_rdm1()))
    if density not in ('valence', 'all'):
        raise ValueError("density must be 'valence', 'all', 'scf' or a real AO density")
    rdm, blocks = np.zeros((m.norb, m.norb)), 0
    for s, sec in m.sectors.items():
        use = np.flatnonzero((sec['kind'] == 'valence') | (density == 'all'))
        if not len(use):
            continue
        blocks += 1
        for d in vectors[s]['removed']:
            if d is not None:
                x = host(d[:, use]).reshape(m.norb, -1)
                rdm += x @ x.T/len(use)
    if not blocks:
        raise ValueError("no valence states, choose density='all' or 'scf'")
    inactive = m.mo[:, :m.sizes[0]]
    return 2*inactive @ inactive.T+m.active @ (rdm/blocks) @ m.active.T


def _ground_levels(m):
    """Mixed levels that belong to the lowest spin-free energy."""
    low = min(sec['energy'].min() for sec in m.sectors.values())
    return sum(int(2*s+1)*int(np.sum(sec['energy']-low < _DEGENERATE))
               for s, sec in m.sectors.items())


def _scalar_moments(xp, sectors, u, operators, odd):
    """Electronic spin scalars in the mixed basis, with the electron charge.

    A spin scalar only couples equal S,M. Apply the two sets of SOC
    coefficients blockwise to avoid expanding every operator in S,M.
    Gradients (odd) are anti-Hermitian before the factor -i.
    """
    n = len(u)
    op = xp.asarray(operators)
    out = xp.zeros((len(op), n, n), dtype=complex)
    offset = 0
    for s, sec in sectors.items():
        block = sum(_contract(xp, op, d, d) for d in sec['removed'] if d is not None)
        block = -.5*(block + (-1 if odd else 1)*block.transpose(0, 2, 1))
        mult = int(2*s+1)
        stop = offset+mult*len(sec['energy'])
        for j in range(mult):
            c = u[offset+j:stop:mult]
            out += c.conj().T @ (block @ c)
        offset = stop
    if not xp.isfinite(out).all():
        raise FloatingPointError('nonfinite mixed-state transition moments')
    return host(out)


def couple(m, *, soc_scale=1., method='exact', somf_device='auto',
           auxbasis='def2-universal-jfit', density='valence', temperature=10., initial=None,
           origin='charge', quadrupole=False, velocity=False):
    """Mix the states of a Manifold by SOC and return the absorption lines.

    The SOC operator is the SOMF one of rocis_soc (method 'exact',
    'ri1x' or '1e'). density selects its mean field: the average of the
    valence states ('valence') or of all states ('all'), with equal
    weights for each spin and for each root of a spin, the SCF density,
    or an AO matrix. The initial lowest mixed levels are populated at
    temperature (kelvin). By default these are as many levels as the
    lowest spin-free energy has. The lines go to all higher levels, so
    that valence transitions are included. The dictionary has the keys
    of rocis_soc.analyze and works with group_lines, spectrum, emission
    and rixs. core_hole and, for a second shell, donor_hole give the
    mean hole counts per mixed level. l2_hole and l3_hole count p-shell
    holes in j=1/2 and 3/2 spinors. Dipoles contain all electrons and nuclei.

    quadrupole=True includes Cartesian electric quadrupoles at the
    specified origin ('charge', 'mass', 'edge' for a localized core or
    a point in bohr). velocity=True adds gradient forms of the requested
    one-photon electric moments. The default f_length remains E1.
    f_quadrupole_length and f_electric_length are E2 and E1+E2, both
    population weighted. These truncated intensities can depend on origin.
    """
    for name, flag in (('quadrupole', quadrupole), ('velocity', velocity)):
        if not isinstance(flag, (bool, np.bool_)):
            raise ValueError(f'{name} must be a boolean')
    for key, value in (('soc_scale', soc_scale), ('temperature', temperature)):
        if (not isinstance(value, Real) or isinstance(value, bool)
                or not np.isfinite(value) or value < 0):
            raise ValueError(f'{key} must be finite and nonnegative')
    if method not in somf.PRESETS:
        raise ValueError("method must be 'exact', 'ri1x' or '1e'")
    if m.backend == 'gpu':
        import cupy as xp
    else:
        xp = np
    if isinstance(origin, str) and origin == 'edge':
        atoms = m.core_level.get('atoms', ())
        if len(atoms) != 1:
            raise ValueError("origin='edge' requires one identified absorbing atom")
        origin = m.mol.atom_coord(atoms[0])
    if origin is not None and not isinstance(origin, str) and np.iscomplexobj(origin):
        raise ValueError('origin must be real')
    point = gauge_origin(m.mol, origin)
    if not np.isfinite(point).all():
        raise ValueError('origin must be finite')
    vectors = _sector_vectors(xp, m)
    c = m.active
    z = np.zeros((3, m.norb, m.norb))
    if soc_scale:
        z = c.T @ somf.somf_integrals(m.mol, _density(m, vectors, density), method, auxbasis,
                                      device=somf.resolve_device(m.mol, somf_device)) @ c
        z = .5*(z-z.transpose(0, 2, 1))
    with m.mol.with_common_orig(point):
        r = m.mol.intor_symmetric('int1e_r', comp=3)
    zx, rx = xp.asarray(z), xp.asarray(c.T @ r @ c)
    nc, nd = m.sizes[1:3]
    build = _operators(nc+nd)
    roots = np.concatenate([sec['energy'] for sec in m.sectors.values()])
    result = rocis_soc._diagonalize(*build(vectors, soc_scale*zx, rx), roots)
    # Constant part: nuclei, inactive electrons and the filled core and donors.
    closed = m.mo[:, :m.sizes[0]+nc+nd]
    fixed = m.mol.atom_charges() @ (m.mol.atom_coords()-point)
    fixed -= 2*np.einsum('xij,ik,jk->x', r, closed, closed)
    result['dipoles'] = result['dipoles']+fixed[:, None, None]*np.eye(len(result['energies']))
    v = result['vectors']
    number = xp.zeros_like(rx)
    number[0, :nc, :nc] = xp.eye(nc)
    # Carry both number operators through the one-body contraction. This
    # keeps off-diagonal transition densities when hole classes mix.
    if nd:
        number[1, nc:nc+nd, nc:nc+nd] = xp.eye(nd)
    holes = build(vectors, xp.zeros_like(zx), number)[2]
    result['core_number'] = host(holes[0])
    result['core_hole'] = np.sum(v.conj()*(result['core_number'] @ v), axis=0).real
    if nd:
        result['donor_number'] = host(holes[1])
        result['donor_hole'] = np.sum(v.conj()*(result['donor_number'] @ v), axis=0).real
    shell = m.core_level
    if 'error' not in shell:
        holes, w = hole_operators(vectors, zx, nc, shell['l'], spinors=soc_scale != 0,
                                  operators=_operators(nc))
        holes = host(holes)
        level = np.einsum('ij,kij->kj', v.conj(), holes @ v).real
        if shell['l']:
            level[1] -= level[0]
            result.update(l2_hole=level[0], l3_hole=level[1])
        result.update(hole_operators=holes, level_holes=level, core_spinor_energy=w)
    if initial is None:
        initial = _ground_levels(m)
    if not isinstance(initial, Integral) or isinstance(initial, bool) or initial < 1:
        raise ValueError('initial must be a positive integer')
    rocis_soc._sticks(result, int(initial), temperature)
    result.update(core_level=shell, backend=m.backend, method=method, soc_scale=soc_scale,
                  origin=point, z_active=z, space=m.space,
                  total_energies=result['ground_shift']+result['energies'],
                  kind=np.concatenate([sec['kind'] for sec in m.sectors.values()]))
    if quadrupole or velocity:
        u = xp.asarray(v)

        def mix(op, odd):
            return _scalar_moments(xp, vectors, u, c.T @ op @ c, odd)

        electric.operators(result, m, mix, quadrupole, velocity)
        i = result['initial']
        electric.lines(result, result, i, result['final'], result['populations'][i])
    return result


# -- emission and scattering --------------------------------------------------

def _check_assignment(result, shell):
    """Reject a threshold that can split a degenerate multiplet after rotation."""
    projected = result[shell+'_number'] @ result['vectors']
    for first, size in zip(*rocis_rixs._groups(result['energies'])):
        sl = slice(first, first+size)
        if size == 1:
            w = result[shell+'_hole'][sl]
        else:
            v = result['vectors'][:, sl]
            w = np.linalg.eigvalsh(v.conj().T @ projected[:, sl])
        if w[0] <= .5+1.e-10 and w[-1] >= .5-1.e-10:
            raise ValueError(f'ambiguous {shell} hole in a mixed level')


def emission(result, populations='equal', *, temperature=None, final='all'):
    """Spontaneous emission lines from the core-hole levels of couple.

    Use an ionized manifold for ordinary XES. Each core-hole level emits
    to lower levels without a core hole. final='donor' restricts these
    to levels with more than half a hole in the donor shell. populations
    is 'equal' over the core-hole levels, 'lowest' over just the lowest
    core-hole level and its degenerate partners (within 1e-8 Hartree),
    'thermal' with a temperature in kelvin, or one nonnegative weight
    per core-hole level. Weights are normalized to
    one. f_length is the population-weighted emission oscillator
    strength (positive) and rate the Einstein coefficient in atomic
    units, 2 alpha^3 E^2 f. The keys initial, final, energy_ev and
    f_length work with spectrum. Optional quadrupoles and velocities
    propagate from couple. With quadrupoles, rate_quadrupole and
    rate_electric give the E2 and E1+E2 rates in length form.
    """
    e, holes = result['energies'], result['core_hole']
    v, f = np.flatnonzero(holes > .5), np.flatnonzero(holes < .5)
    if not len(v) or not len(f):
        raise ValueError('need levels with and without a core hole')
    if final == 'donor':
        if 'donor_hole' not in result:
            raise ValueError("final='donor' requires donor orbitals in states")
        _check_assignment(result, 'donor')
        f = f[result['donor_hole'][f] > .5]
        if not len(f):
            raise ValueError('no donor-hole final levels')
    elif final != 'all':
        raise ValueError("final must be 'all' or 'donor'")
    if final == 'donor' or (isinstance(populations, str) and populations == 'lowest'):
        _check_assignment(result, 'core')
    if isinstance(populations, str):
        if populations in ('equal', 'lowest') and temperature is None:
            if populations == 'lowest':
                v = v[e[v]-e[v[0]] < _DEGENERATE]
            p = np.ones(len(v))
        elif (populations == 'thermal' and isinstance(temperature, Real)
              and not isinstance(temperature, bool) and np.isfinite(temperature)
              and temperature > 0):
            p = np.exp(-(e[v]-e[v[0]])*nist.HARTREE2J/(nist.BOLTZMANN*temperature))
        else:
            raise ValueError("populations must be 'equal', 'lowest', 'thermal' with a positive "
                             'temperature, or an array')
    else:
        if temperature is not None or np.iscomplexobj(populations):
            raise ValueError('give real populations without a temperature')
        p = np.asarray(populations, dtype=float)
        if (p.shape != v.shape or not np.isfinite(p).all() or p.min() < 0 or p.max() <= 0):
            raise ValueError(f'give {len(v)} nonnegative populations')
        p = p/p.max()
    p = p/p.sum()
    gap = e[v][:, None]-e[f]
    i, j = np.nonzero(gap > 0)
    if not len(i):
        raise ValueError('no selected emission with positive photon energy')
    gap = gap[i, j]
    dipole = result['dipoles'][:, f[j], v[i]].T
    strength = 2./3*gap*(abs(dipole)**2).sum(axis=1)
    weighted = strength*p[i]
    out = dict(initial=v[i], final=f[j], populations=p, levels=v, energy=gap,
               energy_ev=gap*ops.HARTREE2EV, dipole=dipole, f_unweighted=strength,
               f_length=weighted, rate=2*nist.ALPHA**3*gap**2*weighted)
    if 'quadrupoles' in result or 'velocities' in result:
        electric.lines(out, result, f[j], v[i], p[i])
    return out


def rixs(result, incident_ev, loss_ev=None, *, operators='E1', directions=None,
         powder=False, **options):
    """Resonant Kramers-Heisenberg map from couple, see rocis_rixs.spectrum.

    Intermediate levels have more than half a core hole. The final levels
    are the valence and donor-hole levels above the initial ones, and the
    initial ones with elastic=True. Core-hole widths, polarization, the
    emission axis and mix_widths follow rocis_rixs. operators specifies
    'E1', 'E2' or 'E1+E2' on both legs or a pair (incoming, outgoing).
    Quadrupole scattering uses length moments from quadrupole=True
    and the photon frequencies on the grid.

    The default integrates over outgoing angles and averages the sample
    orientation. For angle-resolved scattering give directions=(n_in,
    n_out) and optionally polarization=(e_in, e_out), a transverse unit
    vector (possibly complex) or None on each leg. None averages the
    incident modes and sums the outgoing modes. powder=True rotates the
    sample uniformly at those fixed laboratory beam settings.
    """
    if 'intermediate' not in result:
        projected = result['core_number'] @ result['vectors']
        elastic = options.get('elastic', False)
        if isinstance(elastic, (bool, np.bool_)) and elastic:
            # A closed-shell edge can have only elastic final channels.
            # Classify all levels first so the same degeneracy checks apply.
            all_levels = dict(result, populations=())
            rocis_rixs._classify(all_levels, projected, tol=.5)
            n = len(result['populations'])
            if all_levels['intermediate'][0] < n:
                raise ValueError('initial manifold contains a core excitation')
            result = dict(result, intermediate=all_levels['intermediate'],
                          inelastic=all_levels['inelastic'][n:])
        else:
            rocis_rixs._classify(result, projected, tol=.5)
    if (directions is None and isinstance(powder, (bool, np.bool_)) and not powder
            and scattering._ranks(operators) == ((0,), (0,))):
        return rocis_rixs.spectrum(result, incident_ev, loss_ev, **options)
    return scattering.spectrum(result, incident_ev, loss_ev, operators=operators,
                               directions=directions, powder=powder, **options)
