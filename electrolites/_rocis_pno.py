"""Common core-pair virtuals for high-spin ROCIS (J. Phys. Chem. A 122, 1215)."""
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np

from ._population import array_module, host
from ._rocis_space import donor_windows
from .rohf_cis import _window


@dataclass(frozen=True)
class CorePNO:
    """Choose closed spatial MOs or absorber atoms, both indexed from zero.

    Use core for explicit orbital indices, atoms for Li-Kr absorbers.
    localize=True projects MINAO cores into the entire molecular core
    space for density construction only. It leaves CI donors unchanged.
    include_virtual adds the span of specified input virtual MOs after
    thresholding. Check higher roots against the uncompressed spectrum.
    cutoff applies to the mean density. scale=2 reproduces the ORCA 7
    occupation convention. The paper gives scale=1000. For ROKS the
    default uses HF virtual energies on KS orbitals. virtual_fock='reference'
    instead keeps the KS convention for both denominators and rotations.
    project_dft=True restricts the original DFT/ROCIS Hamiltonian to the
    selected space. The default rebuilds it on the rotated virtuals.
    """
    core: tuple | None = None
    atoms: tuple | None = None
    cutoff: float = 1.e-11
    scale: float = 2.
    virtual_fock: str = 'hf'
    localize: bool = False
    include_virtual: tuple = ()
    project_dft: bool = False

    def __post_init__(self):
        if (self.core is None) == (self.atoms is None):
            raise ValueError('specify exactly one of core or atoms')
        if not isinstance(self.localize, bool) or (self.localize and self.atoms is None):
            raise ValueError('localize requires a boolean and atom selection')
        key = 'core' if self.atoms is None else 'atoms'
        for name in (key, 'include_virtual'):
            idx = getattr(self, name)
            if (not isinstance(idx, (tuple, list, range, np.ndarray)) or np.ndim(idx) != 1
                    or (name == key and not len(idx)) or len(set(idx)) != len(idx)
                    or any(not isinstance(i, Integral) or isinstance(i, bool) or i < 0 for i in idx)):
                raise ValueError(f'{name} requires distinct nonnegative integer indices')
            object.__setattr__(self, name, tuple(map(int, idx)))
        for name in ('cutoff', 'scale'):
            value = getattr(self, name)
            if (not isinstance(value, Real) or isinstance(value, bool) or not np.isfinite(value)
                    or value < 0 or (name == 'scale' and not value)):
                raise ValueError('require finite cutoff >= 0 and scale > 0')
        if self.virtual_fock not in ('hf', 'reference'):
            raise ValueError("virtual_fock must be 'hf' or 'reference'")
        if not isinstance(self.project_dft, (bool, np.bool_)):
            raise ValueError('project_dft must be boolean')


def _atomic_core(mol, c, occ, atoms, localize):
    """Match occupied MOs to the inner s,p shells of each absorber.

    Match each centre separately or project all inner shells jointly
    and symmetrically orthogonalize in the identified core subspace.
    """
    from pyscf import gto
    closed = np.flatnonzero(occ == 2)
    coeff = host(c[:, closed])
    if any(i >= mol.natm for i in atoms):
        raise ValueError('absorber index outside molecule')
    found, blocks, centres = [], [], []
    for i in (range(mol.natm) if localize else atoms):
        z = mol.atom_charge(i)
        if z < 3 and i not in atoms:
            continue
        if not 3 <= z <= 36:
            raise NotImplementedError('automatic PNO cores cover Li through Kr, use explicit core MOs')
        shells = 1 if z <= 10 else 2 if z <= 18 else 3
        atom = gto.M(atom=[(mol.atom_pure_symbol(i), mol.atom_coord(i))], charge=int(z),
                     basis='minao', unit='Bohr', verbose=0)
        idx = [j for j, (_, _, nl, _) in enumerate(atom.ao_labels(fmt=False))
               if nl[-1] in 'sp' and int(nl[:-1]) <= shells]
        metric = atom.intor_symmetric('int1e_ovlp')[np.ix_(idx, idx)]
        cross = gto.intor_cross('int1e_ovlp', atom, mol)[idx] @ coeff
        a = np.linalg.solve(np.linalg.cholesky(metric), cross)
        if len(idx) != 4*shells-3:
            raise ValueError('unexpected MINAO inner shells')
        if localize:
            blocks.append(a)
            centres.extend([i]*len(idx))
            continue
        mask = (a*a).sum(axis=0) > .5
        if (mask.sum() != len(idx)
                or np.linalg.eigvalsh(a[:, mask].T @ a[:, mask])[0] <= .5):
            raise ValueError(f'ambiguous PNO core on atom {i}, use localize=True or explicit core')
        found.extend(closed[mask].tolist())
    if localize:
        a = np.vstack(blocks)
        mask = (a*a).sum(axis=0) > .5
        if mask.sum() != len(a):
            raise ValueError('ambiguous molecular PNO core space')
        u, s, vt = np.linalg.svd(a[:, mask], full_matrices=False)
        if s[-1]**2 <= .5:
            raise ValueError('poor projection onto the molecular PNO core space')
        rotation = (u @ vt)[np.isin(centres, atoms)].T
        return tuple(closed[mask].tolist()), rotation
    if len(set(found)) != len(found):
        raise ValueError('overlapping PNO cores, supply explicit core orbitals')
    return tuple(sorted(found)), None


def indices(pno, mf, c, occ, orbwin, block_size, limit):
    if not isinstance(pno, CorePNO):
        raise ValueError('pno requires a CorePNO selection')
    if isinstance(orbwin, (list, tuple, np.ndarray)) and np.shape(orbwin) == (6,):
        start, stop = donor_windows(occ, orbwin)[-2:]
    else:
        start, stop = _window(occ, orbwin)[-2:]
    ids = np.arange(len(occ))
    v = ids[(occ == 0) & (ids >= start) & (ids <= stop)]
    if not len(v):
        raise ValueError('the PNO acceptor window must contain virtual MOs')
    if any(i not in v for i in pno.include_virtual):
        raise ValueError('include_virtual requires virtual MOs inside the acceptor window')
    n = len(v)
    # Full SCF-spin and working Focks, input/output rotations, exchange
    # batches and eigensolver matrices. Backend integral caches are separate.
    nao = mf.mol.nao
    static = 8.e-6*(20*nao**2+12*n*n)
    if static > limit:
        raise MemoryError('core PNO workspace exceeds max_memory')
    core, rotation = (pno.core, None) if pno.core else _atomic_core(
        mf.mol, c, occ, pno.atoms, pno.localize)
    if any(i >= len(occ) or occ[i] != 2 for i in core):
        raise ValueError('PNO core indices must select doubly occupied orbitals')
    batch = min(len(core) if rotation is None else rotation.shape[1], block_size)
    work = static+8.e-6*batch*(4*nao**2+5*n*n)
    if work > limit:
        raise MemoryError('core PNO exchange batch exceeds max_memory')
    return core, rotation, v, batch, work


def select(mf, pno, selection, c, reference, hf):
    """Diagonal pairs only, Eqs. 9-11 of doi:10.1021/acs.jpca.7b10880."""
    xp = array_module(c)
    core, local, v, batch, work = selection
    cv = c[:, v]
    closed = xp.asarray(core)
    ci = c[:, closed]
    fc = reference.mean(axis=0)[xp.ix_(closed, closed)]
    if local is not None:
        q = xp.asarray(local)
        ci, fc = ci @ q, q.T @ fc @ q
    ncore = ci.shape[1]
    fock = hf if pno.virtual_fock == 'hf' else reference
    fv = fock.mean(axis=0)[xp.ix_(xp.asarray(v), xp.asarray(v))]
    gaps = fv.diagonal()[None, :]-fc.diagonal()[:, None]
    if not xp.isfinite(gaps).all() or float(gaps.min()) <= 1.e-10:
        raise ValueError('require positive core to virtual energy gaps for PNOs')
    density = xp.zeros_like(fv)
    for start in range(0, ncore, batch):
        sl = slice(start, start+batch)
        u = ci[:, sl].T
        dm = u[:, :, None]*u[:, None, :]
        k = mf.get_k(mf.mol, dm, hermi=1)
        pair = cv.T @ k @ cv
        e = gaps[sl]
        t = .5*(pair+pair.transpose(0, 2, 1))/(e[:, :, None]+e[:, None, :])
        density += (t @ t.transpose(0, 2, 1)).sum(axis=0)
    density *= 2.*pno.scale/ncore
    if not xp.isfinite(density).all():
        raise ValueError('nonfinite core PNO density')
    w, u = xp.linalg.eigh(density)
    pops = host(w[::-1]).copy()
    if (not np.isfinite(pops).all() or pops[-1] < -1.e-12*max(1., pops[0])
            or not xp.isfinite(u).all()):
        raise RuntimeError('invalid core PNO eigenproblem')
    pops = np.maximum(pops, 0.)
    rank = int((pops > pno.cutoff).sum()) if pno.cutoff else len(v)
    split = len(v)-rank
    sub = u[:, split:]
    discarded = float(pops[rank:].sum())
    if pno.include_virtual and split:
        # Only the components perpendicular to the selected PNOs can
        # enlarge the span. Work in the orthonormal discarded basis to
        # avoid cancellation when a requested MO is already represented.
        rest = u[:, :split]
        rows = np.searchsorted(v, pno.include_virtual)
        left, sigma, _ = xp.linalg.svd(rest[rows].T, full_matrices=False)
        extra = left[:, sigma > 1.e-9]
        sub = xp.concatenate((sub, rest @ extra), axis=1)
        remaining = xp.maximum(0., 1.-(extra*extra).sum(axis=1))
        discarded = float(host(remaining) @ pops[rank:][::-1])
    keep = sub.shape[1]
    if not keep:
        raise ValueError('no surviving virtuals, decrease the PNO cutoff')
    # Keep the input gauge when no truncation is requested with the
    # reference Fock. This also preserves virtual degeneracies exactly.
    if keep == len(v) and (hf is reference or pno.virtual_fock == 'reference'):
        rotation = xp.eye(keep)
        energies = fv.diagonal()
    else:
        energies, vectors = xp.linalg.eigh(sub.T @ fv @ sub)
        rotation = sub @ vectors
    if (not xp.isfinite(energies).all() or
            not xp.allclose(rotation.T @ rotation, xp.eye(keep), atol=1.e-9, rtol=0.)):
        raise RuntimeError('invalid core PNO rotation')
    info = dict(core=core, core_rotation=local, atoms=pno.atoms, core_energies=host(fc.diagonal()),
                virtual=v, slots=v[:keep], occupations=pops, retained=keep,
                pno_rank=rank, include_virtual=pno.include_virtual,
                discarded_weight=discarded if keep < len(v) else 0.,
                cutoff=pno.cutoff, scale=pno.scale,
                virtual_fock=pno.virtual_fock, energies=host(energies), rotation=host(rotation),
                project_dft=pno.project_dft, workspace_mb=work)
    return rotation, info


def project(c, active, f, hf, rotation, info):
    """One common rotation of the virtual columns for all spin sectors."""
    xp = array_module(c)
    nocc = len(active)-info['retained']
    t = xp.zeros((c.shape[1], len(active)))
    t[active[:nocc], xp.arange(nocc)] = 1.
    t[info['virtual'], nocc:] = rotation
    projected = t.T @ f @ t
    return c @ t, projected, projected if hf is f else t.T @ hf @ t
