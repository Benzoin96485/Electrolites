"""Point-group symmetry for GPU4PySCF SCF and for the CI and CASSCF here (A02).

PySCF has symmetry-adapted SCF, CASSCF and CI on the CPU. GPU4PySCF 1.8.1
maps them to the classes without symmetry. This module reuses PySCF's
symmetry-adapted basis and occupation code and adds

* :func:`symmetrize`, detection with a threshold and an exact geometry;
* :func:`adapt`, SCF blocked by irrep for RHF, UHF, ROHF, RKS, UKS, ROKS;
* :class:`PetiteList`, unique shell quartets for exact Coulomb and exchange;
* :class:`FCISolver`, the GPU CI restricted to one irrep, and
  :func:`set_roots`, roots per multiplicity and irrep for CASCI and CASSCF;
* labels for orbitals, CI roots, and multistate PT2 and QDPT states.

Electronic irreps are those of D2h and its subgroups. See docs/M4_SYMMETRY.md.
"""
from dataclasses import dataclass

import numpy as np
from pyscf import lib, symm
from pyscf.data import nist
from pyscf.fci import cistring, direct_spin1, direct_spin1_symm, spin_op
from pyscf.fci.addons import SpinPenaltyFCISolver, fix_spin_
from pyscf.gto import mole
from pyscf.lib import logger
from pyscf.scf import hf_symm, uhf_symm

from electrolites._petite import PetiteList as PetiteList, PetiteSCF, _ao_rotation
from electrolites._population import array_module, host

# Larger groups first. D2 precedes C2v, so Td and D2d use D2 by default.
SUBGROUPS = ('D2h', 'D2', 'C2v', 'C2h', 'C2', 'Cs', 'Ci', 'C1')
_OPS = {k: np.diag(v).astype(float) for k, v in dict(
    E=(1, 1, 1), C2x=(1, -1, -1), C2y=(-1, 1, -1), C2z=(-1, -1, 1),
    i=(-1, -1, -1), sx=(-1, 1, 1), sy=(1, -1, 1), sz=(1, 1, -1)).items()}


# ------------------------------------------------------------- geometry
def _atom_keys(mol):
    """Atoms are equivalent only with equal charge, mass, basis and ECP."""
    keys, out = {}, []
    mass = mol.atom_mass_list()
    for i in range(mol.natm):
        sym = mol.atom_symbol(i)
        pure = mol.atom_pure_symbol(i)
        k = repr((mole.is_ghost_atom(sym), int(mol.atom_charge(i)), float(mass[i]),
                  mol._basis.get(sym, mol._basis.get(pure)),
                  mol._ecp.get(sym, mol._ecp.get(pure))))
        out.append(keys.setdefault(k, len(keys)))
    return np.array(out)


def _match(x, y, keys):
    """perm with x[i] on y[perm[i]] within classes, or None if not one-to-one."""
    d = np.linalg.norm(x[:, None] - y, axis=2)
    d[keys[:, None] != keys] = np.inf
    p = d.argmin(axis=1)
    return p if len(set(p)) == len(p) else None


def _fit(x, y, det):
    """Orthogonal R of the given determinant that minimizes |x R^T - y|."""
    u, _, vt = np.linalg.svd(x.T @ y)
    s = np.array([1., 1., det * np.sign(np.linalg.det(u) * np.linalg.det(vt))])
    return (u * s @ vt).T


def _candidates(x, keys, tol):
    """{(permutation, det): largest atomic deviation} for all isometries."""
    r = np.linalg.norm(x, axis=1)
    size = np.bincount(keys)[keys]
    i = min(np.flatnonzero(r > .3 * r.max()), key=lambda a: (size[a], -r[a], a))
    perp = np.linalg.norm(np.cross(x, x[i] / r[i]), axis=1)
    j = min(np.flatnonzero(perp > .3 * perp.max()), key=lambda a: (size[a], -perp[a], a))

    def frame(a, b):
        e1 = a / np.linalg.norm(a)
        e2 = b - (b @ e1) * e1
        e2 /= np.linalg.norm(e2)
        return np.array([e1, e2, np.cross(e1, e2)])
    f0 = frame(x[i], x[j])
    dij = np.linalg.norm(x[i] - x[j])
    out = {}
    for a in np.flatnonzero((keys == keys[i]) & (abs(r - r[i]) <= 2 * tol)):
        d = np.linalg.norm(x - x[a], axis=1)
        for b in np.flatnonzero((keys == keys[j]) & (abs(r - r[j]) <= 2 * tol)
                                & (abs(d - dij) <= 4 * tol)):
            if np.linalg.norm(np.cross(x[a], x[b])) < 1e-3 * r[a] * r[b]:
                continue
            f1 = frame(x[a], x[b])
            for det in (1, -1):
                p = _match(x @ (f1.T @ np.diag([1, 1, det]) @ f0).T, x, keys)
                if p is None or (tuple(p), det) in out:
                    continue
                y = x @ _fit(x, x[p], det).T
                out[tuple(p), det] = np.linalg.norm(y - x[p], axis=1).max()
    return out


def _closed(ops):
    return all((tuple(np.array(q)[list(p)]), a * b) in ops
               for p, a in ops for q, b in ops)


def _average(x, ops):
    """Exactly symmetric geometry for a permutation group, closest to x."""
    y = x.copy()
    for _ in range(100):
        new = np.zeros_like(y)
        for p, det in ops:
            p = list(p)
            new += y[p] @ _fit(y, y[p], det)
        new /= len(ops)
        step = abs(new - y).max()
        y = new
        if step < 1e-14:
            break
    return y @ _fit(y, x, 1).T


def _axis_order(r):
    """(rotation order, unit axis) of r, or of -r for an improper r."""
    q = r * np.sign(np.linalg.det(r))
    ang = np.arccos(np.clip((np.trace(q) - 1) / 2, -1, 1))
    if ang < 1e-4:
        return 1, None
    w, v = np.linalg.eigh(q + q.T)
    axis = v[:, w.argmax()]
    n = next(n for n in range(2, 200) if abs(n * ang / (2 * np.pi)
             - round(n * ang / (2 * np.pi))) < 1e-4)
    return n, axis


def _group_name(mats):
    """Schoenflies symbol and principal axis of a finite set of matrices."""
    proper = [_axis_order(m) for m in mats if np.linalg.det(m) > 0]
    mirrors = [a for m in mats if np.linalg.det(m) < 0
               for n, a in [_axis_order(m)] if n == 2]
    inv = any(abs(m + np.eye(3)).max() < 1e-6 for m in mats)
    h, improper = len(proper), len(mats) > len(proper)
    n, axis = max(proper, key=lambda t: t[0])
    c3 = [a for k, a in proper if k == 3]
    if any(abs(abs(a @ c3[0]) - 1) > 1e-4 for a in c3):
        name = {12: 'T', 24: 'O', 60: 'I'}[h]
        if improper:
            name = {'T': 'Th' if inv else 'Td', 'O': 'Oh', 'I': 'Ih'}[name]
        return name, None
    if h == 1:
        if not improper:
            return 'C1', None
        return ('Ci', None) if inv else ('Cs', mirrors[0])
    horizontal = any(abs(abs(m @ axis) - 1) < 1e-4 for m in mirrors)
    if n == h:                                              # cyclic
        tail = 'h' if horizontal else 'v'
        name = f'C{n}' if not improper else f'C{n}{tail}' if mirrors else f'S{2 * n}'
        return name, axis
    n = h // 2
    if improper:
        return f'D{n}' + ('h' if (inv if n == 2 else horizontal) else 'd'), axis
    return f'D{n}', axis


def _standard_frame(x, keys, name, vectors, principal, frame):
    """Rows are the x, y, z axes in which `name` has its PySCF orientation."""
    def valid(f, tol=1e-10):
        y = x @ f.T
        for op in symm.param.OPERATOR_TABLE[name]:
            z = y @ _OPS[op]
            p = _match(z, y, keys)
            if p is None or abs(z - y[p]).max() > tol:
                return False
        return True
    # A small physical tilt must also act on p, d and higher AO components.
    if (frame == 'input' or name in ('C1', 'Ci')) and valid(np.eye(3), 2e-13):
        return np.eye(3)
    sv = np.linalg.svd(x)
    normal = sv[2][2] if len(x) > 2 and sv[1][-1] < 1e-6 < sv[1][1] else None
    best = None
    for z in vectors:
        others = [v for v in vectors if abs(v @ z) < 1e-6]
        if not others:
            e = np.eye(3)[abs(z).argmin()]
            others = [np.cross(z, e) / np.linalg.norm(np.cross(z, e))]
        for v in others:
            for a in (v, np.cross(z, v)):
                for sz in (1, -1):
                    for sx in (1, -1):
                        f = np.array([sx * a, np.cross(sz * z, sx * a), sz * z])
                        if not valid(f):
                            continue
                        on_axis = int((np.linalg.norm(np.cross(x, z), axis=1) < 1e-6).sum())
                        score = (principal is not None and abs(z @ principal) > 1 - 1e-6,
                                 normal is not None and abs(a @ normal) > 1 - 1e-6,
                                 on_axis, round(((x @ z)**2).sum(), 5),
                                 round(((x @ a)**2).sum(), 5), round(np.trace(f), 8))
                        if best is None or score > best[0]:
                            best = score, f
    return None if best is None else best[1]


@dataclass
class Report:
    """Result of :func:`symmetrize`. Lengths are in bohr."""
    mol: object
    point_group: str
    subgroup: str
    order: float
    irreps: list
    threshold: float
    displacements: np.ndarray
    next_deviation: float | None
    equivalent_atoms: list

    @property
    def max_displacement(self):
        return float(self.displacements.max())

    @property
    def rms_displacement(self):
        return float(np.sqrt((self.displacements**2).mean()))

    def __str__(self):
        near = ('none' if self.next_deviation is None
                else f'{self.next_deviation:.2e} bohr')
        return (f'point group {self.point_group}, electronic subgroup {self.subgroup} '
                f'({" ".join(self.irreps)})\n'
                f'threshold {self.threshold:.1e} bohr, atoms moved by at most '
                f'{self.max_displacement:.2e} (rms {self.rms_displacement:.2e}) bohr\n'
                f'deviation of the closest rejected operation: {near}\n'
                f'{len(self.equivalent_atoms)} sets of equivalent atoms')


def symmetrize(mol, threshold=1e-4, subgroup=None, frame='input', orient=True):
    """Detect the point group and return a Report with an exact geometry.

    An operation is accepted when the symmetric geometry moves no atom by
    more than `threshold` (bohr). `subgroup` selects the D2h subgroup for
    orbitals and states, by default the largest. frame='input' keeps the
    coordinate axes when they already fit the subgroup, 'standard' does not
    depend on the input axes. With orient=False the molecule keeps its
    position and only the basis follows the symmetry axes.
    """
    if hasattr(mol, 'lattice_vectors'):
        raise NotImplementedError('molecules only')
    if not (np.isscalar(threshold) and 0 < threshold < 1):
        raise ValueError('threshold must be between 0 and 1 bohr')
    if frame not in ('input', 'standard'):
        raise ValueError("frame must be 'input' or 'standard'")
    if subgroup is not None and subgroup not in SUBGROUPS:
        raise ValueError(f'subgroup must be one of {SUBGROUPS}')
    x0, keys = mol.atom_coords(), _atom_keys(mol)
    center = x0.mean(axis=0)
    x = x0 - center
    axis = np.linalg.svd(x)[2][0]
    line = np.outer(x @ axis, axis)
    nearest = None
    if mol.natm == 1:
        y, name, order, principal = x * 0, 'Kh', np.inf, None
        vectors = list(np.eye(3))
        classes = [[0]]
    elif np.linalg.norm(x - line, axis=1).max() <= threshold:
        t, name, order, principal = x @ axis, 'Coov', np.inf, axis
        p = _match(-line, line, keys)
        classes = [[i] for i in range(mol.natm)]
        if p is not None:
            dev = abs(t + t[p]).max()
            if dev <= 2 * threshold:
                t, name = (t - t[p]) / 2, 'Dooh'
                classes = sorted({tuple(sorted((i, int(j)))) for i, j in enumerate(p)})
                classes = [sorted(set(c)) for c in classes]
            else:
                nearest = dev
        y = np.outer(t, axis)
        e = np.eye(3)[abs(axis).argmin()]
        v = np.cross(np.cross(axis, e), axis)
        v /= np.linalg.norm(v)
        vectors = [axis, v, np.cross(axis, v)]
    else:
        cand = _candidates(x, keys, threshold)
        levels = sorted({v for v in cand.values() if v <= 2 * threshold})
        while True:
            top = levels.pop()
            ops = {k for k, v in cand.items() if v <= top}
            if not _closed(ops):
                continue
            y = _average(x, ops)
            if np.linalg.norm(y - x, axis=1).max() <= threshold or len(ops) == 1:
                break
        rest = [v for k, v in cand.items() if k not in ops]
        nearest = min(rest, default=None)
        mats = [_fit(y, y[list(p)], det) for p, det in ops]
        for m, (p, _) in zip(mats, ops, strict=True):
            if abs(y @ m.T - y[list(p)]).max() > 1e-10:
                raise RuntimeError('the symmetrized geometry did not converge')
        name, principal = _group_name(mats)
        order = len(ops)
        vectors = []
        for m in mats:
            n, a = _axis_order(m)
            if n == 2 and not any(abs(a @ v) > 1 - 1e-6 for v in vectors):
                vectors.append(a)
        classes = sorted({tuple(sorted({p[i] for p, _ in ops})) for i in range(mol.natm)})
        classes = [list(c) for c in classes]
    if order == 1:
        y = x
    for sub in SUBGROUPS if subgroup is None else (subgroup,):
        axes = _standard_frame(y, keys, sub, vectors, principal, frame)
        if axes is not None:
            break
    else:
        raise ValueError(f'{subgroup} is not a subgroup of {name}')
    new = mol.copy()
    if order == 1:                      # do not move a molecule without symmetry
        orig = np.zeros(3)
    elif orient:
        new.set_geom_(y @ axes.T, unit='Bohr', symmetry=False)
        orig, axes = np.zeros(3), np.eye(3)
    else:
        new.set_geom_(y + center, unit='Bohr', symmetry=False)
        orig = center
    new.symmetry, new.symmetry_subgroup = sub, None
    new.topgroup, new.groupname = {'Kh': 'SO3'}.get(name, name), sub
    new._symm_orig, new._symm_axes = orig, axes
    if np.array_equal(axes, np.eye(3)):
        new.symm_orb, new.irrep_id = symm.symm_adapted_basis(new, sub, orig, axes)
    else:
        # Build the SALCs in the aligned frame, then express them in the
        # input basis without the near-pole rounding of Euler angles.
        aligned = new.set_geom_(y @ axes.T, unit='Bohr', symmetry=False, inplace=False)
        salcs, new.irrep_id = symm.symm_adapted_basis(aligned, sub, np.zeros(3), np.eye(3))
        u = _ao_rotation(new, axes)
        new.symm_orb = [u @ c for c in salcs]
    new.irrep_name = [symm.irrep_id2name(sub, ir) for ir in new.irrep_id]
    return Report(new, name, sub, order, list(new.irrep_name), threshold,
                  np.linalg.norm(y - x, axis=1), nearest, classes)


def _check_mol(mol):
    if not mol.symmetry or getattr(mol, 'symm_orb', None) is None:
        raise ValueError('build the method on symmetrize(mol).mol')
    if mol.groupname not in SUBGROUPS:
        raise ValueError(f'{mol.groupname}: select a D2h subgroup with symmetrize')
    return mol


# ------------------------------------------------------------------ labels
def orbital_irreps(mol, mo, s=None):
    """Irrep id of each orbital. Raises ValueError for mixed orbitals."""
    _check_mol(mol)
    tag = getattr(mo, 'orbsym', None)
    if tag is not None:
        return np.asarray(tag)
    return np.asarray(symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, host(mo),
                                          s=None if s is None else host(s), check=True))


def irrep_names(mol, ids):
    return [symm.irrep_id2name(mol.groupname, int(i)) for i in ids]


def orbital_labels(mol, mo):
    """Labels such as '3-B1u', counted per irrep in the given order."""
    count, out = {}, []
    for name in irrep_names(mol, orbital_irreps(mol, mo)):
        count[name] = count.get(name, 0) + 1
        out.append(f'{count[name]}-{name}')
    return out


def _irrep_id(mol, irrep):
    if isinstance(irrep, str):
        table = {symm.irrep_id2name(mol.groupname, i).lower(): i for i in
                 symm.param.IRREP_ID_TABLE[mol.groupname].values()}
        if irrep.lower() not in table:
            raise ValueError(f'{irrep} is not an irrep of {mol.groupname}')
        return table[irrep.lower()]
    if irrep not in symm.param.IRREP_ID_TABLE[mol.groupname].values():
        raise ValueError(f'{irrep} is not an irrep id of {mol.groupname}')
    return int(irrep)


def ci_weights(ci, norb, nelec, orbsym):
    """Weight of a CI vector in each of the eight irrep ids."""
    na, nb = direct_spin1._unpack_nelec(nelec)
    irr = [direct_spin1_symm._gen_strs_irrep(
        cistring.gen_strings4orblist(range(norb), n), orbsym) for n in (na, nb)]
    p = abs(host(ci).reshape(len(irr[0]), len(irr[1])))**2
    w = np.bincount((irr[0][:, None] ^ irr[1]).ravel(), p.ravel(), minlength=8)
    return w / w.sum()


def _label(mol, weights, tol):
    k = int(np.argmax(weights))
    return symm.irrep_id2name(mol.groupname, k) if weights[k] > 1 - tol else None


def ci_labels(mc, tol=1e-6):
    """[{energy, multiplicity, irrep, weight}] of the CASCI or CASSCF roots.

    irrep is None when a vector mixes irreps, as accidental or non-Abelian
    degenerate roots of an unconstrained CI can.
    """
    _check_mol(mc.mol)
    act = host(mc.mo_coeff)[:, mc.ncore:mc.ncore + mc.ncas]
    orbsym = orbital_irreps(mc.mol, act)
    many = isinstance(mc.ci, (list, tuple))
    cis = mc.ci if many else [mc.ci]
    e = getattr(mc, 'e_states', None)
    e = np.atleast_1d(mc.e_tot if e is None else e)
    fs, spins = mc.fcisolver, []
    for s in getattr(fs, 'fcisolvers', [fs]):
        spins += [s.spin] * (s.nroots if many else 1)
    out = []
    for ci, ei, spin in zip(cis, e, spins, strict=True):
        nelec = direct_spin1._unpack_nelec(mc.nelecas, spin)
        w = ci_weights(ci, mc.ncas, nelec, orbsym)
        mult = spin_op.spin_square0(host(ci), mc.ncas, nelec)[1]
        out.append(dict(energy=float(ei), multiplicity=float(mult),
                        irrep=_label(mc.mol, w, tol), weight=float(w.max())))
    return out


def multistate_labels(pt, tol=1e-6):
    """Irreps of MS/XMS-CASPT2 or QD-NEVPT2 states after ``pt.kernel()``.

    A state is a combination of the CASSCF roots (or their XMS rotation).
    """
    mc = pt.mc
    act = host(mc.mo_coeff)[:, mc.ncore:mc.ncore + mc.ncas]
    orbsym = orbital_irreps(_check_mol(mc.mol), act)
    roots = range(len(mc.ci)) if pt.states is None else pt.states
    c = np.array([host(mc.ci[r]).ravel() for r in roots]).T
    u = getattr(pt, 'u_xms', None)
    c = c @ (pt.si if u is None else u @ pt.si)
    out = []
    for k, e in enumerate(pt.e_tot):
        w = ci_weights(c[:, k], mc.ncas, mc.nelecas, orbsym)
        out.append(dict(energy=float(e), irrep=_label(mc.mol, w, tol), weight=float(w.max())))
    return out


def qdpt_labels(result, mol=None, tol=1e-6):
    """Spin-free composition of the SOC states of ``qdpt.casci``.

    Returns (roots, levels). roots are 'multiplicity-irrep' labels of the
    spin-free roots. levels lists the weight per label in each mixed state.
    The mixed states themselves belong to the double group, which is not
    assigned here.
    """
    mol = _check_mol(result.mol if mol is None else mol)
    orbsym = orbital_irreps(mol, result.active)
    roots = []
    for st in result.states:
        name = _label(mol, ci_weights(st.highest, st.norb, st.nelec, orbsym), tol)
        roots.append(f'{int(round(2 * st.s + 1))}-{name or "mixed"}')
    levels = []
    for w in result.weights.T:
        d = {}
        for name, x in zip(roots, w, strict=True):
            d[name] = d.get(name, 0.) + float(x)
        levels.append(d)
    return roots, levels


# --------------------------------------------------------------------- SCF
def _tag(a, **kwargs):
    if array_module(a) is np:
        return lib.tag_array(a, **kwargs)
    from gpu4pyscf.lib.cupy_helper import tag_array
    return tag_array(a, **kwargs)


def _plain(a):
    return array_module(a).array(a, copy=True, subok=False)


def block_eigh(h, x, orbsym):
    """Eigenpairs of h in the orthonormal basis x, one eigh per irrep.

    Columns of x are grouped by irrep. Returns energies in ascending order,
    AO coefficients and the irrep ids. Off-diagonal blocks are not read.
    """
    xp = array_module(h)
    es, cs, irs = [], [], []
    for ir in dict.fromkeys(orbsym.tolist()):
        idx = np.flatnonzero(orbsym == ir)
        xi = x[:, idx[0]:idx[-1] + 1]
        e, v = xp.linalg.eigh(xi.T @ (h @ xi))
        es.append(e)
        cs.append(xi @ v)
        irs += [ir] * len(idx)
    e, c = xp.concatenate(es), xp.concatenate(cs, axis=1)
    order = np.argsort(host(e).round(9), kind='stable')
    i = xp.asarray(order)
    return e[i], c[:, i], np.array(irs)[order]


class SymmetrySCF:
    """Mixin made by :func:`adapt` ahead of a CPU or GPU mean-field class."""
    __name_mixin__ = 'IrrepBlocked'
    _keys = {'irrep_nelec', 'symmetry_leak', 'one_electron_tol'}
    one_electron_tol = 1e-6

    @property
    def _kind(self):
        return ('rohf' if self.istype('ROHF') else
                'uhf' if self.istype('UHF') else 'rhf')

    def build(self, mol=None):
        mol = _check_mol(self.mol if mol is None else mol)
        self._sym_x = None
        ne = mol.nelectron if self._kind == 'rhf' else self.nelec
        if self._kind == 'rhf' and any(
                not isinstance(n, (int, np.integer)) or n % 2 for n in self.irrep_nelec.values()):
            raise ValueError('RHF/RKS irrep_nelec needs even integers')
        if any(np.min(n) < 0 for n in self.irrep_nelec.values()):
            raise ValueError('irrep_nelec must not be negative')
        if self._kind == 'rohf' and any(
                np.ndim(n) and n[0] < n[1] for n in self.irrep_nelec.values()):
            raise ValueError('ROHF needs at least as many alpha as beta electrons per irrep')
        hf_symm.check_irrep_nelec(mol, self.irrep_nelec, ne)
        super().build(mol)
        return self

    def check_linear_dependency(self, s, verbose=None):
        """Orthonormal basis grouped by irrep. Also checks h and s."""
        xp = array_module(s)
        x = hf_symm.SymAdaptedRHF.check_linear_dependency(self, host(s), verbose)
        orbsym = np.asarray(x.orbsym)
        self._sym_x = _tag(xp.asarray(np.asarray(x)), orbsym=orbsym)
        leak = self._leak(xp.asarray(self.get_hcore()))
        if leak > self.one_electron_tol:
            raise ValueError(f'the one-electron Hamiltonian breaks {self.mol.groupname} '
                             f'symmetry by {leak:.1e} Eh')
        return self._sym_x

    def _leak(self, f):
        """Largest matrix element between two irreps in the orthonormal basis."""
        x = self._sym_x
        xp = array_module(x)
        m = abs(x.T @ f @ x)
        m[xp.asarray(x.orbsym[:, None] == x.orbsym)] = 0
        return float(m.max())

    def eig(self, h, s, overwrite=False, x=None):
        if getattr(x, 'orbsym', None) is None:
            x = getattr(self, '_sym_x', None)
            if x is None:
                x = self.check_linear_dependency(s)
        xp = array_module(x)
        orbsym = np.asarray(x.orbsym)
        x = _plain(x)
        if self._kind == 'uhf':
            a, b = (block_eigh(xp.asarray(f), x, orbsym) for f in h)
            return xp.stack((a[0], b[0])), _tag(xp.stack((a[1], b[1])),
                                               orbsym=np.array([a[2], b[2]]))
        e, c, ir = block_eigh(xp.asarray(h), x, orbsym)
        if getattr(h, 'focka', None) is not None:
            e = _tag(e, mo_ea=xp.einsum('pi,pi->i', c, h.focka @ c),
                     mo_eb=xp.einsum('pi,pi->i', c, h.fockb @ c))
        return e, _tag(c, orbsym=ir)

    def get_orbsym(self, mo_coeff=None, s=None):
        mo = self.mo_coeff if mo_coeff is None else mo_coeff
        if getattr(mo, 'orbsym', None) is not None:
            return mo.orbsym
        s = self.get_ovlp() if s is None else s
        if self._kind == 'uhf':
            return np.array([orbital_irreps(self.mol, c, s) for c in mo])
        return orbital_irreps(self.mol, mo, s)

    orbsym = property(get_orbsym)

    def get_occ(self, mo_energy=None, mo_coeff=None):
        """PySCF's occupation per irrep, free where irrep_nelec has no entry."""
        e = self.mo_energy if mo_energy is None else mo_energy
        cls = {'rhf': hf_symm.SymAdaptedRHF, 'uhf': uhf_symm.SymAdaptedUHF,
               'rohf': hf_symm.SymAdaptedROHF}[self._kind]
        eh = np.asarray(host(e))
        if getattr(e, 'mo_ea', None) is not None:
            eh = lib.tag_array(eh, mo_ea=host(e.mo_ea), mo_eb=host(e.mo_eb))
        mo = self.mo_coeff if mo_coeff is None else mo_coeff
        tags = lib.tag_array(np.empty(0), orbsym=self.get_orbsym(mo))
        # The parent call only prints at INFO and above, from host arrays.
        with lib.temporary_env(self, verbose=min(self.verbose, logger.NOTE)):
            occ = np.asarray(cls.get_occ(self, eh, tags))
        return array_module(mo).asarray(occ)

    def get_grad(self, mo_coeff, mo_occ, fock=None):
        """Orbital gradient. Elements between irreps are zero by definition."""
        if fock is None:                # GPU4PySCF's RHF and ROHF need it
            fock = self.get_fock(dm=self.make_rdm1(mo_coeff, mo_occ))
        g = super().get_grad(mo_coeff, mo_occ, fock)
        ir, occ = self.get_orbsym(mo_coeff), host(mo_occ)

        def forbidden(ir, row, col):
            return (ir[row][:, None] != ir[col]).ravel()
        if self._kind == 'uhf':
            bad = np.hstack([forbidden(i, o == 0, o > 0) for i, o in zip(ir, occ)])
        elif self._kind == 'rohf':
            uniq = ((occ == 0)[:, None] & (occ > 0)) | ((occ != 2)[:, None] & (occ == 2))
            bad = (ir[:, None] != ir)[uniq]
        else:
            bad = forbidden(ir, occ == 0, occ > 0)
        g[array_module(g).asarray(bad)] = 0
        return g

    def _finalize(self):
        """Occupied orbitals first, then record the symmetry error of F."""
        super()._finalize()
        ir = self.get_orbsym()
        xp = array_module(self.mo_coeff)
        occ, e = host(self.mo_occ), host(self.mo_energy)

        def order(o, w):
            return np.lexsort((w.round(9), -o))
        c = _plain(self.mo_coeff)
        if self._kind == 'uhf':
            idx = [order(o, w) for o, w in zip(occ, e)]
            self.mo_coeff = _tag(xp.stack([c[k][:, xp.asarray(i)] for k, i in enumerate(idx)]),
                                 orbsym=np.array([ir[k][i] for k, i in enumerate(idx)]))
            self.mo_energy = xp.stack([self.mo_energy[k][i] for k, i in enumerate(idx)])
            self.mo_occ = xp.stack([self.mo_occ[k][i] for k, i in enumerate(idx)])
        else:
            i = order(occ, e)
            tags = {k: getattr(self.mo_energy, k)[i] for k in ('mo_ea', 'mo_eb')
                    if getattr(self.mo_energy, k, None) is not None}
            self.mo_coeff = _tag(c[:, xp.asarray(i)], orbsym=ir[i])
            self.mo_energy = _plain(self.mo_energy)[i]
            if tags:
                self.mo_energy = _tag(self.mo_energy, **tags)
            self.mo_occ = self.mo_occ[i]
        return self

    def check_symmetry(self):
        """Largest Fock element between irreps (Eh) for the current orbitals.

        It is zero for an exact Hamiltonian and measures the quadrature grid
        in DFT. The SCF ignores these elements.
        """
        dm = self.make_rdm1()
        v = self.get_veff(self.mol, dm)
        xp = array_module(self.mo_coeff)
        if getattr(self, '_sym_x', None) is None:
            self.check_linear_dependency(xp.asarray(self.get_ovlp()))
        f = xp.asarray(self.get_hcore()) + _plain(v)
        self.symmetry_leak = max(self._leak(m) for m in f.reshape(-1, *f.shape[-2:]))
        return self.symmetry_leak

    def get_irrep_nelec(self, mol=None, mo_coeff=None, mo_occ=None, s=None):
        """Electrons per irrep, (alpha, beta) for open-shell references."""
        ir = self.get_orbsym(mo_coeff, s)
        occ = host(self.mo_occ if mo_occ is None else mo_occ)
        if self._kind == 'rhf':
            return {n: int(round(occ[ir == i].sum()))
                    for n, i in zip(self.mol.irrep_name, self.mol.irrep_id)}
        if self._kind == 'rohf':
            ir, occ = np.array([ir, ir]), np.array([occ > 0, occ == 2], dtype=float)
        return {n: tuple(int(round(occ[k][ir[k] == i].sum())) for k in (0, 1))
                for n, i in zip(self.mol.irrep_name, self.mol.irrep_id)}

    def get_wfnsym(self, mo_coeff=None, mo_occ=None, orbsym=None):
        """Irrep id of the determinant, the product of its open shells."""
        ir = self.get_orbsym(mo_coeff) if orbsym is None else np.asarray(orbsym)
        occ = host(self.mo_occ if mo_occ is None else mo_occ)
        odd = ir[occ > 0] if self._kind == 'uhf' else ir[occ == 1]
        return int(np.bitwise_xor.reduce(odd, initial=0))

    wfnsym = property(get_wfnsym)

    def orbital_table(self):
        """[(spin, label, occupation, energy in Eh, energy in eV)]."""
        blocks = zip(self.mo_coeff, self.get_orbsym(), self.mo_occ, self.mo_energy) \
            if self._kind == 'uhf' else \
            [(self.mo_coeff, self.get_orbsym(), self.mo_occ, self.mo_energy)]
        out = []
        for k, (_, ir, occ, e) in enumerate(blocks):
            count = {}
            occ, e = host(occ), host(e)
            for i in np.argsort(e, kind='stable'):
                name = symm.irrep_id2name(self.mol.groupname, int(ir[i]))
                count[name] = count.get(name, 0) + 1
                out.append((k, f'{count[name]}-{name}', float(occ[i]), float(e[i]),
                            float(e[i]) * nist.HARTREE2EV))
        return out

    def newton(self):
        raise NotImplementedError('the second-order solver does not keep the irrep blocks')

    def undo_symmetry(self):
        """The same mean field without this class."""
        obj = lib.view(self, lib.drop_class(self.__class__, SymmetrySCF))
        for k in ('irrep_nelec', 'symmetry_leak', '_sym_x'):
            obj.__dict__.pop(k, None)
        return obj

    def to_cpu(self):
        """PySCF's own symmetry-adapted mean field with these orbitals."""
        return to_cpu(self)


def adapt(mf, irrep_nelec=None, *, petite=False):
    """Symmetry-adapted copy of a molecular RHF/UHF/ROHF/RKS/UKS/ROKS object.

    `mf` must be built on ``symmetrize(mol).mol`` with density fitting, if
    any, already applied. `irrep_nelec` fixes electrons per irrep as in
    PySCF: {'A1': 6, 'B1': (1, 0)}. Other irreps are filled by energy.
    CPU objects are accepted for tests. PySCF's own classes do the same.
    `petite=True` selects conventional in-core J/K using only unique shell
    quartets. Combine it with a nontrivial D2h subgroup and no density fitting.
    """
    from pyscf.scf import hf
    if not isinstance(mf, hf.SCF) and getattr(mf, 'device', None) != 'gpu':
        raise ValueError('expected a PySCF or GPU4PySCF mean field')
    if isinstance(mf, (hf_symm.SymAdaptedRHF, hf_symm.SymAdaptedROHF, uhf_symm.SymAdaptedUHF)):
        raise ValueError('this PySCF object is already symmetry adapted')
    if hasattr(mf.mol, 'lattice_vectors') or not any(
            mf.istype(k) for k in ('RHF', 'UHF', 'ROHF')) or mf.istype('GHF'):
        raise NotImplementedError('molecular RHF, UHF, ROHF and their KS variants only')
    if getattr(mf, 'smearing_method', None) or getattr(mf, 'sigma', None):
        raise NotImplementedError('smearing with irrep occupations')
    if getattr(mf, 'with_solvent', None) is not None:
        raise NotImplementedError('solvent models with irrep blocks')
    _check_mol(mf.mol)
    if isinstance(mf, PetiteSCF):
        petite = True
    if petite and getattr(mf, 'with_df', None) is not None:
        raise ValueError('petite lists require conventional, not fitted, J/K')
    if isinstance(mf, SymmetrySCF):
        new = mf.copy()
    else:
        new = lib.set_class(mf.copy(), (SymmetrySCF, mf.__class__))
        new.symmetry_leak = None
        # Orbitals from elsewhere may mix irreps. Start from the usual guess.
        new.mo_coeff = new.mo_occ = new.mo_energy = None
        new.converged = False
    new.irrep_nelec = dict(irrep_nelec or {})
    new._sym_x = None
    if petite:
        if not isinstance(new, PetiteSCF):
            new = lib.set_class(new, (PetiteSCF, new.__class__))
        new.petite_list = PetiteList(new.mol, new.max_memory)
        new._eri = None
    return new


def to_cpu(mf):
    """PySCF mean field in its symmetry-adapted class when the group allows.

    GPU4PySCF's ``to_cpu`` gives the class without symmetry, which PySCF's
    symmetric CASSCF cannot use.
    """
    from pyscf import dft, scf
    irrep, orbsym = {}, None
    if isinstance(mf, (hf_symm.SymAdaptedRHF, hf_symm.SymAdaptedROHF, uhf_symm.SymAdaptedUHF)):
        return mf
    if isinstance(mf, SymmetrySCF):
        irrep = mf.irrep_nelec
        if mf.mo_coeff is not None:
            orbsym = np.asarray(mf.get_orbsym())
        mf = mf.undo_symmetry()
    if getattr(mf, 'device', 'cpu') == 'gpu':
        mf = mf.to_cpu()
    if not mf.mol.symmetry or mf.mol.groupname == 'C1':
        return mf
    # Open-shell restricted classes derive from hf.RHF, so they come first.
    pairs = ((dft.roks.ROKS, dft.rks_symm.SymAdaptedROKS),
             (dft.rks.RKS, dft.rks_symm.SymAdaptedRKS), (dft.uks.UKS, dft.uks_symm.SymAdaptedUKS),
             (scf.rohf.ROHF, scf.hf_symm.SymAdaptedROHF),
             (scf.hf.RHF, scf.hf_symm.SymAdaptedRHF), (scf.uhf.UHF, scf.uhf_symm.SymAdaptedUHF))
    for old, new in pairs:
        if old in mf.__class__.__mro__:
            if new not in mf.__class__.__mro__:
                mf = lib.view(mf, lib.replace_class(mf.__class__, old, new))
            break
    mf.irrep_nelec = dict(irrep)
    if orbsym is not None:
        mo = [np.array(c) for c in mf.mo_coeff] if orbsym.ndim == 2 else np.array(mf.mo_coeff)
        mf.mo_coeff = tuple(lib.tag_array(c, orbsym=o) for c, o in zip(mo, orbsym)) \
            if orbsym.ndim == 2 else lib.tag_array(mo, orbsym=orbsym)
    return mf


# ---------------------------------------------------------------------- CI
_GPU_SOLVER = None


def gpu_solver():
    """The class FCISolver. It needs CuPy and is made on first use."""
    global _GPU_SOLVER
    if _GPU_SOLVER is None:
        _GPU_SOLVER = _make_gpu_solver()
    return _GPU_SOLVER


def _make_gpu_solver():
    """The GPU CI restricted to the determinants of one irrep."""
    from electrolites import fci_gpu
    import cupy as cp

    class FCISolver(fci_gpu.FCISolver, direct_spin1_symm.FCISolver):
        """PySCF's ``direct_spin1_symm`` with sigma, Davidson and RDMs on the GPU.

        Davidson vectors hold only the allowed determinants. ``orbsym`` and
        ``wfnsym`` have PySCF's meaning. A spin penalty (``fix_spin_``) is
        applied on the device.
        """
        _hop_data = None

        def _allowed(self):
            return np.hstack(self.sym_allowed_idx)

        def kernel(self, h1e, eri, norb, nelec, ci0=None, **kwargs):
            base = direct_spin1_symm.FCISolver.kernel
            ne = direct_spin1._unpack_nelec(nelec, self.spin)
            tb = fci_gpu._tables(norb, ne)
            if not tb.sigma_ok or 'hop' in kwargs:
                return base(self, h1e, eri, norb, nelec, ci0, **kwargs)
            h2e = cp.asarray(self.absorb_h1e(h1e, eri, norb, ne, .5))
            hd = cp.asarray(direct_spin1.make_hdiag(h1e, eri, norb, ne)).ravel()
            data = {}

            def hop(c):
                if not data:
                    data['idx'] = cp.asarray(self._allowed())
                full = cp.zeros(tb.na * tb.nb)
                full[data['idx']] = cp.asarray(c)
                out = fci_gpu._contract_2e_dev(h2e, full, norb, ne).ravel()
                out += self._penalty(full, norb, ne)
                return out[data['idx']]
            hop._device = True
            self._hop_data = hd
            try:
                return base(self, h1e, eri, norb, nelec, ci0, hop=hop, **kwargs)
            finally:
                self._hop_data = None

        def _penalty(self, c, norb, ne):
            """PySCF's SpinPenaltyFCISolver operator, zero without fix_spin_."""
            if not isinstance(self, SpinPenaltyFCISolver):
                return 0.
            op = fci_gpu._ss_sparse(norb, *ne)

            def s2(v):
                if op is not None:
                    return op @ v
                return cp.asarray(fci_gpu.FCISolver.contract_ss(self, v, norb, ne)).ravel()
            sz = abs(ne[0] - ne[1]) * .5
            ss = sz * (sz + 1) if self.ss_value is None else self.ss_value
            v = s2(c) - ss * c
            if ss >= sz * (sz + 1) + .1:
                v = s2(v) - ss * v
            return self.ss_penalty * v

        def eig(self, op, x0=None, precond=None, **kwargs):
            if not getattr(op, '_device', False):
                return direct_spin1_symm.FCISolver.eig(self, op, x0, precond, **kwargs)
            log = kwargs.get('verbose')
            if not isinstance(log, logger.Logger):
                log = logger.new_logger(self, log)
            nroots = kwargs['nroots']
            idx = cp.asarray(self._allowed())
            if nroots > idx.size:
                raise ValueError(f'only {idx.size} determinants for {nroots} roots')
            conv, e, x = fci_gpu._davidson(
                op, x0() if callable(x0) else x0, self._hop_data[idx], self.level_shift,
                nroots, kwargs['tol'], kwargs.get('tol_residual'), kwargs['lindep'],
                kwargs['max_cycle'], kwargs['max_space'], log)
            self.converged = conv[0] if nroots == 1 else conv
            return (e[0], x[0]) if nroots == 1 else (e, x)

        def contract_2e(self, eri, fcivec, norb, nelec, link_index=None, **kwargs):
            """Host interface for full or compressed vectors."""
            ne = direct_spin1._unpack_nelec(nelec, self.spin)
            tb = fci_gpu._tables(norb, ne)
            v = np.asarray(fcivec)
            if v.size == tb.na * tb.nb:
                return fci_gpu.contract_2e(eri, v, norb, ne, link_index)
            idx = self._allowed()
            full = np.zeros(tb.na * tb.nb)
            full[idx] = v.ravel()
            return fci_gpu.contract_2e(eri, full, norb, ne, link_index)[idx].reshape(v.shape)

        def contract_ss(self, fcivec, norb, nelec):
            ne = direct_spin1._unpack_nelec(nelec, self.spin)
            v = np.asarray(fcivec)
            size = cistring.num_strings(norb, ne[0]) * cistring.num_strings(norb, ne[1])
            if v.size == size:
                return fci_gpu.FCISolver.contract_ss(self, v, norb, ne)
            idx = self._allowed()
            full = np.zeros(size)
            full[idx] = v.ravel()
            return fci_gpu.FCISolver.contract_ss(self, full, norb, ne)[idx].reshape(v.shape)

        def make_hdiag(self, h1e, eri, norb, nelec, compress=False):
            return direct_spin1_symm.FCISolver.make_hdiag(self, h1e, eri, norb, nelec, compress)

    FCISolver.__module__ = __name__
    FCISolver.__qualname__ = 'FCISolver'
    return FCISolver


def __getattr__(name):
    if name == 'FCISolver':
        return gpu_solver()
    raise AttributeError(name)


def _n_configurations(norb, nelec, orbsym, irrep, spin):
    """Number of CSFs of one spin and irrep, from M_s = S minus M_s = S + 1."""
    def count(na, nb):
        if nb < 0 or na > norb:
            return 0
        a, b = (np.bincount(direct_spin1_symm._gen_strs_irrep(
            cistring.gen_strings4orblist(range(norb), n), orbsym), minlength=8)
            for n in (na, nb))
        return int(sum(a[k] * b[k ^ irrep] for k in range(8)))
    na = (nelec + spin) // 2
    return count(na, nelec - na) - count(na + 1, nelec - na - 1)


def set_roots(mc, blocks, weights=None, mo_coeff=None, spin_shift=1.):
    """Select CI roots by multiplicity and irrep, with state averaging.

    `blocks` is a list of (multiplicity, irrep, number of roots). Roots keep
    this order in e_states and ci. `weights` (one per root, default equal)
    must sum to one. Works for CASCI and CASSCF from PySCF or casscf_gpu on
    a symmetric molecule. The returned object replaces `mc`.
    """
    mol = _check_mol(mc.mol)
    if mol.groupname == 'C1' or not hasattr(mc, 'sort_mo_by_irrep'):
        raise ValueError('C1 has one irrep: use the solvers without symmetry')
    if not isinstance(mc.fcisolver, direct_spin1.FCISolver):
        raise NotImplementedError('only determinant CI solvers')
    if hasattr(mc, 'undo_state_average'):
        mc = mc.undo_state_average()
    from pyscf import mcscf
    gpu = any(c.__module__ == 'electrolites.casscf_gpu' for c in type(mc).__mro__)
    solver = gpu_solver() if gpu else direct_spin1_symm.FCISolver
    mo = mc.mo_coeff if mo_coeff is None else mo_coeff
    orbsym = orbital_irreps(mol, np.asarray(mo)[:, mc.ncore:mc.ncore + mc.ncas])
    nelec, solvers, total = int(sum(mc.nelecas)), [], 0
    if not blocks:
        raise ValueError('give at least one (multiplicity, irrep, roots) block')
    seen = set()
    for mult, irrep, nroots in blocks:
        ir, spin = _irrep_id(mol, irrep), mult - 1
        if mult < 1 or (nelec - spin) % 2 or spin > min(nelec, 2 * mc.ncas - nelec):
            raise ValueError(f'multiplicity {mult} is impossible in this active space')
        if (mult, ir) in seen:
            raise ValueError(f'more than one block for {mult}-{irrep}')
        seen.add((mult, ir))
        dim = _n_configurations(mc.ncas, nelec, orbsym, ir, spin)
        if not 0 < nroots <= dim:
            raise ValueError(f'{nroots} roots requested, {dim} exist for {mult}-{irrep}')
        fs = solver(mol)
        for k in ('conv_tol', 'max_cycle', 'max_space', 'conv_tol_residual', 'threads',
                  'lindep', 'max_memory', 'verbose'):
            if k in mc.fcisolver.__dict__:
                setattr(fs, k, mc.fcisolver.__dict__[k])
        fs.spin, fs.wfnsym, fs.nroots = spin, ir, nroots
        if spin < min(nelec, 2 * mc.ncas - nelec):
            fs = fix_spin_(fs, shift=spin_shift, ss=spin / 2 * (spin / 2 + 1))
        solvers.append(fs)
        total += nroots
    if weights is None:
        weights = np.full(total, 1. / total)
    weights = np.asarray(weights, dtype=float)
    if weights.shape != (total,) or (weights < 0).any() or abs(weights.sum() - 1) > 1e-10:
        raise ValueError(f'need {total} nonnegative weights that sum to one')
    if mo_coeff is not None:
        mc.mo_coeff = mo_coeff
    mc.ci = None
    if total == 1:
        mc.fcisolver = solvers[0]
        mc.nelecas = direct_spin1._unpack_nelec(nelec, solvers[0].spin)
        return mc
    return mcscf.state_average_mix(mc, solvers, weights.tolist())
