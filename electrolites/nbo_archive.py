"""Read real Gaussian FILE47 archives for population and bond analysis.

NBO 7 manual, section B.7. Data and analysis are independent of GenNBO.
No archive keywords are executed.
"""
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import re
import warnings

import numpy as np
from pyscf import gto
from pyscf.data import elements
from pyscf.data.nist import BOHR, HARTREE2EV
from scipy.optimize import linear_sum_assignment

from . import nbo

__all__ = ['Archive', 'read_47']


@dataclass(frozen=True)
class Archive:
    """Arrays in PySCF AO order, normalization and atomic units.

    density, fock and mo_coeff have one block for a restricted calculation
    (2-D array), two for OPEN (3-D array). The original column count is
    retained, including any trailing null MO vectors. file_index[i] is the
    zero-based index of target AO i in FILE47. phase is its relative sign.
    """
    mol: gto.Mole
    density: np.ndarray
    overlap: np.ndarray
    fock: np.ndarray | None
    mo_coeff: np.ndarray | None
    kinetic: np.ndarray | None
    nuclear: np.ndarray | None
    dipole: np.ndarray | None
    title: str
    keywords: str
    file_index: np.ndarray
    phase: np.ndarray
    normalization: str
    errors: dict

    def npa(self, **options):
        """Use the imported density for natural populations."""
        if self.density.ndim == 2 and self.mol.spin:
            return nbo._npa(self.mol, self.density[None], **options)
        return nbo.npa(self.mol, self.density, **options)

    def nbo(self, **options):
        """Use the imported density and Fock operator unless overridden.

        Pass fock=None to limit the analysis to density-based quantities.
        """
        if self.density.ndim == 2 and self.mol.spin:
            raise ValueError('open-shell bond analysis requires separate spin densities')
        options.setdefault('fock', self.fock)
        return nbo.nbo(self.mol, self.density, **options)


def _lists(text):
    src = re.sub(r'![^\n]*', '', text)
    groups = {}
    start = 0
    for match in re.finditer(r'\$([A-Za-z][A-Za-z0-9]*)\b(.*?)\$END\b', src, re.S | re.I):
        name = match[1].upper()
        if name in groups or name == 'END' or src[start:match.start()].strip():
            raise ValueError(f'duplicate or malformed FILE47 list before {name}')
        if re.search(r'(?im)^\s*\$[A-Za-z]', match[2]):
            raise ValueError(f'unterminated FILE47 list {name}')
        groups[name] = match[2]
        start = match.end()
    if src[start:].strip():
        raise ValueError('trailing text or unterminated FILE47 list')
    missing = {'GENNBO', 'COORD', 'BASIS', 'DENSITY'}-groups.keys()
    if missing:
        raise ValueError(f'missing FILE47 lists {sorted(missing)}')
    return groups


def _words(s):
    return s.replace('=', ' ').replace(',', ' ').split()


def _numeric(values, key, size=None, integer=False):
    if size is not None and len(values) != size:
        raise ValueError(f'{key} needs {size} values, got {len(values)}')
    try:
        a = np.array([s.upper().replace('D', 'E') for s in values],
                     dtype=np.int64 if integer else float)
    except (ValueError, OverflowError) as e:
        raise ValueError(f'invalid {key} entry') from e
    if not np.isfinite(a).all():
        raise ValueError(f'nonfinite {key}')
    return a


def _header(text):
    items = iter(_words(text.upper()))
    fields = {}
    for name in items:
        if name in fields:
            raise ValueError(f'duplicate GENNBO keyword {name}')
        if name in ('NATOMS', 'NBAS'):
            value = int(_numeric([next(items, '')], name, integer=True)[0])
            if value < 1:
                raise ValueError(f'nonpositive {name}')
            fields[name] = value
        elif name in ('BODM', 'UPPER', 'BOHR', 'EV', 'OPEN', 'ORTHO', 'FORMAT', 'PRECISE',
                      'SAVE'):
            fields[name] = True
        else:
            raise NotImplementedError(f'unsupported GENNBO keyword {name}')
    if 'NATOMS' not in fields or 'NBAS' not in fields:
        raise ValueError('NATOMS and NBAS are required')
    if 'PRECISE' in fields and 'FORMAT' not in fields:
        raise ValueError('PRECISE requires FORMAT')
    return fields


def _arrays(text, required, optional=()):
    entries = {}
    key = None
    for word in _words(text.upper()):
        if word in required or word in optional:
            key = word
            if key in entries:
                raise ValueError(f'duplicate array {key}')
            entries[key] = []
        elif key is None:
            raise ValueError('expected array name')
        else:
            entries[key].append(word)
    if set(required)-entries.keys():
        raise ValueError(f'missing arrays {sorted(set(required)-entries.keys())}')
    return entries


def _coordinates(text, header):
    rows = text.splitlines()
    if len(rows) < 3 or rows[0].strip():
        raise ValueError('expected COORD followed by a title and coordinates')
    values = _numeric(_words(' '.join(rows[2:])), 'COORD', 5*header['NATOMS']).reshape(-1, 5)
    charges = values[:, :2]
    if (not np.array_equal(charges, np.rint(charges)) or np.any(charges < 0) or
            np.any(charges[:, 0] > 118) or np.any(charges[:, 1] > charges[:, 0])):
        raise ValueError('invalid atomic number or effective charge in COORD')
    return (rows[1].strip(), charges.astype(int),
            values[:, 2:] / (1. if 'BOHR' in header else BOHR))


def _matrix(text, key, header, count, *, mo=False):
    n = header['NBAS']
    upper = not mo and 'UPPER' in header
    size = count * (n*(n+1)//2 if upper else n*n)
    if 'FORMAT' in header:
        skip, width = (0, 20) if 'PRECISE' in header else (2, 15)
        vals = [line[i:i+width].strip() for line in text.splitlines()
                for i in range(skip, len(line), width) if line[i:i+width].strip()]
    else:
        vals = _words(text)
    data = _numeric(vals, key, size)
    if upper:
        a = np.empty((count, n, n))
        i, j = np.tril_indices(n)
        a[:, i, j] = a[:, j, i] = data.reshape(count, -1)
        return a
    # Consecutive MO vectors are columns. Symmetric operators are
    # independent of the major order.
    a = data.reshape(count, n, n).swapaxes(1, 2)
    if mo:
        return a
    if not np.allclose(a, a.swapaxes(1, 2), atol=2.e-8, rtol=2.e-6):
        raise ValueError(f'nonsymmetric {key}')
    return (a+a.swapaxes(1, 2))*.5


def _read_matrices(groups, h):
    spins = 2 if 'OPEN' in h else 1
    if 'ORTHO' in h and 'OVERLAP' in groups:
        raise ValueError('ORTHO excludes an explicit overlap')
    if 'ORTHO' not in h and 'OVERLAP' not in groups:
        raise ValueError('missing OVERLAP')
    arrays = {}
    for key, count in [('DENSITY', spins), ('OVERLAP', 1), ('FOCK', spins),
                       ('LCAOMO', spins), ('DIPOLE', 3), ('KINETIC', 1), ('NUCLEAR', 1)]:
        if key in groups:
            arrays[key] = _matrix(groups[key], key, h, count, mo=key == 'LCAOMO')
    if 'ORTHO' in h:
        arrays['OVERLAP'] = np.eye(h['NBAS'])[None]
    s = arrays['OVERLAP'][0]
    if np.max(abs(s.diagonal()-1.)) > 2.e-6 or np.linalg.eigvalsh(s)[0] < -2.e-6:
        raise ValueError('expected normalized AOs and a positive semidefinite overlap')
    if 'BODM' not in h:
        if np.linalg.cond(s) > 1.e12:
            raise ValueError('density matrix elements need a nonsingular overlap')
        # Without BODM the list contains <mu|rho|nu> = S D S.
        d = np.linalg.solve(s, arrays['DENSITY'])
        d = np.linalg.solve(s, d.swapaxes(1, 2))
        arrays['DENSITY'] = (d+d.swapaxes(1, 2))*.5
    if 'EV' in h and 'FOCK' in arrays:
        arrays['FOCK'] /= HARTREE2EV
    if 'BOHR' not in h and 'DIPOLE' in arrays:
        arrays['DIPOLE'] /= BOHR
    return arrays


def _labels(center, label, natm):
    if np.any((center < 1) | (center > natm)) or np.any((label <= 0) | (label > 663)):
        raise ValueError('invalid AO label or center')
    # Both notations refer to the same normalized s and p components.
    lab = np.where((label == 51) | ((151 <= label) & (label <= 153)), label-50, label)
    l, m = np.divmod(lab, 100)
    cart = (l >= 2) & (m < 50)
    pure = (l >= 2) & (m >= 50)
    size = np.where(pure, 2*l+1, (l+1)*(l+2)//2)
    if np.any((l > 5) & ~pure) or np.any((m % 50 == 0) | (m % 50 > size)):
        raise ValueError('unsupported AO component')
    if cart.any() and pure.any():
        raise NotImplementedError('mixed Cartesian and spherical high angular momenta')
    return list(zip((center-1).tolist(), lab.tolist())), bool(cart.any())


def _contract(text, labels, cart):
    """Expand shared-exponent SP and general shells into individual contractions."""
    names = ['C'+x.upper() for x in nbo._L[:7]]
    fields = _arrays(text, ('NSHELL', 'NEXP', 'NCOMP', 'NPRIM', 'NPTR', 'EXP'), names)
    ns, ne = (int(_numeric(fields[k], k, 1, True)[0]) for k in ('NSHELL', 'NEXP'))
    if ns < 1 or ne < 1:
        raise ValueError('invalid CONTRACT dimensions')
    counts, nprim, ptr = (_numeric(fields[k], k, ns, True) for k in ('NCOMP', 'NPRIM', 'NPTR'))
    if (np.any(counts <= 0) or sum(counts.tolist()) != len(labels) or np.any(nprim <= 0)
            or np.any(ptr <= 0) or np.any(ptr > ne) or np.any(nprim > ne-ptr+1)):
        raise ValueError('invalid shell sizes or primitive pointers')
    exps = _numeric(fields['EXP'], 'EXP', ne)
    if np.any(exps <= 0.):
        raise ValueError('nonpositive Gaussian exponent')
    coef = {l: _numeric(fields[k], k, ne) for l, k in enumerate(names) if k in fields}
    shells = defaultdict(list)
    off = 0
    for nc, np_, start in zip(counts, nprim, ptr, strict=True):
        sl = slice(start-1, start-1+np_)
        components = labels[off:off+nc]
        atom = components[0][0]
        if any(a != atom for a, _ in components):
            raise ValueError('a shell must belong to one atom')
        for l in sorted({x//100 for _, x in components}):
            count = (l+1)*(l+2)//2 if cart else 2*l+1
            ref = 100*l+(50 if l >= 2 and not cart else 0)
            found = sorted(x-ref for _, x in components if x//100 == l)
            if found != list(range(1, count+1)):
                raise ValueError('incomplete or repeated shell components')
            if l not in coef or not np.any(coef[l][sl]):
                raise ValueError(f'missing or zero coefficients for angular momentum {l}')
            shells[atom].append((l, exps[sl], coef[l][sl]))
        off += nc
    return shells


def _molecule(shells, charges, xyz, nelec, spin, cart, convention):
    atom, basis = [], {}
    for i, ((z, _), r) in enumerate(zip(charges, xyz)):
        key = elements.ELEMENTS[z]+str(i+1)
        atom.append((key, r))
        rows = []
        for l, exps, coeff in shells[i]:
            if convention == 'raw':
                coeff = coeff/gto.gto_norm(l, exps)
            rows.append([l, *np.column_stack((exps, coeff)).tolist()])
        if not rows:
            raise ValueError('each atom needs basis functions for reconstruction')
        basis[key] = rows
    # For an ECP, this temporary all-electron Mole is used only for basis
    # overlaps. The matched user Mole supplies the actual core operator.
    return gto.M(atom=atom, basis=basis, cart=cart, unit='Bohr', spin=spin,
                 charge=int(charges[:, 0].sum())-nelec, verbose=0, parse_arg=False)


def _groups(labels):
    result = defaultdict(list)
    for i, k in enumerate(labels):
        result[k].append(i)
    return result


def _mol_labels(mol):
    a, b = nbo._ao_labels(mol)
    return _labels(np.asarray(a), np.asarray(b), mol.natm)[0]


def _permutation(target, source, cross=None):
    """Target to source. Within an AO type use radial order or maximum overlap."""
    left, right = _groups(target), _groups(source)
    if left.keys() != right.keys():
        raise ValueError('AO labels differ from the target molecule')
    perm = np.empty(len(target), dtype=int)
    for label, indices in left.items():
        other = right[label]
        if len(indices) != len(other):
            raise ValueError('inconsistent shell counts')
        if cross is None:
            perm[indices] = other
        else:
            row, col = linear_sum_assignment(-abs(cross[np.ix_(indices, other)]))
            perm[np.asarray(indices)[row]] = np.asarray(other)[col]
    return perm


def _check_target(mol, charges, xyz, nelec, spin, n):
    if hasattr(mol, 'lattice_vectors'):
        raise NotImplementedError('FILE47 requires a molecule')
    if mol.natm != len(charges) or mol.nao != n:
        raise ValueError('molecule and FILE47 dimensions differ')
    if mol.nelectron != nelec or mol.spin != spin:
        raise ValueError('molecule and FILE47 electron counts differ')
    effective = mol.atom_charges()
    full = effective + [mol.atom_nelec_core(i) for i in range(mol.natm)]
    if not np.array_equal(np.column_stack((full, effective)), charges):
        raise ValueError('atomic numbers or effective charges differ')
    if np.max(abs(mol.atom_coords()-xyz)) > 2.e-6:
        raise ValueError('molecule and FILE47 coordinates differ')


def _match(target, source, labels, arrays):
    """Map all arrays to the reference AO convention without refitting the density."""
    mol = source if target is None else target
    s = mol.intor_symmetric('int1e_ovlp')
    norm = 1./np.sqrt(s.diagonal())
    phase = np.ones(mol.nao)
    if source is None:
        index = _permutation(_mol_labels(mol), labels)
    else:
        src_labels = _mol_labels(source)
        index = _permutation(src_labels, labels)
        if target is not None:
            ov = gto.intor_cross('int1e_ovlp', mol, source)
            sn = np.sqrt(source.intor_symmetric('int1e_ovlp').diagonal())
            cross = norm[:, None]*ov/sn
            perm = _permutation(_mol_labels(mol), src_labels, cross)
            signed = cross[np.arange(mol.nao), perm]
            if np.max(abs(abs(signed)-1.)) > 2.e-10:
                raise ValueError('radial functions do not match the supplied molecule')
            phase = np.sign(signed)
            index = index[perm]
    # File AOs are normalized. The density is contravariant and the
    # integral matrices covariant. Transform both axes for each spin.
    f = norm*phase
    scale = f[:, None]*f
    transformed = {}
    for key, a in arrays.items():
        x = a[:, index]
        if key == 'LCAOMO':
            y = x*f[None, :, None]
        else:
            x = x[:, :, index]
            y = x*scale if key == 'DENSITY' else x/scale
        transformed[key] = y[0] if len(y) == 1 else y
    err = {'overlap': float(np.max(abs(transformed['OVERLAP']-s)*abs(scale)))}
    if 'KINETIC' in transformed:
        t = mol.intor_symmetric('int1e_kin')
        err['kinetic'] = float(np.max(abs(t-transformed['KINETIC'])/(1+abs(t))))
    return mol, index, phase, transformed, err


def _basis_match(mol, shells, charges, xyz, nelec, spin, cart, normalization, labels, arrays):
    if shells is None:
        if mol is None:
            raise ValueError('provide a matching molecule when CONTRACT is absent')
        return 'supplied', _match(mol, None, labels, arrays)
    if mol is None and np.any(charges[:, 0] != charges[:, 1]):
        raise ValueError('provide the molecule with its actual ECP for effective charges')
    choices = ('normalized', 'raw') if normalization == 'auto' else (normalization,)
    candidates, errors = [], []
    for mode in choices:
        # Once the geometry has been checked, compare radial functions
        # about the very same centers. Unit-conversion rounding otherwise
        # falsely changes tight core overlaps, especially far from zero.
        coords = xyz if mol is None else mol.atom_coords()
        source = _molecule(shells, charges, coords, nelec, spin, cart, mode)
        try:
            candidate = _match(mol, source, labels, arrays)
        except ValueError as exc:
            errors.append(str(exc))
            continue
        candidates.append((max(candidate[-1].values()), mode, candidate))
    if not candidates:
        raise ValueError('no matching FILE47 basis: '+errors[0])
    candidates.sort(key=lambda x: x[0])
    if (mol is None and len(candidates) == 2 and candidates[1][0] <= 2.e-6
            and candidates[1][0] < candidates[0][0]+1.e-9):
        # Normalized one-center overlap can be the identity in both
        # conventions. Do not infer a radial function from that alone.
        a, b = (x[2][0] for x in candidates)
        cross = gto.intor_cross('int1e_ovlp', a, b).diagonal()
        norm = np.sqrt(a.intor_symmetric('int1e_ovlp').diagonal()
                       * b.intor_symmetric('int1e_ovlp').diagonal())
        if np.max(abs(cross/norm-1.)) > 1.e-10:
            raise ValueError('ambiguous radial weights, specify normalization or supply mol')
    return candidates[0][1:]


def _counts(d, s):
    counts = np.einsum('...ij,ji->...', d, s)
    exact = np.rint(counts)
    err = float(abs(counts-exact).max())
    if (not np.isfinite(err) or err > 1.e-4 or np.any(exact < 0)
            or np.any(exact > 2*s.shape[0])):
        raise ValueError('density trace inconsistent with integer electron counts')
    return np.atleast_1d(exact).astype(int), err


def _check_molden_fock(title, coeff, fock):
    """Flag matching alpha and beta MO spectra from the tested converter."""
    if ('Molden2AIM' not in title or coeff is None or coeff.ndim != 3
            or fock is None):
        return
    eps = np.einsum('sik,sik->sk', coeff, fock @ coeff)
    if np.max(abs(eps[0]-eps[1])/(1+abs(eps).max(axis=0))) < 1.e-4:
        warnings.warn('Molden2AIM archive has nearly identical alpha and beta MO energies. '
                      'Check for reused alpha energies in the beta Fock matrix before '
                      'using orbital energies or perturbation analysis. '
                      'Use archive.nbo(fock=None) for density-only analysis.',
                      RuntimeWarning, stacklevel=3)


def read_47(filename, mol=None, *, normalization='auto'):
    """Load an NBO 7 FILE47 into PySCF AO conventions for independent analysis.

    Give a matching molecule for ECPs or missing CONTRACT lists. Automatic
    reconstruction verifies the basis against the supplied overlap. Set
    normalization to 'normalized' for coefficients of normalized primitives
    or 'raw' when primitive normalization is already in the coefficients.
    Nuclear potentials, optional operators and analysis requests in the
    input are never used to construct a Hamiltonian or run external codes.
    """
    if normalization not in ('auto', 'normalized', 'raw'):
        raise ValueError('unknown primitive normalization')
    groups = _lists(Path(filename).read_text())
    h = _header(groups['GENNBO'])
    title, charges, xyz = _coordinates(groups['COORD'], h)
    n = h['NBAS']
    fields = _arrays(groups['BASIS'], ('CENTER', 'LABEL'))
    center, label = (_numeric(fields[k], k, n, True) for k in ('CENTER', 'LABEL'))
    labels, cart = _labels(center, label, h['NATOMS'])
    shells = _contract(groups['CONTRACT'], labels, cart) if 'CONTRACT' in groups else None
    arrays = _read_matrices(groups, h)
    counts, err = _counts(arrays['DENSITY'], arrays['OVERLAP'][0])
    if np.any(counts > (n if 'OPEN' in h else 2*n)):
        raise ValueError('too many electrons for the FILE47 basis')
    nelec = int(sum(counts))
    # Without OPEN the file only supplies the total density. Respect
    # the caller's spin, or build the minimal compatible spin sector.
    spin = (int(counts[0]-counts[-1]) if 'OPEN' in h else
            (mol.spin if mol is not None else nelec % 2))
    if mol is not None:
        _check_target(mol, charges, xyz, nelec, spin, n)
    mode, (target, index, phase, out, errors) = _basis_match(
        mol, shells, charges, xyz, nelec, spin, cart, normalization, labels, arrays)
    if max(errors.values()) > 2.e-6:
        raise ValueError(f'FILE47 basis inconsistent with integral matrices {errors}')
    s = target.intor_symmetric('int1e_ovlp')
    check, err2 = _counts(out['DENSITY'], s)
    if not np.array_equal(check, counts):
        raise ValueError('electron counts changed on mapping FILE47')
    errors.update(trace=err, target_trace=err2)
    coeff = out.get('LCAOMO')
    if coeff is not None:
        gram = 0.
        for block, electrons in zip(coeff.reshape(-1, n, n), counts, strict=True):
            keep = np.any(block != 0, axis=0)
            k = int(keep.sum())
            if k < electrons/(1 if 'OPEN' in h else 2) or not keep[:k].all():
                raise ValueError('LCAOMO needs occupied columns and trailing null padding')
            if k:
                c = block[:, :k]
                gram = max(gram, float(np.max(abs(c.T @ s @ c-np.eye(k)))))
        if not gram <= 2.e-5:
            raise ValueError(f'LCAOMO columns are not orthonormal ({gram:.3g})')
        errors['mo'] = gram
    _check_molden_fock(title, coeff, out.get('FOCK'))
    return Archive(target, out['DENSITY'], out['OVERLAP'], out.get('FOCK'), coeff,
                   out.get('KINETIC'), out.get('NUCLEAR'), out.get('DIPOLE'),
                   title, groups.get('NBO', '').strip(), index, phase, mode, errors)
