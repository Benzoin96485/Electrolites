"""Validated single-writer checkpoints for displaced VPT2 Hessians.

The identity archive binds the centre, the centre binds one orientation
of the harmonic modes, and each displacement belongs to those modes.
Only checked, complete numeric records are published. No pickled input.
"""
from contextlib import contextmanager
import hashlib
import json
from numbers import Integral, Real
import os
from pathlib import Path
import tempfile
from zipfile import BadZipFile

import numpy as np
import pyscf
from pyscf.gto import mole

from ._population import array_module, host, real_array

# Bump when coordinates, units, sampling or the electronic evaluator change.
_SCHEMA = 'electrolites-vpt2-1'


class ForceFieldIncomplete(RuntimeError):
    """A requested budget stopped before the next uncached Hessian."""

    def __init__(self, path, point, new, reused):
        self.path = path
        self.point = point
        self.new_points = new
        self.reused_points = reused
        super().__init__(f'VPT2 checkpoint {path}: completed {new} new and {reused} reused '
                         f'points, resume to compute {point}')


def _digest(data):
    """Unambiguous representation of a collection of named arrays."""
    code = hashlib.sha256()
    for key, raw in sorted(data.items()):
        value = np.asarray(raw)
        if value.dtype.kind not in 'biufU':
            raise ValueError(f'unsupported VPT2 checkpoint array {key}')
        meta = json.dumps([key, value.dtype.str, value.shape]).encode('utf8')
        code.update(len(meta).to_bytes(8, 'big'))
        code.update(meta)
        if value.size:
            code.update(memoryview(np.ascontiguousarray(value)).cast('B'))
    return code.hexdigest()


def _read(path, parent):
    try:
        with np.load(path, allow_pickle=False) as archive:
            data = dict(archive)
        digest = data.pop('_digest').item()
        if digest != _digest(data) or data.pop('_record').item() != path.stem:
            raise ValueError('checksum or point label')
        source = data.pop('_parent').item()
    except (OSError, BadZipFile, KeyError, ValueError, EOFError, TypeError) as error:
        raise ValueError(f'corrupt VPT2 checkpoint record {path}') from error
    if source != parent:
        raise ValueError(f'VPT2 checkpoint {path} belongs to a different reference or mode basis')
    return data, digest


def _write(path, parent, data):
    """Publish one whole archive by same-directory rename, then sync the directory."""
    record = dict(data, _record=path.stem, _parent=parent)
    digest = _digest(record)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix='.vpt2-', suffix='.tmp')
    try:
        with os.fdopen(fd, 'wb') as stream:
            np.savez(stream, _digest=digest, **record)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
        folder = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(folder)
        finally:
            os.close(folder)
    finally:
        Path(name).unlink(missing_ok=True)
    return digest


def _name(obj):
    kind = type(obj)
    return f'{kind.__module__}.{kind.__qualname__}'


def _setting(x):
    """Encode only stable model settings, including the selected grid algorithms."""
    if isinstance(x, (tuple, list)):
        return [_setting(v) for v in x]
    if isinstance(x, dict):
        return sorted([str(k), _setting(v)] for k, v in x.items())
    if x is None or isinstance(x, str):
        return x
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, Integral):
        return int(x)
    if isinstance(x, Real):
        return float(x)
    if callable(x):
        mod = getattr(x, '__module__', '') or ''
        if mod.startswith(('pyscf.', 'gpu4pyscf.')) and hasattr(x, '__qualname__'):
            return mod+'.'+x.__qualname__
        raise ValueError('custom SCF or grid functions require a custom evaluate and evaluator_id')
    if hasattr(x, 'dtype'):
        return _digest({'array': host(x)})
    raise ValueError(f'unsupported VPT2 checkpoint setting {_name(x)}')


def _options(obj, names):
    return {key: _setting(getattr(obj, key, None)) for key in names.split()}


def _scf_state(ref, meta):
    """Fingerprint a built-in SCF Hamiltonian separately from the converged state."""
    from .multipole import _reference

    _reference(ref, 1.e-11, 80)
    if hasattr(ref, 'field_components') or getattr(ref, 'with_df', None) is not None:
        raise NotImplementedError('VPT2 restart requires unperturbed SCF without density fitting')
    if not _name(ref).startswith(('pyscf.scf.', 'pyscf.dft.', 'gpu4pyscf.scf.', 'gpu4pyscf.dft.')):
        raise ValueError('use a custom evaluate and evaluator_id for a modified SCF class')
    meta['method'] = _name(ref)
    if array_module(ref.mo_coeff) is not np:
        import gpu4pyscf
        meta['gpu4pyscf'] = gpu4pyscf.__version__
    meta['scf'] = _options(ref, 'xc nlc disp conv_tol conv_tol_grad max_cycle direct_scf '
                               'direct_scf_tol damp level_shift small_rho_cutoff '
                               'kernel get_hcore get_veff get_jk gen_response nuc_grad_method Hessian')
    if hasattr(ref, 'xc'):
        meta['numint'] = _name(ref._numint)
        if (not meta['numint'].startswith(('pyscf.dft.', 'gpu4pyscf.dft.'))
                or any(callable(v) for v in vars(ref._numint).values())):
            raise ValueError('custom XC integration requires a custom evaluate and evaluator_id')
        meta['omega'] = _setting(getattr(ref._numint, 'omega', None))
        for name in ('grids', 'cphf_grids'):
            grid = getattr(ref, name, None)
            if grid is not None:
                meta[name] = dict(kind=_name(grid), **_options(
                    grid, 'level prune radi_method radii_adjust atomic_radii atom_grid '
                          'becke_scheme alignment cutoff symmetry sort_grids coords weights'))
    # MO phases and rotations in degenerate occupied spaces need not match.
    return {k: real_array(np, host(v), k) for k, v in {
        'density': ref.make_rdm1(), 'energy': ref.e_tot, 'orbital_energies': ref.mo_energy,
        'occupations': ref.mo_occ, 'core': ref.get_hcore()}.items()}


def _integrals(mol):
    """Fingerprint the actual shells in AO order, independent of buffer layout.

    PySCF can allocate the exponent/coefficient blocks for the elements
    in a different order in each Python process. Keep the entries addressed
    by the integral tables, never their offsets or mutable scratch slots.
    """
    data = dict(charges=mol.atom_charges(), models=mol._atm[:, mole.NUC_MOD_OF],
                zeta=mol._env[mol._atm[:, mole.PTR_ZETA]])
    for kind, shells in (('basis', mol._bas), ('ecp', mol._ecpbas)):
        data[kind] = shells[:, :mole.PTR_EXP]
        for i, shell in enumerate(shells):
            nexp = int(shell[mole.NPRIM_OF])
            # In an ECP table NCTR_OF stores the radial power.
            ncoeff = nexp if kind == 'ecp' else nexp*int(shell[mole.NCTR_OF])
            exp, coeff = shell[mole.PTR_EXP], shell[mole.PTR_COEFF]
            data[f'{kind}_{i}_exp'] = mol._env[exp:exp+nexp]
            data[f'{kind}_{i}_coeff'] = mol._env[coeff:coeff+ncoeff]
    return _digest(data)


def _identity(ref, custom, evaluator_id, mass, step, harmonic):
    mol = getattr(ref, 'mol', ref)
    if evaluator_id is not None and (not isinstance(evaluator_id, str) or not evaluator_id.strip()):
        raise ValueError('evaluator_id must be a nonempty string')
    if custom and evaluator_id is None:
        raise ValueError('custom evaluate requires an evaluator_id identifying the complete model')
    meta = dict(schema=_SCHEMA, evaluator_id=evaluator_id, pyscf=pyscf.__version__,
                source='custom' if custom else 'scf', step=step,
                molecule=_options(mol, 'cart charge spin nelectron omega symmetry groupname'),
                coords_bohr=mol.atom_coords().tolist(), masses_amu=mass.tolist(),
                labels=[mol.atom_symbol(i) for i in range(mol.natm)])
    meta['integrals'] = _integrals(mol)
    if harmonic is not None:
        meta['harmonic'] = _digest(dict(hessian=harmonic[0], polar=harmonic[1]))
    # A callback on a Mole is fully identified by its explicit model
    # label. If a reference object is supplied also validate its state.
    state = {} if ref is mol else _scf_state(ref, meta)
    return dict(settings=json.dumps(meta, sort_keys=True, allow_nan=False), **state)


def _validate(saved, current, path):
    old = json.loads(saved['settings'].item())
    new = json.loads(current['settings'])
    changes = sorted(k for k in old.keys() | new.keys() if k not in old or k not in new
                     or old[k] != new[k])
    if changes or saved.keys() != current.keys():
        raise ValueError(f'VPT2 checkpoint {path} does not match the requested model '
                         f'({", ".join(changes) or "state arrays"})')
    # Explicitly limit cross-process SCF round-off, especially on GPUs.
    for key, tol in [('density', 1.e-10), ('energy', 1.e-11), ('orbital_energies', 1.e-10),
                     ('occupations', 0.), ('core', 1.e-13)]:
        if key in saved and (saved[key].shape != current[key].shape or not np.allclose(
                saved[key], current[key], rtol=0., atol=tol)):
            raise ValueError(f'VPT2 checkpoint {path} has different reference {key}')


class _Points:
    def __init__(self, path, budget, identity):
        self.root = path
        self.budget = budget
        self.new = self.reused = 0
        header = path/'reference.npz'
        if header.exists():
            saved, self.parent = _read(header, _SCHEMA)
            _validate(saved, identity, path)
        else:
            if any(p.name != '.vpt2.lock' and not (p.name.startswith('.vpt2-')
                   and p.suffix == '.tmp') for p in path.iterdir()):
                raise ValueError(f'expected an empty VPT2 checkpoint directory or reference.npz in {path}')
            self.parent = _write(header, _SCHEMA, identity)

    def sample(self, key, coords, evaluate):
        path = self.root/(key+'.npz')
        if path.exists():
            data, digest = _read(path, self.parent)
            if not np.array_equal(data['coords'], coords):
                raise ValueError(f'different displacement coordinates for VPT2 point {key}')
            h, p, e = data['h'], data['p'], data['e'].item()
            self.reused += 1
        else:
            if self.budget is not None and self.new >= self.budget:
                raise ForceFieldIncomplete(self.root, key, self.new, self.reused)
            h, p, e = evaluate(coords.copy())
            digest = _write(path, self.parent, dict(coords=coords, h=h, p=p, e=e))
            self.new += 1
        if key == 'centre':
            self.parent = digest
        return h, p, e

    def modes(self, make):
        """Restore the very same displacements even in a degenerate subspace."""
        path = self.root/'modes.npz'
        if path.exists():
            data, self.parent = _read(path, self.parent)
            return data['omega'], data['modes']
        omega, modes = make()
        self.parent = _write(path, self.parent, dict(omega=omega, modes=modes))
        return omega, modes


@contextmanager
def checkpoint(path, max_new_points, **settings):
    """Hold a nonblocking advisory lock through the entire read/extend cycle."""
    import fcntl

    if max_new_points is not None and (isinstance(max_new_points, bool)
            or not isinstance(max_new_points, Integral) or max_new_points < 0):
        raise ValueError('max_new_points must be a nonnegative integer')
    if not isinstance(path, (str, os.PathLike)) or not str(path).strip():
        raise ValueError('checkpoint must be a directory path')
    identity = _identity(**settings)
    root = Path(path)
    if root.exists() and not root.is_dir():
        raise ValueError('checkpoint must be a directory path')
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (root/'.vpt2.lock').open('a+b') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f'VPT2 checkpoint {path} is already in use') from error
        yield _Points(root, max_new_points, identity)
