"""Closed-shell single points via the external MRCC program.

This writes the spatial-orbital fort.55 / fort.56 interface, with explicit
core contraction and an independent determinant energy check. The executable
is a separate installation. See docs/M6_MRCC.md for the validation boundary.
"""
from dataclasses import dataclass
from numbers import Integral, Real
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import tempfile

import h5py
import numpy as np
from pyscf import ao2mo, scf


# (highest excitation rank, MRCC equation selector), see M6_MRCC.md.
_METHODS = {'CC3': (3, 7)}
for _rank in range(2, 7):
    _ranks = 'SDTQPH'[:_rank]
    _METHODS['CI'+_ranks] = (_rank, 0)
    _METHODS['CC'+_ranks] = (_rank, 1)
    if _rank >= 3:
        _prefix = 'CC'+_ranks[:-1]
        _last = _ranks[-1]
        _METHODS[f'{_prefix}[{_last}]'] = (_rank, 2)
        _METHODS[f'{_prefix}({_last})'] = (_rank, 3)
        _METHODS[f'{_prefix}({_last})_L'] = (_rank, 4)
        _METHODS['CC'+_ranks+'-1A'] = (_rank, 5)
        _METHODS['CC'+_ranks+'-1B'] = (_rank, 6)


@dataclass(frozen=True)
class Input:
    method: str
    norb: int
    nelec: int
    frozen: int
    e_ref: float
    e_core: float
    etol: int
    memory_mb: int


@dataclass(frozen=True)
class Result:
    method: str
    e_tot: float
    e_ref: float
    version: str | None
    workdir: Path | None

    @property
    def e_corr(self):
        return self.e_tot - self.e_ref


class MRCCError(RuntimeError):
    """Failed invocation, incomplete run or inconsistent MRCC result."""


def _integer(name, value, lower, upper):
    if not isinstance(value, Integral) or isinstance(value, bool) or not lower <= value <= upper:
        raise ValueError(f'{name} must be an integer between {lower} and {upper}')
    return int(value)


def _method(name):
    if not isinstance(name, str) or name.upper() not in _METHODS:
        raise ValueError(f'unsupported MRCC method {name!r}')
    return name.upper()


def _reference(mf, method, frozen, etol, memory_mb):
    method = _method(method)
    etol = _integer('etol', etol, 1, 15)
    memory_mb = _integer('memory_mb', memory_mb, 1, 2**31 - 1)
    if (not isinstance(mf, scf.hf.RHF) or hasattr(mf, 'xc') or mf.mol.spin
            or getattr(mf, 'with_df', None) is not None or getattr(mf, 'with_solvent', None)
            or getattr(mf.mol, 'dimension', 0)):
        raise ValueError('MRCC requires a conventional closed-shell molecular RHF reference')
    if not mf.converged:
        raise ValueError('MRCC requires a converged RHF reference')
    c, eps, occ = map(np.asarray, (mf.mo_coeff, mf.mo_energy, mf.mo_occ))
    nocc = mf.mol.nelectron // 2
    if (c.ndim != 2 or c.shape[0] != mf.mol.nao or eps.shape != (c.shape[1],)
            or occ.shape != eps.shape or mf.mol.nelectron != 2*nocc or nocc < 1
            or nocc >= len(occ) or not np.all(occ[:nocc] == 2) or np.any(occ[nocc:] != 0)
            or not all(np.isrealobj(a) and np.isfinite(a).all() for a in (c, eps, occ))
            or not isinstance(mf.e_tot, Real) or not np.isfinite(mf.e_tot)):
        raise ValueError('expected real finite occupied then virtual RHF orbitals')
    frozen = _integer('frozen', frozen, 0, nocc - 1)
    if frozen and eps[:frozen].max() > eps[frozen:nocc].min() + 1.e-8:
        raise ValueError('frozen orbitals must be the lowest occupied orbitals')
    nelec = 2*(nocc-frozen)
    if _METHODS[method][0] > min(nelec, 2*(len(occ)-nocc)):
        raise ValueError('excitation rank exceeds the occupied or virtual spin space')
    if not np.allclose(c.T @ mf.get_ovlp() @ c, np.eye(len(occ)), atol=1.e-7, rtol=0):
        raise ValueError('orbitals are not orthonormal')
    h = mf.get_hcore()
    fock = h + mf.get_veff(dm=mf.make_rdm1())
    if not np.allclose(c.T @ fock @ c, np.diag(eps), atol=1.e-5, rtol=0):
        raise ValueError('MRCC requires canonical RHF orbitals')
    e_core = float(mf.energy_nuc())
    active = c[:, frozen:]
    if frozen:
        core = c[:, :frozen]
        dm = 2 * core @ core.T
        heff = h + mf.get_veff(dm=dm)
        e_core += .5 * np.einsum('pq,qp->', dm, h+heff)
    else:
        heff = h
    spec = Input(method, active.shape[1], nelec, frozen, float(mf.e_tot),
                 float(e_core), etol, memory_mb)
    return spec, active, active.T @ heff @ active


def _control(spec, path):
    rank, selector = _METHODS[spec.method]
    # C1, one ground-state singlet, real canonical spatial orbitals.
    fields = (rank, 1, 0, 0, selector, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0,
              spec.etol, 0, 0, '0.00', 0, spec.memory_mb)
    occ = ['2'] * (spec.nelec//2) + ['0'] * (spec.norb - spec.nelec//2)
    with path.open('x') as out:
        out.write(' '.join(map(str, fields)) + '\n')
        out.write('ex.lev, nsing, ntrip, rest, CC/CI, dens, conver, symm, diag, CS, '
                  'spatial, HF, ndoub, nacto, nactv, tol, maxex, sacc, freq, dboc, mem\n')
        out.write(' '.join(occ) + '\n')


def _pair(i, j):
    return i*(i+1)//2 + j


def _integrals(spec, h, eri, out):
    """Serialize real eightfold chemists' ERIs, checking the determinant in flight."""
    n, no = spec.norb, spec.nelec//2
    i, j = np.tril_indices(n)
    if (eri.shape != (len(i), len(i)) or not np.isfinite(h).all()
            or not np.allclose(h, h.T, atol=1.e-10, rtol=0)):
        raise ValueError('invalid transformed integrals')
    out.write(f'{n} {spec.nelec}\n' + ' '.join(['1']*n) + '\n150000\n')
    ref = spec.e_core + 2*np.trace(h[:no, :no])
    occ_diag = [_pair(k, k) for k in range(no)]
    for ij, (a, b) in enumerate(zip(i, j)):
        row = eri[ij, :ij+1]
        if not np.isfinite(row).all():
            raise ValueError('non-finite two-electron integral')
        if a < no:
            if a == b:
                ref += row[ij] + 4*row[occ_diag[:a]].sum()
            else:
                ref -= 2*row[ij]
        for kl in np.flatnonzero(row):
            out.write(f'{row[kl]: .20E} {a+1} {b+1} {i[kl]+1} {j[kl]+1}\n')
    for a, b in zip(i, j):
        out.write(f'{h[a,b]: .20E} {a+1} {b+1} 0 0\n')
    out.write(f'{spec.e_core: .20E} 0 0 0 0\n')
    if not np.isfinite(ref) or abs(ref - spec.e_ref) > 1.e-7:
        raise ValueError(f'exported RHF determinant energy {ref} disagrees with {spec.e_ref}')


def _export(mf, folder, spec, active, h):
    # Keep the full pair matrix on disk. Only one triangular row is needed.
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        path = str(Path(tmp)/'integrals.h5')
        ao2mo.kernel(mf.mol, active, erifile=path, compact=True, max_memory=mf.max_memory)
        with h5py.File(path, 'r') as data, (folder/'fort.55').open('x') as out:
            _integrals(spec, h, data['eri_mo'], out)
    _control(spec, folder/'fort.56')


def write_input(mf, directory, method='CCSDT', *, frozen=0, etol=9, memory_mb=4096):
    """Create a new directory with fort.55 and fort.56. Return input metadata.

    frozen counts doubly occupied core orbitals. etol is the exponent in
    10**(-etol). memory_mb refers to MRCC. PySCF uses mf.max_memory.
    """
    args = _reference(mf, method, frozen, etol, memory_mb)
    folder = Path(directory)
    folder.mkdir()
    try:
        _export(mf, folder, *args)
    except BaseException:
        shutil.rmtree(folder)
        raise
    return args[0]


_FATAL = re.compile(
    r'fatal error|error at the termination|segmentation fault|(?:failed to|did not) converge'
    r'|not converged|program will stop|no such file or directory|abnormal termination',
    re.IGNORECASE)
_RELEASE = re.compile(
    r'\b(?:MRCC (?:program )?version|release date)\s*[:=]?\s*([^\r\n*]+)', re.IGNORECASE)


def _number(field):
    try:
        x = float(field.replace('D', 'E').replace('d', 'e'))
    except ValueError as exc:
        raise MRCCError(f'invalid energy field {field!r}') from exc
    if not np.isfinite(x) or x == 0:
        raise MRCCError('zero or non-finite MRCC energy')
    return x


def _result(log, iface, spec, workdir):
    error = _FATAL.search(log)
    if error:
        raise MRCCError(f'MRCC failure marker: {error[0]}')
    if not re.search(r'\bnormal termination of mrcc\b', log, re.IGNORECASE):
        raise MRCCError('missing normal MRCC termination')
    version = _RELEASE.search(log)
    energies = []
    for line in iface.splitlines():
        fields = line.split()
        # Other rows can contain intermediate methods. Never use the last row blindly.
        if len(fields) < 2 or fields[1].upper() != spec.method:
            continue
        if len(fields) < 6:
            raise MRCCError('truncated MRCC iface record')
        energies.append(_number(fields[5]))
    if not energies:
        raise MRCCError(f'no {spec.method} energy in MRCC iface')
    printed = re.findall(r'\bTotal\s+' + re.escape(spec.method) +
                         r'\s+energy\s*\[au\]\s*:\s*(\S+)', log, re.IGNORECASE)
    if any(abs(x-energies[0]) > 1.e-8 for x in energies[1:]+list(map(_number, printed))):
        raise MRCCError(f'inconsistent {spec.method} energies')
    return Result(spec.method, energies[0], spec.e_ref,
                  version[1].strip() if version else None, workdir)


def _invoke(executable, folder, timeout, threads):
    # Some releases use the existence of iface to select external input.
    (folder/'iface').touch(exist_ok=False)
    env = os.environ.copy()
    env['PATH'] = str(executable.parent) + os.pathsep + env.get('PATH', '')
    env['TMPDIR'] = str(folder)
    if threads is not None:
        env['OMP_NUM_THREADS'] = env['MKL_NUM_THREADS'] = str(threads)
    log = folder/'mrcc.log'
    with log.open('xb') as stream:
        with subprocess.Popen([str(executable)], cwd=folder, env=env,
                              stdin=subprocess.DEVNULL, stdout=stream,
                              stderr=subprocess.STDOUT, start_new_session=True) as proc:
            try:
                code = proc.wait(timeout=timeout)
            except BaseException as exc:
                # dmrcc starts child programs. Stop the whole process group
                # before removing a failed run's scratch directory.
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
                if isinstance(exc, subprocess.TimeoutExpired):
                    raise MRCCError(f'MRCC timed out after {timeout} seconds') from exc
                raise
    if code:
        raise MRCCError(f'dmrcc exited with status {code}')
    iface = folder/'iface'
    if not iface.is_file():
        raise MRCCError('missing MRCC iface result')
    return log.read_text(errors='replace'), iface.read_text(errors='replace')


def run(mf, method='CCSDT', *, frozen=0, etol=9, memory_mb=4096, executable=None,
        scratch=None, keep=False, timeout=None, threads=None):
    """Run dmrcc in a fresh directory and return a checked single-point Result.

    Set executable or ELECTROLITES_MRCC to a local dmrcc, or put dmrcc on PATH.
    scratch is an existing parent directory. keep=True retains the complete
    run including on failure. timeout is in seconds for the external program.
    """
    if not isinstance(keep, bool):
        raise ValueError('keep must be a boolean')
    if timeout is not None and (not isinstance(timeout, Real) or isinstance(timeout, bool)
                                or not np.isfinite(timeout) or timeout <= 0):
        raise ValueError('timeout must be a positive finite number of seconds')
    if threads is not None:
        threads = _integer('threads', threads, 1, 2**31 - 1)
    if executable is None:
        executable = os.environ.get('ELECTROLITES_MRCC', 'dmrcc')
    path = shutil.which(os.fspath(executable))
    if path is None:
        raise FileNotFoundError(f'could not find executable dmrcc at {executable!r}')
    path = Path(path).absolute()
    args = _reference(mf, method, frozen, etol, memory_mb)
    folder = Path(tempfile.mkdtemp(prefix='mrcc-', dir=scratch)).resolve()
    try:
        _export(mf, folder, *args)
        log, iface = _invoke(path, folder, timeout, threads)
        return _result(log, iface, args[0], folder if keep else None)
    except (MRCCError, OSError) as exc:
        if keep:
            raise MRCCError(f'{exc} (files in {folder})') from exc
        raise
    finally:
        if not keep:
            shutil.rmtree(folder)
