"""Isolated interfaces to user-installed DRACO, xTB and tblite executables."""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import lru_cache
import json
from numbers import Real
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from pyscf.data import nist
from pyscf.data.elements import ELEMENTS

from . import _eeq


def program(executable, engine='DRACO'):
    key = 'ELECTROLITES_'+engine
    path = executable or os.getenv(key)
    if not path:
        raise FileNotFoundError(f'give a {engine} executable or set {key}')
    match = shutil.which(os.path.expanduser(os.fspath(path)))
    if match is None:
        raise FileNotFoundError(f'{engine} executable unavailable: {path!s}')
    return str(Path(match).resolve())


def parse(text, n):
    """High-precision Angstrom radii written to a fresh ORCA input, indexed from zero."""
    r = np.full(n, np.nan)
    for line in text.splitlines():
        if 'atomradii' not in line.lower():
            continue
        hit = re.fullmatch(r'\s*AtomRadii\(\s*(\d+)\s*,\s*([0-9.Ee+-]+)\s*\)\s*', line, re.I)
        if not hit:
            raise ValueError('malformed DRACO radius')
        i, value = int(hit[1]), float(hit[2])
        if i >= n or np.isfinite(r[i]):
            raise ValueError('unexpected or duplicate DRACO atom index')
        if not np.isfinite(value) or value <= 0:
            raise ValueError('invalid DRACO radius')
        r[i] = value
    if not np.isfinite(r).all():
        raise ValueError('DRACO did not write one radius per atom')
    return r/nist.BOHR


def _xyz(z, x):
    xyz = ''.join(f'{ELEMENTS[i]} {a:.16g} {b:.16g} {c:.16g}\n'
                  for i, (a, b, c) in zip(z, x*nist.BOHR))
    return f'{len(z)}\n\n{xyz}'


def _env():
    return dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')


def evaluate(executable, solvent, model, charges, z, x, charge, timeout):
    n = len(z)
    # Only DRACO runs. Its ORCA writer supplies more digits than stdout.
    with TemporaryDirectory(prefix='el-draco-') as tmp:
        (Path(tmp)/'solute.xyz').write_text(_xyz(z, x))
        inp = Path(tmp)/'model.inp'
        inp.write_text(f'! HF\n* xyzfile {charge} 1 solute.xyz\n')
        cmd = [executable, 'solute.xyz', '--solvent', solvent, '--rad', model,
               '--qmodel', charges, '--charge', str(charge), '--writeall',
               '--nodamp', '--verbose', '--prog', 'orca', inp.name]
        proc = subprocess.run(cmd, cwd=tmp, env=_env(), stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, errors='replace', timeout=timeout)
        if proc.returncode:
            raise RuntimeError(f'DRACO exited with status {proc.returncode}: {proc.stdout[-600:]}')
        for label, expected in [('Solvent', solvent), ('Radii', model),
                                ('Charge model', charges), ('Charge', str(charge))]:
            if not re.search(rf'^\s*{label}:\s*{re.escape(expected)}\s*$', proc.stdout, re.I | re.M):
                raise RuntimeError(f'DRACO did not confirm {label}={expected}')
        return parse(inp.read_text(), n)


def _ceh_state(z, charge, spin):
    """Validate the CEH-v2 occupations before tblite can replace or clip U."""
    for label, value in (('charge', charge), ('spin', spin)):
        if (isinstance(value, bool) or not isinstance(value, Real) or
                not np.isfinite(value) or value != int(value)):
            raise ValueError(f'CEH needs an integer {label}')
    charge, unpaired = int(charge), abs(int(spin))
    # Shared spatial orbitals, two Fermi levels. The sign just exchanges
    # alpha and beta. Count effective cores and s/sp/spd/spdf capacities
    # in the CEH basis, independently of ECPs in the electronic calculation.
    # See tblite v0.8.0 src/tblite/ceh/ceh.f90 and M6_DRACO_OPEN_CEH.md.
    core = np.select((z <= 2, z <= 10, z <= 18, z <= 29, z <= 36, z <= 47,
                      z <= 54, z <= 56, z <= 71, z <= 79, z <= 86),
                     (0, 2, 10, 18, 28, 36, 46, 54, z-3, 68, 78), default=86)
    valence = int((z-core).sum())-charge
    sp = (z <= 11) | np.isin(z, (19, 30, 37, 48, 55, 80, 87))
    nao = int(np.select((z <= 2, sp, z <= 88), (1, 4, 9), default=16).sum())
    if unpaired and ((58 <= z) & (z <= 70)).any():
        raise NotImplementedError('CEH cannot infer the valence spin of an f-in-core lanthanide')
    if (int(z.sum())-charge-unpaired) % 2 or (valence-unpaired) % 2:
        raise ValueError('CEH requires even electron count minus spin, including valence')
    if unpaired > valence or valence+unpaired > 2*nao:
        raise ValueError('charge or spin outside the CEH valence space')
    return charge, unpaired


@dataclass(frozen=True)
class CEHCharges(ABC):
    """Use a fixed molecular charge and spin for each independent pullback."""

    executable: str
    step: float
    timeout: float = 60.

    def __post_init__(self):
        if not np.isfinite([self.step, self.timeout]).all() or min(self.step, self.timeout) <= 0.:
            raise ValueError('CEH step and timeout must be positive and finite')

    @abstractmethod
    def _charges(self, z, x, charge, unpaired):
        """Return the atomic charges in electrons."""

    @abstractmethod
    def _jacobian(self, z, x, charge, unpaired, q):
        """Return the charge by atom by Cartesian derivative array."""

    def __call__(self, z, x, charge, *, spin=0):
        """Use PySCF's signed N_alpha - N_beta for all CEH calls."""
        z, x = _eeq.geometry(z, x)
        charge, unpaired = _ceh_state(z, charge, spin)
        z, x = z.copy(), x.copy()
        q = self._charges(z, x, charge, unpaired)

        @lru_cache(maxsize=1)
        def jacobian():
            return self._jacobian(z, x, charge, unpaired, q)

        def pullback(bar):
            return np.einsum('j,jix->ix', bar, jacobian())

        return q, pullback


class XTBCharges(CEHCharges):
    """xTB 6.8 evaluates the optional numerical derivative internally."""

    def _charges(self, z, x, charge, unpaired):
        if (z > 86).any():
            raise ValueError('xTB 6.8 initializes a GFN basis only through Z = 86')
        return self._run(z, x, charge, unpaired, False)[0]

    def _jacobian(self, z, x, charge, unpaired, q):
        repeated, jac = self._run(z, x, charge, unpaired, True)
        if np.max(abs(repeated-q)) > 2.e-8:
            raise RuntimeError('CEH charges changed on the derivative call')
        return jac

    def _run(self, z, x, charge, unpaired, gradient):
        with TemporaryDirectory(prefix='el-xtb-ceh-') as tmp:
            folder = Path(tmp)
            (folder/'solute.xyz').write_text(_xyz(z, x))
            cmd = [self.executable, 'solute.xyz', '--chrg', str(charge),
                   '--uhf', str(unpaired), '--ceh']
            if gradient:
                cmd.extend(('grad', f'{self.step:.16g}'))
            proc = subprocess.run(cmd, cwd=tmp, env=_env(), stdin=subprocess.DEVNULL,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, errors='replace', timeout=self.timeout)
            if proc.returncode or 'normal termination of xtb' not in proc.stdout.lower():
                raise RuntimeError(f'xTB CEH calculation failed: {proc.stdout[-600:]}')
            n = len(z)
            q = np.loadtxt(folder/'ceh.charges', ndmin=1)
            if q.shape != (n,) or not np.isfinite(q).all() or abs(q.sum()-charge) > n*1.e-8:
                raise ValueError('incomplete or inconsistent xTB CEH charges')
            if not gradient:
                return q, None
            file = folder/'ceh.charges.numgrad'
            if not file.is_file():
                raise RuntimeError('xTB did not return CEH derivatives. Use xTB 6.8 with tblite')
            dq = np.loadtxt(file, ndmin=1)
            if dq.size != 3*n*n or not np.isfinite(dq).all():
                raise ValueError('invalid xTB CEH derivative array')
            # One contiguous block of 3N nuclear derivatives per charge.
            return q, dq.reshape(n, n, 3)


class TBLiteCharges(CEHCharges):
    """CEH-v2 charge output at full JSON precision from tblite 0.8.0."""

    def _charges(self, z, x, charge, unpaired):
        with TemporaryDirectory(prefix='el-tblite-ceh-') as tmp:
            folder = Path(tmp)
            (folder/'solute.xyz').write_text(_xyz(z, x))
            cmd = [self.executable, 'guess', '--method', 'ceh', '--etemp-guess', '4000',
                   '--charge', str(charge), '--spin', str(unpaired), '--json', 'ceh.json',
                   'solute.xyz']
            proc = subprocess.run(cmd, cwd=tmp, env=_env(), stdin=subprocess.DEVNULL,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, errors='replace', timeout=self.timeout)
            path = folder/'ceh.json'
            if proc.returncode or not path.is_file():
                raise RuntimeError('tblite CEH requires the 0.8.0 CLI with JSON output. '
                                   f'Calculation failed: {proc.stdout[-600:]}')
            data = json.loads(path.read_text())
            if not isinstance(data, dict) or data.get('version') != '0.8.0':
                raise ValueError('expected tblite 0.8.0 CEH JSON output')
            q = np.asarray(data.get('charges'))
            if (q.dtype.kind not in 'iuf' or q.shape != z.shape or not np.isfinite(q).all()
                    or abs(q.sum()-charge) > len(z)*1.e-10):
                raise ValueError('incomplete or inconsistent tblite CEH charges')
            return q.astype(float, copy=False)

    def _jacobian(self, z, x, charge, unpaired, q):
        # Keep all 3N columns independent, as in the xTB stencil. Forward
        # and backward calls get distinct workspaces and identical spins.
        jac = np.empty((len(z),)+x.shape)
        for i, axis in np.ndindex(x.shape):
            dx = np.zeros_like(x)
            dx[i, axis] = self.step
            plus = self._charges(z, x+dx, charge, unpaired)
            minus = self._charges(z, x-dx, charge, unpaired)
            jac[:, i, axis] = (plus-minus)/(2.*self.step)
        return jac
