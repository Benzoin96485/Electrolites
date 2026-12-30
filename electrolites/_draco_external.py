"""Isolated input/output interface to the user-installed DRACO executable."""
from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from pyscf.data import nist
from pyscf.data.elements import ELEMENTS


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


@dataclass(frozen=True)
class XTBCharges:
    """CEH charge provider. xTB 6.8 evaluates the optional derivative numerically."""

    executable: str
    step: float
    timeout: float = 60.

    def _run(self, z, x, charge, gradient):
        with TemporaryDirectory(prefix='el-xtb-ceh-') as tmp:
            folder = Path(tmp)
            (folder/'solute.xyz').write_text(_xyz(z, x))
            cmd = [self.executable, 'solute.xyz', '--chrg', str(int(charge)), '--ceh']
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

    def __call__(self, z, x, charge):
        if not np.isfinite(charge) or charge != int(charge) or (sum(z)-charge) % 2:
            raise ValueError('external CEH needs an integer charge and an even electron count')
        z, x = z.copy(), x.copy()
        q, _ = self._run(z, x, charge, False)

        @lru_cache(maxsize=1)
        def jacobian():
            repeated, jac = self._run(z, x, charge, True)
            if np.max(abs(repeated-q)) > 2.e-8:
                raise RuntimeError('CEH charges changed on the derivative call')
            return jac

        def pullback(bar):
            return np.einsum('j,jix->ix', bar, jacobian())

        return q, pullback
