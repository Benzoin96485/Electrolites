"""One spin state's SCF + gradient on its own GPU, in a child process.

The two states of an MECP search are independent at every step, so the
second can run on another GPU while this process computes the first.  A
thread with a second CuPy device context would share this process's
caches (DF tensors, grid and AO tables keyed by the molecule, Electrolites'
compiled-kernel tables) across devices; a child process started with
``spawn`` and ``CUDA_VISIBLE_DEVICES`` set to the other GPU shares nothing,
so it computes exactly what this process would.

    st = RemoteState(symbols, coords, state, method, dm0, gpu='1')
    st.submit(x)          # starts the SCF + gradient at x on GPU 1
    e1, g1 = scanner1(x)  # meanwhile, here
    e2, g2 = st.result()
    dm = st.make_rdm1()
    st.close()

``RemoteState`` is also a plain callable (``st(x)`` = submit + result) with
the ``.last`` dict of :func:`electrolites.isc.mecp.scanner`, so
:func:`electrolites.isc.mecp.optimize` takes it as either state and runs
the two concurrently.

This process itself must see one GPU only: GPU4PySCF spreads its J/K over
every GPU it sees (``__config__.num_devices``, fixed at import), so with
two visible the local state would compete with the remote one for the
second GPU (and Electrolites' non-DF K refuses several devices).
:func:`claim_first_gpu`, called before anything starts CUDA, narrows the
process to the first of its GPUs and keeps the others for remote states
(CUDA_VISIBLE_DEVICES names physical devices, so a child can be given a
GPU this process no longer sees).  The workflow's CLI does this with
``--mecp-parallel``.
"""
import multiprocessing as mp
import os
import subprocess
import sys
import traceback

import numpy as np


#: the GPUs this job may use, kept by :func:`claim_first_gpu`
GPUS_ENV = 'ELECTROLITES_ISC_GPUS'


def _split(v):
    return [s.strip() for s in v.split(',') if s.strip()]


def visible_gpus():
    """The GPUs this job may use, as CUDA_VISIBLE_DEVICES entries: those
    :func:`claim_first_gpu` kept, else CUDA_VISIBLE_DEVICES, else the CUDA
    ordinals (counted in a child process, so CUDA does not start here)."""
    if os.environ.get(GPUS_ENV):
        return _split(os.environ[GPUS_ENV])
    v = os.environ.get('CUDA_VISIBLE_DEVICES')
    if v is not None:
        return _split(v)
    try:
        out = subprocess.run(
            [sys.executable, '-c', 'import cupy; '
             'print(cupy.cuda.runtime.getDeviceCount())'],
            capture_output=True, text=True, timeout=120)
        return [str(i) for i in range(int(out.stdout.strip()))]
    except Exception:                                   # noqa: BLE001
        return []


def claim_first_gpu():
    """Narrow this process to the first GPU it may use and keep the full
    list for remote states; call before CUDA starts here (before GPU4PySCF
    is imported).  Returns the list."""
    gpus = visible_gpus()
    if len(gpus) > 1 and not os.environ.get(GPUS_ENV):
        if 'gpu4pyscf.__config__' in sys.modules:
            raise RuntimeError('claim_first_gpu: GPU4PySCF is already '
                               'initialised with every visible GPU')
        os.environ[GPUS_ENV] = ','.join(gpus)
        os.environ['CUDA_VISIBLE_DEVICES'] = gpus[0]
    return gpus


def local_gpu_count():
    """How many GPUs GPU4PySCF in this process works on (0 before it is
    imported)."""
    cfg = sys.modules.get('gpu4pyscf.__config__')
    return getattr(cfg, 'num_devices', 0) if cfg else 0


def _worker(conn, payload):
    try:
        if payload.get('omp'):
            os.environ['OMP_NUM_THREADS'] = str(payload['omp'])
        if payload.get('patch'):
            import electrolites
            electrolites.patch_all()
        from electrolites.isc import electronic as el, mecp as M
        symbols, x0 = payload['symbols'], payload['coords']
        state, method = payload['state'], payload['method']
        mf = el.make_scf(el.build_mol(symbols, x0, state, method), state, method)
        el.run_scf(mf, dm0=payload.get('dm0'), stability=False)
        sc = M.scanner(mf)
        conn.send(('ok', {'energy': float(mf.e_tot), 'converged': bool(mf.converged)}))
    except Exception:                                   # noqa: BLE001
        conn.send(('error', traceback.format_exc()))
        return
    while True:
        cmd, arg = conn.recv()
        try:
            if cmd == 'egrad':
                e, g = sc(np.asarray(arg))
                conn.send(('ok', (e, g, dict(sc.last))))
            elif cmd == 'dm':
                conn.send(('ok', el._np(sc.scanner.base.make_rdm1())))
            elif cmd == 'close':
                conn.send(('ok', None))
                return
            else:
                conn.send(('error', f'unknown command {cmd!r}'))
        except Exception:                               # noqa: BLE001
            conn.send(('error', traceback.format_exc()))


class RemoteState:
    """A spin state's SCF scanner in a child process on GPU ``gpu`` (a
    CUDA_VISIBLE_DEVICES entry).  Converges at ``coords`` from ``dm0``
    when started; see the module docstring."""

    def __init__(self, symbols, coords, state, method, dm0=None, gpu='1',
                 patch=True, omp=None):
        ctx = mp.get_context('spawn')
        self._conn, child = ctx.Pipe()
        payload = dict(symbols=list(symbols), coords=np.asarray(coords, float),
                       state=state, method=method, patch=patch, omp=omp,
                       dm0=None if dm0 is None else np.asarray(
                           dm0.get() if hasattr(dm0, 'get') else dm0))
        old = os.environ.get('CUDA_VISIBLE_DEVICES')
        os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
        try:
            self._proc = ctx.Process(target=_worker, args=(child, payload),
                                     daemon=True)
            self._proc.start()
        finally:
            if old is None:
                del os.environ['CUDA_VISIBLE_DEVICES']
            else:
                os.environ['CUDA_VISIBLE_DEVICES'] = old
        child.close()
        self.gpu = str(gpu)
        self.last = {}
        self._pending = False
        self.start_info = self._recv()

    def _recv(self):
        if not self._conn.poll(None):
            raise RuntimeError('the remote state worker did not answer')
        try:
            status, val = self._conn.recv()
        except EOFError:
            raise RuntimeError(f'the remote state worker on GPU {self.gpu} died '
                               f'(exit code {self._proc.exitcode})') from None
        if status != 'ok':
            raise RuntimeError(f'remote state worker on GPU {self.gpu}:\n{val}')
        return val

    def submit(self, coords):
        if self._pending:
            raise RuntimeError('a step is already pending')
        self._conn.send(('egrad', np.asarray(coords, dtype=float)))
        self._pending = True

    def result(self):
        self._pending = False
        e, g, info = self._recv()
        self.last = info
        return float(e), np.asarray(g, dtype=float)

    def __call__(self, coords):
        self.submit(coords)
        return self.result()

    def make_rdm1(self):
        self._conn.send(('dm', None))
        return self._recv()

    def close(self):
        if self._proc.is_alive():
            try:
                if self._pending:
                    self.result()
                self._conn.send(('close', None))
                self._recv()
            except Exception:                            # noqa: BLE001
                pass
            self._proc.join(timeout=30)
            if self._proc.is_alive():
                self._proc.terminate()
        self._conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
