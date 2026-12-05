"""One optional strict restart when a direct molecular SCF levels off."""
from collections import deque
from contextlib import contextmanager
from math import isfinite


class Plateau:
    def __init__(self, window=4, minimum_cycles=12):
        self.recent = deque(maxlen=window)
        self.minimum_cycles = minimum_cycles

    def __call__(self, env):
        mf = env["mf"]
        tol = mf.conv_tol
        grad_tol = env["conv_tol_grad"]
        delta = abs(float(env["e_tot"]) - float(env["last_hf_e"]))
        grad = float(env["norm_gorb"])
        tight = getattr(mf, "_fastscfscreen_phase", "tight") == "tight"
        self.recent.append(tight and isfinite(delta) and isfinite(grad)
                           and delta <= 1000 * tol and grad <= grad_tol)
        return (env["cycle"] + 1 >= self.minimum_cycles
                and len(self.recent) == self.recent.maxlen and all(self.recent)
                and delta >= tol)


@contextmanager
def _temporary(mf, **changes):
    missing = object()
    old = {key: mf.__dict__.get(key, missing) for key in changes}
    try:
        for key, value in changes.items():
            setattr(mf, key, value)
        yield
    finally:
        for key, value in old.items():
            if value is missing:
                mf.__dict__.pop(key, None)
            else:
                setattr(mf, key, value)


@contextmanager
def strict_builds(mf, full_fock=False):
    """Use the target integral threshold and optionally discard every incremental potential."""
    changes = {}
    if full_fock:
        original = mf.get_veff

        def rebuild(mol=None, dm=None, dm_last=None, vhf_last=None, hermi=1):
            return original(mol, dm, None, None, hermi)

        changes["get_veff"] = rebuild
    with _temporary(mf, _fastscfscreen_tight_only=True, **changes):
        yield


def continue_tight(mf, dm, max_cycle, *, history=None, shift=0.0, callback=None, full_fock=False):
    """Rebuild the seed at full precision. full_fock also rebuilds every subsequent update."""
    diis = history if history is not None else bool(mf.diis)
    with strict_builds(mf, full_fock), _temporary(
            mf, diis=diis, max_cycle=max_cycle, level_shift=shift, callback=callback):
        return mf.kernel(dm0=dm)


class _Restart(Exception):
    pass


def kernel(mf, dm0=None, *, keep_diis=False, shift=0.0, watcher=None, full_fock=False):
    """Use the caller's cycle budget and convergence tests across both segments."""
    watch = Plateau() if watcher is None else watcher
    previous = mf.callback
    state = {}

    def callback(env):
        if previous is not None:
            previous(env)
        cycle = env["cycle"] + 1
        if cycle < mf.max_cycle and watch(env):
            state.update(dm=env["dm"], cycle=cycle,
                         history=env["mf_diis"] if keep_diis else None)
            raise _Restart

    try:
        with _temporary(mf, callback=callback):
            return mf.kernel(dm0=dm0)
    except _Restart:
        pass

    def resumed(env):
        if previous is not None:
            env = dict(env, cycle=env["cycle"] + state["cycle"])
            previous(env)

    energy = continue_tight(mf, state["dm"], mf.max_cycle - state["cycle"],
                            history=state["history"], shift=shift, callback=resumed, full_fock=full_fock)
    mf.cycles += state["cycle"]
    return energy
