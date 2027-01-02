"""Orbital BFGS/BDIIS and unscaled AH or Newton finalizers for molecular SCF.

These are opt-in local solvers for PySCF and GPU4PySCF. The default opening
uses projected orbital DIIS at fixed occupations. A pure local run returns the
last accepted orbitals to the caller after a failed finalizer.

    from electrolites import smartscf
    result = smartscf.kernel(mf, method='ah')
    result = smartscf.kernel(mf, method='nr', start='local',
                             mo_coeff=mf.mo_coeff, mo_occ=mf.mo_occ)

See docs/M1_SMARTSCF.md for the ORCA 7 comparison and solver choices.
"""
from collections import deque
from numbers import Integral, Real

import numpy as np

from . import trah
from ._smartscf_kdiis import KDIIS
from ._smartscf_start import Opening
from ._population import array_module, host, real_array
from .scf_recovery import strict_builds

__all__ = ['kernel']


class _Secants:
    """Limited-memory inverse BFGS in the moving occupied/virtual frames."""

    def __init__(self, limit):
        self.pairs = deque(maxlen=limit)

    def add(self, s, y):
        sy = float(s @ y)
        # Ill-resolved and negative curvature updates destroy the
        # positive definiteness used by the descent check.
        if not np.isfinite(sy) or sy <= 1.e-8*np.sqrt(float(s @ s)*float(y @ y)):
            return False
        self.pairs.append((s, y, 1./sy))
        return True

    def apply(self, g, inverse):
        q, alpha = g.copy(), []
        for s, y, rho in reversed(self.pairs):
            a = rho*(s @ q)
            alpha.append(a)
            q -= a*y
        z = inverse(q)
        for (s, y, rho), a in zip(self.pairs, reversed(alpha)):
            z += (a-rho*(y @ z))*s
        return z


class _Pulay:
    """Extrapolate proposed endpoints relative to the last accepted point."""

    def __init__(self, limit):
        self.data = deque(maxlen=limit)

    def clear(self):
        self.data.clear()

    def move(self, step):
        # The free orbital labels stay fixed during the local solve. Use
        # additive tangent coordinates locally and forget distant frames.
        if float(step @ step) > .04:
            self.data.clear()
        else:
            for _, end in self.data:
                end -= step

    def propose(self, g, step):
        xp = array_module(g)
        self.data.append((g, step.copy()))
        while len(self.data) >= 2:
            gradients, ends = zip(*self.data)
            a = xp.stack(gradients)
            gram = host(a @ a.T)
            n = len(gram)
            scale = abs(gram).max()
            if not scale or not np.isfinite(scale):
                self.data.popleft()
                continue
            # Constrained minimization with a small regularizer. Only
            # this history-sized Gram matrix goes to the host.
            b = np.ones((n+1, n+1))
            b[:-1, :-1] = gram/scale + 1.e-14*np.eye(n)
            b[-1, -1] = 0.
            try:
                coef = np.linalg.solve(b, np.eye(n+1)[-1])[:-1]
            except np.linalg.LinAlgError:
                self.data.popleft()
                continue
            if np.max(abs(coef)) <= 10.:
                trial = xp.asarray(coef) @ xp.stack(ends)
                if float(trial @ g) < 0 and float(trial @ trial) <= 16*float(step @ step):
                    return trial
            self.data.popleft()
        return None


class _Inverse:
    """Positive diagonal preconditioner with an optional exact active block."""

    def __init__(self, point, active, space=None):
        xp = point.model.xp
        diag = point.diagonal()
        self.diag = xp.maximum(diag, .05)
        self.index = xp.argsort(abs(diag))[:active]
        self.products = 0
        self.minimum = None
        if len(self.index):
            v = xp.zeros((len(self.index), point.model.size))
            v[xp.arange(len(v)), self.index] = 1.
            if space is None:
                h = host(point.product(v)[:, self.index])
            else:
                space.add(v)
                h = space.reduced()[0]
            self.products = len(v)
            w, u = np.linalg.eigh(.5*(h+h.T))
            self.minimum = float(w[0])
            self.block = xp.asarray((u/np.maximum(w, .01)) @ u.T)

    def __call__(self, x):
        z = x/self.diag
        if self.products:
            z[self.index] = self.block @ x[self.index]
        return z


class _LocalFailure(Exception):
    """The projected local model cannot supply a reliable step."""


def _projected(h, g, method):
    """Unscaled AH or true NR in an orthonormal Krylov space."""
    h = .5*(h+h.T)
    w = np.linalg.eigvalsh(h)
    if w[0] < -.5e-5:
        raise _LocalFailure('negative_curvature')
    if method == 'nr':
        if w[0] <= 1.e-12*max(1., w[-1]):
            raise _LocalFailure('singular_hessian')
        return np.linalg.solve(h, -g), 0.
    # The leading entry fixes the normalization. A root confined to the
    # Hessian block cannot be used as an orbital correction.
    a = np.empty((len(g)+1, len(g)+1))
    a[1:, 1:] = h
    a[0, 1:] = a[1:, 0] = g
    a[0, 0] = 0.
    e, u = np.linalg.eigh(a)
    if abs(u[0, 0]) < 1.e-10:
        raise _LocalFailure('zero_reference_weight')
    return u[1:, 0]/u[0, 0], float(e[0])


def _krylov(point, method, active, max_micro, tol):
    """Compute one local step and check its *full-space* residual."""
    space = trah._Space(point, None)
    xp = point.model.xp
    inverse = _Inverse(point, min(active, max_micro-1), space)
    space.add(inverse(point.g)[None])
    info = dict(minimum=inverse.minimum, residual=None)
    while len(space.v):
        info['products'] = space.products
        h, g = space.reduced()
        try:
            y, shift = _projected(h, g, method)
        except (_LocalFailure, np.linalg.LinAlgError) as err:
            return None, dict(info, reason=str(err))
        c = xp.asarray(y)
        x = c @ space.v
        r = point.g + c @ space.hv - shift*x
        residual = float(xp.linalg.norm(r))
        info.update(residual=residual, shift=shift)
        if np.isfinite(residual) and residual <= tol:
            return x, info
        if space.products >= max_micro or not space.add(inverse(r)[None]):
            break
    return None, dict(info, products=space.products, reason='micro_limit')


def _stability(point, limit):
    """Internal stability in the allowed rotation space, in physical units."""
    n = point.model.size
    if not n:
        return True, [], [], 0
    space = trah._Space(point, None)
    if n <= 12:
        space.add(point.model.xp.eye(n))
    else:
        space.add(space.seed(4, np.random.default_rng(0), 1.e-2))
    w, res, resolved = space.lowest(1, 1.e-4, max(64, 2*limit))
    stable = False if w[0] < trah.UNSTABLE else (True if resolved else None)
    return stable, w.tolist(), res.tolist(), space.products


class _Run:
    """Single-call state. Rejected points are never used as optimizer history."""

    def __init__(self, model, callback):
        self.model, self.callback = model, callback
        self.history, self.events = [], []
        self.macro = self.builds = self.products = 0
        self.point = self.evaluate(model.start)
        if not np.isfinite(self.point.energy) or not np.isfinite(self.point.norm):
            raise ValueError('nonfinite initial SCF energy or orbital gradient')
        self.point.canonical()
        self.floor = max(1.e-11, 2.e-13*abs(self.point.energy))
        self.dirty = False

    def evaluate(self, coeff):
        self.builds += 1
        return trah._Point(self.model, coeff)

    def event(self, reason, **details):
        self.events.append(dict(macro=self.macro, reason=reason, **details))

    def search(self, step, kind, radius, retries, **details):
        """Try the proposal and shorter steps from *the same* orbitals."""
        xp, point = self.model.xp, self.point
        dot = float(point.g @ step)
        norm = float(xp.linalg.norm(step))
        rescue = kind == 'camp_king'
        if not (np.isfinite(norm) and norm > 0 and np.isfinite(dot) and (rescue or dot < 0)):
            self.event('non_descent', kind=kind)
            return None
        local = kind in ('bfgs', 'bdiis', 'ah', 'nr')
        # An AO proposal already obeys the first-order coefficient
        # bound. Test its physical full-diagonalization endpoint first.
        scale = 1. if radius is None else min(1., radius/norm)
        if radius is not None and not local:
            scale = min(scale, .1/float(abs(step).max()))
        for retry in range(retries+1):
            dx = scale*step
            trial = self.evaluate(self.model.rotate(point.c, dx))
            change = trial.energy-point.energy
            # At the precision floor the sign of the energy change is
            # unreliable. Gradient reduction is mandatory there and on
            # every local step, including extrapolated BFGS proposals.
            quiet = abs(change) <= self.floor and abs(2*scale*dot) <= 10*self.floor
            # A Camp–King endpoint can improve even with an uphill
            # initial tangent, but must never be accepted uphill.
            descent = change < 0 if rescue else quiet or change <= 2.e-4*scale*dot
            accepted = bool(np.isfinite(change) and np.isfinite(trial.norm) and descent
                            and (trial.norm < point.norm or not (quiet or local)))
            row = dict(macro=self.macro, kind=kind, trial=trial.energy, gradient=trial.norm,
                       energy=trial.energy if accepted else point.energy, step=scale*norm,
                       scale=scale, accepted=accepted, retry=retry, **details)
            self.history.append(row)
            if self.callback is not None:
                self.callback(row.copy())
            self.dirty = not accepted
            if accepted:
                self.macro += 1
                self.point = trial
                return dx
            scale *= .5
        return None

    def finish(self, status, stable=None, w=None, residuals=None):
        # get_veff/energy_tot can leave a trial solvent and SCF summary
        # on mf even though we never wrote its orbitals. Restore them too.
        if self.dirty:
            self.point = self.evaluate(self.point.c)
            self.dirty = False
        self.point.canonical()
        converged = status == 'converged'
        gap = trah._finish(self.model, self.point, converged)
        return dict(status=status, converged=converged, e_tot=self.point.energy,
                    gradient_norm=self.point.norm, stable=stable, eigenvalues=w, residuals=residuals,
                    macro=self.macro, rejected=len(self.history)-self.macro, gap=gap,
                    products=self.products, fock_builds=self.builds, energy_floor=self.floor,
                    constrained=self.model.constrained, history=self.history, events=self.events,
                    backend='cpu' if self.model.xp is np else 'gpu', fallback=None, saddles=0)


def _solve(run, method, local, max_macro, max_micro, grad_tol, collect, bfgs_start, so_start,
           radius, active, memory, bdiis, max_searches, max_so_steps, check, ao=None):
    history = _Secants(memory)
    first, extrapolate = ao or _Pulay(memory), _Pulay(memory)
    use_bfgs = method in ('bfgs', 'auto')
    use_so = method in ('ah', 'nr', 'auto')
    so_method = 'nr' if method == 'nr' else 'ah'
    failures = steps = 0
    inverse = None
    bfgs_live = so_live = False
    norms = []
    while True:
        p = run.point
        if p.norm <= grad_tol:
            if not check:
                return run.finish('converged')
            stable, w, res, n = _stability(p, max_micro)
            run.products += n
            status = 'converged' if stable else 'unstable' if stable is False else 'stability_unresolved'
            return run.finish(status, stable, w, res)
        if run.macro >= max_macro:
            return run.finish('macro_limit')
        norms.append(p.norm)
        plateau = len(norms) >= 8 and trah.stagnated(norms, window=8, factor=1.1)
        peak = float(abs(p.g).max())
        step = None
        # AUTO retains the BFGS stage. Its AH escape is conditional on
        # a plateau, unsuccessful BFGS, or a long quasi-Newton tail.
        auto = method == 'auto'
        if (use_so and (ao is None or run.macro) and (local or so_live or peak <= so_start)
                and (not auto or so_live or plateau or not use_bfgs or steps >= 5)):
            if not so_live:
                run.event('launch', kind=so_method, threshold=so_start, peak=peak)
            so_live = True
            tol = max(.1*grad_tol, p.norm*min(.02, np.sqrt(p.norm)))
            proposal, info = _krylov(p, so_method, active, max_micro, tol)
            run.products += info['products']
            if proposal is not None:
                step = run.search(proposal, so_method, radius, max_so_steps-1, **info)
            if step is None:
                failures += 1
                so_live = False
                so_start *= .1
                use_so = failures < 2
                run.event(info.get('reason', 'line_search'), kind=so_method,
                          retry_threshold=so_start if use_so and not local else None,
                          residual=info['residual'], products=info['products'])
                if local:
                    return run.finish('local_rejected')
                # After a rollback take at least one first-order step.
                # Discard all local secants before accepting a fresh pair.
                first.clear()
                use_bfgs = bfgs_live = False
            else:
                use_bfgs = bfgs_live = False
        if use_bfgs and (local or bfgs_live or (
                peak <= bfgs_start and len(history.pairs) >= 2 and run.macro >= 2)):
            if not bfgs_live:
                run.event('launch', kind='bfgs', peak=peak, pairs=len(history.pairs))
                inverse = _Inverse(p, min(active, max_micro))
                run.products += inverse.products
            bfgs_live = True
            direction = -history.apply(p.g, inverse)
            mixed = extrapolate.propose(p.g, direction) if bdiis else None
            if mixed is not None:
                step = run.search(mixed, 'bdiis', radius, 0, pairs=len(history.pairs))
                if step is None:
                    extrapolate.data.clear()
            if step is None:
                step = run.search(direction, 'bfgs', radius, max_searches, pairs=len(history.pairs))
            if step is None:
                run.event('retire', kind='bfgs', saved_diis=len(first.data))
                if local:
                    return run.finish('local_rejected')
                use_bfgs = bfgs_live = False
            else:
                steps += 1
                extrapolate.move(step)
                # Keep a first-order safety net for two accepted BFGS
                # steps. Only its endpoint coordinates need recentering.
                if steps > 2:
                    first.clear()
                elif ao is None:
                    first.move(step)
        if step is None and ao is not None:
            step = ao.step(run)
            if step is None:
                step = ao.rescue(run, 'no_descent')
                if step is None:
                    return run.finish('no_descent')
                history.pairs.clear()
                norms.clear()
                continue
        elif step is None:
            raw = -p.g / run.model.xp.maximum(p.diagonal(), .05)
            proposal = first.propose(p.g, raw)
            if proposal is not None:
                step = run.search(proposal, 'diis', .4, 1)
            if step is None:
                if proposal is not None:
                    first.data.clear()
                step = run.search(raw, 'diagonal', .4, 10)
            if step is None:
                return run.finish('no_descent')
            first.move(step)
        if use_bfgs:
            if local or bfgs_live or (peak <= collect and float(abs(run.point.g).max()) <= collect):
                valid = history.add(step, run.point.g-p.g)
                if not valid:
                    run.event('skip_curvature', kind='bfgs')
            else:
                history.pairs.clear()
        if not local and not so_live and plateau and len(norms) >= 14:
            if ao is None:
                return run.finish('stagnation')
            if run.macro >= max_macro or run.point.norm <= grad_tol:
                continue
            if not ao.restart(run) and ao.rescue(run, 'stagnation') is None:
                return run.finish('stagnation')
            use_bfgs = bfgs_live = False
            history.pairs.clear()
            norms.clear()


def kernel(mf, dm0=None, mo_coeff=None, mo_occ=None, *, method='auto', start='diis',
           frozen=None, window=None, conv_tol=None, conv_tol_grad=None, max_macro=100, max_micro=32,
           collect=3.33e-3, bfgs_start=1.e-4, so_start=None, radius=.005, active=8,
           memory=15, bdiis=True, max_searches=3, max_so_steps=3, check=True,
           fallback=True, callback=None, max_first_order=.1, camp_king=True,
           mo_collect=3.33e-2, mo_start=.01, mo_memory=6, mo_min=3, mo_start_iter=3):
    """Optimize a real, integer-occupation determinant in the free rotations.

    `method` chooses `'diis'`, `'bfgs'`, `'ah'`, `'nr'` or `'auto'`. The last tries
    AH after a slow or failed BFGS tail. `start='local'` applies just the
    requested finalizer to explicit orbitals and returns control on failure.
    `start='diis'` uses a safeguarded projected orbital opening and can
    continue with TRAH on stagnation or a confirmed saddle. `start='ao'`
    opens with shifted full diagonalization and AO commutator DIIS, using
    `max_first_order` to bound the predictor and `camp_king` to allow one
    unshifted rescue. `start='mixed'` collects MO rotation updates and
    switches to KDIIS once either the AO error or the orbital gradient
    meets `mo_start`. `start='mo'` starts KDIIS after one physical step,
    bypassing the mixed startup thresholds. These three openings support
    RHF, RKS, UHF and UKS. With `method='diis'` there is no local finalizer.
    `fallback=False` disables the TRAH continuation. Internal stability
    is checked by default.

    `active` caps the number of frontier orbital pairs in the initial
    Hessian block. Zero gives diagonal preconditioning. `frozen` and
    `window` follow electrolites.trah. The gradient test uses ||dE/dx||/2.
    Callbacks receive one copy of each trial record, including rejections.
    """
    trah._check(mf)
    if not isinstance(method, str) or method.lower() not in ('diis', 'bfgs', 'ah', 'nr', 'auto'):
        raise ValueError("method must be 'diis', 'bfgs', 'ah', 'nr' or 'auto'")
    method = method.lower()
    local = start == 'local'
    staged = start in ('ao', 'mixed', 'mo')
    if not staged and (start not in ('diis', 'local') or (local and method in ('auto', 'diis'))):
        raise ValueError("use start='diis', 'ao', 'mixed', 'mo' or 'local' with a finalizer")
    if staged and mf.istype('ROHF'):
        raise NotImplementedError(f"start='{start}' requires RHF, RKS, UHF or UKS")
    if (mo_coeff is None) != (mo_occ is None) or (dm0 is not None and mo_coeff is not None):
        raise ValueError('supply mo_coeff and mo_occ together, or dm0')
    if local and mo_coeff is None:
        raise ValueError('a pure local finalizer needs explicit mo_coeff and mo_occ')
    if callback is not None and not callable(callback):
        raise ValueError('callback must be callable')
    if any(not isinstance(v, (bool, np.bool_)) for v in (check, bdiis, fallback, camp_king)):
        raise ValueError('check, bdiis, fallback and camp_king must be boolean')
    for key, x in dict(max_macro=max_macro, max_micro=max_micro, active=active, memory=memory,
                       max_searches=max_searches, max_so_steps=max_so_steps, mo_memory=mo_memory,
                       mo_min=mo_min, mo_start_iter=mo_start_iter).items():
        lower = 0 if key in ('active', 'max_searches') else 2 if key == 'memory' else 1
        if isinstance(x, bool) or not isinstance(x, Integral) or x < lower:
            raise ValueError(f'{key} must be an integer >= {lower}')
    if start == 'mixed' and mo_min > mo_memory:
        raise ValueError('mo_min cannot exceed mo_memory for the mixed opening')
    if so_start is None:
        so_start = 5.e-4 if method == 'auto' else 3.33e-4
    if conv_tol is None:
        conv_tol = mf.conv_tol
    for key, x in dict(conv_tol=conv_tol, collect=collect, bfgs_start=bfgs_start,
                       so_start=so_start, radius=radius, max_first_order=max_first_order,
                       mo_collect=mo_collect, mo_start=mo_start).items():
        if isinstance(x, bool) or not isinstance(x, Real) or not np.isfinite(x) or x <= 0:
            raise ValueError(f'{key} must be finite and positive')
    if conv_tol_grad is None:
        conv_tol_grad = mf.conv_tol_grad
        if conv_tol_grad is None:
            conv_tol_grad = min(1.e-6, np.sqrt(conv_tol))
    if (isinstance(conv_tol_grad, bool) or not isinstance(conv_tol_grad, Real)
            or not np.isfinite(conv_tol_grad) or conv_tol_grad <= 0):
        raise ValueError('conv_tol_grad must be finite and positive')
    mf.build()
    with strict_builds(mf):
        xp = array_module(mf.get_ovlp())
        if mo_coeff is None:
            if dm0 is not None:
                dm0 = real_array(xp, dm0, 'initial density')
            mo_coeff, mo_occ = trah._guess(mf, dm0)
        c = real_array(xp, mo_coeff, 'orbital coefficients')
        occ = real_array(xp, mo_occ, 'occupations')
        model = trah._Model(mf, c, occ, frozen, window)
        mf.converged = False
        mo = None
        if start in ('mixed', 'mo'):
            mo = KDIIS(start == 'mo', max_first_order, mo_collect, mo_start, mo_memory,
                       mo_min, mo_start_iter)
        ao = Opening(memory, max_first_order, camp_king, mo) if staged else None
        result = _solve(_Run(model, callback), method, local, max_macro, max_micro, conv_tol_grad,
                        collect, bfgs_start, so_start, radius, active, memory, bdiis,
                        max_searches, max_so_steps, check, ao)
    result['method'] = method
    result['start'] = start
    remaining = max_macro-result['macro']
    if (fallback and not local and remaining > 0
            and result['status'] in ('no_descent', 'stagnation', 'unstable')):
        reason = result['status']
        result['fallback'] = 'trah'
        result['events'].append(dict(macro=result['macro'], kind='trah', reason=reason))

        def on_trial(row):
            record = dict(row, kind='trah_'+row['kind'], macro=result['macro'])
            result['history'].append(record)
            result['macro'] += int(row['accepted'])
            if callback is not None:
                callback(record.copy())

        follow = trah.kernel(mf, mo_coeff=mf.mo_coeff, mo_occ=mf.mo_occ,
                             frozen=frozen, window=window, conv_tol=conv_tol,
                             conv_tol_grad=conv_tol_grad, max_macro=remaining,
                             max_micro=max(6, max_micro), check=check, callback=on_trial)
        result['energy_floor'] = max(result['energy_floor'], follow['energy_floor'])
        for key in ('products', 'fock_builds', 'rejected'):
            result[key] += follow[key]
        for key in ('status', 'converged', 'stable', 'gradient_norm', 'saddles',
                    'gap', 'e_tot', 'eigenvalues', 'residuals'):
            result[key] = follow[key]
        if check and result['stable'] is not True:
            mf.converged = result['converged'] = False
    return result
