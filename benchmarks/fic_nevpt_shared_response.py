"""Independent determinant slopes for the shared-diagonal FIC-NEVPT series.

Use --case beh2 [--fit] [--cartesian] [--gpu] for one example.
Rebuild the average frame and the projected target on every displacement.
"""
import argparse

import numpy as np
from pyscf import ao2mo, fci, scf

from benchmarks import caspt2k_ri as ri
from benchmarks.caspt2k_state_average import Fields, _ensemble
from benchmarks.fic_nevpt_shared import axes, dense
from electrolites.fic_nevpt import fic_nevpt

# Highest order, include normalization terms, frozen count
CASES = {
    'h4': (3, False, 0), 'h4-mix': (6, True, 0), 'h4-extra': (5, False, 0),
    'beh2': (7, False, 1), 'beh2-mix': (4, True, 1),
    'beh2-full': (4, True, 0), 'beh2-mix-full': (5, False, 0),
}
MODES = ('fixed', 'sa-casci', 'sa-casscf')


class Control(Fields):
    def __init__(self, name, fitted=False, backend='cpu'):
        super().__init__(name.removesuffix('-full'), fitted)
        order, norm, frozen = CASES[name]
        opts = dict(nfrozen=frozen, order=order, renormalize=norm,
                    external_fock='shared-diagonal', backend=backend,
                    density_fit=self.mc.with_df if fitted else None)
        self.results = [fic_nevpt(self.mc, root=i, **opts) for i in range(len(self.mc.ci))]
        series = np.array([np.r_[r.e_ref, 0., r.energies[2:]] for r in self.results])
        self.error = self.energy(self.mc, self.g)-series
        if np.max(abs(self.error)) > 1.e-9:
            raise ArithmeticError(f'inconsistent central coefficients {self.error}')

    def configure(self, mode):
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        self.props = [r.properties() for r in self.results]
        if mode != 'fixed':
            self.props = [p.relaxed(mode, mc=self.mc) for p in self.props]

    def energy(self, mc, g, field=None, *, hold_axes=False):
        avg = axes(mc, g)
        if field is not None and not hold_axes:
            # Fixed CI coefficients at the displaced one-electron operator.
            avg += mc.mo_coeff.T @ field @ mc.mo_coeff
        rows = []
        for state, r in zip(self.states(mc), self.results):
            if field is not None:
                nc, mo = state.ncore, state.mo_coeff
                dm = fci.direct_spin1.make_rdm1(state.ci, state.ncas, state.nelecas)
                act = mo[:, nc:nc+state.ncas]
                d = 2.*mo[:, :nc] @ mo[:, :nc].T + act @ dm @ act.T
                state.e_tot += np.sum(d*field)
                state.get_hcore = lambda: mc.get_hcore()+field
            rows.append(dense(state, g, r, avg))
        return np.array(rows)

    def directions(self, cartesian=False, *, beh2_step=8.e-6):
        if not np.isfinite(beh2_step) or beh2_step <= 0.:
            raise ValueError('expected a positive finite BeH2 field step')
        for kind, op, step in super().directions(cartesian):
            if self.mode != 'sa-casscf' and kind == 'geometry':
                continue
            if self.mode == 'fixed' and kind != 'one':
                continue
            # The very small electronic steps of the CASPT2-K controls
            # lose resolution here when subtracting total CAS energies.
            if self.name.startswith('beh2') and kind != 'geometry':
                step = beh2_step
            yield kind, op, step

    def at(self, kind, field):
        if self.mode == 'sa-casscf':
            return super().at(kind, field)
        if self.mode == 'fixed':
            return self.energy(self.mc, self.g, field), 1.
        h, g = self.mc.get_hcore(), self.g
        if kind == 'one':
            h = h+field
        elif kind == 'two':
            g = g+field
        elif kind == 'raw':
            g = ri.four_index(self.b+field, self.v, self.rank)
        elif kind == 'metric':
            g = ri.four_index(self.b, self.v+field, self.rank)
        else:
            raise ValueError(kind)
        mf = scf.RHF(self.mc.mol)
        mf.direct_scf = False
        mf._eri = ao2mo.restore(8, g, self.mc.mol.nao)
        mf.get_hcore = lambda *args: h
        m = _ensemble(mf, self.system)
        m.mo_coeff = self.mc.mo_coeff
        m.e_tot, m.e_cas, m.ci = m.casci(m.mo_coeff, self.mc.ci, eris=m.ao2mo())
        overlap = min(abs(np.vdot(x, y)) for x, y in zip(m.ci, self.mc.ci))
        if overlap < .99:
            raise ArithmeticError('a displaced CASCI root changed')
        return self.energy(m, g), overlap


def run(name, fitted, backend, cartesian, modes, beh2_step):
    c = Control(name, fitted, backend)
    info = c.results[0].shared_info
    print(name, 'energy', np.max(abs(c.error)), 'roots, orders', c.error.shape,
          'gap', info['axis_gap'], 'discarded', info['max_off_diagonal'], flush=True)
    for mode in modes:
        c.configure(mode)
        for kind, op, step in c.directions(cartesian, beh2_step=beh2_step):
            analytic, errors, ov = c.check(kind, op, step, by_order=True)
            if mode == 'fixed':
                up, down = [c.energy(c.mc, c.g, s*op, hold_axes=True) for s in (step, -step)]
                held = ((up-down)/(2.*step))-analytic
                print(name, 'omitting axis rotation', np.max(abs(held[:, 2:])), flush=True)
            last = errors[-1]
            individual = np.max(abs(last))
            gaps = np.max(np.ptp(last, axis=0))
            total = np.max(abs(last.sum(axis=1)))
            print(name, mode, kind, 'coefficient', individual, 'gap', gaps, 'total', total,
                  'overlap', ov, flush=True)
            if max(individual, gaps, total) > 1.e-7:
                raise ArithmeticError('inconsistent shared FIC-NEVPT response')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=CASES, action='append')
    parser.add_argument('--mode', choices=MODES, action='append')
    parser.add_argument('--fit', action='store_true')
    parser.add_argument('--cartesian', action='store_true')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--beh2-step', type=float, default=8.e-6)
    args = parser.parse_args()
    for case in args.case or CASES:
        run(case, args.fit, 'gpu' if args.gpu else 'cpu',
            args.cartesian, args.mode or MODES, args.beh2_step)
