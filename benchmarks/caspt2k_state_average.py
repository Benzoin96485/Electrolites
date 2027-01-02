"""Independent field checks for individual CASPT2-K states on SA-CASSCF orbitals.

Run python -m benchmarks.caspt2k_state_average [--case h4] [--fit] [--gpu]
[--cartesian]. Reoptimize every displaced ensemble from its own AO integrals
and diagonalize each PT model in a full determinant construction.
"""
import argparse
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
from pyscf import ao2mo, df, fci, gto, mcscf, scf
from scipy import linalg, optimize

from benchmarks import caspt2k_ri as ri
from benchmarks import fic_nevpt_eri as two
from benchmarks import fic_nevpt_relax as one
from benchmarks.caspt2k_orbitals import determinants
from benchmarks.caspt2k_response import solve
from electrolites.mrpt2_ref import embed_ci

H4 = 'H 0 0 0; H 1 0 0; H 0 1.16 0; H 1.08 1.08 .22'
LIH = 'Li 0 0 0; H .1 0 1.6'
WEIGHTS = (.62, .38)


@dataclass
class System:
    atom: str
    spins: tuple
    options: dict
    ncas: int = 2
    weights: tuple = WEIGHTS


# Each sector is labelled by 2S. The mixed triplet is represented by M_S = 1.
CASES = {
    'h4': System(H4, (0, 0), dict(nfrozen=0, active_basis='canonical')),
    'h4-mix': System(H4, (0, 2), dict(nfrozen=0, active_basis='canonical', coupled=False)),
    'lih': System(LIH, (0, 0), dict(nfrozen=0, active_basis='natural')),
    'lih-mix': System(LIH, (0, 2), dict(nfrozen=0, active_basis='canonical')),
    'beh2': System(one.BEH2, (0, 0), dict(nfrozen=1, active_basis='canonical')),
    'beh2-mix': System(one.BEH2, (0, 2), dict(nfrozen=1, active_basis='canonical')),
    'h4-extra': System(H4+'; ghost-H 1.8 -.43 .27', (0, 0, 2),
                       dict(nfrozen=0, active_basis='canonical'), 3, (.5, .3, .2)),
}


def _ensemble(mf, system):
    spins = system.spins

    def solver(spin):
        cls = fci.direct_spin1 if spin else fci.direct_spin0
        fs = cls.FCISolver(mf.mol)
        fs.spin = spin
        fs.conv_tol, fs.conv_tol_residual, fs.lindep = 1.e-14, 1.e-12, 1.e-24
        return fs

    mc = mcscf.CASSCF(mf, system.ncas, 2)
    if len(set(spins)) == 1:
        mc.fcisolver = solver(0)
        mc.state_average_(list(system.weights))
    else:
        ss = solver(0)
        ss.nroots = spins.count(0)
        mc = mcscf.addons.state_average_mix_(mc, [ss, solver(2)], list(system.weights))
    mc.canonicalization = False
    mc.conv_tol, mc.conv_tol_grad = 1.e-12, 1.e-6
    mc.max_cycle_macro, mc.max_cycle_micro = 90, 6
    mc.ah_conv_tol, mc.ah_lindep, mc.ah_start_tol = 1.e-14, 1.e-20, 1.e-6
    return mc


def _stationary(mc, guess, ci):
    """Solve PySCF's orbital stationarity equations independently by differencing."""
    mc.mo_coeff, mc.ci = guess, ci

    def rotate(x):
        return guess @ linalg.expm(mc.unpack_uniq_var(x))

    x0 = np.zeros_like(mc.get_grad())
    result = optimize.root(lambda x: mc.get_grad(rotate(x)), x0,
                           options=dict(eps=1.e-12, maxfev=120))
    if np.linalg.norm(result.x) > .1 or np.max(abs(result.fun)) > 1.e-10:
        raise ArithmeticError(f'orbital refinement failed ({np.linalg.norm(result.x):.3g}, '
                              f'{np.max(abs(result.fun)):.3g})')
    mc.mo_coeff = rotate(result.x)
    mc.e_tot, mc.e_cas, mc.ci = mc.casci(mc.mo_coeff, mc.ci, eris=mc.ao2mo())
    if np.max(abs(mc.get_grad())) > 1.e-10:
        raise ArithmeticError('nonstationary displaced state average')
    return one.canonical_core(mc)


def reference(name, fitted=False):
    system = CASES[name]
    mf = scf.RHF(gto.M(atom=system.atom, basis='sto-3g', verbose=0))
    if fitted:
        mf = mf.density_fit(auxbasis='weigend')
    mf.run(conv_tol=1.e-13)
    mc = _ensemble(mf, system)
    mc.kernel()
    if not mf.converged or not mc.converged:
        raise ArithmeticError('unconverged starting reference')
    return _stationary(mc, mc.mo_coeff, mc.ci)


def _ne(spin):
    return 1+spin//2, 1-spin//2


def _displaced(mc, system, mol, h, g):
    mf = scf.RHF(mol)
    mf.direct_scf = False
    mf._eri = ao2mo.restore(8, g, mol.nao)
    mf.get_hcore = lambda *args: h
    cross = gto.intor_cross('int1e_ovlp', mc.mol, mol)
    s = mf.get_ovlp()
    u = np.linalg.solve(s, cross.T @ mc.mo_coeff)
    w, v = np.linalg.eigh(u.T @ s @ u)
    guess = u @ (v/np.sqrt(w)) @ v.T
    out = _stationary(_ensemble(mf, system), guess, mc.ci)
    no = mc.ncore+mc.ncas
    ov = mc.mo_coeff[:, :no].T @ cross @ out.mo_coeff[:, :no]
    overlaps = []
    for i, spin in enumerate(system.spins):
        left, ne = embed_ci(mc.ci[i], mc.ncore, mc.ncas, _ne(spin), no)
        right, _ = embed_ci(out.ci[i], mc.ncore, mc.ncas, _ne(spin), no)
        overlaps.append(abs(fci.addons.overlap(left, right, no, ne, s=ov)))
    if min(overlaps) < .99:
        raise ArithmeticError('a displaced reference root changed')
    return out, min(overlaps)


class Fields:
    """Common fixed-weight ensembles, displaced orbitals and field directions."""

    def __init__(self, name, fitted):
        self.system = CASES[name]
        self.name, self.fitted = name, fitted
        mc = self.mc = reference(name, fitted)
        if fitted:
            self.aux = mc.with_df.auxmol
            self.b = ri._three(mc.mol, self.aux)
            self.v = ri._metric(self.aux)
            self.rank = mc.with_df.get_naoaux()
            self.g = ri.four_index(self.b, self.v, self.rank)
        else:
            self.g = mc.mol.intor('int2e', aosym='s1')

    def states(self, mc):
        for i, spin in enumerate(self.system.spins):
            yield SimpleNamespace(mol=mc.mol, ncas=mc.ncas, ncore=mc.ncore,
                                  nelecas=_ne(spin), mo_coeff=mc.mo_coeff, ci=mc.ci[i],
                                  e_tot=mc.e_states[i], get_hcore=mc.get_hcore)

    def at(self, kind, field):
        mol = self.mc.mol
        h, g = self.mc.get_hcore(), self.g
        if kind == 'one':
            h = h+field
        elif kind == 'two':
            g = g+field
        elif kind == 'raw':
            g = ri.four_index(self.b+field, self.v, self.rank)
        elif kind == 'metric':
            g = ri.four_index(self.b, self.v+field, self.rank)
        elif kind == 'geometry':
            mol = mol.set_geom_(mol.atom_coords()+field, unit='Bohr', inplace=False)
            h = scf.hf.get_hcore(mol)
            if self.fitted:
                aux = df.addons.make_auxmol(mol, self.mc.with_df.auxbasis)
                g = ri.four_index(ri._three(mol, aux), ri._metric(aux), self.rank)
            else:
                g = mol.intor('int2e', aosym='s1')
        else:
            raise ValueError(kind)
        m, ov = _displaced(self.mc, self.system, mol, h, g)
        return self.energy(m, g), ov

    def directions(self, cartesian=False):
        difficult = self.name.startswith('beh2')
        step = .000002 if difficult else .0001
        yield 'one', one.external_operator(self.mc), step
        yield 'two', two.operator(self.mc), step
        rng = np.random.default_rng(317)
        if self.fitted:
            for kind, array in [('raw', self.b), ('metric', self.v)]:
                a = rng.normal(size=array.shape)
                a += a.swapaxes(-1, -2)
                yield kind, a/np.linalg.norm(a), min(.00005, step)
        x = np.random.default_rng(518).normal(size=(self.mc.mol.natm, 3))
        yield 'geometry', x/np.linalg.norm(x), .0005
        if cartesian:
            for e in np.eye(x.size):
                yield 'geometry', e.reshape(x.shape), .0005

    def check(self, kind, op, step, **flags):
        def analytic(p):
            if kind == 'one':
                return p.one_body(op, ao_repr=True, **flags)
            if kind == 'two':
                return p.two_body(op, ao_repr=True, **flags)
            if kind == 'geometry':
                derivative = p.nuclear_gradient(**flags)
            else:
                derivative = p.fitting_derivatives(**flags)[int(kind == 'metric')]
            return np.tensordot(derivative, op, axes=op.ndim)

        def slope(t):
            plus, a = self.at(kind, t*op)
            minus, b = self.at(kind, -t*op)
            return (plus-minus)/(2.*t), min(a, b)

        values = np.array([analytic(p) for p in self.props])
        coarse, a = slope(step)
        fine, b = slope(.5*step)
        errors = np.array([coarse, fine, (4.*fine-coarse)/3.])-values
        return values, errors, min(a, b)


class Control(Fields):
    def __init__(self, name, fitted=False, backend='cpu'):
        super().__init__(name, fitted)
        mc = self.mc
        self.options = dict(self.system.options, shift=.18, imag_shift=.12)
        self.pts = [solve(mc, backend, root=i, **self.options) for i in range(len(mc.ci))]
        self.props = [pt.integral_derivatives('sa-casscf') for pt in self.pts]
        self.ranks = [sum(s.rank*s.next for s in pt._subs) for pt in self.pts]
        err = self.energy(mc, self.g)-[pt.e_tot for pt in self.pts]
        if np.max(abs(err)) > 1.e-9:
            raise ArithmeticError(f'inconsistent central energies {err}')
        self.error = err

    def energy(self, mc, g):
        values = []
        for i, state in enumerate(self.states(mc)):
            e, rank = determinants(state, self.options, g)
            if rank != self.ranks[i]:
                raise ArithmeticError('displaced contraction rank changed')
            values.append(e)
        return np.array(values)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=CASES, action='append')
    parser.add_argument('--fit', action='store_true')
    parser.add_argument('--cartesian', action='store_true')
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    for case in args.case or CASES:
        c = Control(case, args.fit, 'gpu' if args.gpu else 'cpu')
        print(case, 'ranks', c.ranks, 'energy error', c.error, flush=True)
        for kind, op, step in c.directions(args.cartesian):
            derivatives, errors, ov = c.check(kind, op, step)
            print(case, kind, 'target', derivatives, 'errors', errors[-1],
                  'overlap', ov, flush=True)
            if np.max(abs(errors[-1])) > 1.e-7:
                raise ArithmeticError('inconsistent state-specific response')
