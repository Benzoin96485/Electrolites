"""Rebuild RI-CASPT2-K energies from raw Coulomb integrals on the host.

Run python -m benchmarks.caspt2k_ri [--case water] [--gpu] [--cartesian].
The production energy, fit adjoints and AO gradients are used only at the
central geometry. Displaced solves use explicit four-index integrals.
"""
import argparse

import numpy as np
from pyscf import ao2mo, df, fci, gto, scf

from benchmarks import fic_nevpt_relax as one
from benchmarks.caspt2k_casci import reference as casci
from benchmarks.caspt2k_orbitals import CASES as EXACT
from benchmarks.caspt2k_orbitals import determinants
from benchmarks.caspt2k_response import checkpoint, solve

CASES = dict(EXACT)
CASES['beh2-casscf'] = ('casscf', dict(EXACT['beh2-casscf'][1], nfrozen=0))


def _scf(mf):
    mf.run(conv_tol=1.e-13, conv_tol_grad=5.e-12, max_cycle=120, diis_space=12)
    if not mf.converged:
        raise ArithmeticError('unconverged SCF')
    return mf


def molecule(name, auxbasis='weigend'):
    if name == 'ch2':
        return casci(checkpoint().density_fit(auxbasis=auxbasis), 0)
    ref, options = CASES[name]
    atom, na, ne = {'water': (one.H2O, 3, 4), 'nh2': (one.NH2, 3, 3)}.get(
        name, (one.BEH2, 2, 2))
    mol = gto.M(atom=atom, basis='sto-3g', spin=ne % 2, verbose=0)
    mf = _scf(scf.RHF(mol).density_fit(auxbasis=auxbasis))
    if ref == 'rhf':
        return one._casci(mf, na, ne, options.get('root', 0), mf.get_hcore(), mf.mo_coeff)
    mc = one._optimize(mf, na, ne, mf.mo_coeff)
    # Supply the fitted integrals explicitly to the post-refinement CASCI.
    mc.e_tot, mc.e_cas, mc.ci = mc.casci(mc.mo_coeff, mc.ci, eris=mc.ao2mo())
    return one.canonical_core(mc)


def _three(mol, aux):
    return df.incore.aux_e2(mol, aux).transpose(2, 0, 1)


def _metric(aux):
    return aux.intor('int2c2e', hermi=1)


def four_index(b, v, rank):
    """Explicit Coulomb fit. Follow the retained eigenspace when truncated."""
    raw = b.reshape(len(b), -1)
    if rank == len(b):
        z = np.linalg.solve(v, raw)
    else:
        eig, u = np.linalg.eigh(v)
        u = u[:, -rank:]
        z = (u/eig[-rank:]) @ (u.T @ raw)
    return (raw.T @ z).reshape((b.shape[1],)*4)


def _displaced(mc, reference, root, mol, g):
    """All reference equations see the independently assembled AO ERIs."""
    mf = scf.RHF(mol)
    mf._eri = ao2mo.restore(8, g, mol.nao)
    mf.direct_scf = False
    cross = gto.intor_cross('int1e_ovlp', mc.mol, mol)
    if reference == 'casscf':
        s = mf.get_ovlp()
        u = np.linalg.solve(s, cross.T @ mc.mo_coeff)
        w, v = np.linalg.eigh(u.T @ s @ u)
        guess = u @ (v/np.sqrt(w)) @ v.T
        m = one.canonical_core(one._optimize(mf, mc.ncas, mc.nelecas, guess, ci=mc.ci))
    else:
        mo = _scf(mf).mo_coeff if reference == 'rhf' else mc.mo_coeff
        m = one._casci(mf, mc.ncas, mc.nelecas, root, mf.get_hcore(), mo)
    no = mc.ncore+mc.ncas
    overlap = mc.mo_coeff[:, :no].T @ cross @ m.mo_coeff[:, :no]
    vector = one._vector(m, root)
    ov = abs(fci.addons.overlap(one._vector(mc, root), vector, no, mol.nelec, s=overlap))
    ss = fci.spin_op.spin_square0(vector, no, mol.nelec)[0]
    if ov < .99 or abs(ss-mol.spin*(mol.spin+2)/4) > 1.e-9:
        raise ArithmeticError(f'root changed at displaced point ({ov=}, {ss=})')
    return m, ov


class Control:
    """Check independent primary, auxiliary and metric contributions."""

    def __init__(self, mc, reference, options, backend='cpu'):
        self.mc, self.name, self.options = mc, reference, options
        self.pt = solve(mc, backend, **options)
        self.p = self.pt.integral_derivatives(reference)
        self.size = sum(s.rank*s.next for s in self.pt._subs)
        self.aux = mc.with_df.auxmol
        self.b, self.v = _three(mc.mol, self.aux), _metric(self.aux)
        self.rank = mc.with_df.get_naoaux()
        e, size = determinants(mc, options, four_index(self.b, self.v, self.rank))
        self.error = e-self.pt.e_tot
        if abs(self.error) > 1.e-9 or size != self.size:
            raise ArithmeticError('inconsistent zero-field energy or rank')
        self.gradients = {}
        if reference != 'casci':
            self.gradients = self.p.fitting_gradient_components()
            self.gradients['geometry'] = self.p.nuclear_gradient()

    def directions(self, cartesian=False):
        rng = np.random.default_rng(317)
        for kind, tensor in [('raw', self.b), ('metric_field', self.v)]:
            a = rng.normal(size=tensor.shape)
            a += a.swapaxes(-1, -2)
            yield kind, a/np.linalg.norm(a), .00005
        if self.gradients:
            a = np.random.default_rng(518).normal(size=(self.mc.mol.natm, 3))
            for kind in self.gradients:
                yield kind, a/np.linalg.norm(a), .002 if kind == 'geometry' else .0002
            if cartesian:
                for x in np.eye(a.size):
                    yield 'geometry', x.reshape(-1, 3), .002

    def at(self, kind, field):
        mol, b, v = self.mc.mol, self.b, self.v
        if kind == 'raw':
            b = b+field
        elif kind == 'metric_field':
            v = v+field
        elif kind in self.gradients:
            moved = mol.set_geom_(mol.atom_coords()+field, unit='Bohr', inplace=False)
            aux = df.addons.make_auxmol(moved, self.mc.with_df.auxbasis)
            if kind == 'geometry':
                mol, b, v = moved, _three(moved, aux), _metric(aux)
            elif kind == 'primary':
                b = _three(moved, self.aux)
            elif kind == 'auxiliary':
                b = _three(mol, aux)
            elif kind == 'metric':
                v = _metric(aux)
        else:
            raise ValueError(kind)
        g = four_index(b, v, self.rank)
        m, ov = _displaced(self.mc, self.name, self.options.get('root', 0), mol, g)
        e, size = determinants(m, self.options, g)
        if size != self.size:
            raise ArithmeticError('the contraction rank changed under perturbation')
        return e, ov

    def check(self, kind, direction, step):
        d = self.p.fitting_derivatives()
        target = dict(raw=d[0], metric_field=d[1], **self.gradients)[kind]
        slope = np.sum(target*direction)
        slopes, overlaps = [], []
        for h in (step, step/2.):
            high, low = [self.at(kind, t*direction) for t in (h, -h)]
            slopes.append((high[0]-low[0])/(2.*h))
            overlaps.extend([high[1], low[1]])
        slopes.append((4.*slopes[1]-slopes[0])/3.)
        return slope, np.asarray(slopes)-slope, min(overlaps)


def run(name, backend, cartesian=False):
    c = Control(molecule(name), *CASES[name], backend=backend)
    print(name, 'energy error', c.error, 'rank', c.size, c.p.df_info, flush=True)
    for kind, direction, step in c.directions(cartesian):
        value, err, ov = c.check(kind, direction, step)
        print(name, kind, 'derivative', value, 'errors', err, 'overlap', ov, flush=True)
        if abs(err[-1]) > 1.e-8:
            raise ArithmeticError(f'{name} {kind} check failed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=CASES, action='append')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--cartesian', action='store_true')
    args = parser.parse_args()
    for case in args.case or CASES:
        run(case, 'gpu' if args.gpu else 'cpu', args.cartesian)
