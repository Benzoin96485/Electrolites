"""DLPNO-CCSD and DLPNO-CCSD(T) free energies in a polarizable continuum.

    mf = scf.RHF(mol).PCM().run()
    r = dlpno_pcm.kernel(mf, 'ptes-half', pno='tight', triples='t1')
    r.e_tot, r.e_corr, r.e_t, r.e_field

The reference carries the reaction field of the SCF density. The schemes add
the energy of the potential of the singles ('pte(s)') and its feedback on the
amplitudes ('ptes-half', 'ptes'). See docs/M5_DLPNO_PCM.md.
"""
from dataclasses import dataclass, field as _field
from functools import partial
from types import SimpleNamespace

import numpy as np
from pyscf import scf
from pyscf.lib import logger

from . import cc_pcm
from ._population import host
from .dlpno import reference_cpu as rc
from .dlpno.options import DEFAULTS
from .solvent_corr import Field

__all__ = ['Result', 'kernel']
# (feedback on the amplitudes, explicit energy), as in cc_pcm
SCHEMES = dict(cc_pcm._FEEDBACK)
_OPTIONS = {*DEFAULTS, 'localizer', 'c_lmo', 'qro_fock', 'verbose'}


# ------------------------------------------------------------- reference
def _reference(mf):
    """(host SCF object whose core Hamiltonian contains the field, Field, constant).

    The constant completes the energy of any determinant in the fixed field.
    """
    if getattr(mf, 'with_solvent', None) is None:
        raise ValueError('a mean field with a PCM or SMD solvent is needed')
    if (hasattr(mf, 'xc') or mf.istype('GHF') or hasattr(mf.mol, 'lattice_vectors')
            or getattr(mf, 'with_x2c', None) is not None or getattr(mf, 'mm_mol', None) is not None
            or getattr(mf, 'only_dfj', False) or not (mf.istype('RHF') or mf.istype('UHF'))):
        raise NotImplementedError('requires a nonrelativistic molecular RHF, ROHF or UHF reference')
    if not mf.converged:
        raise ValueError('converge the SCF first')
    c, occ = host(mf.mo_coeff), host(mf.mo_occ)
    if np.iscomplexobj(c) or not np.isin(occ, (0., 1., 2.)).all():
        raise NotImplementedError('requires real orbitals with integer occupations')
    if occ.ndim == 1 and np.any(np.diff(occ) > 0):
        raise NotImplementedError('requires the occupied orbitals in front of the virtual ones')
    field = Field(mf)
    dm = mf.make_rdm1()
    dm = field.xp.asarray(dm).view(field.xp.ndarray)
    dm = dm if dm.ndim == 2 else dm[0]+dm[1]
    e, v = field(dm)
    constant = e-float((v*dm).sum())
    plain = mf.undo_solvent()
    h, e_nuc = host(plain.get_hcore())+host(v), float(plain.energy_nuc())+constant
    # A converted mixin object can lose the field: build the host object anew.
    kind = scf.ROHF if mf.istype('ROHF') else scf.UHF if mf.istype('UHF') else scf.RHF
    new = kind(mf.mol)
    if getattr(mf, 'with_df', None) is not None:
        new = new.density_fit(auxbasis=mf.with_df.auxbasis)
    new.mo_coeff, new.mo_occ, new.mo_energy = c, occ, host(mf.mo_energy)
    new.e_tot, new.converged = float(mf.e_tot), True
    new.verbose, new.stdout, new.max_memory = mf.verbose, mf.stdout, mf.max_memory
    new.get_hcore = lambda *args: h
    new.energy_nuc = lambda *args: e_nuc
    new.reaction_field = field           # the gas-phase response code refuses this object
    return new, field, constant


# ------------------------------------------------------------ singles field
class Coupling:
    """Reaction field of the singles density in the local orbitals of a solver.

    The virtual orbitals of each pair are columns of ``basis`` (the PAOs,
    followed by the singly occupied LMOs for the beta virtual spaces).
    """

    def __init__(self, solver, field, scale):
        self.field, self.scale = field, scale
        xp = field.xp
        self.open = hasattr(solver, 'so')
        orb, self.pair, self.pao = solver.orb, solver.pl.ij, solver.pao
        self.occ = orb.C_lmo
        self.npao = orb.C_pao.shape[1]
        if self.open:
            self.so, self.somo = solver.so, self.npao+np.arange(solver.ns)
            self.basis = np.hstack([orb.C_pao, self.occ[:, solver.nda:]])
            self.spaces = solver.Xa, solver.Xb
        else:
            self.so, self.somo = [(i, 0) for i in range(solver.n)], None
            self.basis = orb.C_pao
            self.spaces = (solver.X,)
        self._occ, self._basis = xp.asarray(self.occ), xp.asarray(self.basis)

    def space(self, p, s):
        """Columns of ``basis`` and coefficients of the virtuals of spin s in pair p."""
        cols = self.pao[p]
        if s:
            cols = np.concatenate([cols, self.somo])
        return cols, self.spaces[s][p]

    def density(self, t1):
        """Symmetrized AO density of the singles. t1[I] holds the PNO components
        of spin orbital I (of the doubly occupied orbital I for a closed shell)."""
        w = np.zeros((self.basis.shape[1], self.occ.shape[1]))
        for (x, s), t in zip(self.so, t1):
            cols, c = self.space(self.pair[x, x], s)
            w[cols, x] += c @ t
        xp = self.field.xp
        d = (1. if self.open else 2.)*self._occ @ (self._basis @ xp.asarray(w)).T
        return .5*(d+d.T)

    def blocks(self, t1):
        """Scaled potential (oo, ov, vv) between LMOs and ``basis``, on the host."""
        v = self.scale*self.field.linear(self.density(t1))
        vo, vb = v @ self._occ, v @ self._basis
        return tuple(host(x) for x in (self._occ.T @ vo, self._occ.T @ vb, self._basis.T @ vb))

    def virtual(self, v, p, s, rows):
        """(rows x virtual, virtual x virtual) potential in the space of pair p."""
        cols, c = self.space(p, s)
        return v[1][np.ix_(rows, cols)] @ c, c.T @ v[2][np.ix_(cols, cols)] @ c

    def energy(self, t1):
        d = self.density(t1)
        return .5*float((self.field.linear(d)*d).sum())


class _Solvated:
    """Amplitudes and explicit energy of one scheme, on top of a DLPNO solver."""

    def attach(self, field, scheme, constant):
        self._solvent = field, *SCHEMES[scheme], constant
        return self

    def setup(self):
        super().setup()
        if hasattr(self, 'e_ref'):          # built from the core Hamiltonian only
            self.e_ref += self._solvent[3]

    def lccsd_iterations(self):
        field, scale, explicit, _ = self._solvent
        self.coupling = Coupling(self, field, scale)
        super().lccsd_iterations()
        # the drivers return dense vectors over both spins for an open shell
        self.e_solvent = self.coupling.energy(self._spin_singles()) if explicit else 0.
        self.e_lccsd += self.e_solvent

    def _spin_singles(self):
        if not self.coupling.open:
            return self.T1
        return [t[self._vslice(self.pl.ij[x, x], s)] for (x, s), t in zip(self.so, self.T1)]


class _Closed(rc.CPUDLPNO):
    # the default host localization can stop at a saddle point
    setup = rc.rebind(rc.CPUDLPNO.setup, su=SimpleNamespace(**dict(
        vars(rc._setup), Orbitals=partial(rc.orbitals, ensure_minimum=True))))


def add_potential(solver, w, v):
    """Add the T1-dressed potential v = w.blocks(T1) to the dressed Fock blocks.

    Also used on the graph of the adjoint (dlpno_pcm_grad.py), where the arrays
    are differentiable and the occupied block can be sparse.
    """
    pl = solver.pl
    solver.Fkj = (solver.Fkj.plus(v[0]) if hasattr(solver.Fkj, 'plus') else solver.Fkj+v[0])
    for p, (i, j) in enumerate(pl.pairs):
        solver.Fkc[p] = solver.Fkc[p]+w.virtual(v, p, 0, [i])[0][0]
        if i > j or not solver.strong[p]:
            continue
        lm, tn = solver.lmos[p], solver.T_n[p]
        ov, vv = w.virtual(v, p, 0, lm)
        dressed = vv-tn.T @ ov
        solver.Fab[p] = solver.Fab[p]+dressed
        if i == j:
            t = solver.T1[i]
            solver.Fai[i] = (solver.Fai[i]+ov[solver.lmo_pos[p][i]]+dressed @ t
                             - tn.T @ v[0][lm, i])
            for k in lm:
                solver.Fkj[k, i] += ov[solver.lmo_pos[p][k]] @ t


class HostClosed(_Solvated, _Closed):

    def _t1_fock(self):
        """Add the T1-dressed singles potential to every dressed Fock block."""
        super()._t1_fock()
        if self.coupling.scale:
            add_potential(self, self.coupling, self.coupling.blocks(self.T1))


class HostOpen(_Solvated, rc.CPUUDLPNO):

    def _set_field(self, v):
        """Pair Fock matrices with the potential v (None: reference field only)."""
        w, blocked = self.coupling, set()
        for p, d in enumerate(self.cc):
            if id(d) in blocked:
                continue
            blocked.add(id(d))
            f = d.setdefault('f0', d['f'])
            if v is not None:
                f, o = f.copy(), d['o']
                for s in (0, 1):
                    rows = [r for r, i in enumerate(d['occ']) if self.so[i][1] == s]
                    lm = [self.so[d['occ'][r]][0] for r in rows]
                    a = self._vslice(p, s)
                    cols = np.arange(o+a.start, o+a.stop)
                    ov, vv = w.virtual(v, p, s, lm)
                    f[np.ix_(rows, rows)] += v[0][np.ix_(lm, lm)]
                    f[np.ix_(rows, cols)] += ov
                    f[np.ix_(cols, rows)] += ov.T
                    f[np.ix_(cols, cols)] += vv
            d['f'] = f

    def cc_energy(self, Gu, **kwargs):
        """Energy without the potential, which then follows the new singles."""
        if not self.coupling.scale:
            return super().cc_energy(Gu, **kwargs)
        self._set_field(None)
        result = super().cc_energy(Gu, **kwargs)
        self._set_field(self.coupling.blocks(self._spin_singles()))
        return result


# ------------------------------------------------------------------ driver
@dataclass
class Result:
    """Free energies in Eh.

    e_ref is the energy of the correlated determinant in the field of the SCF
    density. e_corr = e_ccsd + e_t contains e_field, the explicit energy of the
    singles potential. e holds the components of the DLPNO solver.
    """
    scheme: str
    e_ref: float
    e_ccsd: float
    e_t: float
    e_field: float
    e: dict
    solver: object = _field(repr=False)

    @property
    def e_corr(self):
        return self.e_ccsd+self.e_t

    @property
    def e_tot(self):
        return self.e_ref+self.e_corr


def _solver_class(driver, closed):
    if driver == 'cpu':
        return HostClosed if closed else HostOpen
    from .dlpno import singles_field_gpu
    return singles_field_gpu.DeviceClosed if closed else singles_field_gpu.DeviceOpen


def kernel(mf, scheme, *, pno='normal', triples=None, driver=None, frozen_core=True,
           auxbasis=None, **options):
    """DLPNO-CCSD(T) with one coupling scheme for a converged solvated reference.

    mf: RHF, ROHF or UHF (through its quasi-restricted orbitals) with PCM or SMD.
    scheme: 'pte', 'pte(s)', 'ptes-half' or 'ptes'. triples: None, 't0' or 't1'.
    driver: 'cpu' (pair loops of the host reference) or 'gpu'. None follows the
    mean field. options: thresholds of dlpno/options.py, localizer, c_lmo, qro_fock.
    """
    name = str(scheme).lower()
    if name not in SCHEMES:
        raise ValueError(f'unknown scheme {scheme!r}, choose one of {", ".join(SCHEMES)}')
    if triples not in (None, 't0', 't1'):
        raise ValueError("triples must be None, 't0' or 't1'")
    if driver not in (None, 'cpu', 'gpu'):
        raise ValueError("driver must be 'cpu' or 'gpu'")
    unknown = set(options)-_OPTIONS
    if unknown:
        raise ValueError(f'unsupported options in a continuum: {", ".join(sorted(unknown))}')
    reference, field, constant = _reference(mf)
    if driver is None:
        driver = 'cpu' if field.xp is np else 'gpu'
    closed = reference.istype('RHF') and not reference.istype('ROHF')
    # the solvent terms are of the order of 1e-6 Eh
    opts = dict(E_CONVERGENCE=1e-9, R_CONVERGENCE=1e-8, MAXITER=100)
    opts.update(options)
    if not closed:
        opts['reference'] = 'qro' if reference.mo_occ.ndim == 2 else 'rohf'
        if driver == 'cpu':
            opts['ensure_minimum'] = opts.get('localizer', 'boys').lower() in ('boys', 'fb')
    elif 'qro_fock' in opts:
        raise ValueError('qro_fock requires a UHF reference')
    solver = _solver_class(driver, closed)(reference, pno=pno, triples=triples, auxbasis=auxbasis,
                                           frozen_core=frozen_core, **opts)
    solver.attach(field, name, constant)
    solver.kernel()
    e = dict(solver.e, solvent=solver.e_solvent)
    r = Result(name, float(e['tot']-e['corr']), float(e['ccsd']), float(e.get('t', 0.)),
               solver.e_solvent, e, solver)
    logger.note(mf, 'E(DLPNO-CCSD%s, %s) = %.12f  E_corr = %.12f  solvent term = %.3e',
                '(T)' if triples else '', name.upper(), r.e_tot, r.e_corr, r.e_field)
    return r
