"""Dynamic correlation in CAS spin-orbit state interaction and magnetism.

Every model supplies an effective Hamiltonian over the CASCI roots of one spin.
Its eigenvectors define the states in all property matrices. The result is a
qdpt.Interaction with its magnetic, g, zero-field and spin-spin methods, also
accepted by kramers, aniso and mcd. Energies are in hartree. See
docs/M5_CAS_MAGNETIC.md.
"""
import numpy as np
from pyscf import fci, mcscf
from pyscf.data import nist
from pyscf.lib import logger

from electrolites import qdpt
from electrolites._population import host
from electrolites.isc.soc import SpinState

__all__ = ['CASReference', 'MODELS']

DIAGONAL = ('cas', 'sc-nevpt2', 'fic-nevpt2', 'fic-nevpt3', 'fic-nevpt4', 'caspt2',
            'ac0', 'ac0d', 'nevpts', 'fic-mrci', 'fic-cepa0', 'fic-acpf',
            'fic-aqcc', 'mrpt2')
MULTISTATE = ('qd-nevpt2', 'ms-caspt2', 'xms-caspt2', 'xdw-caspt2',
              'rms-caspt2', 'dcd-cas2')
MODELS = DIAGONAL + MULTISTATE + ('mrci',)
_GPU_ONLY = ('caspt2', 'ms-caspt2', 'xms-caspt2', 'xdw-caspt2', 'rms-caspt2')
# models whose Fock operator can be built from the common average density
_FOCK = ('sc-nevpt2', 'fic-nevpt2', 'caspt2', 'qd-nevpt2', 'ms-caspt2')


def _pt_options(name, options):
    """Keep all roots, spin sectors and orbital choices fixed by CASReference."""
    allowed = {'metric', 'thresh', 'dthresh', 'scaled', 'spin_project',
               'h_class', 'h_block_size'}
    if name.endswith('caspt2'):
        allowed |= {'shift', 'imag_shift', 'ipea', 'ipea_basis', 'ipea_density',
                    'conv_tol', 'max_cycle'}
        if name == 'xms-caspt2':
            allowed.add('msmr')
        if name == 'xdw-caspt2':
            allowed.add('zeta')
            zeta = options.get('zeta')
            if zeta is None or not np.isfinite(zeta) or zeta < 0:
                raise ValueError('XDW-CASPT2 needs finite nonnegative zeta in hartree^-2')
    elif name != 'fic-nevpt2':
        allowed.add('sc_thresh')
        if name == 'qd-nevpt2':
            allowed.add('contraction')
    unknown = options.keys() - allowed
    if unknown:
        raise ValueError(f'unknown options for {name}: {sorted(unknown)}')
    if options.get('metric', 'orca') not in ('orca', 'molcas'):
        raise ValueError("metric must be 'orca' or 'molcas'")
    for key in ('max_cycle', 'h_block_size'):
        value = options.get(key, 1)
        if value is None and key == 'h_block_size':
            continue
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f'{key} must be a positive integer')
    for key in ('conv_tol', 'thresh', 'dthresh', 'sc_thresh'):
        value = options.get(key)
        if value is not None and (not np.isfinite(value) or value < 0
                                  or (key == 'conv_tol' and value == 0)):
            raise ValueError(f'invalid {key} threshold')


def _solved(pt):
    """Check the iterative first-order equations of a PT2 object."""
    if pt.coupled and getattr(pt, 'cycles', 0) >= pt.max_cycle - 1:
        raise RuntimeError('the first-order equations did not converge')


def _single(cls, attribute='e_tot'):
    def energies(ref, mc, options):
        out = []
        for root in range(len(mc.ci)):
            pt = cls()(mc, root=root, nfrozen=options['nfrozen'])
            for k, v in options.items():
                setattr(pt, k, v)
            pt.kernel()
            _solved(pt)
            out.append(getattr(pt, attribute))
        return np.array(out)
    return energies


def _caspt2():
    from electrolites.caspt2_gpu import CASPT2
    return CASPT2


def _nevpt2():
    from electrolites.fic_nevpt2_gpu import FICNEVPT2
    return FICNEVPT2


def _sc_nevpt2(ref, mc, options):
    if 'fock_dm_ao' in options or options['nfrozen'] or ref.density_fit:
        return _single(_nevpt2, 'e_tot_sc')(ref, mc, options)
    options = dict(options)
    backend, _ = options.pop('backend'), options.pop('nfrozen')
    cutoff = options.pop('pt2_single_cutoff', None)
    if cutoff is not None and (not np.isfinite(cutoff) or cutoff < 0):
        raise ValueError('pt2_single_cutoff must be finite and nonnegative')
    if options:
        raise ValueError(f'unknown options {sorted(options)}')
    states = ref.sectors[mc.nelecas]
    return mc.e_tot + qdpt._sc_nevpt2(ref.mf, ref.mo, states, backend, cutoff)


def _ac0(method):
    def energies(ref, mc, options):
        from electrolites import ac0
        return np.array([x['total'] for x in ac0.spectrum(mc, method, **options)['states']])
    return energies


def _fic(method, order=None):
    def energies(ref, mc, options):
        options = dict(options)
        davidson = options.pop('davidson', False)
        out = []
        for root in range(len(mc.ci)):
            if order:
                from electrolites.fic_nevpt import fic_nevpt
                r = fic_nevpt(mc, order, root=root, **options)
                out.append(r.e_ref + r.e_corr)
                continue
            from electrolites.fic_mrci import fic_mrci
            r = fic_mrci(mc, method, root=root, **options)
            if not r.converged:
                raise RuntimeError(f'FIC-{method} root {root} did not converge')
            out.append(r.e_tot + (r.e_davidson if davidson else 0.))
        return np.array(out)
    return energies


def _mrpt2(ref, mc, options):
    from electrolites import mrci
    options = dict(options)
    r = mrci.mrpt2(ref.mf, ref.ncas, ref.nelecas, {mc.spin_s: len(mc.ci)}, h0='projected',
                   frozen=options.pop('nfrozen'), mo_coeff=ref.mo,
                   auxbasis=ref.auxbasis, **options)
    if len(r.states) != len(mc.ci) or any(
            abs(x.e_ref - e) > 1e-6 for x, e in zip(r.states, mc.e_tot)):
        raise RuntimeError('MRPT2 found other reference roots than the CASCI')
    return r.e_tot


_ENERGIES = {
    'cas': lambda ref, mc, options: np.array(mc.e_tot),
    'sc-nevpt2': _sc_nevpt2, 'fic-nevpt2': _single(_nevpt2),
    'fic-nevpt3': _fic(None, 3), 'fic-nevpt4': _fic(None, 4),
    'caspt2': _single(_caspt2),
    'ac0': _ac0('AC0'), 'ac0d': _ac0('AC0D'), 'nevpts': _ac0('NEVPTS'),
    'fic-mrci': _fic('mrci'), 'fic-cepa0': _fic('cepa0'), 'fic-acpf': _fic('acpf'),
    'fic-aqcc': _fic('aqcc'), 'mrpt2': _mrpt2,
}


def _multistate(mc, model, options):
    """Symmetric effective Hamiltonian over the CASCI roots of mc."""
    from electrolites import mrpt2_multistate as ms
    options = dict(options)
    driver = ms.QDNEVPT2 if model == 'qd-nevpt2' else ms.MSCASPT2
    if 'fock_dm_ao' in options:
        # _MultiState._single sets this argument *after* applying its options.
        # QD and MS pass no per-state density; supply the cross-spin average.
        common = options.pop('fock_dm_ao')

        class CommonFock(driver):
            def _single(self, cls, root=0, ci=None, fock_dm_ao=None, *, reference_energy=None):
                return super()._single(cls, root, ci, common, reference_energy=reference_energy)

        driver = CommonFock
    if model == 'xms-caspt2':
        options['xms'] = True
    if model == 'rms-caspt2':
        options['zeta'] = np.inf
    s = driver(mc, **options)
    s.kernel()
    for pt in s.pts:
        _solved(pt)
    # XMS and XDW use rotated reference states
    u = getattr(s, 'u_xms', None)
    return s.heff if u is None else u @ s.heff @ u.T


def _degenerate_sets(e, tol):
    cuts = [0] + [i for i in range(1, len(e)) if e[i] - e[i-1] > tol] + [len(e)]
    return [slice(a, b) for a, b in zip(cuts, cuts[1:]) if b - a > 1]


def _splitting(heff, sets):
    """Largest energy splitting of degenerate CASCI roots inside heff."""
    return max((float(np.ptp(np.linalg.eigvalsh(heff[k, k]))) for k in sets), default=0.)


class CASReference:
    """CASCI roots, mean field and orbitals shared by all correlation models.

    The arguments are those of ``qdpt.casci`` without shifts and pt2. The
    orbitals must be complete. ``cas`` is the uncorrelated qdpt.Interaction and
    ``interaction(model)`` a correlated one.
    """

    def __init__(self, mf, ncas, nelecas, roots, *, mo_coeff=None, backend='cpu', **options):
        if options.get('shifts') is not None or options.get('pt2') is not None:
            raise ValueError('choose the correlation in interaction(model)')
        self.cas = r = qdpt.casci(mf, ncas, nelecas, roots, mo_coeff=mo_coeff,
                                  backend=backend, **options)
        self.mol, self.roots, self.backend = mf.mol, dict(roots), backend
        self.ncas, self.nelecas, self.ncore = ncas, nelecas, r.core.shape[1]
        self.mo = np.array(host(mf.mo_coeff if mo_coeff is None else mo_coeff))
        if self.mo.shape[1] != self.mol.nao:
            raise ValueError('dynamic correlation needs the complete virtual space')
        overlap = self.mo.T @ self.mol.intor_symmetric('int1e_ovlp') @ self.mo
        if not np.allclose(overlap, np.eye(self.mol.nao), rtol=0, atol=1e-8):
            raise ValueError('all orbitals including the virtuals must be S-orthonormal')
        ref = mf.to_cpu() if getattr(mf, 'device', 'cpu') == 'gpu' else mf
        self.density_fit = r.metadata['density_fit']
        self.auxbasis = None
        if self.density_fit:
            self.auxbasis = getattr(getattr(ref, 'with_df', None), 'auxbasis', None)
            if self.auxbasis is None:
                from pyscf import df
                self.auxbasis = df.make_auxbasis(self.mol)
        self.mf = ref.undo_df() if hasattr(ref, 'undo_df') else ref
        self._somf = {'method': r.metadata['method'], 'somf_device': r.metadata['somf_device'],
                      'auxbasis': options.get('auxbasis', 'def2-universal-jfit')}
        self.sectors = {}
        for st in r.states:
            self.sectors.setdefault(tuple(st.nelec), []).append(st)
        # equal weight for each spin, then for each root
        self.dm_active = sum(
            fci.direct_spin1.make_rdm1(st.highest, ncas, st.nelec) / len(s) / len(self.sectors)
            for s in self.sectors.values() for st in s)

    def solver(self, nelec):
        """PySCF CASCI object that holds the roots of one spin."""
        mc = mcscf.CASCI(self.mf, self.ncas, nelec, ncore=self.ncore)
        if self.density_fit:
            mc = mc.density_fit(auxbasis=self.auxbasis)
        states = self.sectors[nelec]
        mc.mo_coeff, mc.converged, mc.verbose = self.mo, True, self.mol.verbose
        mc.ci = [np.array(st.highest) for st in states]
        mc.e_tot = np.array([st.energy for st in states])
        mc.spin_s = states[0].s
        mc.fcisolver.spin = nelec[0] - nelec[1]
        return mc

    def _given(self, model):
        """User matrices or vectors of total energies, {S: array}."""
        out = {}
        if model.keys() != self.roots.keys():
            raise ValueError('give one effective Hamiltonian for each requested spin')
        for nelec, states in self.sectors.items():
            s = states[0].s
            h = np.asarray(model[s])
            h = np.diag(h) if h.ndim == 1 else h
            if (h.shape != (len(states),) * 2 or h.dtype.kind not in 'fui'
                    or not np.isfinite(h).all()
                    or abs(h - h.T).max() > 1e-10):
                raise ValueError(f'need energies or a real symmetric matrix for S={s}')
            out[nelec] = (h.astype(float) + h.T) * .5
        return out

    def interaction(self, model='cas', *, nfrozen=0, fock='state', average_degenerate=False,
                    degeneracy_tol=1e-7, **options):
        """qdpt.Interaction with the dynamic correlation of ``model``.

        model is one of MODELS or {S: energies or effective Hamiltonian}, total
        energies in the CASCI roots of ``cas``. nfrozen core orbitals are not
        correlated. fock='average' takes the Fock operator of NEVPT2 and CASPT2
        from the average density of all roots and spins. average_degenerate gives degenerate
        CASCI roots (degeneracy_tol) their mean diagonal correction. options go
        to the model, for example backend, shift, imag_shift, contraction, zeta.
        The metadata hold the effective Hamiltonian, the rotation of the CASCI
        roots (columns) and the splitting of degenerate CASCI roots.
        """
        name = 'custom' if isinstance(model, dict) else str(model).lower()
        if not isinstance(model, dict) and name not in MODELS:
            raise ValueError(f'model must be one of {MODELS} or a dictionary')
        if 'h0' in options:
            raise ValueError('the zeroth-order Hamiltonian is fixed by the model')
        if {'root', 'roots', 'refs', 'states', 'density_fit', 'mo_coeff', 'auxbasis'} & options.keys():
            raise ValueError('roots, orbitals and density fitting are fixed by CASReference')
        if 'davidson' in options and name != 'fic-mrci':
            raise ValueError('davidson is available only for fic-mrci')
        if (isinstance(nfrozen, bool) or not isinstance(nfrozen, (int, np.integer))
                or not 0 <= nfrozen <= self.ncore):
            raise ValueError('nfrozen must count inactive doubly occupied orbitals')
        if fock not in ('state', 'average'):
            raise ValueError("fock must be 'state' or 'average'")
        if fock == 'average' and name not in _FOCK:
            raise ValueError(f"fock='average' is available for {_FOCK}")
        if average_degenerate and name not in DIAGONAL:
            raise ValueError('average_degenerate is for diagonal corrections')
        if not np.isfinite(degeneracy_tol) or degeneracy_tol < 0:
            raise ValueError('degeneracy_tol must be finite and nonnegative')
        if name in ('custom', 'cas') and (options or nfrozen):
            raise ValueError('this model has no options')
        if name.startswith('fic-') and name != 'fic-nevpt2' and self.density_fit:
            raise ValueError(f'{name} requires exact integrals')
        backend = options.get('backend', self.backend)
        if backend not in ('cpu', 'gpu'):
            raise ValueError("backend must be 'cpu' or 'gpu'")
        use_fic = name == 'sc-nevpt2' and (nfrozen or self.density_fit or fock == 'average')
        if name in _GPU_ONLY:
            if backend != 'gpu':
                raise ValueError(f"{name} with these options requires backend='gpu'")
            options.pop('backend', None)       # native GPU-only PT2 drivers
            _pt_options(name, options)
        elif name in ('fic-nevpt2', 'qd-nevpt2') or use_fic:
            options.pop('backend', None)
            _pt_options(name, options)
            options['backend'] = backend
        elif name == 'dcd-cas2':
            if options.pop('backend', 'cpu') != 'cpu':
                raise ValueError("dcd-cas2 runs on the host")
        elif name not in ('custom', 'cas'):
            options.setdefault('backend', self.backend)
        if name == 'mrci':
            return self._mrci(nfrozen, options)
        shown = dict(options)
        if name not in ('custom', 'cas'):
            shown['backend'] = 'cpu' if name == 'dcd-cas2' else backend
        options['nfrozen'] = nfrozen
        if fock == 'average':
            act = self.mo[:, self.ncore:self.ncore + self.ncas]
            options['fock_dm_ao'] = act @ self.dm_active @ act.T
        if name == 'custom':
            heffs = self._given(model)
        elif name == 'dcd-cas2':
            return self._dcdcas(shown, options)
        else:
            heffs = {}
            for nelec in self.sectors:
                mc = self.solver(nelec)
                heffs[nelec] = np.diag(_ENERGIES[name](self, mc, options)) \
                    if name in DIAGONAL else _multistate(mc, name, options)
        states, shifts, info = [], [], {}
        worst = 0.
        for nelec, roots in self.sectors.items():
            h, e = heffs[nelec], np.array([st.energy for st in roots])
            if (h.shape != (len(e), len(e)) or not np.isfinite(h).all()
                    or np.iscomplexobj(h) or abs(h - h.T).max() > 1e-10):
                raise RuntimeError(f'{name} returned an invalid effective Hamiltonian')
            sets = _degenerate_sets(e, degeneracy_tol)
            worst = max(worst, _splitting(h, sets))
            if average_degenerate:
                for k in sets:
                    correction = np.mean(np.diag(h)[k] - e[k])
                    h[k, k] = np.diag(e[k] + correction)
            if np.any(h - np.diag(np.diag(h))):
                total, u = np.linalg.eigh(h)
                u = u * np.where(u[abs(u).argmax(axis=0), np.arange(len(e))] < 0, -1, 1)
                roots = self._rotated(roots, u, name)
            else:                            # keep the order of the CASCI roots
                total, u = np.diag(h), np.eye(len(e))
            states += roots
            shifts.append(total - u.T**2 @ e)
            info[roots[0].s] = h, u
        worst *= nist.HARTREE2WAVENUMBER
        if worst > .1:
            logger.warn(self.mol, '%s splits degenerate CASCI roots by %.2f cm-1%s', name, worst,
                        ', averaged' if average_degenerate else '')
        return self._finish(states, np.concatenate(shifts), name, dict(shown, nfrozen=nfrozen),
                            fock=fock, average_degenerate=average_degenerate,
                            effective_hamiltonian={s: x[0] for s, x in info.items()},
                            rotation={s: x[1] for s, x in info.items()},
                            degeneracy_error_cm=worst)

    def _rotated(self, roots, u, name):
        e = np.array([st.energy for st in roots])
        return [SpinState(roots[0].s, sum(x * st.highest for x, st in zip(c, roots)),
                          roots[0].nelec, self.ncas, float(c**2 @ e),
                          f'{name} S={roots[0].s} root {k}') for k, c in enumerate(u.T)]

    def _finish(self, states, shifts, name, options, **info):
        r, base = qdpt.state_interaction(states, self.cas.z_act, shifts=shifts), self.cas
        r.core, r.active, r.mol, r.density = base.core, base.active, base.mol, base.density
        r.metadata = dict(base.metadata, diagonal_shifts=bool(np.any(shifts)), model=name,
                          model_options=options, **info)
        return r

    def _dcdcas(self, shown, options):
        """The lowest DCD-CAS(2) states of the whole CASCI space."""
        from electrolites.dcdcas import dcdcas2
        options = dict(options)
        corrected = options.pop('corrected', None)
        if corrected is not None and (
                not isinstance(corrected, dict) or any(
                    s not in self.roots or isinstance(n, bool)
                    or not isinstance(n, (int, np.integer)) or not 0 <= n <= self.roots[s]
                    for s, n in corrected.items())):
            raise ValueError('corrected must give counts of requested roots by spin')
        options.setdefault('dm_active', self.dm_active)
        mc = self.solver(next(iter(self.sectors)))
        res = dcdcas2(mc, list(self.roots), density_fit=mc.with_df if self.density_fit else None,
                      **options)
        states, shifts = [], []
        for st, (s, k) in zip(res.spin_states(self.roots, corrected),
                              [(s, k) for s, n in self.roots.items() for k in range(n)]):
            b = res.blocks[s]
            e = float(b.coeff[:, k]**2 @ b.e_cas)
            shifts.append(st.energy - e)
            states.append(SpinState(st.s, st.ci, st.nelec, st.norb, e, st.label))
        # Reconstruct the scalar matrix with exactly the same bias corrections
        # as the states above (Lang & Neese 2019, Eq. 10).
        heff = {}
        for s, b in res.blocks.items():
            n = len(b.e_tot) if corrected is None else corrected.get(s, 0)
            e = np.concatenate((b.e_tot[:n], b.e_dressed[n:]))
            heff[s] = (b.coeff * e) @ b.coeff.T
        return self._finish(
            states, np.array(shifts), 'dcd-cas2', dict(shown, nfrozen=options['nfrozen']),
            effective_hamiltonian=heff,
            rotation={s: b.coeff[:, :self.roots[s]] for s, b in res.blocks.items()})

    def _mrci(self, nfrozen, options):
        """Correlated wave functions in all property matrices."""
        from electrolites import mrci
        options = dict(options)
        correction = options.pop('correction', None)
        if options.get('method', 'mrci') != 'mrci' and max(self.roots.values()) > 1:
            raise ValueError('coupled-pair roots of equal spin are not orthogonal')
        res = mrci.kernel(self.mf, self.ncas, self.nelecas, self.roots, frozen=nfrozen,
                          mo_coeff=self.mo, auxbasis=self.auxbasis,
                          **dict({'backend': self.backend}, **options))
        if not res.converged:
            raise RuntimeError('MRCI did not converge')
        r = mrci.state_interaction(res.states, correction=correction,
                                   density=self.cas.density, **self._somf)
        r.metadata.update(model='mrci', model_options=dict(options, nfrozen=nfrozen,
                                                           correction=correction))
        return r
