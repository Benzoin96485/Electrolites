"""Resonant E1 RIXS with separate valence and CVS EE-ADC(2) SOC blocks.

Pass run(...) or analyze(...) results to adc_rixs.amplitudes and
adc_rixs.spectrum. See docs/M3_ADC_SOC_RIXS.md for the projections,
energy zero, units and range of the finite state-interaction model.
"""
from dataclasses import dataclass
from numbers import Real

import numpy as np

from . import adc_ee, adc_rixs, adc_soc, radc_triplet, uadc_population

__all__ = ['Transitions', 'transitions', 'analyze', 'run']


def _window(levels, vectors, ns, tol):
    """Repeat centroid energy and trace-averaged triplet weight within each group."""
    indices = np.arange(len(levels))
    groups = uadc_population._groups(levels, indices, True, tol)
    sizes = np.array(list(map(len, groups)))
    starts = np.cumsum(sizes)-sizes

    def average(a):
        return np.repeat(np.add.reduceat(a, starts)/sizes, sizes)

    weight = np.sum(abs(vectors[ns:])**2, axis=0)
    return indices, groups, average(levels), average(weight)


@dataclass
class Transitions:
    """Spin-free valence (with ground) and CVS (excited only) interaction data.

    dipoles[xyz, v, c] = <v|r|c> in bohr. Both containers retain
    the common reference for density checks. Only valence.labels and
    core.labels[1:] enter the two Hamiltonians.
    """
    valence: adc_soc.Transitions
    core: adc_soc.Transitions
    dipoles: np.ndarray
    origin: np.ndarray
    reference_energy: float

    @property
    def mol(self):
        return self.valence.mol

    def mean_density(self, mean_field):
        """One SOMF density shared by both blocks. Count each spatial parent once."""
        if mean_field != 'average':
            return self.valence.mean_density(mean_field)
        v, c = self.valence, self.core
        nv, nc = (1+d.metadata['nsinglets']+d.metadata['ntriplets'] for d in (v, c))
        return (nv*v.mean_density('average')+nc*c.mean_density('average')-v.reference)/(nv+nc-1)

    def interact(self, z, *, soc_scale=1., degeneracy_tol=1.e-8):
        """Apply the same i z dot s to both blocks using real AO z[3,nao,nao].

        Return host arrays for adc_rixs.amplitudes and adc_rixs.spectrum.
        Levels and Hamiltonians use the MP2 reference zero in hartree.
        Both *_energy arrays are gaps from the mixed valence ground state,
        averaged within adjacent-gap groups (degeneracy_tol in hartree).
        """
        if (isinstance(soc_scale, bool) or not isinstance(soc_scale, Real)
                or not np.isfinite(soc_scale) or soc_scale < 0):
            raise ValueError('soc_scale must be finite and nonnegative')
        v, c = self.valence, self.core
        hv = np.diag(v.spin_free) + soc_scale*v._soc(z)
        hc = np.diag(c.spin_free[1:]) + soc_scale*c._soc(z, with_reference=False)
        ev, uv = np.linalg.eigh(hv)
        ec, uc = np.linalg.eigh(hc)
        vi, vg, ve, vt = _window(ev[1:]-ev[0], uv[:, 1:], v.metadata['nsinglets']+1,
                                  degeneracy_tol)
        ci, cg, ce, ct = _window(ec-ev[0], uc, c.metadata['nsinglets'], degeneracy_tol)
        if ev[1]-ev[0] <= max(1.e-10, degeneracy_tol):
            raise ValueError('a unique mixed ground state is required for RIXS')
        if ec[0] <= ev[-1]+1.e-8:
            raise ValueError('mixed CVS levels must exceed all valence levels by >1e-8 Eh')
        d = uv.conj().T @ self.dipoles @ uc
        if not np.isfinite(d).all():
            raise ArithmeticError('nonfinite mixed RIXS transition dipoles')
        info = dict(method='supplied', soc_scale=float(soc_scale), degeneracy_tol=degeneracy_tol,
                    verified_count=v.metadata['verified_count'] and c.metadata['verified_count'],
                    fitted=v.metadata['fitted'])
        return dict(method='SOC-CVS-EE/EE-ADC(2)', backend=v.metadata['backend'], metadata=info,
                    origin=self.origin.copy(), core_orbitals=c.metadata['core_orbitals'],
                    include_double_core=c.metadata['include_double_core'],
                    reference_energy=self.reference_energy, ground_shift=ev[0],
                    valence_spin_free=v.spin_free.copy(), core_spin_free=c.spin_free[1:].copy(),
                    valence_hamiltonian=hv, core_hamiltonian=hc,
                    valence_vectors=uv, core_vectors=uc, valence_levels=ev, core_levels=ec,
                    valence_labels=v.labels, core_labels=c.labels[1:],
                    valence_indices=vi, core_indices=ci, valence_groups=vg, core_groups=cg,
                    valence_energy=ve, core_energy=ce,
                    valence_triplet_weight=vt, core_triplet_weight=ct,
                    absorption=d[:, 0].conj().T, emission=d[:, 1:].transpose(1, 2, 0))

    def mix(self, *, method='exact', somf_device='auto', mean_field='scf',
            somf_auxbasis='def2-universal-jfit', soc_scale=1., degeneracy_tol=1.e-8):
        """Build one molecular SOC operator using the choices of adc_soc.Transitions.mix."""
        z, info = adc_soc._operator(self, method, somf_device, mean_field, somf_auxbasis)
        result = self.interact(z, soc_scale=soc_scale, degeneracy_tol=degeneracy_tol)
        result['metadata'].update(info)
        return result


def transitions(valence_s, valence_t, core_s, core_t, *, origin='mass', verify_count=True):
    """Assemble ordered EE-ADC(2) singlet and projected triplet windows.

    Use four adc_ee.solve results with the same canonical RHF reference,
    correlation fit, spectator/virtual exclusions and device. Freeze the
    CVS holes in both valence solves and set correlate_core=False in CVS.
    """
    v = adc_soc.densities(valence_s, valence_t, verify_count=verify_count)
    c = adc_soc.densities(core_s, core_t, verify_count=verify_count)
    if ('core_orbitals' in v.metadata or 'core_orbitals' not in c.metadata
            or c.metadata['correlate_core']):
        raise ValueError('use valence then neutral CVS pairs with correlate_core=False')
    if c.spin_free[1:].min() <= v.spin_free[1:].max()+1.e-8:
        raise ValueError('CVS levels must exceed all valence levels by >1e-8 Eh')
    ss = adc_rixs.analyze(valence_s, core_s, origin=origin)
    tt = adc_rixs.analyze(valence_t, core_t, origin=ss['origin'])
    energies = np.array([(a.scf_energy, a.e_corr, a._adc_es.e_corr)
                         for a in (valence_s, valence_t, core_s, core_t)], dtype=float)
    if (not np.isfinite(energies).all()
            or not np.allclose(energies, energies[0, [0, 1, 1]], rtol=0., atol=1.e-9)
            or not np.allclose(v.reference, c.reference, rtol=0., atol=1.e-8)):
        raise ValueError('all four solves must have the same HF and MP2 reference')
    if np.max(abs(tt['absorption'])) > 1.e-9:
        raise ArithmeticError('nonzero spin-free ground-to-triplet absorption')
    nv, nc = ss['emission'].shape[:2]
    d = np.zeros((3, len(v.labels), len(c.labels)-1))
    d[:, 0, :nc] = ss['absorption'].T
    d[:, 1:nv+1, :nc] = ss['emission'].transpose(2, 0, 1)
    # A scalar in spin space preserves S and M. The M=0 triplet
    # emission applies identically to each of +1, 0 and -1.
    d[:, nv+1:, nc:] = np.kron(tt['emission'].transpose(2, 0, 1), np.eye(3))
    return Transitions(v, c, d, ss['origin'], float(energies[0, :2].sum()))


def analyze(valence_s, valence_t, core_s, core_t, *, origin='mass', verify_count=True, **options):
    """Mix four precomputed windows. See transitions and Transitions.mix."""
    data = transitions(valence_s, valence_t, core_s, core_t, origin=origin,
                       verify_count=verify_count)
    return data.mix(**options)


def run(mf, nvalence=4, ncore=4, *, valence_triplets=None, core_triplets=None,
        core_orbitals=None, ncvs=None, frozen=None, include_double_core=False,
        gpu=False, auxbasis=None, verify_count=True, max_roots=None, tol_residual=1.e-9,
        origin='mass', **options):
    """Solve and mix all four windows for resonant neutral ADC(2) RIXS.

    nvalence and ncore request spatial singlets. Triplet requests default
    to the same counts. frozen contains common spectators in the original
    MO numbering. Select additional CVS holes via core_orbitals or ncvs.
    Pass SOC settings as in Transitions.mix.
    """
    if getattr(mf, 'device', 'cpu') == 'gpu':
        mf = mf.to_cpu()
    if not mf.istype('RHF') or mf.istype('KohnShamDFT') or mf.istype('ROHF'):
        raise TypeError('use a canonical RHF reference')
    no = mf.mol.nelec[0]
    frozen = adc_ee._frozen(frozen, no, len(mf.mo_occ))
    core = radc_triplet._core(no, (frozen,), ncvs, core_orbitals, False, include_double_core)
    if core is None:
        raise ValueError('select core_orbitals or ncvs for RIXS')
    settings = dict(gpu=gpu, auxbasis=auxbasis, tol_residual=tol_residual,
                    verify_count=verify_count, max_roots=max_roots)
    val = dict(settings, frozen=tuple(sorted(frozen+core)))
    cvs = dict(settings, frozen=frozen, core_orbitals=core, include_double_core=include_double_core)
    sv = adc_ee.solve(mf, nvalence, **val)
    tv = adc_ee.solve(mf, nvalence if valence_triplets is None else valence_triplets,
                      triplet=True, **val)
    sc = adc_ee.solve(mf, ncore, **cvs)
    tc = adc_ee.solve(mf, ncore if core_triplets is None else core_triplets, triplet=True, **cvs)
    # The four solves already counted and expanded their individual windows.
    data = transitions(sv, tv, sc, tc, origin=origin, verify_count=False)
    for block in (data.valence, data.core):
        block.metadata['verified_count'] = bool(verify_count)
    return data.mix(**options)
