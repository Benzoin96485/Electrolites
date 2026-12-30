"""Second-order spin-orbit contribution to the CCSD zero-field splitting.

See docs/M6_CC_SOC_ZFS.md for the orientation derivative and the separate
definitions for complete and truncated coupled-cluster spaces.
"""
from dataclasses import dataclass

import numpy as np
from pyscf import gto
from pyscf.data import nist

from . import _cc_transverse as flip
from . import cc_magnetic as mag
from . import epr_response, somf
from ._population import host
from .cas_ramsey import _positive
from .qdpt import _spin

__all__ = ['ZFS', 'zfs']


@dataclass
class ZFS(epr_response.ZFS):
    """A spin Hamiltonian S.D.S, with axes in columns and energies in cm^-1.

    chi_parallel and chi_transverse are energy Hessians (Eh) for the
    three spatial SOC matrices times s_z or s_y. The latter includes
    both signs of a single spin flip. effective_cm is traceless, in order
    M = S,...,-S. soc_centroid_cm is the omitted scalar SOC energy.
    """
    spin: float
    model: str
    orbitals: str
    backend: str
    operator: str
    chi_parallel: np.ndarray
    chi_transverse: np.ndarray
    effective_cm: np.ndarray
    soc_centroid_cm: float
    diagnostics: dict
    memory_mb: float

    @property
    def levels_cm(self):
        """Splittings about the multiplet mean, in increasing energy order."""
        return np.linalg.eigvalsh(self.effective_cm)


def _integrals(st, soc, mean_field):
    """Make one fixed real antisymmetric spatial operator in hartree."""
    mol = st.mf.mol
    if mean_field not in ('scf', 'correlated'):
        raise ValueError("mean_field must be 'scf' or 'correlated'")
    if mean_field != 'scf' and (not isinstance(soc, str) or soc != 'exact'):
        raise ValueError("mean_field='correlated' requires soc='exact'")
    if isinstance(soc, str):
        if soc not in ('1e', 'exact'):
            raise ValueError("use soc='1e', 'exact' or three real antisymmetric AO matrices")
        dm, _ = mag._mean_field(st, mean_field)
        z = somf.somf_integrals(mol, dm, method=soc)
        label = '1e' if soc == '1e' else 'somf_'+mean_field
    else:
        z = np.asarray(host(soc))
        label = 'supplied'
    if (z.shape != (3, mol.nao, mol.nao) or z.dtype.kind not in 'iuf'
            or not np.isfinite(z).all()):
        raise ValueError('expected three finite real SOC matrices (3, nao, nao)')
    z = np.asarray(z, dtype=float)
    scale = np.max(abs(z), axis=(1, 2))
    err = np.max(abs(z+z.transpose(0, 2, 1)), axis=(1, 2))
    if np.any(err > 1.e-10*scale):
        raise ValueError('each SOC spatial matrix must be antisymmetric')
    # Normalize for the linear solves, including very small components.
    scale[scale == 0.] = 1.
    z = z/scale[:, None, None]
    return .5*(z-z.transpose(0, 2, 1)), np.outer(scale, scale), label


def _check_state(st, model):
    if not isinstance(st, mag.State) or st.method != 'ccsd':
        raise TypeError('use a cc_magnetic CCSD state')
    mag._open_shell(st, 2)
    w, mol = st.work, st.mf.mol
    if (mol.has_ecp() or mol._pseudo or np.any(mol._atm[:, gto.NUC_MOD_OF] != gto.NUC_POINT)
            or any(getattr(st.mf, f, None) is not None for f in ('with_pressure', 'mm_mol'))):
        raise NotImplementedError('use an all-electron vacuum reference with point nuclei')
    if st.mf.get_hcore().ndim != 2:
        raise NotImplementedError('a spin-independent core Hamiltonian is required')
    if w.nf or len(w.spin) != 2*mol.nao:
        raise NotImplementedError('use all electrons, no frozen orbitals and complete AO spaces')
    if mol.spin != int(np.sum(1-2*w.spin[:w.no])):
        raise ValueError('occupied spin labels disagree with the molecular spin')
    if model not in ('complete', 'constrained'):
        raise ValueError("model must be 'complete' or 'constrained'")
    complete = min(w.no, len(w.spin)-w.no) == 2
    if complete != (model == 'complete'):
        if complete:
            raise ValueError("use model='complete' for two electrons or two holes")
        raise ValueError("this is a truncated space, explicitly request model='constrained'")
    return complete


def _longitudinal(w, z, pole_tol, check_tol, info):
    """Imaginary antisymmetric SOC field, using the spin-conserving engine."""
    if not len(w.vo):
        return np.zeros((3, 3)), 0.
    if w.relaxed:
        sv = flip._minimum(w.xp, mag._hessian(w, -1))
        if not sv > pole_tol:
            raise ValueError('singular imaginary collinear orbital Hessian')
        info['hf_imaginary_min'] = sv
    fields = w.xp.stack([mag._spin_matrix(w, (.5*t, -.5*t)) for t in z])
    results = [mag._perturb(w, x, -1) for x in fields]
    dens = w.xp.stack([r[0] for r in results])
    # Both operator and bra-ket density carry i. There is no conjugation.
    a = -host(fields.reshape(3, -1) @ dens.reshape(3, -1).T)
    err = float(np.max(abs(a-a.T)))/max(1., float(np.max(abs(a))))
    residual = max(r[2] for r in results)
    flip._check(err, check_tol, 'longitudinal reciprocity')
    flip._check(residual, check_tol, 'longitudinal response')
    info.update(longitudinal_reciprocity=err, longitudinal_residual=residual)
    return .5*(a+a.T), residual


def zfs(st, *, model='complete', soc='1e', mean_field='scf', spin_spin=False,
        pole_tol=1.e-7, check_tol=1.e-7, max_memory=None):
    """Static second-order spin-orbit splitting of a high-spin UHF CCSD state.

    Pass cc_magnetic.solve(mf) for a real all-electron system, with
    M_S = S >= 1. Both relaxed and unrelaxed orbitals are supported.
    model='complete' requires two electrons or two holes and an isolated
    triplet. For a truncated CCSD space use model='constrained' to select
    a specific projected spin-rotation model. It assumes the highest spin
    projection and cannot certify an exact spin multiplet.

    soc='1e' uses one-electron Breit-Pauli, 'exact' uses the fixed SOMF
    operator with exact Coulomb/exchange integrals at the 'scf' or
    'correlated' total density. A real antisymmetric AO array z of shape
    (3,nao,nao) in Eh specifies H_so = sum_k i z_k sigma_k / 2 directly.
    No two-body SOC response is implied. spin_spin=True adds the direct
    first-order electronic dipole interaction of cc_magnetic.zfs_spin_spin.

    pole_tol (Eh) bounds the singular values of the required inverses.
    check_tol controls solve and symmetry checks. max_memory is in MB.
    Returns a ZFS result, with contributions given before trace removal.
    See docs/M6_CC_SOC_ZFS.md for the projected model and checks.
    """
    complete = _check_state(st, model)
    if not isinstance(spin_spin, bool):
        raise ValueError('spin_spin must be a boolean')
    w, mol, xp = st.work, st.mf.mol, st.work.xp
    pole_tol = _positive(pole_tol, 'pole_tol')
    check_tol = _positive(check_tol, 'check_tol')
    flip._check(st.residual, check_tol, 'CCSD state')
    memory = _positive(mol.max_memory if max_memory is None else max_memory, 'max_memory')
    if xp is not np:
        memory = min(memory, .85*xp.cuda.runtime.memGetInfo()[0]*1.e-6)
    need = flip.budget(w, 7)+8.e-6*240*sum(t.size for t in w.t)
    if need > memory:
        raise MemoryError(f'CCSD SOC response needs about {need:.3g} MB, '
                          f'{memory:.3g} MB available')
    overlap = st.mf.get_ovlp()
    for c in w.c:
        err = xp.max(abs(c.T @ xp.asarray(overlap) @ c-xp.eye(mol.nao)))
        if not float(err) < 1.e-8:
            raise ValueError('inconsistent reference orbitals and AO overlap')
    z, scale, label = _integrals(st, soc, mean_field)

    # i z sigma_y/2 is real symmetric: alpha-beta z/2, beta-alpha -z/2.
    # The real transpose used by flip() provides precisely the minus sign.
    uniform = flip.flip(w, overlap[None])[0]
    engine = flip.Response(w, 0., uniform, complete, not complete, pole_tol, check_tol,
                           anchor=not complete)
    transverse = engine.kernel(flip.flip(w, .5*z))*scale
    info = engine.info
    parallel, residual = _longitudinal(w, z, pole_tol, check_tol, info)
    parallel *= scale
    s = .5*mol.spin
    info['hf_spin_square'] = float(st.mf.spin_square()[0])
    # Highest-M expectation of a traceless quadratic spin Hamiltonian
    # along n is S(S-1/2) n^T D n. Each E^(2) is half an energy Hessian.
    prefactor = 1./(s*(2*s-1))
    parts = dict(soc_parallel=prefactor*parallel, soc_transverse=-prefactor*transverse)
    if spin_spin:
        ss = mag.zfs_spin_spin(st)
        parts['spin_spin'] = ss.contributions['spin_spin']/nist.HARTREE2WAVENUMBER
    scalar = nist.HARTREE2WAVENUMBER*np.trace(parallel+2*transverse)/6
    q = epr_response._zfs_result(parts, max(residual, engine.residual, st.residual))
    spin = _spin(s)
    effective = np.einsum('ij,iab,jbc->ac', q.tensor_cm, spin, spin)
    return ZFS(**vars(q), spin=s, model=model, orbitals=st.orbitals,
               backend='cpu' if xp is np else 'gpu', operator=label,
               chi_parallel=parallel, chi_transverse=transverse, effective_cm=effective,
               soc_centroid_cm=float(scalar), diagnostics=info, memory_mb=need)
