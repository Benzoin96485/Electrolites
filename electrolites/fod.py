"""Fractional occupation number weighted density (FOD) on the GPU (roadmap
M1, first queue item 2; Grimme and Hansen, Angew. Chem. Int. Ed. 54, 12308
(2015); ORCA 7.0 manual §5.3).

Convention, as in ORCA:

* a finite-temperature (Fermi-smeared) KS-DFT SCF at the electronic
  temperature ``T_el`` -- by default ORCA's ``T_el = 20000 K * a_x + 5000 K``
  with ``a_x`` the global fraction of exact exchange of the functional
  (5000 K for TPSS, 9000 K for B3LYP); ``sigma = k_B T_el``;
* occupations ``f_i`` in ``[0, 1]`` per spin orbital (an RKS spatial orbital
  holding ``mo_occ = 2 f_i`` counts once per spin);
* the FOD weight of a level is ``delta_1 - delta_2 f_i``: ``1 - f_i`` for
  levels below the Fermi level (``f_i > 1/2``) and ``f_i`` above it;
* ``rho_FOD(r) = sum_i w_i |phi_i(r)|^2``, ``N_FOD = integral rho_FOD =
  sum_i w_i``, and the per-atom FOD is the Mulliken partition of ``rho_FOD``
  (ORCA's "Mulliken reduced orbital charges based on rho_FOD").

With ``fix_spin=False`` (default) one Fermi level is shared by both spins,
which is what a free-energy minimisation over all spin orbitals gives;
``fix_spin=True`` keeps ``N_alpha`` and ``N_beta`` fixed with one Fermi level
per spin.  The smearing itself is GPU4PySCF's (``mf.smearing``).

    from electrolites import fod
    res = fod.fod(dft.RKS(mol, xc='tpss'))      # runs the smeared SCF
    res['n_fod'], res['atom_fod']
    fod.cube(mol, 'fod.cube', res['dm_fod'])    # plot at 0.005 e/bohr^3
"""
import numpy as np
import cupy as cp

from pyscf.lib import logger

#: Boltzmann constant in Hartree/K (CODATA 2018: k_B / E_h)
KB_HARTREE = 3.166811563455608e-06

__all__ = ['orca_temperature', 'fod', 'fod_weights', 'fod_density', 'cube']


def orca_temperature(mf):
    """ORCA's FOD temperature (manual eq. 5.27): ``20000 K * a_x + 5000 K``.

    ``a_x`` is the global exact-exchange fraction (0 for HF-free functionals;
    for range-separated hybrids the short-range fraction ``hyb``, which is
    what ``rsh_and_hybrid_coeff`` reports).  HF (no ``xc``) counts as 1."""
    xc = getattr(mf, 'xc', None)
    if xc is None:
        return 25000.
    omega, alpha, hyb = mf._numint.rsh_and_hybrid_coeff(xc, spin=mf.mol.spin)
    return 20000. * float(hyb) + 5000.


def fod_weights(mo_occ, restricted):
    """FOD weights per orbital, ``(nmo,)`` for RKS (per spin) or ``(2, nmo)``.

    ``f = mo_occ / 2`` (RKS) or ``mo_occ`` (UKS); weight ``1 - f`` where
    ``f > 1/2``, else ``f``."""
    f = cp.asarray(mo_occ) * (.5 if restricted else 1.)
    return cp.where(f > .5, 1. - f, f)


def fod_density(mo_coeff, mo_occ, restricted):
    """AO matrix of ``rho_FOD`` (total over both spins), device."""
    w = fod_weights(mo_occ, restricted)
    c = cp.asarray(mo_coeff)
    if restricted:
        return 2. * (c * w) @ c.T
    return (c[0] * w[0]) @ c[0].T + (c[1] * w[1]) @ c[1].T


def cube(mol, outfile, dm_fod, **kwargs):
    """``rho_FOD`` on a cube grid (``cubegen_gpu.density``)."""
    from electrolites import cubegen_gpu
    return cubegen_gpu.density(mol, outfile, dm_fod, **kwargs)


def fod(mf, temperature=None, fix_spin=False, dm0=None, conv_tol=1e-9,
        verbose=None):
    """Run the Fermi-smeared SCF of ``mf``'s method at ``temperature`` (K;
    ORCA's default from the functional if None) and return the FOD analysis.

    ``mf`` is a GPU4PySCF RKS/UKS (or RHF/UHF) object; it is not modified.
    Returns a dict: ``temperature``, ``sigma`` (Eh), ``mf`` (the converged
    smeared SCF), ``weights`` (host), ``n_fod``, ``n_fod_spin``
    (alpha, beta), ``dm_fod`` (device AO matrix), ``atom_fod`` (Mulliken
    partition per atom), ``e_free`` and ``entropy``.
    """
    from electrolites.population import _atom_sum, _diag_prod
    if temperature is None:
        temperature = orca_temperature(mf)
    sigma = KB_HARTREE * temperature
    restricted = mf.istype('RHF') and not mf.istype('ROHF')
    if mf.istype('ROHF'):
        raise NotImplementedError('FOD: smearing is defined for RKS/UKS '
                                  '(and RHF/UHF), not ROHF/ROKS')
    mfs = mf.copy().smearing(sigma=sigma, method='fermi', fix_spin=fix_spin)
    mfs.conv_tol = conv_tol
    if verbose is not None:
        mfs.verbose = verbose
    if dm0 is None and mf.mo_coeff is not None:
        dm0 = mf.make_rdm1()
    mfs.kernel(dm0=dm0)
    if not mfs.converged:
        logger.warn(mfs, 'FOD: the smeared SCF did not converge')
    mol = mf.mol
    w = fod_weights(mfs.mo_occ, restricted)
    dm = fod_density(mfs.mo_coeff, mfs.mo_occ, restricted)
    s = cp.asarray(mfs.get_ovlp())
    atom = _atom_sum(mol, _diag_prod(dm, s))
    if restricted:
        nspin = (float(w.sum()),) * 2
    else:
        nspin = (float(w[0].sum()), float(w[1].sum()))
    out = dict(temperature=temperature, sigma=sigma, mf=mfs,
               weights=cp.asnumpy(w), n_fod=sum(nspin), n_fod_spin=nspin,
               dm_fod=dm, atom_fod=atom, e_free=float(mfs.e_free),
               entropy=float(mfs.entropy), converged=bool(mfs.converged))
    log = logger.new_logger(mf, verbose)
    log.note('FOD at T_el = %.1f K (sigma = %.6g Eh): N_FOD = %.6f '
             '(alpha %.6f, beta %.6f)', temperature, sigma, out['n_fod'],
             *nspin)
    for ia in range(mol.natm):
        log.note('  FOD %3d %-2s %10.6f', ia, mol.atom_symbol(ia), atom[ia])
    return out
