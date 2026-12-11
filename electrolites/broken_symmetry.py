"""Broken-symmetry exchange couplings on the GPU (roadmap M1, first queue
item 5).

Spin Hamiltonian and sign convention (ORCA's): ``H = -2 J S_A . S_B``, so
``J < 0`` is antiferromagnetic.  From the high-spin (HS, ``M_S = S_A +
S_B``) and broken-symmetry (BS, ``M_S = |S_A - S_B|``) single determinants,
with ``Delta = E_HS - E_BS`` and ``S_max = S_A + S_B``:

* ``J1 = -Delta / S_max^2``                  (Noodleman, strong-overlap-free
  limit; Ginsberg / Noodleman / Davidson)
* ``J2 = -Delta / (S_max (S_max + 1))``      (Bencini / Ruiz, strong
  overlap)
* ``J3 = -Delta / (<S^2>_HS - <S^2>_BS)``    (Yamaguchi; interpolates)

ORCA prints the same three ``J(1)``, ``J(2)``, ``J(3)``.  :func:`flip_guess`
builds the BS starting density the usual way: the converged HS alpha and
beta densities with the AO blocks of the flipped fragment exchanged, so the
fragment's unpaired electrons change spin; :func:`broken_symmetry` runs both
determinants and returns the couplings (cm^-1, and the energies, ``<S^2>``,
and the UCO overlap of the magnetic pair as a diagnostic).

    from electrolites import broken_symmetry as bs
    res = bs.broken_symmetry(dft.UKS(mol_hs, xc='b3lyp'), flip_atoms=[1])
    res['J'] # {'J1': ..., 'J2': ..., 'J3': ...} in cm^-1
"""
import numpy as np
import cupy as cp

from pyscf.data import nist
from pyscf.lib import logger

__all__ = ['exchange_couplings', 'flip_guess', 'broken_symmetry']


def exchange_couplings(e_hs, e_bs, s2_hs, s2_bs, s_max):
    """J1, J2, J3 (cm^-1, ``H = -2 J S_A . S_B``) from HS and BS energies
    (Hartree) and ``<S^2>`` values; ``s_max = S_A + S_B``."""
    d = (e_hs - e_bs) * nist.HARTREE2WAVENUMBER
    return dict(J1=-d / s_max**2, J2=-d / (s_max * (s_max + 1)),
                J3=-d / (s2_hs - s2_bs))


def flip_guess(mol, dm_hs, flip_atoms):
    """BS starting density: the HS ``(dm_a, dm_b)`` with the alpha and beta
    blocks exchanged on every AO pair that involves a flipped atom (the
    flipped fragment's own block and its coupling to the rest)."""
    dm = cp.asarray(dm_hs).copy()
    idx = np.concatenate([np.arange(p0, p1) for ia, (_, _, p0, p1)
                          in enumerate(mol.aoslice_by_atom())
                          if ia in set(flip_atoms)])
    idx = cp.asarray(idx)
    a, b = dm[0].copy(), dm[1].copy()
    for src, dst in ((b, dm[0]), (a, dm[1])):
        dst[idx, :] = src[idx, :]
        dst[:, idx] = src[:, idx]
    return dm


def _run(mf, dm0, conv_tol, max_cycle):
    mf.conv_tol = conv_tol
    mf.max_cycle = max_cycle
    mf.kernel(dm0=dm0)
    if not mf.converged:
        logger.warn(mf, 'broken symmetry: SCF did not converge')
    return mf


def broken_symmetry(mf_hs, flip_atoms, n_flip=None, conv_tol=1e-10,
                    max_cycle=200, stability=False, verbose=None):
    """HS and BS determinants of ``mf_hs``'s method and the couplings.

    ``mf_hs`` is a GPU4PySCF UHF/UKS object on the high-spin molecule
    (``mol.spin = 2 S_max``), run here unless already converged.
    ``flip_atoms`` lists the atoms of fragment B whose ``n_flip`` unpaired
    electrons (default: all of fragment B's, i.e. ``S_B = n_flip / 2``) are
    flipped; the BS state has ``mol.spin = 2 S_max - 2 n_flip``.  With
    ``stability=True`` both determinants are followed to an internally
    stable UHF/UKS solution (``mf.stability()`` from
    ``electrolites.enable('stability')``).

    Returns a dict with ``J`` (J1, J2, J3 in cm^-1), ``e_hs``, ``e_bs``,
    ``s2_hs``, ``s2_bs``, ``s_a``, ``s_b``, ``spin_pop_bs`` (Mulliken spin
    per atom of the BS state), ``sigma_magnetic`` (the smallest UCO overlap
    of the BS determinant, the magnetic pair's), and both mean fields.
    """
    from electrolites.population import mulliken_spin_pop
    from electrolites.active_space import uco
    mol = mf_hs.mol
    log = logger.new_logger(mf_hs, verbose)
    if not getattr(mf_hs, 'converged', False):
        _run(mf_hs, None, conv_tol, max_cycle)
    if stability:
        mf_hs = _follow(mf_hs, conv_tol, max_cycle)
    s_max = .5 * mol.spin
    if n_flip is None:
        _, ms = mulliken_spin_pop(mol, mf_hs.make_rdm1(), mf_hs.get_ovlp(),
                                  verbose=0)
        n_flip = int(round(sum(ms[i] for i in flip_atoms)))
    if not 0 < n_flip <= mol.spin:
        raise ValueError(f'cannot flip {n_flip} of {mol.spin} unpaired '
                         'electrons')
    s_b = .5 * n_flip
    s_a = s_max - s_b
    mol_bs = mol.copy()
    mol_bs.spin = mol.spin - 2 * n_flip
    mol_bs.build(False, False)
    mf_bs = mf_hs.copy()
    mf_bs.reset(mol_bs)
    mf_bs.mo_coeff = mf_bs.mo_occ = mf_bs.mo_energy = None
    mf_bs.converged = False
    dm0 = flip_guess(mol, mf_hs.make_rdm1(), flip_atoms)
    _run(mf_bs, dm0, conv_tol, max_cycle)
    if stability:
        mf_bs = _follow(mf_bs, conv_tol, max_cycle)
    s2_hs = float(mf_hs.spin_square()[0])
    s2_bs = float(mf_bs.spin_square()[0])
    j = exchange_couplings(mf_hs.e_tot, mf_bs.e_tot, s2_hs, s2_bs, s_max)
    _, ms_bs = mulliken_spin_pop(mol_bs, mf_bs.make_rdm1(), mf_bs.get_ovlp(),
                                 verbose=0)
    sig = uco(mf_bs)['sigma'] if mol_bs.nelec[1] else np.ones(0)
    out = dict(J=j, e_hs=float(mf_hs.e_tot), e_bs=float(mf_bs.e_tot),
               s2_hs=s2_hs, s2_bs=s2_bs, s_a=s_a, s_b=s_b, s_max=s_max,
               spin_pop_bs=ms_bs,
               sigma_magnetic=float(sig.min()) if sig.size else None,
               mf_hs=mf_hs, mf_bs=mf_bs,
               converged=bool(mf_hs.converged and mf_bs.converged))
    log.note('BS: E_HS %.10f  E_BS %.10f  <S^2> %.4f / %.4f  '
             'J1 %.2f J2 %.2f J3 %.2f cm-1 (H = -2J SA.SB)', out['e_hs'],
             out['e_bs'], s2_hs, s2_bs, j['J1'], j['J2'], j['J3'])
    return out


def _follow(mf, conv_tol, max_cycle, steps=5):
    """Follow internal UHF/UKS instabilities to a stable determinant."""
    import electrolites
    electrolites.enable('stability')
    for _ in range(steps):
        mo_i, _, stable_i, _ = mf.stability(return_status=True)
        if stable_i:
            break
        dm0 = mf.make_rdm1(mo_i, mf.mo_occ)
        _run(mf, dm0, conv_tol, max_cycle)
    return mf
