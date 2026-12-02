"""Spin-orbit coupling between CASCI states of different spin multiplicity:
the spin-orbit mean-field (SOMF) operator and the M_S-resolved matrix
<S M| H_SO |S' M'> that SPINKS (step 2) takes from ORCA.

Operator (Neese, J. Chem. Phys. 122, 034107 (2005), eq 19): the Breit-Pauli
one-electron term plus the mean field of the two-electron spin-same-orbit
and spin-other-orbit terms,

    z_k[mu nu] = h1_k[mu nu] + J_k[mu nu] - 3/2 K_k[mu nu],     k = x, y, z,
    J_k = sum_kt P_kt (mu nu|g_k|k t),
    K_k = sum_kt P_kt [(mu k|g_k|t nu) + (t nu|g_k|mu k)],

with P the total (spin-summed) density, and H_SO = sum_k sum_pq
(i c z_k)_pq s_k,pq on the active orbitals.  The core contributes nothing to
a matrix element between states of different spin.

The two-electron part is evaluated three ways, named after ORCA's
``%rel SOCFlags`` as ORCA 6.1.1 prints them (`docs/SPIN_CROSSING_PLAN.md`):

* ``'exact'``  -- Coulomb from exact integrals (Coulomb flag 4) and exchange
  from all-centre integrals (exchange flag 3, ``SOCMaxCenter 4``): ORCA's
  ``SOCFlags 1,4,3,0`` -- what SPINKS runs, and ORCA's own default for a
  CASSCF without an auxiliary basis;
* ``'ri1x'``   -- Coulomb by density fitting (flag 3, RI-J) and exchange
  restricted to one-centre integrals: ORCA's ``RI-SOMF(1X)``;
* ``'1e'``     -- the one-electron term only.

The exact integrals are libcint's ``int2e_p1vxp1`` contracted by PySCF's
``direct_mapdm`` on the CPU, O(N^4); the RI-J route uses ``int3c2e_pvxp1``.

The M_S-resolved matrix needs no Clebsch-Gordan algebra: every M component
of each state is generated with S-, and <I| a+_{p s} a_{q s'} |J> for all
four spin blocks is the overlap of a_{p s}|I> with a_{q s'}|J>.
"""
from dataclasses import dataclass, field

import numpy as np
from pyscf import df, gto, lib
from pyscf.data import nist
from pyscf.fci import addons as fci_addons, cistring
from pyscf.scf import _vhf

HARTREE2CM = nist.HARTREE2WAVENUMBER
#: Breit-Pauli prefactor alpha^2 / 2 of the SOC operator in s (Neese eq 2)
BP_PREFACTOR = nist.ALPHA ** 2 / 2.0

PRESETS = {
    'exact': ('exact', 'exact'),
    'ri1x': ('ri', 'onecenter'),
    '1e': (None, None),
}


# ---------------------------------------------------------------------------
# AO integrals
# ---------------------------------------------------------------------------

def _jk_p1vxp1(mol, dm, with_j=True, with_k=True):
    """J_k and K_k (3, nao, nao) of int2e_p1vxp1 = (p* i x p j | k l)."""
    scripts, which = [], []
    if with_j:
        scripts.append('lk->s2ij')
        which.append('j')
    if with_k:
        scripts += ['jk->s1il', 'li->s1kj']
        which += ['k1', 'k2']
    out = _vhf.direct_mapdm(mol._add_suffix('int2e_p1vxp1'), 'a4ij',
                            tuple(scripts), dm, 3, mol._atm, mol._bas,
                            mol._env)
    if isinstance(out, np.ndarray) and len(scripts) == 1:
        out = [out]
    res = dict(zip(which, out))
    vj = vk = None
    if with_j:
        vj = res['j']
        for k in range(3):
            lib.hermi_triu(vj[k], hermi=2, inplace=True)
    if with_k:
        vk = res['k1'] + res['k2']
    return vj, vk


def _k_onecenter(mol, dm):
    """K_k with all four functions on one atom, the rest dropped (1X)."""
    nao = mol.nao
    vk = np.zeros((3, nao, nao))
    atom = mol.copy(deep=False)
    for b0, b1, p0, p1 in mol.aoslice_by_atom():
        if b1 <= b0:
            continue
        atom._bas = mol._bas[b0:b1]
        _, k = _jk_p1vxp1(atom, np.ascontiguousarray(dm[p0:p1, p0:p1]),
                          with_j=False)
        vk[:, p0:p1, p0:p1] = k
    return vk


def _j_ri(mol, dm, auxbasis):
    """J_k with the density fitted in the Coulomb metric (RI-J):
    J_k[mu nu] = sum_x (p mu x p nu | x) d_x."""
    auxmol = df.addons.make_auxmol(mol, auxbasis)
    j2c = auxmol.intor('int2c2e', hermi=1)
    j3c = df.incore.aux_e2(mol, auxmol, 'int3c2e', aosym='s1')
    rho = np.einsum('ijx,ij->x', j3c.reshape(mol.nao, mol.nao, -1), dm)
    d = np.linalg.solve(j2c, rho)
    j3c_so = df.incore.aux_e2(mol, auxmol, 'int3c2e_pvxp1', comp=3,
                              aosym='s1')
    j3c_so = j3c_so.reshape(3, mol.nao, mol.nao, -1)
    return np.einsum('kijx,x->kij', j3c_so, d)


def somf_integrals(mol, dm, method='exact', auxbasis='def2-universal-jfit'):
    """Real antisymmetric AO matrices z (3, nao, nao), hartree, of the SOMF
    spatial operator for the total density ``dm`` (or (dma, dmb)), with the
    Breit-Pauli prefactor alpha^2/2 included.  ``method``: see the module
    docstring."""
    if mol.has_ecp():
        raise NotImplementedError('SOMF with ECPs needs the ECP spin-orbit '
                                  'term (SI8); not implemented')
    dm = np.asarray(dm)
    if dm.ndim == 3:
        dm = dm[0] + dm[1]
    coul, exch = PRESETS[method] if method in PRESETS else method
    z = mol.intor_asymmetric('int1e_pnucxp', 3)
    if coul == 'exact' and exch == 'exact':
        vj, vk = _jk_p1vxp1(mol, dm)
        z = z + vj - 1.5 * vk
    else:
        if coul == 'exact':
            z = z + _jk_p1vxp1(mol, dm, with_k=False)[0]
        elif coul == 'ri':
            z = z + _j_ri(mol, dm, auxbasis)
        elif coul is not None:
            raise ValueError(f'unknown Coulomb treatment {coul!r}')
        if exch == 'exact':
            z = z - 1.5 * _jk_p1vxp1(mol, dm, with_j=False)[1]
        elif exch == 'onecenter':
            z = z - 1.5 * _k_onecenter(mol, dm)
        elif exch is not None:
            raise ValueError(f'unknown exchange treatment {exch!r}')
    return z * BP_PREFACTOR


# ---------------------------------------------------------------------------
# spin states and transition densities
# ---------------------------------------------------------------------------

def _des(ci, norb, nelec, p, spin):
    na, nb = nelec
    if (na if spin == 0 else nb) == 0:
        return None
    f = fci_addons.des_a if spin == 0 else fci_addons.des_b
    return f(ci, norb, nelec, p)


def _lower(ci, norb, nelec):
    """S- |ci>, as a CI vector of (na - 1, nb + 1) electrons."""
    na, nb = nelec
    out = np.zeros((cistring.num_strings(norb, na - 1),
                    cistring.num_strings(norb, nb + 1)))
    for p in range(norb):
        t = fci_addons.des_a(ci, norb, (na, nb), p)
        out += fci_addons.cre_b(t, norb, (na - 1, nb), p)
    return out


@dataclass
class SpinState:
    """A CASCI state of spin ``s`` given by its M = s component ``ci`` with
    ``nelec`` = (n_alpha, n_beta), n_alpha - n_beta = 2s.  ``components``
    holds all 2s + 1 components, M = s, s - 1, ..., -s."""
    s: float
    ci: np.ndarray
    nelec: tuple
    norb: int
    energy: float = None
    label: str = ''
    components: list = field(default_factory=list)

    def __post_init__(self):
        na, nb = self.nelec
        if abs((na - nb) / 2.0 - self.s) > 1e-12:
            raise ValueError('give the M = S component (n_alpha - n_beta = 2S)')
        ci = np.asarray(self.ci).reshape(cistring.num_strings(self.norb, na),
                                         cistring.num_strings(self.norb, nb))
        comps = [(self.s, ci / np.linalg.norm(ci), (na, nb))]
        m = self.s
        while m > -self.s + 1e-12:
            _, c, (a, b) = comps[-1]
            c1 = _lower(c, self.norb, (a, b))
            norm = np.sqrt(self.s * (self.s + 1) - m * (m - 1))
            comps.append((m - 1, c1 / norm, (a - 1, b + 1)))
            m -= 1
        self.components = comps


def _tdm_blocks(bra, nbra, ket, nket, norb):
    """{(s, s'): g} with g[p, q] = <bra| a+_{p s} a_{q s'} |ket>, s = 0
    alpha, 1 beta, for the blocks that connect the two sectors."""
    out = {}
    for s in (0, 1):
        for t in (0, 1):
            shift_b = np.array(nbra) - (1 - s, s)
            shift_k = np.array(nket) - (1 - t, t)
            if np.any(shift_b != shift_k) or min(shift_b) < 0:
                continue
            db = [_des(bra, norb, nbra, p, s) for p in range(norb)]
            dk = [_des(ket, norb, nket, q, t) for q in range(norb)]
            if db[0] is None or dk[0] is None:
                continue
            db = np.array([x.ravel() for x in db])
            dk = np.array([x.ravel() for x in dk])
            out[(s, t)] = db @ dk.T
    return out


def soc_matrix(bra, ket, z_act):
    """<bra S M| H_SO |ket S' M'> in cm-1, complex, rows M = S..-S of the
    bra, columns M' = S'..-S' of the ket.  ``z_act``: (3, ncas, ncas) SOMF
    integrals over the active orbitals (:func:`somf_integrals`, transformed).

    H_SO = i sum_k sum_pq z_k[p q] s_k[p q],
    s_z = (aa - bb)/2, s_x = (ab + ba)/2, s_y = (ab - ba)/(2i),
    with ab = a+_alpha a_beta.
    """
    norb = bra.norb
    zx, zy, zz = z_act
    out = np.zeros((len(bra.components), len(ket.components)), complex)
    for i, (m, cb, nb) in enumerate(bra.components):
        for j, (mp, ck, nk) in enumerate(ket.components):
            if abs(m - mp) > 1 + 1e-12:
                continue
            g = _tdm_blocks(cb, nb, ck, nk, norb)
            val = 0.0
            if (0, 0) in g:
                val += 0.5 * np.sum(zz * (g[(0, 0)] - g[(1, 1)]))
            if (0, 1) in g:
                val += np.sum((0.5 * zx - 0.5j * zy) * g[(0, 1)])
            if (1, 0) in g:
                val += np.sum((0.5 * zx + 0.5j * zy) * g[(1, 0)])
            out[i, j] = 1j * val
    return out * HARTREE2CM


def ms_labels(state):
    return [m for m, _, _ in state.components]


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------

def casci_spin_state(mf, ncas, nelecas, spin, ncore=None, mo_coeff=None,
                     nroots=1, conv_tol=1e-12):
    """CASCI on ``mf``'s orbitals for spin S = ``spin`` (CPU PySCF; CAS
    sizes up to a few tens of determinants per string are instant).
    Returns a list of :class:`SpinState`, lowest first."""
    from pyscf import fci, mcscf
    n = sum(nelecas) if isinstance(nelecas, (tuple, list)) else int(nelecas)
    na = (n + int(round(2 * spin))) // 2
    nb = n - na
    mc = mcscf.CASCI(mf, ncas, (na, nb), ncore=ncore)
    mc.fcisolver = fci.direct_spin1.FCI(mf.mol)
    mc.fcisolver.conv_tol = conv_tol
    mc.fcisolver.nroots = nroots
    mc.fcisolver = fci.addons.fix_spin_(mc.fcisolver, ss=spin * (spin + 1))
    mc.verbose = 0
    mc.kernel(mo_coeff)
    cis = mc.ci if nroots > 1 else [mc.ci]
    es = np.atleast_1d(mc.e_tot)
    return mc, [SpinState(spin, c, (na, nb), ncas, e, f'S={spin} root {r}')
                for r, (c, e) in enumerate(zip(cis, es))]


@dataclass
class SOCResult:
    matrix: np.ndarray          # cm-1, rows low-spin M, columns high-spin M'
    ms_low: list
    ms_high: list
    representations: dict       # kinetics.soc_representations output
    energies: tuple = ()
    method: str = ''


def soc_between(mf, ncas, nelecas, s_low, s_high, method='exact',
                density='sa', weights=(0.5, 0.5), mo_coeff=None,
                auxbasis='def2-universal-jfit', z_ao=None):
    """The SPINKS step-2 quantity: CASCI(ncas, nelecas) for spins ``s_low``
    and ``s_high`` on the orbitals of ``mf`` (normally the high-spin ROHF),
    the SOMF integrals, and the M_S-resolved matrix with its condensations.

    ``density`` for the SOMF mean field: ``'sa'`` the state average of the
    two CASCI densities with ``weights`` (ORCA's CASSCF+SOC uses the state-
    averaged CASSCF density, equal block weights by default: checked to
    the 3 printed decimals on CH2), ``'scf'`` the SCF density of ``mf``, or
    an AO density matrix.
    """
    from electrolites.isc.kinetics import soc_representations
    mol = mf.mol
    mo = mf.mo_coeff if mo_coeff is None else mo_coeff
    mc_lo, lo = casci_spin_state(mf, ncas, nelecas, s_low, mo_coeff=mo)
    mc_hi, hi = casci_spin_state(mf, ncas, nelecas, s_high, mo_coeff=mo)
    act = mc_hi.mo_coeff[:, mc_hi.ncore:mc_hi.ncore + ncas]
    act_lo = mc_lo.mo_coeff[:, mc_lo.ncore:mc_lo.ncore + ncas]
    if np.abs(act - act_lo).max() > 1e-8:
        raise RuntimeError('the two CASCI runs used different active orbitals')
    if z_ao is None:
        if isinstance(density, str) and density == 'sa':
            dm = weights[0] * mc_lo.make_rdm1() + weights[1] * mc_hi.make_rdm1()
        elif isinstance(density, str) and density == 'scf':
            dm = mf.make_rdm1()
        else:
            dm = density
        z_ao = somf_integrals(mol, dm, method, auxbasis)
    z_act = np.einsum('kmn,mp,nq->kpq', z_ao, act, act)
    h = soc_matrix(lo[0], hi[0], z_act)
    rep = soc_representations(h, ms_labels(lo[0]), ms_labels(hi[0]))
    return SOCResult(h, ms_labels(lo[0]), ms_labels(hi[0]), rep,
                     (lo[0].energy, hi[0].energy), str(method))
