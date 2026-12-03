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


#: below this many AOs the host's int2e_p1vxp1 beats the GPU route (whose
#: J/K build runs on a basis about 3.6x larger): FeCl4- def2-TZVP, 193
#: AOs, 9.9 s on 16 host threads against 7.7 s; rubredoxin site, 389 AOs,
#: 63 s against 16 s (A100)
SOMF_GPU_NAO_MIN = 200


def _somf_jk(mol, dm, with_j=True, with_k=True, device='cpu'):
    if device == 'auto':
        device = 'gpu' if mol.nao >= SOMF_GPU_NAO_MIN and _have_gpu() else 'cpu'
    if device == 'gpu':
        from electrolites.isc import somf_gpu
        return somf_gpu.jk_p1vxp1(mol, dm, with_j, with_k)
    if device != 'cpu':
        raise ValueError(f'device {device!r}: cpu, gpu or auto')
    return _jk_p1vxp1(mol, dm, with_j, with_k)


def _have_gpu():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:                                   # noqa: BLE001
        return False


def somf_integrals(mol, dm, method='exact', auxbasis='def2-universal-jfit',
                   device='cpu'):
    """Real antisymmetric AO matrices z (3, nao, nao), hartree, of the SOMF
    spatial operator for the total density ``dm`` (or (dma, dmb)), with the
    Breit-Pauli prefactor alpha^2/2 included.  ``method``: see the module
    docstring.  ``device``: where the exact (int2e_p1vxp1) Coulomb and
    exchange are built -- ``'cpu'`` (libcint through PySCF), ``'gpu'``
    (:mod:`electrolites.isc.somf_gpu`, the same to ~1e-13 relative) or
    ``'auto'`` (the GPU from :data:`SOMF_GPU_NAO_MIN` AOs on).

    Atoms with an ECP need its spin-orbit part (an SO-ECP, e.g. PySCF's
    ``ecpds28mdfso`` / ``ecpds46mdfso`` / ``ecpds60mdfso`` /
    ``ecpds78mdfso`` or ``crenbl``): on them the one-electron Breit-Pauli
    term (of a pseudo-nucleus with the core removed) is replaced by the
    SO-ECP, ``-ECPso`` in this sign convention (PySCF's GHF adds
    ``-i s . ECPso``); the two-electron mean field stays that of the
    valence density, as for every other atom."""
    ecp_atoms = _ecp_atoms(mol)
    dm = np.asarray(dm)
    if dm.ndim == 3:
        dm = dm[0] + dm[1]
    coul, exch = PRESETS[method] if method in PRESETS else method
    z = _pnucxp(mol, ecp_atoms)
    if coul == 'exact' and exch == 'exact':
        vj, vk = _somf_jk(mol, dm, device=device)
        z = z + vj - 1.5 * vk
    else:
        if coul == 'exact':
            z = z + _somf_jk(mol, dm, with_k=False, device=device)[0]
        elif coul == 'ri':
            z = z + _j_ri(mol, dm, auxbasis)
        elif coul is not None:
            raise ValueError(f'unknown Coulomb treatment {coul!r}')
        if exch == 'exact':
            z = z - 1.5 * _somf_jk(mol, dm, with_j=False, device=device)[1]
        elif exch == 'onecenter':
            z = z - 1.5 * _k_onecenter(mol, dm)
        elif exch is not None:
            raise ValueError(f'unknown exchange treatment {exch!r}')
    z = z * BP_PREFACTOR
    if ecp_atoms:
        z = z - mol.intor('ECPso')
    return z


def _ecp_atoms(mol):
    """The atoms carrying an ECP; each must have spin-orbit terms."""
    if not mol.has_ecp():
        return []
    from pyscf.gto.mole import ATOM_OF, SO_TYPE_OF
    eb = mol._ecpbas
    atoms = sorted(set(int(a) for a in eb[:, ATOM_OF]))
    with_so = set(int(a) for a in eb[eb[:, SO_TYPE_OF] == 1, ATOM_OF])
    missing = [mol.atom_symbol(a) for a in atoms if a not in with_so]
    if missing:
        raise NotImplementedError(
            f'SOMF with a scalar ECP on {", ".join(missing)}: its spin-orbit '
            'coupling would be missing; use an ECP with spin-orbit terms '
            '(e.g. ecpds28mdfso / ecpds46mdfso / ecpds60mdfso / ecpds78mdfso)')
    return atoms


def _pnucxp(mol, skip_atoms=()):
    """The one-electron Breit-Pauli spatial integrals (no prefactor) of the
    nuclei not in ``skip_atoms``."""
    if not len(skip_atoms):
        return mol.intor_asymmetric('int1e_pnucxp', 3)
    from pyscf.gto.mole import CHARGE_OF
    m = mol.copy(deep=False)
    m._atm = mol._atm.copy()
    m._atm[list(skip_atoms), CHARGE_OF] = 0
    return m.intor_asymmetric('int1e_pnucxp', 3)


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

def _host(a):
    return a.get() if hasattr(a, 'get') else np.asarray(a)


def casci_spin_state(mf, ncas, nelecas, spin, ncore=None, mo_coeff=None,
                     nroots=1, conv_tol=1e-12, backend='cpu', density_fit=None):
    """CASCI on ``mf``'s orbitals (or ``mo_coeff``) for spin S = ``spin``.
    Returns (the CASCI object, a list of :class:`SpinState`, lowest first).

    ``backend``: ``'cpu'`` -- PySCF's CASCI and FCI (the core potential
    from ``mf``'s J/K, DF if ``mf`` is; active integrals exact); ``'gpu'``
    -- :func:`electrolites.casscf_gpu.CASCI`: core J/K and active integrals
    on the GPU, density-fitted when ``mf`` is (or ``density_fit``), and the
    CI in :mod:`electrolites.fci_gpu`.  Either way the state is pinned to
    S by PySCF's ``fix_spin_`` (S^2 penalty)."""
    from pyscf import fci, mcscf
    n = sum(nelecas) if isinstance(nelecas, (tuple, list)) else int(nelecas)
    na = (n + int(round(2 * spin))) // 2
    nb = n - na
    if backend == 'gpu':
        from electrolites import casscf_gpu
        mc = casscf_gpu.CASCI(mf, ncas, (na, nb), ncore=ncore,
                              density_fit=density_fit)
    elif backend == 'cpu':
        mc = mcscf.CASCI(mf, ncas, (na, nb), ncore=ncore)
        mc.fcisolver = fci.direct_spin1.FCI(mf.mol)
    else:
        raise ValueError(f'backend {backend!r}: use cpu or gpu')
    mc.fcisolver.conv_tol = conv_tol
    mc.fcisolver.nroots = nroots
    mc.fcisolver = fci.addons.fix_spin_(mc.fcisolver, ss=spin * (spin + 1))
    mc.verbose = 0
    mc.kernel(mo_coeff)
    cis = mc.ci if nroots > 1 else [mc.ci]
    es = np.atleast_1d(_host(mc.e_tot))
    return mc, [SpinState(spin, _host(c), (na, nb), ncas, float(e),
                          f'S={spin} root {r}')
                for r, (c, e) in enumerate(zip(cis, es))]


def sa_casscf(mf, ncas, nelecas, spins, weights=None, ncore=None, mo_coeff=None,
              backend='cpu', density_fit=None, conv_tol=1e-10,
              conv_tol_grad=1e-6, max_cycle=200):
    """State-averaged CASSCF over one state of each spin in ``spins``
    (equal ``weights`` by default), as ORCA's ``%casscf mult ...; nroots
    1,...`` -- the orbitals ORCA's CASSCF+SOC uses once it is iterated to
    convergence.  Each spin has its own FCI solver pinned to S by
    ``fix_spin_`` (PySCF ``state_average_mix_``).  ``backend``: ``'cpu'``
    PySCF's CASSCF (exact integrals, or DF if ``mf`` is), ``'gpu'``
    :func:`electrolites.casscf_gpu.CASSCF`.

    Returns (mo_coeff, ncore, e_states, converged); a CASCI on these
    orbitals (:func:`casci_spin_state`) gives back the SA-CASSCF states."""
    from pyscf import fci, mcscf
    n = sum(nelecas) if isinstance(nelecas, (tuple, list)) else int(nelecas)
    spins = [float(s) for s in spins]
    weights = ([1.0 / len(spins)] * len(spins) if weights is None
               else [float(w) for w in weights])
    if backend == 'gpu':
        from electrolites import casscf_gpu, fci_gpu
        mc = casscf_gpu.CASSCF(mf, ncas, n, ncore=ncore, density_fit=density_fit)
        new = lambda: fci_gpu.FCISolver(mc.mol)
    elif backend == 'cpu':
        mc = mcscf.CASSCF(mf, ncas, n, ncore=ncore)
        new = lambda: fci.direct_spin1.FCI(mf.mol)
    else:
        raise ValueError(f'backend {backend!r}: use cpu or gpu')
    solvers = []
    for s in spins:
        f = new()
        f.spin = int(round(2 * s))
        f.nroots = 1
        # the CI keeps the solver's own tolerance: at 1e-12 the state-
        # specific CASSCF of Mn(CO)5Br's triplet (AVAS CAS(8,6), workflow
        # refine) oscillates and does not converge
        solvers.append(fci.addons.fix_spin_(f, ss=s * (s + 1)))
    mc = mcscf.addons.state_average_mix_(mc, solvers, weights)
    mc.conv_tol, mc.conv_tol_grad, mc.max_cycle_macro = conv_tol, conv_tol_grad, max_cycle
    mc.verbose = 0
    mc.kernel(mo_coeff)
    return (_host(mc.mo_coeff), mc.ncore, [float(e) for e in np.atleast_1d(_host(mc.e_states))],
            bool(mc.converged))


def natural_orbitals(dm, ovlp):
    """Natural orbitals of the spin-summed AO density ``dm`` (``dm`` or
    (dm_alpha, dm_beta)): C with C^T S C = 1 and C^T S P S C = diag(n),
    occupations ``n`` in descending order.  For a UHF density these are
    the UHF natural orbitals (UNO, Pulay & Hamilton, J. Chem. Phys. 88,
    4926 (1988))."""
    from scipy.linalg import eigh
    p = np.asarray(dm)
    if p.ndim == 3:
        p = p[0] + p[1]
    s = np.asarray(ovlp)
    n, c = eigh(s @ p @ s, s)
    order = np.argsort(-n, kind='stable')
    return n[order], c[:, order]


def uno_active_space(occ, nelectron, thresh=0.02):
    """The UNO active space: orbitals with ``thresh`` < n < 2 - ``thresh``
    (occupations in descending order, as :func:`natural_orbitals` gives
    them).  Returns (ncore, ncas, nelecas); the active electrons are what
    the doubly occupied core leaves, nelectron - 2 ncore."""
    occ = np.asarray(occ)
    core = occ >= 2.0 - thresh
    act = (occ > thresh) & ~core
    ncore, ncas = int(core.sum()), int(act.sum())
    if not (core[:ncore].all() and act[ncore:ncore + ncas].all()):
        raise ValueError('occupations are not in descending order')
    nelecas = int(nelectron) - 2 * ncore
    if not 0 < nelecas <= 2 * ncas:
        raise ValueError(f'{nelecas} active electrons in {ncas} orbitals')
    return ncore, ncas, nelecas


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
                auxbasis='def2-universal-jfit', z_ao=None, ncore=None,
                backend='cpu', density_fit=None, somf_device='cpu'):
    """The SPINKS step-2 quantity: CASCI(ncas, nelecas) for spins ``s_low``
    and ``s_high`` on the orbitals of ``mf`` (normally the high-spin ROHF)
    or ``mo_coeff`` (e.g. UHF natural orbitals, with ``ncore``), the SOMF
    integrals, and the M_S-resolved matrix with its condensations.
    ``backend``/``density_fit``: the CASCI's, see :func:`casci_spin_state`;
    ``somf_device``: the SOMF integrals', see :func:`somf_integrals`.

    ``density`` for the SOMF mean field: ``'sa'`` the state average of the
    two CASCI densities with ``weights`` (ORCA's CASSCF+SOC uses the state-
    averaged CASSCF density, equal block weights by default: checked to
    the 3 printed decimals on CH2), ``'scf'`` the SCF density of ``mf``, or
    an AO density matrix.
    """
    from electrolites.isc.kinetics import soc_representations
    mol = mf.mol
    mo = mf.mo_coeff if mo_coeff is None else mo_coeff
    kw = dict(ncore=ncore, mo_coeff=mo, backend=backend, density_fit=density_fit)
    mc_lo, lo = casci_spin_state(mf, ncas, nelecas, s_low, **kw)
    mc_hi, hi = casci_spin_state(mf, ncas, nelecas, s_high, **kw)
    act = _host(mc_hi.mo_coeff)[:, mc_hi.ncore:mc_hi.ncore + ncas]
    act_lo = _host(mc_lo.mo_coeff)[:, mc_lo.ncore:mc_lo.ncore + ncas]
    if np.abs(act - act_lo).max() > 1e-8:
        raise RuntimeError('the two CASCI runs used different active orbitals')
    if abs(s_high - s_low) > 1 + 1e-9:
        # a one-electron (rank-1 spin tensor) operator couples |dS| <= 1
        # only: the matrix vanishes identically, no integrals needed
        h = np.zeros((len(ms_labels(lo[0])), len(ms_labels(hi[0]))), complex)
        rep = soc_representations(h, ms_labels(lo[0]), ms_labels(hi[0]))
        return SOCResult(h, ms_labels(lo[0]), ms_labels(hi[0]), rep,
                         (lo[0].energy, hi[0].energy), str(method))
    if z_ao is None:
        if isinstance(density, str) and density == 'sa':
            dm = (weights[0] * _host(mc_lo.make_rdm1())
                  + weights[1] * _host(mc_hi.make_rdm1()))
        elif isinstance(density, str) and density == 'scf':
            dm = mf.make_rdm1()
        else:
            dm = density
        z_ao = somf_integrals(mol, dm, method, auxbasis, device=somf_device)
    z_act = np.einsum('kmn,mp,nq->kpq', z_ao, act, act)
    h = soc_matrix(lo[0], hi[0], z_act)
    rep = soc_representations(h, ms_labels(lo[0]), ms_labels(hi[0]))
    return SOCResult(h, ms_labels(lo[0]), ms_labels(hi[0]), rep,
                     (lo[0].energy, hi[0].energy), str(method))
