"""Spin-orbit mean-field (SOMF) integrals for real spatial orbitals.

Operator (Neese, J. Chem. Phys. 122, 034107 (2005), eq 19): the Breit-Pauli
one-electron term plus the mean field of the two-electron spin-same-orbit
and spin-other-orbit terms,

    z_k[mu nu] = h1_k[mu nu] + J_k[mu nu] - 3/2 K_k[mu nu],     k = x, y, z,
    J_k = sum_kt P_kt (mu nu|g_k|k t),
    K_k = sum_kt P_kt [(mu k|g_k|t nu) + (t nu|g_k|mu k)],

with P the total (spin-summed) density, and H_SO = sum_k sum_pq
(i c z_k)_pq s_k,pq on the active orbitals.  The core contributes nothing to
a matrix element between states of different spin.

The two-electron part is evaluated in several ways, named after ORCA's
``%rel SOCFlags`` as ORCA 6.1.1 prints them (`docs/SPIN_CROSSING_PLAN.md`):

* ``'exact'``  -- Coulomb from exact integrals (Coulomb flag 4) and exchange
  from all-centre integrals (exchange flag 3, ``SOCMaxCenter 4``): ORCA's
  ``SOCFlags 1,4,3,0`` -- what SPINKS runs, and ORCA's own default for a
  CASSCF without an auxiliary basis;
* ``'ri1x'``   -- Coulomb by density fitting (flag 3, RI-J) and exchange
  restricted to one-centre integrals: ORCA's ``RI-SOMF(1X)``;
* ``'1e'``     -- the one-electron term only;
* ``'ri'``     -- RI-J Coulomb with exact all-centre exchange (RIJONX-SOMF);
* ``'rijk'``   -- density fitting for both parts (RIJK-SOMF);
* ``'rijcosx'`` -- RI-J Coulomb with seminumerical exchange on a DFT grid
  (one electron integrated numerically, no overlap fitting);
* ``'zeff'``   -- the one-electron term with effective nuclear charges.

The exact integrals are libcint's ``int2e_p1vxp1`` contracted by PySCF's
``direct_mapdm`` on the CPU, O(N^4); the RI-J route uses ``int3c2e_pvxp1``.

The returned spatial matrices are real and antisymmetric, in hartree.
The Hermitian Pauli operator is i times the spatial matrix times spin.
"""
import numpy as np
from pyscf import df, lib
from pyscf.data import nist
from pyscf.scf import _vhf

#: Breit-Pauli prefactor alpha^2 / 2 of the SOC operator in s (Neese eq 2)
BP_PREFACTOR = nist.ALPHA ** 2 / 2.0

PRESETS = {
    'exact': ('exact', 'exact'),
    'ri1x': ('ri', 'onecenter'),
    '1e': (None, None),
    'ri': ('ri', 'exact'),
    'rijk': ('ri', 'ri'),
    'rijcosx': ('ri', 'cosx'),
    'zeff': (None, None),
}

#: Angular and radial grid level for seminumerical exchange
COSX_GRID_LEVEL = 4


def effective_charge(z):
    """One-electron SOC charge of Koseki et al. for H-Ar and Sc-Zn.

    J. Phys. Chem. 96, 10768 (1992) for the main group and J. Phys. Chem. A
    102, 10430 (1998) for the first transition row. Other elements need an
    explicit charge.
    """
    z = int(z)
    if 0 <= z <= 2:
        return float(z)
    if z <= 10:
        return z*(.3+.05*z)
    if z <= 18:
        return z*(1.05-.0125*z)
    if 21 <= z <= 30:
        return z*(.385+.025*(z-20))
    raise ValueError(f'no tabulated effective charge for Z={z}, supply zeff')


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


def _fit(mol, dm, auxbasis, with_j=True, with_k=False):
    """RI contractions of (p mu x p nu | x) V^-1 (y | kappa tau) with dm."""
    auxmol = df.addons.make_auxmol(mol, auxbasis)
    j2c = auxmol.intor('int2c2e', hermi=1)
    j3c = df.incore.aux_e2(mol, auxmol, 'int3c2e', aosym='s1')
    j3c = j3c.reshape(mol.nao, mol.nao, -1)
    j3c_so = df.incore.aux_e2(mol, auxmol, 'int3c2e_pvxp1', comp=3,
                              aosym='s1')
    j3c_so = j3c_so.reshape(3, mol.nao, mol.nao, -1)
    vj = vk = None
    if with_j:
        d = np.linalg.solve(j2c, np.einsum('ijx,ij->x', j3c, dm))
        vj = np.einsum('kijx,x->kij', j3c_so, d)
    if with_k:
        half = np.einsum('jk,klx->jlx', dm, j3c, optimize=True)
        half = np.linalg.solve(j2c, half.reshape(-1, len(j2c)).T).T
        vk = np.einsum('cijx,jlx->cil', j3c_so, half.reshape(j3c.shape), optimize=True)
        vk = vk - vk.transpose(0, 2, 1)
    return vj, vk


def _j_ri(mol, dm, auxbasis):
    """J_k with the density fitted in the Coulomb metric (RI-J):
    J_k[mu nu] = sum_x (p mu x p nu | x) d_x."""
    return _fit(mol, dm, auxbasis)[0]


def _k_cosx(mol, dm, level=None):
    """K_k with the electron carrying the SOC operator on a DFT grid."""
    from pyscf import dft
    grids = dft.gen_grid.Grids(mol)
    grids.level = COSX_GRID_LEVEL if level is None else level
    grids.prune = None
    grids.build(with_non0tab=False, sort_grids=False)
    vk = np.zeros((3, mol.nao, mol.nao))
    block = max(200, int(4e8/(8*mol.nao**2)))
    for i in range(0, len(grids.weights), block):
        coords = grids.coords[i:i+block]
        grad = mol.eval_gto('GTOval_ip', coords)
        pot = mol.intor('int1e_grids', grids=coords).reshape(-1, mol.nao, mol.nao)
        right = np.einsum('xgj,jk,gkl,g->xgl', grad, dm, pot, grids.weights[i:i+block],
                          optimize=True)
        for k in range(3):
            a, b = (k+1) % 3, (k+2) % 3
            vk[k] += grad[a].T @ right[b] - grad[b].T @ right[a]
    return vk - vk.transpose(0, 2, 1)


#: below this many AOs the host's int2e_p1vxp1 beats the GPU route (whose
#: J/K build runs on a basis about 3.6x larger): FeCl4- def2-TZVP, 193
#: AOs, 9.9 s on 16 host threads against 7.7 s; rubredoxin site, 389 AOs,
#: 63 s against 16 s (A100)
SOMF_GPU_NAO_MIN = 200


def resolve_device(mol, device):
    """Resolve the device for the exact two-electron integrals."""
    if device == 'auto':
        return 'gpu' if mol.nao >= SOMF_GPU_NAO_MIN and _have_gpu() else 'cpu'
    if device not in ('cpu', 'gpu'):
        raise ValueError(f'device {device!r}: cpu, gpu or auto')
    return device


def _somf_jk(mol, dm, with_j=True, with_k=True, device='cpu'):
    device = resolve_device(mol, device)
    if device == 'gpu':
        from electrolites.isc import somf_gpu
        return somf_gpu.jk_p1vxp1(mol, dm, with_j, with_k)
    return _jk_p1vxp1(mol, dm, with_j, with_k)


def _have_gpu():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:                                   # noqa: BLE001
        return False


def total_density(mol, dm):
    """Real symmetric, spin-summed AO density in libcint's AO order."""
    def host(x):
        return x.get() if hasattr(x, 'get') else x

    if isinstance(dm, (tuple, list)):
        dm = [host(x) for x in dm]
    dm = np.asarray(host(dm))
    if dm.shape == (2, mol.nao, mol.nao):
        dm = dm.sum(axis=0)
    if dm.shape != (mol.nao, mol.nao) or np.iscomplexobj(dm):
        raise ValueError('expected a real AO density or an alpha/beta pair')
    if not np.isfinite(dm).all() or not np.allclose(dm, dm.T, rtol=0, atol=1e-10):
        raise ValueError('the spin-summed AO density must be finite and symmetric')
    return np.ascontiguousarray(dm, dtype=np.float64)


def somf_integrals(mol, dm, method='exact', auxbasis='def2-universal-jfit',
                   device='cpu', zeff=None):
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
    valence density, as for every other atom.

    ``zeff``: with ``method='zeff'``, one charge per atom or a dictionary
    from element symbols to charges that overrides :func:`effective_charge`.
    ``method='rijk'`` needs an exchange-fitting ``auxbasis`` such as
    ``'def2-universal-jkfit'``, not the default."""
    ecp_atoms = _ecp_atoms(mol)
    dm = total_density(mol, dm)
    device = resolve_device(mol, device)
    if isinstance(method, str):
        if method not in PRESETS:
            raise ValueError(f'unknown SOMF method {method!r}')
        if method == 'zeff':
            if ecp_atoms:
                raise NotImplementedError('effective charges need all-electron atoms')
            return _zeff_integrals(mol, zeff)
        if method == 'rijk' and auxbasis == 'def2-universal-jfit':
            raise ValueError('rijk needs an exchange-fitting auxbasis')
        method = PRESETS[method]
    if zeff is not None:
        raise ValueError("zeff applies only to method='zeff'")
    coul, exch = method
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
        elif exch == 'ri':
            z = z - 1.5 * _fit(mol, dm, auxbasis, with_j=False, with_k=True)[1]
        elif exch == 'cosx':
            z = z - 1.5 * _k_cosx(mol, dm)
        elif exch is not None:
            raise ValueError(f'unknown exchange treatment {exch!r}')
    z = z * BP_PREFACTOR
    if ecp_atoms:
        z = z - mol.intor('ECPso')
    return z


def _zeff_integrals(mol, zeff=None):
    """One-electron SOC integrals with an effective charge on every atom."""
    if zeff is None or isinstance(zeff, dict):
        table = zeff or {}
        charges = [table[mol.atom_pure_symbol(i)] if mol.atom_pure_symbol(i) in table
                   else effective_charge(mol.atom_charge(i)) for i in range(mol.natm)]
    else:
        charges = zeff
    charges = np.asarray(charges, dtype=float)
    if charges.shape != (mol.natm,) or not np.isfinite(charges).all():
        raise ValueError('expected one finite effective charge per atom')
    z = np.zeros((3, mol.nao, mol.nao))
    for i, q in enumerate(charges):
        if q:
            with mol.with_rinv_at_nucleus(i):
                z -= q*mol.intor_asymmetric('int1e_prinvxp', 3)
    return z*BP_PREFACTOR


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
