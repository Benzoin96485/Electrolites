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
    dm = total_density(mol, dm)
    device = resolve_device(mol, device)
    if isinstance(method, str):
        if method not in PRESETS:
            raise ValueError(f'unknown SOMF method {method!r}')
        method = PRESETS[method]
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
