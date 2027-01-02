"""NMR shieldings, NICS and indirect spin-spin couplings of HF and KS determinants.

Closed and open shells, global and range-separated hybrids and meta-GGAs, on
the CPU or the GPU according to the reference (roadmap I05 and I07).
See docs/M3_NMR.md for equations and conventions.
"""
from numbers import Integral, Real
from types import SimpleNamespace

import numpy as np
from pyscf import gto
from pyscf.data import nist
from pyscf.data.gyro import get_nuc_g_factor

from . import nuclear_isotopes as ni
from ._hf1e import core_only, stationary_fock, zero_response
from ._nuclear_response import _coupled
from ._polar_response import _orbitals
from ._population import host

__all__ = ['shielding', 'orbital_shielding', 'nics', 'analyze', 'spin_spin',
            'paramagnetic_shielding']

PPM = nist.ALPHA**2*1e6
TERMS = ('dso', 'pso', 'fc', 'sd')
_SD = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


def atom_gyro_list(mol):
    gyro = []
    for ia in range(mol.natm):
        symb = mol.atom_symbol(ia)
        mass = mol.nucprop.get(symb, {}).get('mass', None)
        gyro.append(get_nuc_g_factor(symb) if mass is None else ni.lookup(symb, mass).g_N)
    return np.array(gyro)


def dso_integral(mol, orig1, orig2, nquad=30, *, zetas=(0., 0.)):
    """AO integrals of two Coulomb fields, shape (3, 3, nao, nao).

    Use zero for a point and a positive Gaussian exponent in bohr**-2
    for a finite magnetization. See docs/M3_NMR.md for the short-range
    product bound. Positive finite exponents can only decrease that tail.
    """
    distance = np.linalg.norm(np.subtract(orig1, orig2))
    if not np.isfinite(distance) or distance <= 0:
        raise ValueError('the DSO integral requires two distinct finite centers')
    if not isinstance(nquad, Integral) or isinstance(nquad, bool) or nquad < 1:
        raise ValueError('nquad must be a positive integer')
    za, zb = zetas
    if not np.isfinite([za, zb]).all() or min(za, zb) < 0.:
        raise ValueError('expected two nonnegative finite field exponents')
    cut = 12./distance
    t, w = np.polynomial.legendre.leggauss(nquad)

    def mixed(a, b, analytic, upper):
        return _dso_mixed(mol, a, b, .5*upper*(1+t), .5*upper*w, analytic)

    # If a complete Gaussian fits in the integration interval there is
    # no short-range remainder on that side. Avoid a second quadrature.
    if 0. < zb <= cut**2:
        return mixed(orig1, orig2, za, np.sqrt(zb))
    if 0. < za <= cut**2:
        return mixed(orig2, orig1, zb, np.sqrt(za)).swapaxes(0, 1)
    # F_A G_B + F_B G_A - G_A G_B, with G the Gaussian at cut**2.
    ab = mixed(orig1, orig2, za, cut)
    ab += mixed(orig2, orig1, zb, cut).swapaxes(0, 1)
    ab -= mixed(orig1, orig2, cut**2, cut)
    return ab


def _dso_mixed(mol, orig1, orig2, a, w, zeta):
    """Analytic Coulomb gradient at A times the radial expansion at B."""
    nquad = len(a)
    if nquad > 64:
        # libcint's NPRIM_MAX applies also to our synthetic p shell.
        out = _dso_mixed(mol, orig1, orig2, a[:64], w[:64], zeta)
        for i in range(64, nquad, 64):
            out += _dso_mixed(mol, orig1, orig2, a[i:i+64], w[i:i+64], zeta)
        return out
    fakemol = gto.Mole()
    fakemol.cart = mol.cart
    fakemol._atm = np.asarray([[0, 0, 0, 0, 0, 0]], dtype=np.int32)
    fakemol._bas = np.asarray([[0, 1, nquad, 1, 0, 3,
                                3 + nquad, 0]], dtype=np.int32)
    p_cart2sph_factor = 0.488602511902919921
    fakemol._env = np.hstack((orig2, a ** 2, a ** 2 * w * 4 / np.pi ** .5
                              / p_cart2sph_factor))
    fakemol._built = True
    pmol = mol + fakemol
    pmol.set_rinv_origin(orig1)
    pmol.set_rinv_zeta(zeta)
    mat1 = pmol.intor(mol._add_suffix('int3c1e_iprinv'), comp=3,
                      shls_slice=(0, mol.nbas, 0, mol.nbas,
                                  mol.nbas, pmol.nbas))
    mat = pmol.intor(mol._add_suffix('int3c1e_iprinv'), comp=3,
                     shls_slice=(mol.nbas, pmol.nbas, 0, mol.nbas,
                                 0, mol.nbas))
    mat += mat1.transpose(0, 3, 1, 2) + mat1.transpose(0, 3, 2, 1)
    return mat


def long_range_k(mol, dm, omega, xp, *, host_2e=None):
    """London derivative of erf(omega r)/r exchange, [set, B, i, j].

    At omega=0 use Coulomb exchange. A device caller can force explicit
    host or device integrals through host_2e.
    """
    if xp is not np:
        from . import giao_jk
        if host_2e is False or (host_2e is None and giao_jk.use_gpu(mol)):
            return giao_jk.get_jk(mol, dm, with_j=False, omega=omega)[1]
    from pyscf.scf import _vhf
    with mol.with_range_coulomb(omega):
        k = _vhf.direct_mapdm(mol._add_suffix('int2e_ig1'), 'a4ij', 'jk->s1il',
                              host(dm), 3, mol._atm, mol._bas, mol._env)
    return xp.asarray(k.swapaxes(-1, -2)-k)


def _prepare(mf, tol, max_cycle, *, london, fock=None, allow_df=False):
    from .multipole import _reference

    xp = _reference(mf, tol, max_cycle)
    if hasattr(mf, 'field_components'):
        raise NotImplementedError('requires an unperturbed reference')
    if london and not allow_df and getattr(mf, 'with_df', None) is not None:
        raise NotImplementedError('London orbitals require conventional two-electron integrals')
    kind, omega, alpha, hyb = 'HF', 0., 1., 1.
    if hasattr(mf, 'xc'):
        from pyscf.dft import libxc
        kind = mf._numint._xc_type(mf.xc)
        if (kind not in ('HF', 'LDA', 'GGA', 'MGGA') or
                (kind == 'MGGA' and libxc.needs_laplacian(mf.xc))):
            raise NotImplementedError('requires density, gradient and tau only')
        omega, alpha, hyb = mf._numint.rsh_and_hybrid_coeff(mf.xc, spin=mf.mol.spin)
        if omega < 0:
            raise NotImplementedError('negative range separation')
    if fock is None:
        fock = stationary_fock(mf, xp)
    grad = float(abs(xp.asarray(mf.get_grad(mf.mo_coeff, mf.mo_occ, fock))).max())
    if not grad < 1e-4:
        raise ValueError(f'the SCF orbital gradient {grad:.1e} is too large for response')
    return xp, kind, (omega, alpha, hyb), grad


def _magnetic_reference(mf, tol, max_cycle, *, london):
    """Keep the variational PCM Fock for the reference and its London derivative."""
    fock = f1 = None
    pcm = getattr(mf, 'with_solvent', None)
    if pcm is not None:
        from . import _magnetic_pcm

        bare, state = _magnetic_pcm.prepare(mf)
        f1, _ = _magnetic_pcm.response(mf, state, order=int(london))
        # Re-evaluating the original get_fock can replace the stored
        # solvent charges. The stationary potential is already available.
        fock = stationary_fock(bare)+pcm.v
        mf = bare
    elif core_only(mf):
        # NCS must also use the core Fock for its natural orbitals.
        fock = stationary_fock(mf)
    xp, kind, rsh, grad = _prepare(mf, tol, max_cycle, london=london, fock=fock, allow_df=True)
    return SimpleNamespace(mf=mf, xp=xp, kind=kind, rsh=rsh, grad=grad, f1=f1,
                           fock=fock, pcm=pcm)


def magnetic_kernel(mf, tau=None):
    """Response to imaginary densities: exchange and, for meta-GGAs, the current.

    Built from get_k, because GPU4PySCF 1.8.1 omits the long-range exchange in
    the restricted gen_response(hermi=2).
    """
    if core_only(mf):
        return zero_response
    omega, alpha, hyb = 0., 1., 1.
    if hasattr(mf, 'xc'):
        omega, alpha, hyb = mf._numint.rsh_and_hybrid_coeff(mf.xc, spin=mf.mol.spin)
    terms = [(hyb, None)]+([(alpha-hyb, omega)] if omega else [])
    fac = .5 if mf.mo_coeff[0].ndim == 1 else 1.

    def response(dm):
        v = 0*dm
        for c, w in terms:
            if abs(c) > 1e-10:
                v -= fac*c*mf.get_k(mf.mol, dm, hermi=2, omega=w)
        return v if tau is None else v+tau.response(dm)
    return response


def _points(mol, atoms, points):
    if points is None:
        atoms = range(mol.natm) if atoms is None else atoms
        atoms = [int(a) for a in atoms]
        if not atoms or min(atoms) < 0 or max(atoms) >= mol.natm:
            raise ValueError('atom index out of range')
        return atoms, mol.atom_coords()[atoms]
    if atoms is not None:
        raise ValueError('give either atoms or points')
    points = np.array(points, dtype=float)
    if points.ndim == 1:
        points = points[None]
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError('points must be finite Cartesian coordinates in bohr')
    return None, points


def _indices(values):
    atoms = list(values)
    if any(not isinstance(i, Integral) or isinstance(i, bool) for i in atoms):
        raise ValueError('use zero-based atom indices')
    return atoms


def _probes(mol, atoms, points, magnetization):
    """One point or Gaussian moment distribution per selected site."""
    from ._nuclear_probe import exponents

    atoms, coords = _points(mol, None if atoms is None else _indices(atoms), points)
    if atoms is None:
        zeta = exponents(mol, magnetization, 'magnetization', points=coords)
    else:
        zeta = exponents(mol, magnetization, 'magnetization')[atoms]
    return atoms, coords, zeta


def shielding(mf, atoms=None, *, points=None, magnetization='point', tol=1e-10,
              max_cycle=80, block_size=4096):
    """GIAO orbital shielding tensors in ppm, sigma[k, B, m].

    atoms are zero-based (default all, ghost atoms included). points are
    coordinates in bohr, which need neither basis functions nor grid points.
    Meta-GGAs use Dobson's gauge-invariant kinetic energy density. For open
    shells this excludes the temperature-dependent spin part. Equilibrium
    C-PCM, COSMO, IEF-PCM and SS(V)PE include the phase derivative of
    the self-consistent field. Point-solute sampling requires C-PCM.
    Conventional, RI-J and RI-JK SCF references are supported.

    magnetization is 'point' (default), 'charge' for the nuclear charge
    model, or a positive Gaussian exponent in bohr**-2. A mapping selects
    absolute atom indices or free-point indices, with point moments at
    unspecified sites. Free points have no 'charge' option.
    """
    if not isinstance(block_size, Integral) or isinstance(block_size, bool) or block_size < 1:
        raise ValueError('block_size must be a positive integer')
    atoms, coords, zeta = _probes(mf.mol, atoms, points, magnetization)
    ref = _magnetic_reference(mf, tol, max_cycle, london=True)
    d, p, residual = _shielding(ref.mf, ref.xp, ref.kind, ref.rsh, coords, tol, max_cycle,
                                block_size, ref.f1, zeta=zeta)
    total = d+p
    return dict(atoms=atoms, coords=coords, magnetization_exponents=zeta,
                dia=d, para=p, total=total,
                isotropic=np.trace(total, axis1=1, axis2=2)/3, residual=residual,
                orbital_gradient=ref.grad, backend='cpu' if ref.xp is np else 'gpu')


def _london_source(mf, xp, kind, rsh, block_size, f1_pcm=None, *, tau='dobson'):
    """Fixed-density London source for NMR and EPR, including all SCF fit terms."""
    from ._vcd import _fock

    mol = mf.mol
    omega, alpha, hyb = rsh
    slices = mol.aoslice_by_atom()[:, 2:]
    centers = np.repeat(mol.atom_coords(), slices[:, 1]-slices[:, 0], axis=0)
    dm = xp.asarray(mf.make_rdm1())
    restricted = dm.ndim == 2
    if restricted:
        dm = dm[None]
    jk = None
    if core_only(mf):
        # The two-electron part is absent for both spin blocks.
        jk = xp.zeros((len(dm), 1, 1, 1))
    elif getattr(mf, 'with_df', None) is not None:
        from ._london_df import potential
        jk = potential(mf, dm, rsh, xp)
    f1 = _fock(mf, centers, hyb, xp, semilocal=kind != 'MGGA', potential=jk)
    if f1_pcm is not None:
        f1 += xp.asarray(f1_pcm)
    if jk is None and omega and alpha != hyb:
        f1 = f1-(.5 if restricted else 1.)*(alpha-hyb)*long_range_k(mol, dm, omega, xp)
    current = None
    if kind == 'MGGA':
        from ._london_tau import LondonTau
        term = LondonTau(mf, xp, block_size)
        f1 = f1+term.fock(tau=tau)
        if tau == 'dobson':
            current = term
    s1 = -xp.asarray(mol.intor_asymmetric('int1e_igovlp', 3))
    return f1, s1, current


def _london_response(mf, xp, kind, rsh, tol, max_cycle, block_size, f1_pcm=None):
    """First-order Fock and overlap matrices of London orbitals and the orbital response."""
    orbitals = _orbitals(mf, xp)
    co, cv, _, restricted, fac = orbitals
    occ, energy = host(mf.mo_occ), xp.asarray(mf.mo_energy)
    if restricted:
        occ, energy = occ[None], energy[None]
    f1, s1, tau = _london_source(mf, xp, kind, rsh, block_size, f1_pcm)
    oo = [-.5*(o.T @ s1 @ o) for o in co]
    rhs = [v.T @ (f @ o - (s1 @ o)*e[w > 0])
           for o, v, f, e, w in zip(co, cv, f1, energy, occ)]
    kernel = magnetic_kernel(mf, tau)
    u, induced, residual = _coupled(mf, orbitals, rhs, xp, tol, max_cycle, oo=oo, odd=True,
                                    kernel=kernel)
    d1 = [(v @ a + o @ m) @ o.T*fac for o, v, a, m in zip(co, cv, u, oo)]
    return SimpleNamespace(u=u, f1=f1, s1=s1, induced=induced, kernel=kernel, d1=d1,
                           residual=residual)


def _shielding(mf, xp, kind, rsh, coords, tol, max_cycle, block_size, f1_pcm=None, *, zeta=None):
    first = _london_response(mf, xp, kind, rsh, tol, max_cycle, block_size, f1_pcm)
    dm = host(mf.make_rdm1())
    d0 = dm if dm.ndim == 2 else dm.sum(axis=0)
    return *_expectation(mf.mol, d0, host(sum(first.d1)), coords, zeta), first.residual


def _shielding_operators(mol, r):
    """Second (field, moment) and first (moment) derivatives of the one-electron
    Hamiltonian of London orbitals for a moment at r. The first is real and enters with
    its symmetric part only, the second is imaginary and antisymmetric."""
    n = mol.nao
    with mol.with_rinv_origin(r):
        a = mol.intor('int1e_giao_a11part', comp=9).reshape(3, 3, n, n)
        a = a-np.eye(3)[:, :, None, None]*np.einsum('xxij->ij', a)
        a += mol.intor('int1e_a01gp', comp=9).reshape(3, 3, n, n)
        return a, mol.intor_asymmetric('int1e_prinvxp', 3)


def _site_operators(mol, coords, zeta):
    """Integrate all moment terms with the same width, restoring it before yielding."""
    if zeta is None:
        zeta = np.zeros(len(coords))
    for r, width in zip(coords, zeta, strict=True):
        with mol.with_rinv_zeta(width):
            operators = _shielding_operators(mol, r)
        yield operators


def _expectation(mol, d0, d1, coords, zeta=None):
    """Diamagnetic and paramagnetic shieldings in ppm of the density d0 and its
    imaginary first-order part d1, of which only the antisymmetric part counts."""
    dia, para = [], []
    for a, h in _site_operators(mol, coords, zeta):
        dia.append(np.einsum('xyij,ij->xy', a, d0))
        para.append(2*np.einsum('xji,yij->xy', d1, h))
    return np.array(dia)*PPM, np.array(para)*PPM


def orbital_shielding(mf, orbitals=None, atoms=None, *, points=None, origin=None,
                      magnetization='point', tol=1e-10, max_cycle=80, block_size=4096):
    """Shielding tensors divided over orthonormal orbitals and pairs of them.

    orbitals has the shape of mf.mo_coeff (the default); it may mix occupied
    orbitals with each other and virtual ones with each other. Every entry has the
    index [center, orbital, B, m], preceded by the spin for open shells, in ppm:

    * dia -- diamagnetic part, one half of each pair of occupied orbitals.
    * para_oo, para_ov -- paramagnetic part of pairs with occupied orbitals (one
      half each) and with virtual orbitals (assigned to the occupied one).
    * total -- their sum; summed over the orbitals (and spins) the shielding.
    * pairs -- pairs [center, p, q, B, m] of dia + para, whose full sum is the shielding.

    origin (bohr) is the zero of the coordinates in the London phases, by default the
    center of nuclear charge. The shielding does not depend on it, but the contributions do.
    magnetization selects the same moment distributions as shielding.
    """
    if not isinstance(block_size, Integral) or isinstance(block_size, bool) or block_size < 1:
        raise ValueError('block_size must be a positive integer')
    ref = _magnetic_reference(mf, tol, max_cycle, london=True)
    mf, xp = ref.mf, ref.xp
    mol = mf.mol
    atoms, coords, zeta = _probes(mol, atoms, points, magnetization)
    c = host(mf.mo_coeff if orbitals is None else orbitals)
    shape = np.shape(host(mf.mo_coeff))
    c = np.asarray(c)
    if c.shape != shape or np.iscomplexobj(c):
        raise ValueError(f'expected real orbitals of shape {shape}')
    restricted = c.ndim == 2
    slices = mol.aoslice_by_atom()[:, 2:]
    centers = np.repeat(mol.atom_coords(), slices[:, 1]-slices[:, 0], axis=0)
    if origin is None:
        origin = mol.atom_charges() @ mol.atom_coords()/mol.atom_charges().sum()
    origin = np.array(origin, dtype=float)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError('origin must be one Cartesian point in bohr')
    # moving the origin multiplies every London orbital by a constant phase [B, ao]
    phase = .5*np.cross(origin, centers).T
    first = _london_response(mf, xp, ref.kind, ref.rsh, tol, max_cycle, block_size, ref.f1)
    s, d0 = mol.intor('int1e_ovlp'), host(mf.make_rdm1())
    c, d0 = (c[None], d0[None]) if restricted else (c, d0)
    occ, out = [], []
    for cs, dm, d1 in zip(c, d0, first.d1):
        if abs(cs.T @ s @ cs-np.eye(cs.shape[1])).max() > 1e-6:
            raise ValueError('the orbitals are not orthonormal')
        sc = s @ cs
        p, x = sc.T @ dm @ sc, host(d1)
        x = x.transpose(0, 2, 1)-x-(phase[:, :, None]-phase[:, None])*dm
        o = p.diagonal() > (1. if restricted else .5)
        if abs(p[o][:, ~o]).max(initial=0.) > 1e-5:
            raise ValueError('the orbitals mix occupied and virtual space')
        occ.append(o)
        out.append((p, sc.T @ x @ sc))
    keys = ('dia', 'para_oo', 'para_ov', 'total', 'pairs')
    res = {k: [[] for _ in c] for k in keys}
    for a, h in _site_operators(mol, coords, zeta):
        a = (a+a.transpose(0, 1, 3, 2))/2+(phase[:, None, :, None]-phase[:, None, None])*h
        for i, (cs, (p, x), o) in enumerate(zip(c, out, occ)):
            dia = np.einsum('pq,xypq->pqxy', p, cs.T @ a @ cs)*PPM
            para = np.einsum('xpq,ypq->pqxy', x, cs.T @ h @ cs)*PPM
            oo, ov = np.zeros((2, len(o), 3, 3))
            oo[o] = para[o][:, o].sum(axis=1)
            ov[o] = 2*para[o][:, ~o].sum(axis=1)
            for k, v in zip(keys, (dia.sum(axis=1), oo, ov, dia.sum(axis=1)+oo+ov, dia+para)):
                res[k][i].append(v)
    res = {k: np.array(v[0] if restricted else v) for k, v in res.items()}
    return dict(atoms=atoms, coords=coords, magnetization_exponents=zeta,
                occupied=occ[0] if restricted else occ,
                residual=first.residual, **res)


def analyze(tensor, normal=None):
    """Invariants of a shielding tensor, optionally along a direction.

    The principal values of the symmetric part satisfy s11 <= s22 <= s33.
    span = s33 - s11, skew = 3 (iso - s22) / span, anisotropy =
    s33 - (s11 + s22)/2. antisymmetric is the axial vector of the rest.
    """
    s = np.asarray(tensor, dtype=float)
    if s.shape != (3, 3) or not np.isfinite(s).all():
        raise ValueError('expected one finite 3x3 tensor')
    values, axes = np.linalg.eigh((s+s.T)/2)
    iso, span = float(np.trace(s)/3), float(values[2]-values[0])
    a = (s-s.T)/2
    out = dict(isotropic=iso, principal=values, axes=axes, span=span,
               skew=float(3*(iso-values[1])/span) if span > 1e-8 else 0.,
               anisotropy=float(values[2]-(values[0]+values[1])/2),
               antisymmetric=np.array([a[1, 2], a[2, 0], a[0, 1]]))
    if normal is not None:
        n = np.asarray(normal, dtype=float)
        if n.shape != (3,) or not np.linalg.norm(n) > 0:
            raise ValueError('normal must be a nonzero vector')
        n = n/np.linalg.norm(n)
        out['zz'] = float(n @ s @ n)
        out['in_plane'] = (3*iso-out['zz'])/2
    return out


def ring_plane(coords):
    """Centroid and unit normal of the least-squares plane of at least three points."""
    x = np.asarray(coords, dtype=float)
    if x.ndim != 2 or x.shape[1] != 3 or len(x) < 3:
        raise ValueError('a ring needs at least three atoms')
    center = x.mean(axis=0)
    _, w, vt = np.linalg.svd(x-center)
    if w[1] < 1e-6*w[0]:
        raise ValueError('the ring atoms are collinear')
    n = vt[2]
    return center, n*np.sign(n[np.argmax(abs(n))])


def nics(mf, ring, heights=(0., 1.), **kwargs):
    """Nucleus-independent chemical shifts above a ring, in ppm.

    ring lists the zero-based ring atoms and heights the distances in
    angstrom from their centroid along the plane normal. NICS = -shielding.
    Keywords are those of shielding. No ghost atom is needed.
    """
    ring = _indices(ring)
    if len(set(ring)) != len(ring) or min(ring, default=-1) < 0 or max(ring) >= mf.mol.natm:
        raise ValueError('expected distinct zero-based ring atoms')
    center, normal = ring_plane(mf.mol.atom_coords()[ring])
    h = np.atleast_1d(np.asarray(heights, dtype=float))
    if h.ndim != 1 or not h.size or not np.isfinite(h).all():
        raise ValueError('expected finite heights in angstrom')
    res = shielding(mf, points=center+h[:, None]/nist.BOHR*normal, **kwargs)
    info = [analyze(-t, normal) for t in res['total']]
    return dict(heights=h, center=center, normal=normal, coords=res['coords'],
                magnetization_exponents=res['magnetization_exponents'],
                tensor=-res['total'], iso=np.array([a['isotropic'] for a in info]),
                zz=np.array([a['zz'] for a in info]),
                in_plane=np.array([a['in_plane'] for a in info]),
                residual=res['residual'], backend=res['backend'])


def _pso(mol, coord):
    with mol.with_rinv_origin(coord):
        return -mol.intor_asymmetric('int1e_prinvxp', 3)


def _spin_operators(mol, coord):
    """Contact and traceless dipolar operators for spin along each axis (FC, 6 SD)."""
    ao = mol.eval_gto('GTOval', coord[None])[0]
    fc = 4*np.pi/3*np.outer(ao, ao)
    with mol.with_rinv_origin(coord):
        a = mol.intor('int1e_sa01sp', 12).reshape(3, 4, mol.nao, mol.nao)[:, :3]
    a = -.5*(a+a.swapaxes(-1, -2))
    return np.stack([fc]+[a[x, w]-(x == w)*fc for x, w in _SD])


def _moment_spin(mol, site, zeta):
    """FC and the six SD components for a point or Gaussian moment."""
    if not zeta:
        with mol.with_rinv_zeta(0.):
            return _spin_operators(mol, mol.atom_coord(site))
    from .magnetic_pc import _field_derivative

    # The trace of the potential Hessian gives the contact by Poisson's
    # equation. Its traceless part is twice the spin-dipolar term.
    f = _field_derivative(mol, site, zeta)
    h = f+f.swapaxes(-1, -2)
    fc = -np.trace(h)/3
    return np.stack([fc]+[.5*(h[u, v]+(u == v)*fc) for u, v in _SD])


def _pairs(mol, pairs):
    if pairs is None:
        return [(i, j) for i in range(mol.natm) for j in range(i)
                if mol.atom_charge(i) and mol.atom_charge(j)]
    pairs = [(int(i), int(j)) for i, j in pairs]
    if not pairs or any(i == j or min(i, j) < 0 or max(i, j) >= mol.natm for i, j in pairs):
        raise ValueError('expected pairs of two different zero-based atoms')
    if any(not mol.atom_charge(a) for p in pairs for a in p):
        raise ValueError('ghost atoms have no nuclear moment')
    return pairs


def _coupling_sites(mol, pairs, g_factors, magnetization):
    """Validate sites and select isotope moments and widths in atom order."""
    from ._nuclear_probe import exponents

    if pairs is not None:
        pairs = [tuple(p) for p in pairs]
        if any(not ni._integer(i) for p in pairs for i in p):
            raise ValueError('use zero-based integer indices')
    pairs = _pairs(mol, pairs)
    if not pairs:
        raise ValueError('expected at least one pair of non-ghost nuclei')
    g = atom_gyro_list(mol)
    for i, value in (g_factors or {}).items():
        if not ni._integer(i) or not 0 <= i < mol.natm:
            raise ValueError('expected a zero-based isotope site')
        if isinstance(value, ni.Isotope):
            value = ni._check_site(mol, i, value).g_N
        if not ni._number(value):
            raise ValueError('nuclear g factors must be finite real numbers')
        g[i] = value
    return pairs, g, exponents(mol, magnetization, 'magnetization')


def _spin_kernel(mf, restricted, pcm):
    # A restricted triplet changes the spin density only. On an unrestricted
    # reference a longitudinal perturbation can polarize the total density.
    if restricted:
        return mf.gen_response(singlet=False, hermi=1)
    if pcm is None:
        return zero_response if core_only(mf) else None
    vacuum = zero_response if core_only(mf) else mf.gen_response(hermi=1)

    def apply(dm):
        # The electrostatic operator acts with the same sign on both spins.
        return vacuum(dm) + pcm._B_dot_x(dm[0]+dm[1])[None]

    return apply


def spin_spin(mf, pairs=None, *, terms=TERMS, g_factors=None, magnetization='point',
              tol=1e-10, max_cycle=80, nquad=100, block_size=4096, max_rhs=24):
    """Indirect nuclear spin-spin coupling tensors.

    pairs are zero-based (default all). g_factors maps an atom to its nuclear
    g factor, by default from PySCF's isotope table. Returns J in Hz and the
    reduced coupling K in 1e19 T^2/J, in total and for each of the terms
    dso, pso, fc, sd and the traceless fc_sd cross term. For open shells the
    spin terms are the longitudinal response of the M_S = S determinant.
    Equilibrium C-PCM, COSMO, IEF-PCM and SS(V)PE include the charge
    response to the spin perturbation. Point-solute sampling requires C-PCM.
    Use conventional, RI-J or RI-JK SCF and a point or fixed Gaussian
    magnetic moment at each site. magnetization follows shielding and
    applies to all terms. magnetization_exponents lists every atom's
    chosen exponent in bohr**-2, zero for a point.
    """
    ref = _magnetic_reference(mf, tol, max_cycle, london=False)
    mf, xp, kind, grad = ref.mf, ref.xp, ref.kind, ref.grad
    terms = tuple(terms)
    if not terms or not set(terms) <= set(TERMS):
        raise ValueError(f'terms must be chosen from {TERMS}')
    for n in (nquad, block_size, max_rhs):
        if not isinstance(n, Integral) or isinstance(n, bool) or n < 1:
            raise ValueError('nquad, block_size and max_rhs must be positive integers')
    mol = mf.mol
    pairs, g, zeta = _coupling_sites(mol, pairs, g_factors, magnetization)
    coords = mol.atom_coords()
    orbitals = _orbitals(mf, xp)
    co, cv, _, restricted, fac = orbitals
    first, second = ({a: k for k, a in enumerate(sorted({p[i] for p in pairs}))}
                     for i in (0, 1))
    residual = [0.]

    def vo(ops, odd_spin):
        ops = xp.asarray(ops)
        return [v.T @ ops @ o*(-1 if odd_spin and s else 1)
                for s, (o, v) in enumerate(zip(co, cv))]

    def coupling(operators, kernel, odd):
        """Second derivatives [first, a, second, b] of the energy."""
        ops = {a: vo(operators(a), not odd) for a in first.keys() | second.keys()}
        h = [ops[a] for a in first]
        h2 = [ops[a] for a in second]
        h, h2 = ([xp.concatenate([x[s] for x in y]) for s in range(len(co))] for y in (h, h2))
        del ops
        out = np.empty((len(h[0]), len(h2[0])))
        for i in range(0, out.shape[1], max_rhs):
            u, _, err = _coupled(mf, orbitals, [x[i:i+max_rhs] for x in h2], xp, tol,
                                 max_cycle, odd=odd, kernel=kernel)
            residual[0] = max(residual[0], err)
            out[:, i:i+max_rhs] = 2*fac*sum(host(xp.einsum('apq,bpq->ab', x, y))
                                            for x, y in zip(h, u))
        n = len(out)//len(first)
        return out.reshape(len(first), n, len(second), n)

    parts = {}
    if 'dso' in terms:
        dm = host(mf.make_rdm1())
        dm = dm if dm.ndim == 2 else dm.sum(axis=0)
        # (m_A x r_A).(m_B x r_B) = m_A.m_B r_A.r_B - (m_A.r_B) (m_B.r_A)
        k = -np.array([np.einsum('xyij,ji->yx', dso_integral(
            mol, coords[a], coords[b], nquad, zetas=(zeta[a], zeta[b])), dm)
            for a, b in pairs])
        parts['dso'] = k-np.trace(k, axis1=1, axis2=2)[:, None, None]*np.eye(3)
    if 'pso' in terms:
        tau = None
        if kind == 'MGGA':
            from ._london_tau import LondonTau
            tau = LondonTau(mf, xp, block_size)

        def pso(a):
            with mol.with_rinv_zeta(zeta[a]):
                return _pso(mol, coords[a])

        e = coupling(pso, magnetic_kernel(mf, tau), True)
        parts['pso'] = np.array([e[first[a], :, second[b]] for a, b in pairs])
    if 'fc' in terms or 'sd' in terms:
        kernel = _spin_kernel(mf, restricted, ref.pcm)

        def spin(a):
            h = _moment_spin(mol, a, zeta[a])
            return h if 'sd' in terms else h[:1]

        e = coupling(spin, kernel, False)
        e = np.array([e[first[a], :, second[b]] for a, b in pairs])
        parts.update(_spin_parts(e, terms))
    return dict(pairs=pairs, **_coupling_units(parts, pairs, g),
                g_factors=g, magnetization_exponents=zeta, residual=residual[0],
                orbital_gradient=grad,
                backend='cpu' if xp is np else 'gpu')


def _spin_parts(e, terms):
    """Contract the equal spin directions and both FC-SD orders."""
    parts = {}
    if 'fc' in terms:
        parts['fc'] = e[:, 0, 0, None, None]*np.eye(3)
    if 'sd' in terms:
        idx = np.zeros((3, 3), dtype=int)
        for n, (x, w) in enumerate(_SD):
            idx[x, w] = idx[w, x] = n+1
        parts['sd'] = sum(e[:, idx[:, w]][:, :, idx[:, w]] for w in range(3))
        if 'fc' in terms:
            parts['fc_sd'] = e[:, 0][:, idx]+e[:, :, 0][:, idx]
    return parts


def _coupling_units(parts, pairs, g):
    """Convert raw magnetic energy curvatures to Hz and 10^19 T²/J."""
    unit = nist.HARTREE2J*(.5*nist.E_MASS/nist.PROTON_MASS)**2*nist.ALPHA**4
    gg = np.array([g[a]*g[b] for a, b in pairs])
    parts = dict(parts, total=sum(parts.values()))
    j = {t: k*unit/nist.PLANCK*gg[:, None, None] for t, k in parts.items()}
    k = {t: k*unit/nist.NUC_MAGNETON**2*1e-19 for t, k in parts.items()}
    return dict(J=j, K=k,
                J_iso={t: np.trace(x, axis1=1, axis2=2)/3 for t, x in j.items()},
                K_iso={t: np.trace(x, axis1=1, axis2=2)/3 for t, x in k.items()})


def paramagnetic_shielding(hyperfine, nuclear_g, temperature, *, spin=.5, g=None):
    """Temperature-dependent shielding in ppm of a multiplet without zero-field splitting.

    hyperfine is A[electron, nucleus] in MHz for the Hamiltonian S.A.I and g
    is g[field, electron], by default the free-electron value. Add the result
    to the orbital shielding. The multiplet must be isolated from other states.
    """
    a = np.asarray(hyperfine, dtype=float)
    g = nist.G_ELECTRON*np.eye(3) if g is None else np.asarray(g, dtype=float)
    if any(x.shape != (3, 3) or not np.isfinite(x).all() for x in (a, g)):
        raise ValueError('A and g must be finite 3x3 tensors')
    if (not isinstance(temperature, Real) or not np.isfinite(temperature) or temperature <= 0
            or not np.isfinite(nuclear_g) or nuclear_g == 0):
        raise ValueError('use a positive temperature and a nonzero nuclear g factor')
    if spin <= 0 or 2*spin != int(2*spin):
        raise ValueError('spin must be a positive half-integer or integer')
    c = nist.BOHR_MAGNETON*spin*(spin+1)/(
        3*nist.BOLTZMANN*temperature*nuclear_g*nist.NUC_MAGNETON)
    return -c*(g @ a)*1e6*nist.PLANCK*1e6
