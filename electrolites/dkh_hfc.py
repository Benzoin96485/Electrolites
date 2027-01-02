"""One-electron fpFW spin-orbit contributions to DKH hyperfine tensors.

The spin operator, explicit mixed term, and orbital relaxation are kept
separate. See docs/M6_DKH_HFC.md for conventions and scope.
"""
from numbers import Integral

import numpy as np

from ._nuclear_response import _coupled
from ._polar_response import _bare_hf_response, _orbitals
from ._population import host
from ._scalar_property_grad import _validate
from .efg_hfc import _hyperfine_site
from .magnetic_pc import _Magnetic, _picture_order
from .scalar_rel import ScalarHelper

__all__ = ['operators', 'analyze', 'gradients']


def _check_helper(helper):
    if not isinstance(helper, ScalarHelper) or helper.method not in ('dkh1', 'dkh2'):
        raise NotImplementedError('use a scalar_rel DKH1 or DKH2 Hamiltonian')
    if helper.external is not None:
        raise NotImplementedError('SOC requires the nuclear potential without applied fields')
    if helper._built_settings is not None and helper._built_settings != helper.settings():
        raise ValueError('scalar settings changed, reset and rerun SCF')


class _Model(_Magnetic):
    """One scalar transformation and three common spin-orbit perturbations."""

    def __init__(self, helper, picture_change=None):
        _check_helper(helper)
        order = _picture_order(helper, picture_change)
        if not order:
            raise ValueError('the DKH SOC expansion requires order 1 or 2')
        super().__init__(helper, order)
        fw = self.project
        # dp·V×dp is real and antisymmetric. W(s) = W + 2i s · Z.
        z = self.xp.asarray(self.mol.intor_asymmetric('int1e_pnucxp', 3))
        ws = 2j * (self.b.T @ z @ self.b)
        h = fw.b[:, None] * ws * fw.b
        if self.order == 2:
            self.os = fw.b[:, None] * ws * (fw.a / fw.p)
            h += fw.pair(fw.ov, self.os)
        self.soc = self.back.T @ h @ self.back

    def terms(self, atom, magnetization):
        f, _, zeta = self._field(atom, magnetization, None)
        spin = self._transform(f)
        m = self.b.T @ self._noc(f) @ self.b
        fw = self.project
        noc = self.back.T @ fw(m) @ self.back
        if self.order == 1:
            mixed = self.xp.zeros_like(spin)
        else:
            # Retain one power each of spin and nuclear moment. Products
            # of two spin-dependent perturbations are outside this expansion.
            on = fw.odd(m)
            mixed = fw.pair(self.os[:, None], on[None])
            mixed = self.back.T @ mixed.real @ self.back
        return dict(spin=spin, soc=self.soc, noc=noc, mixed=mixed,
                    magnetization_zeta=zeta)


def operators(helper, atom, *, picture_change=None, magnetization='charge'):
    """AO matrices for the single-electron DKH Hamiltonian on the helper backend.

    The imaginary Hermitian `soc` (Hartree) multiplies s = σ/2. The
    imaginary Hermitian `noc` and real `spin` and `mixed` tensors omit
    the common nuclear coupling constant and have units bohr^-3.
    `spin` and `mixed` both multiply s. The Cartesian axes before the
    two AO indices are electron spin, then nuclear moment where applicable.
    The magnetization follows magnetic_pc.magnetic_operators. The default
    order follows the Hamiltonian. DKH2 also accepts picture_change=1.
    """
    if isinstance(atom, bool):
        raise ValueError('expected the index of a real nucleus')
    return _Model(helper, picture_change).terms(atom, magnetization)


def _response(mf, driver, xp, tol, max_cycle, *, spaces=None):
    """Bilinear form for imaginary antisymmetric perturbations iF and iG."""
    from .nmr import magnetic_kernel

    single = _bare_hf_response(mf)
    if spaces is None:
        spaces = _orbitals(mf, xp, one_electron=single)
    co, cv, gaps = spaces[:3]
    # Check even when symmetry makes the whole SOC source vanish. A
    # single occupied s function with no excitations is a valid zero.
    for gap in gaps:
        if gap.size and not bool(xp.all(xp.isfinite(gap) & (gap > 0))):
            raise ValueError('positive finite orbital gaps required for orbital response')
    # The first-order density is antisymmetric. Explicit K avoids a
    # spurious Coulomb term from some fitted hermi=2 kernels.
    tau = None
    if hasattr(driver, 'xc') and driver._numint._xc_type(driver.xc) == 'MGGA':
        from ._london_tau import LondonTau
        tau = LondonTau(driver, xp)
    kernel = xp.zeros_like if single else magnetic_kernel(driver, tau)
    if single:
        o = co[0]
        h = mf.with_x2c.get_hcore()
        error = h @ o-mf.get_ovlp() @ o @ (o.T @ h @ o)
        if not bool(xp.all(xp.abs(error) < 1.e-7)):
            raise ValueError('one-electron orbitals disagree with the scalar core')

    def source(operator, spin):
        blocks = [v.T @ operator.imag @ o for o, v in zip(co, cv)]
        if spin:
            blocks[1] *= -1
        return blocks

    def solve(rhs, *, induced=False):
        # The SOC source can be much smaller than a Krylov cutoff (it
        # vanishes as c^-2). A common scale preserves rotational covariance
        # and lets us report the residual in the original physical units.
        norm = float(xp.sqrt(sum(xp.sum(block**2) for block in rhs)))
        if not np.isfinite(norm):
            raise ValueError('nonfinite magnetic perturbation')
        if not norm:
            zeros = [xp.zeros_like(block) for block in rhs]
            if induced:
                n = mf.mol.nao
                return zeros, 0., xp.zeros((len(co), len(rhs[0]), n, n))
            return zeros, 0.
        scale = min(1., norm)
        scaled = [block/scale for block in rhs]
        u, field, residual = _coupled(driver, spaces, scaled, xp, tol, max_cycle,
                                       odd=True, kernel=kernel)
        result = [scale*block for block in u], scale*residual
        if induced:
            return (*result, scale*field)
        return result

    return source, solve


def _contract(left, right):
    # Tr(i G i d_F) = 2 sum_ai G_ai U^F_ai for real antisymmetric G,d_F.
    return 2 * sum(a.reshape(len(a), -1) @ b.reshape(len(b), -1).T
                   for a, b in zip(left, right))


def _prepare(mf, atoms, picture_change, conv_tol, max_cycle):
    """Common scalar determinant and integral convention for values and gradients."""
    helper = getattr(mf, 'with_x2c', None)
    _check_helper(helper)
    mol = mf.mol
    if mol.spin <= 0 or not mf.istype('UHF'):
        raise NotImplementedError('requires an open-shell UHF or UKS reference')
    if getattr(mf, 'with_df', None) is not None and mol.omega:
        raise NotImplementedError('requires a Coulomb density-fitting reference')
    pcm = getattr(mf, 'with_solvent', None)
    # _validate checks the Gaussian PCM model and handles point-solute
    # C-PCM separately. Both see the static reaction field in the gaps.
    sites = list(range(mol.natm)) if atoms is None else list(atoms)
    if not sites or any(not isinstance(k, Integral) or isinstance(k, bool)
                        or not 0 <= k < mol.natm or mol.atom_charge(k) <= 0 for k in sites):
        raise ValueError('select at least one real nucleus by zero-based atom index')
    driver, kind, dm, field = _validate(mf, helper, conv_tol, max_cycle)
    if kind == 'MGGA':
        from pyscf.dft import libxc
        if libxc.needs_laplacian(mf.xc) or mf.do_nlc():
            raise NotImplementedError('DKH meta-GGA response requires density, gradient and tau only')
        if mf._numint.rsh_and_hybrid_coeff(mf.xc, spin=mol.spin)[0] < 0:
            raise NotImplementedError('negative range separation')
    if len(dm) != 2:
        raise NotImplementedError('use separate alpha and beta orbitals')
    # Odd, imaginary density variations have zero electrostatic potential.
    # The static reaction field remains in the reference orbital energies.
    if pcm is not None and field is None:
        field = driver.with_solvent
        driver = driver.undo_solvent()
    return _Model(helper, picture_change), sites, driver, kind, dm, field


def _environment(mf):
    pcm = getattr(mf, 'with_solvent', None)
    if pcm is None:
        return {}
    return dict(solvent=dict(method=pcm.method, eps=pcm.eps, equilibrium=True,
                             surface=pcm.surface_discretization_method,
                             lebedev_order=pcm.lebedev_order,
                             solute_potential='point' if hasattr(pcm, '_check_point')
                             else 'gaussian'))


def analyze(mf, atoms=None, *, picture_change=None, magnetization='charge', g_factors=None,
            response='soc', conv_tol=1.e-10, max_cycle=80):
    """Spin, explicit mixed and orbital terms in MHz on a scalar DKH determinant.

    Use a converged all-electron DKH1 or DKH2 UHF or UKS reference in
    vacuum or equilibrium C-PCM, COSMO, IEF-PCM or SS(V)PE. Point-solute
    sampling requires direct C-PCM. Direct, RI-J and RI-JK responses follow
    the reference interaction. Meta-GGAs use Dobson's spin-current
    correction to tau. picture_change=1 on DKH2 lowers all
    operator orders together while preserving the SCF orbitals.
    `soc` solves three equations
    for the whole molecule. `nucorb` solves three per requested nucleus
    and contracts in the opposite order.
    g_factors maps atom indices or elements to nuclear g factors.

    Host arrays A_spin, A_mixed, A_orb and their sum A_model have shape
    (site, electron spin, nuclear moment). No two-electron spin-orbit,
    independent Pauli gauge correction or correlation terms are included.
    """
    if response not in ('soc', 'nucorb'):
        raise ValueError("response must be 'soc' or 'nucorb'")
    model, sites, driver, _, dm, _ = _prepare(mf, atoms, picture_change, conv_tol, max_cycle)
    xp, mol = model.xp, mf.mol
    source, solve = _response(mf, driver, xp, conv_tol, max_cycle)
    z = source(model.soc, True)
    residual = 0.
    if response == 'soc':
        u, residual = solve(z)
    spin_dm = dm[0]-dm[1]
    rows = []
    for k in sites:
        iso, g, factor = _hyperfine_site(mol, k, g_factors)
        if not np.isfinite(factor):
            raise ValueError('expected finite nuclear g factors')
        op = model.terms(k, magnetization)
        # We use ±Z for the spin source, absorbing the 1/2 into the
        # common hyperfine prefactor (which already contains 1/(2S)).
        j = source(op['noc'], False)
        if response == 'soc':
            orbital = _contract(u, j)
        else:
            v, err = solve(j)
            residual = max(residual, err)
            orbital = _contract(z, v)
        spin, mixed = (xp.einsum('abij,ji->ab', op[key], spin_dm)
                       for key in ('spin', 'mixed'))
        rows.append((iso, g, op['magnetization_zeta'],
                     factor * host(xp.stack((spin, mixed, orbital)))))
    iso, gn, zeta, terms = zip(*rows)
    spin, mixed, orbital = np.stack(terms, axis=1)
    total = spin+mixed+orbital
    if not np.isfinite(total).all():
        raise RuntimeError('nonfinite hyperfine tensor')
    return dict(atoms=sites, isotopes=list(iso), g_N=np.array(gn), magnetization_zeta=np.array(zeta),
                A_spin=spin, A_mixed=mixed, A_orb=orbital, A_model=total,
                A_iso=np.trace(total, axis1=1, axis2=2)/3,
                method=model.helper.method, picture_change=model.order,
                response=response, response_residual=residual,
                backend='cpu' if xp is np else 'gpu', **_environment(mf))


def gradients(mf, atoms=None, *, picture_change=None, magnetization='charge', g_factors=None,
              directions=None, grid_response=True, conv_tol=1.e-10, max_cycle=80):
    """Analytic nuclear derivatives of the one-electron DKH hyperfine model.

    The SCF and operator conventions match `analyze`. Both response orders
    enter this derivative. With directions=None the output arrays dA_spin,
    dA_mixed, dA_orb and dA_model have shape (site, atom, xyz, 3, 3) in
    MHz/bohr. The last axes are electron spin and nuclear moment. dA_iso
    is the trace of dA_model divided by three. `atoms` selects probes.

    Optional real Cartesian vectors of shape (natm, 3) or (nvec, natm, 3)
    replace the two displacement axes with a single vector index. Vector
    lengths are retained. grid_response=False holds the XC grid fixed.
    """
    from ._dkh_hfc_grad import derivatives

    return derivatives(mf, atoms, picture_change, magnetization, g_factors,
                       directions, grid_response, conv_tol, max_cycle)
