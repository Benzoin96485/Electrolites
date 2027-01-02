"""Moving-nucleus EFG and contact densities of closed-shell MP2 (D04, I02, I08)."""
import numpy as np
from pyscf import lib

from . import efg_hfc, mp2_density_motion, nuclear_isotopes as ni
from ._efg_hfc_grad import _explicit, _nuclear_efg
from ._mp2_nuclear_probe import exponents
from ._mp2_raman import _fit
from ._mp2_vcd import _Response
from ._nuclear_response import _origin
from ._population import array_module, host

__all__ = ['kernel', 'gradients', 'from_density', 'modes']


def _sites(mol, atoms, quad):
    sites = list(range(mol.natm) if atoms is None else atoms)
    if any(not ni._integer(i) or not 0 <= i < mol.natm for i in sites):
        raise ValueError('use zero-based atom indices')
    if any(not mol.atom_charge(i) for i in sites):
        raise ValueError('EFG probes require a real nucleus')
    for value in (quad or {}).values():
        if not isinstance(value, ni.Isotope) and not ni._number(value):
            raise ValueError('use a signed, finite quadrupole moment in barn or an isotope')
    return list(map(int, sites))


def _records(m, sites, dm, quad, residual, zeta, *, response=None, cartesian=False):
    """Evaluate M and its three electronic derivatives at the same probe."""
    xp = array_module(dm)
    if response is not None:
        fixed = host(dm)[None]

    def project(x):
        if cartesian:
            return x
        return np.einsum('nac,acij->nij', response.directions, x)

    records = []
    log = lib.logger.new_logger(m)
    for k in sites:
        with m.with_rinv_origin(m.atom_coord(k)), m.with_rinv_zeta(zeta[k]):
            op = m.intor('int1e_ipiprinv', comp=9)
            op += m.intor('int1e_iprinvip', comp=9)
            if response is not None:
                basis = _explicit(m, fixed)[0]
        op = xp.asarray(op+op.swapaxes(-1, -2))

        def contract(density):
            v = host(xp.einsum('xij,...ij->...x', op, density))
            v = v.reshape(*density.shape[:-2], 3, 3)
            return .5*(v+v.swapaxes(-1, -2))

        value = contract(dm)
        row, = efg_hfc._efg_records(m, [k], [value], quad, log)
        row.update(probe_exponent=float(zeta[k]), backend='cpu' if xp is np else 'gpu',
                   response_residual=residual)
        if response is not None:
            # Rigidly translating the basis and probe leaves M unchanged.
            # Remove the self-center term before summing the other centers.
            explicit = basis.copy()
            explicit[k] = 0.
            explicit[k] = -explicit.sum(axis=0)
            probe = project(explicit-basis)
            orbital = contract(response.derivative)
            if cartesian:
                orbital = orbital.reshape(m.natm, 3, 3, 3)
            change = orbital+project(explicit)
            change = .5*(change+change.swapaxes(-1, -2))
            trace = np.trace(change, axis1=-2, axis2=-1)
            electronic = np.eye(3)*trace[..., None, None]/3-change
            nuclear = project(_nuclear_efg(m, k))
            dv = nuclear+electronic
            row.update(dV=dv, dV_el=electronic, dV_nuc=nuclear, drho0=-trace/(4*np.pi),
                       dM_basis=project(basis), dM_probe=probe, dM_orbital=orbital,
                       **efg_hfc._scalar_derivatives(row, dv))
        records.append(row)
    return records


def kernel(mf, atoms=None, *, frozen=0, auxbasis=None, c_os=1., c_ss=1., quad_moments=None,
           probe='point'):
    """EFG and contact at nuclear probes with the relaxed energy density.

    Provide real canonical RHF orbitals. Use a correlation auxiliary basis
    for RI-MP2, optionally with RI-J or RI-JK SCF. frozen counts leading
    occupied orbitals. c_os and c_ss are fixed spin weights. atoms and
    quad_moments follow efg_hfc.efg. Use probe='point', 'charge' to match
    each nuclear model, or a positive Gaussian exponent in bohr**-2. A
    mapping of atom indices overrides the point default at selected sites.
    Only the electronic terms use this probe. The other nuclei remain point
    charges. All records are returned on the host.
    """
    m = mf.mol
    sites = _sites(m, atoms, quad_moments)
    if not sites:
        return []
    zeta = exponents(m, probe, 'probe')
    with _origin(m):
        r = _Response(mf, frozen, interactions=_fit(mf, auxbasis, False), c_os=c_os, c_ss=c_ss)
        dm = r.c @ (r.d0+r.relaxed) @ r.c.T
    return _records(m, sites, dm, quad_moments, r.residual, zeta)


def from_density(response, atoms=None, *, quad_moments=None, probe='point'):
    """Reuse a full mp2_density_motion.nuclear result, preserving direction order."""
    if not isinstance(response, mp2_density_motion.NuclearDensity) or response.correlation_only:
        raise ValueError('expected a full MP2 nuclear density response')
    m = response.mol
    sites = _sites(m, atoms, quad_moments)
    return _records(m, sites, response.density, quad_moments, response.residual,
                    exponents(m, probe, 'probe'), response=response)


def gradients(mf, atoms=None, *, directions=None, frozen=0, auxbasis=None,
              c_os=1., c_ss=1., quad_moments=None, probe='point'):
    """Analytic EFG, density and quadrupole slopes at moving nuclei.

    The leading axes of each slope are (atom, xyz) per bohr by default.
    Pass one (natm, 3) displacement or a stack of them to get one leading
    direction axis. The amplitudes are preserved. Undefined principal
    derivatives are None. The remaining options follow kernel.
    """
    sites = _sites(mf.mol, atoms, quad_moments)
    if not sites:
        return []
    zeta = exponents(mf.mol, probe, 'probe')
    # PySCF's point-nucleus core derivative inherits the ambient rinv width.
    with mf.mol.with_rinv_zeta(0.):
        response = mp2_density_motion.nuclear(mf, directions, frozen=frozen, auxbasis=auxbasis,
                                              c_os=c_os, c_ss=c_ss)
    return _records(response.mol, sites, response.density, quad_moments, response.residual,
                    zeta, response=response, cartesian=directions is None)


def modes(mf, hessian=None, *, atoms=None, mass=None, frozen=0, auxbasis=None,
          c_os=1., c_ss=1., quad_moments=None, probe='point'):
    """Project EFG slopes on mass-normalized vibrations with signed frequencies.

    A supplied Cartesian Hessian is in Eh/bohr². Otherwise a separate
    analytic MP2 Hessian is evaluated with the same options. Use amu for
    mass and cm^-1 for the returned frequencies. Modes include imaginary
    frequencies as negative values. The site records follow gradients.
    """
    from . import mp2_hessian, vibrations

    options = dict(frozen=frozen, auxbasis=auxbasis, c_os=c_os, c_ss=c_ss)
    if hessian is None:
        with mf.mol.with_rinv_zeta(0.):
            hessian = mp2_hessian.kernel(mf, **options)['hessian']
    h, mass, asymmetry = vibrations._inputs(mf.mol, hessian, mass)
    frequency, directions = vibrations._modes(mf.mol, h, mass)
    sites = gradients(mf, atoms, directions=directions, quad_moments=quad_moments,
                      probe=probe, **options)
    return dict(frequency=frequency, modes=directions, sites=sites, mass=mass,
                hessian=h, hessian_asymmetry=asymmetry)
