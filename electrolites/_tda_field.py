"""Fourth-order field derivative of analytic mixed and electric TDA curvatures."""
from copy import copy

import numpy as np

from . import _raman, tda_hessian
from ._ic_subspace import _singles
from ._population import array_module
from .soc_td import _action_ab


def _private(td):
    """Keep charge caches, checkpoints, grids and changes of root private."""
    other = td.copy()
    other.chkfile = None
    other.xy = None
    # The guarded point-potential TD copy already isolates the SCF and
    # both PCM drivers and preserves their internal identity checks.
    if other._scf is td._scf:
        from .td_point_potential import _copy_grids
        other._scf = td._scf.copy()
        _copy_grids(other._scf)
        for obj in (other._scf, other):
            pcm = getattr(obj, 'with_solvent', None)
            if pcm is not None:
                obj.with_solvent = copy(pcm)
                obj.with_solvent._intermediates = pcm._intermediates.copy()
    other._scf.chkfile = None
    other._scf.scf_summary = {}
    return other


def _biased(td, state, h, s):
    """SCF at fixed nuclei and a dense TDA solve with determinant overlaps."""
    xp = array_module(h)
    other = _private(td)
    mf = other._scf
    mf.get_hcore = lambda *args: h
    no = mf.mol.nelectron//2
    # A full Fock rebuild and residual DIIS suffice for these small fields.
    # Begin each sign and step from the *same* unperturbed occupied space.
    residual = _raman._polish(mf, xp, h, s, 2.e-12)
    dm = mf.make_rdm1()
    mf.e_tot = mf.energy_tot(dm=dm, h1e=h, vhf=mf.get_veff(mf.mol, dm))
    c = mf.mo_coeff
    st = c.T @ s @ td._scf.mo_coeff
    project = _singles(st, no, td.singlet)
    x0 = xp.asarray(td.xy[state-1][0])
    target = project(x0).ravel()/np.sqrt(2.)
    action = tda_hessian._bounded_response(mf, other.gen_vind()[0])
    a, _ = _action_ab(action, target.size, True, xp)
    if not xp.allclose(a, a.T, rtol=0., atol=1.e-8):
        raise ValueError('a real symmetric TDA operator is required')
    e, u = xp.linalg.eigh(.5*(a+a.T))
    matches = xp.abs(target @ u)
    index = int(matches.argmax())
    overlap = float(matches[index])
    if not .98 <= overlap <= 1.+1.e-7:
        raise ValueError(f'field TDA state overlap {overlap:.6g}, reduce step and check the root')
    other.nstates = 1
    other.e = e[index:index+1]
    other.xy = [(u[:, index].reshape(x0.shape)/np.sqrt(2.), 0)]
    other.converged = np.array([True])
    return other, index, overlap, residual


def _core_derivative(mol, bias, origin):
    """Explicit nuclear derivative of bias dot (r-origin)."""
    xp = array_module(bias)
    with mol.with_common_orig(origin):
        rp = xp.asarray(mol.intor('int1e_irp', comp=9)).reshape(3, 3, mol.nao, mol.nao)
    ket = -xp.einsum('f,fxij->xij', bias, rp)
    core = xp.zeros((3*mol.natm, mol.nao, mol.nao))
    for a, (i, j) in enumerate(mol.aoslice_by_atom()[:, 2:]):
        core[3*a:3*a+3, :, i:j] = ket[:, :, i:j]
    return core+core.swapaxes(1, 2)


def response(td, state, origin, nuclear, step, **opts):
    """Electric derivative of analytic alpha and (optionally) atomic polar tensors."""
    from .tda_response import _electronic_derivative
    mf = td._scf
    mol = mf.mol
    xp = array_module(mf.mo_coeff)
    if mol.symmetry:
        raise NotImplementedError('disable spatial symmetry before applying electric fields')
    with mol.with_common_orig(origin):
        fields = xp.asarray(mol.intor_symmetric('int1e_r', comp=3))

    def derivative(mol, dm):
        return _electronic_derivative(mol, dm, origin)

    args = dict(fields=fields, field_derivative=derivative if nuclear else None, **opts)
    result = tda_hessian._second(td, state, **args)
    no = mol.nelectron//2
    if not (xp.all(mf.mo_occ[:no] == 2) and xp.all(mf.mo_occ[no:] == 0)):
        raise ValueError('use ordered, doubly occupied orbitals before applying fields')
    nuclei = mol.atom_charges()
    if nuclear:
        alpha = -result.pop('field_hessian')
        electric = result.pop('field_gradient')
        apt = nuclei[:, None, None]*np.eye(3)-result.pop('mixed_hessian').reshape(-1, 3, 3)
        result.update(dipole_derivative=apt)
    else:
        alpha = -result.pop('hessian')
        electric = result.pop('gradient')
    result.update(dipole=nuclei @ (mol.atom_coords()-origin)-electric, origin=origin,
                  dipole_dipole=alpha, method='finite_field', step=step)

    h0, s = mf.get_hcore(), mf.get_ovlp()
    for key in ('separation', 'cpscf_residual', 'cptda_residual'):
        result['field_'+key] = result[key]
    data = []

    def solve(bias):
        h = h0+xp.einsum('f,fij->ij', bias, fields)
        other, index, overlap, residual = _biased(td, state, h, s)
        if index+1 != result['root_number']:
            raise ValueError('TDA level crossing inside the field stencil, reduce step')
        core = (lambda m: _core_derivative(m, bias, origin)) if nuclear else None
        r = tda_hessian._second(other, 1, bias_derivative=core, **args)
        data.append((overlap, residual))
        result['field_separation'] = min(result['field_separation'], r['separation'])
        for key in ('cpscf_residual', 'cptda_residual', 'workspace_mb'):
            name = 'field_'+key if key != 'workspace_mb' else key
            result[name] = max(result[name], r[key])
        if not nuclear:
            return -r['hessian']
        return -np.vstack((r['field_hessian'], r['mixed_hessian']))

    def central(h):
        return np.stack([(solve(h*d)-solve(-h*d))/(2*h) for d in xp.eye(3)], axis=-1)

    a, b = central(step), central(.5*step)
    if xp is not np:
        result['host_terms'].append('field_scf_diis')
    extrapolated = (4*b-a)/3.
    result.update(field_solves=len(data), minimum_overlap=min(t[0] for t in data),
                  scf_residual=max(t[1] for t in data),
                  hyperpolarizability=extrapolated[:3], beta_correction=float(abs(b[:3]-a[:3]).max()/3))
    if nuclear:
        result.update(derivative=extrapolated[3:].reshape(-1, 3, 3, 3),
                      derivative_correction=float(abs(b[3:]-a[3:]).max()/3))
    return result
