"""RHF DLPNO-MP2 nuclear and mixed derivatives in stable local spaces."""
import argparse
import numpy as np
from pyscf import scf

from benchmarks import dlpno_mp2_second as field
from benchmarks.triplet_grad import _polish
from electrolites import dlpno_field, mp2_polar, mp2_vcd
from electrolites.dlpno.reference_cpu import minimum_boys, stationary_boys

DISPLACEMENT = np.array([[.1, .3, .5], [-.4, .2, -.3], [.8, -.4, .2]])
FIELD = np.array([.21, .13, -.14])


def complete(fitted=False, backend='numpy'):
    mf = field.system(basis='sto-3g', fitted=fitted)
    d = field.solve(mf, field.FULL)
    z = dlpno_field.infrared(d, backend=backend)
    a = mp2_vcd.kernel(mf, frozen=1, auxbasis=field.AUX)
    b = mp2_polar.polarizability(mf, frozen=1, auxbasis=field.AUX)
    err = {k: float(np.max(abs(z[k]-a[k]))) for k in ('hessian', 'gradient', 'apt', 'dipole')}
    for k in ('frequency', 'ir_intensity'):
        err[k] = float(np.max(abs(z[k]-a['length'][k])))
    err['polarizability'] = float(np.max(abs(z['polarizability']-b['polarizability'])))
    print(fitted, backend, err, flush=True)
    return err


def local(mf, opts, initial=None):
    """Stay in one local minimum and track the ordering of the orbitals."""
    if initial is None:
        d = field.solve(mf, opts)
        y, _ = minimum_boys(mf.mol, d.orb.C_lmo)
    else:
        active = mf.mo_coeff[:, initial.orb.ncore:np.count_nonzero(mf.mo_occ)]
        mat = active.T @ mf.get_ovlp() @ initial.orb.C_lmo
        u, _, vt = np.linalg.svd(mat)
        y = stationary_boys(mf.mol, active @ (u @ vt))
    return field.solve(mf, dict(opts, c_lmo=y))


def displaced(case='truncated', backend='numpy', *, fitted=False, step=.0015, gradients=False):
    """A joint field and nuclear displacement, with every smooth step redone."""
    atom, opts = field.CASES[case]
    mf = field.system(atom, fitted=fitted)
    v = DISPLACEMENT
    if case == 'distant':
        v = np.vstack([v, [.2, .3, .4]])
    d = local(mf, opts)
    z = dlpno_field.nuclear_hessian(d, [v, 0*v], fields=[0*FIELD, FIELD], backend=backend)
    components = list(z.components)

    def energy(t, sign=1.):
        mol = mf.mol.copy().set_geom_(mf.mol.atom_coords()+t*v, unit='Bohr')
        m = scf.RHF(mol)
        if fitted:
            m = m.density_fit(auxbasis='weigend', only_dfj=fitted == 'J')
        if not gradients:
            h = m.get_hcore()+np.einsum('x,xij->ij', sign*t*FIELD, mol.intor('int1e_r', comp=3))
            m.get_hcore = lambda *args: h
        m.run(conv_tol=1.e-12)
        _polish(m)
        a = local(m, opts, d)
        if field.topology(d) != field.topology(a):
            raise ValueError(f'changed local branch at step {t}')
        if gradients:
            g = a.nuc_grad_method(level='mp2').kernel()
            return (g*v).sum()
        hf = m.e_tot - sign*t*mol.atom_charges() @ mol.atom_coords() @ FIELD
        return np.array([hf if k == 'reference' else a.e[k] for k in components])

    p, m, q, r = (energy(i*step) for i in (1, -1, 2, -2))
    first = (8*(p-m)-q+r)/(12*step)
    if gradients:
        diff = abs(first-z.total[0, 0])
        print(case, fitted, backend, 'gradient difference', diff, flush=True)
        return diff
    zero = np.array([mf.e_tot if k == 'reference' else d.e[k] for k in components])
    second = (16*(p+m)-30*zero-q-r)/(12*step**2)
    # Reverse the field independently. The difference of the two
    # directional curvatures is four times the mixed response.
    a, b, c, e = (energy(i*step, -1.) for i in (1, -1, 2, -2))
    mixed = (16*(p+m-a-b)-(q+r-c-e))/(48*step**2)
    diff = []
    for i, k in enumerate(components):
        e1 = abs(first[i]-z.gradients[k].sum())
        e2 = abs(second[i]-z.components[k].sum())
        cross = abs(mixed[i]-z.components[k][0, 1])
        print(case, fitted, backend, k, 'mixed', z.components[k][0, 1],
              'dE, d2E, mixed errors', e1, e2, cross, flush=True)
        diff.append((e1, e2, cross))
    return np.asarray(diff), z


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', default='numpy', choices=('numpy', 'cupy'))
    args = parser.parse_args()
    for fit in (False, 'J', True):
        complete(fit, args.backend)
    for name in field.CASES:
        displaced(name, args.backend)
    for fit in (False, 'J', True):
        displaced('truncated', args.backend, fitted=fit, gradients=True)
