"""Check triplet ADC derivatives against displaced adcc triplet calculations.

python -m benchmarks.radc_triplet_grad water --all --frozen 1
"""
import argparse
import json

import numpy as np
from pyscf import gto, scf

from electrolites import radc_triplet, uadc_grad
from .adc_df import RI, ao_fit
from .radc_cvs import external_states
from .radc_triplet import ATOMS, reference, result


def external(mol, field, frozen, fit, roots, tighten, *, ncvs=0, all_active=False):
    mf = scf.RHF(mol)
    h = mf.get_hcore()+np.einsum('x,xpq->pq', field, mol.intor('int1e_r', comp=3))
    mf.get_hcore = lambda *args, **kw: h
    mf.run(conv_tol=1.e-13, conv_tol_grad=5.e-10, max_cycle=180)
    if not mf.converged:
        raise RuntimeError('RHF did not converge')
    if tighten:
        mf.diis = False
        # StreamObject.run forwards positional arguments to the SCF kernel.
        mf.run(mf.make_rdm1(), conv_tol=1.e-14, conv_tol_grad=3.e-13, max_cycle=180)
        if not mf.converged:
            raise RuntimeError('additional RHF iterations did not converge')
    shift = -(mol.atom_charges() @ mol.atom_coords()) @ field
    ad = external_states(mf, ncvs, roots, ao_fit(mol) if fit else None, triplet=True, frozen=frozen)
    mp = ad.ground_state
    # adcc's CVS MP2 energy includes the selected core. For the default
    # reference take its valence-only doubles and integrals explicitly.
    corr = (mp.energy_correction(2) if not ncvs or all_active else
            -.25*mp.reference_state.oovv.dot(mp.t2oo))
    td = np.array([[a.to_ndarray() for a in op.to_ao_basis()] for op in ad.transition_dm])
    return mf.e_tot+shift+corr+ad.excitation_energy, td


def check(name='water', basis='sto-3g', frozen=0, fit=False, index=0, roots=4,
          gpu=False, full=False, tighten=False, field_step=.0002, ncvs=0, all_active=False):
    mf = reference(name, basis)
    mol = mf.mol
    solver = radc_triplet.solve(mf, roots, frozen=frozen, auxbasis=RI if fit else None,
                                 gpu=gpu, tol_residual=1.e-10, ncvs=ncvs or None)
    ref = result(solver).transition[:, index]
    s = mf.get_ovlp()
    norm = np.einsum('sij,sij', ref, s @ ref @ s)**.5
    derivatives = uadc_grad.kernel(solver, index, reference='all-active' if all_active else 'solver')
    minimum = 1.
    count = 0

    def point(d, field):
        nonlocal minimum, count
        other = mol.set_geom_(mol.atom_coords()+d, unit='Bohr', inplace=False)
        energy, dm = external(other, field, frozen, fit, roots, tighten,
                              ncvs=ncvs, all_active=all_active)
        cross = gto.intor_cross('int1e_ovlp', mol, other)
        sn = other.intor_symmetric('int1e_ovlp')
        norms = np.einsum('nsij,nsij->n', dm, sn @ dm @ sn)**.5
        match = abs(np.einsum('sij,nsij->n', ref, cross @ dm @ cross.T))/(norm*norms)
        root = int(np.argmax(match))
        if not match[root] > .99:
            raise RuntimeError(f'poor transition match {match}')
        minimum = min(minimum, float(match[root]))
        count += 1
        return energy[root]

    errors = {}
    for label, exact, h in (('gradient', derivatives.gradient, .0004),
                            ('dipole', derivatives.dipole, field_step)):
        indices = range(exact.size) if full else [4 if label == 'gradient' else 2]
        differences = []
        for i in indices:
            axis = np.eye(exact.size)[i].reshape(exact.shape)

            def value(x):
                if label == 'gradient':
                    return point(x*axis, np.zeros(3))
                return point(0., -x*axis)
            a, b = [(value(u)-value(-u))/(2*u) for u in (h, h/2)]
            differences.append(np.array([a, b, (4*b-a)/3])-exact.flat[i])
        errors[label] = abs(np.array(differences)).max(axis=0).tolist()
    return dict(name=name, basis=basis, index=index, frozen=frozen, fit=fit, gpu=gpu,
                ncvs=ncvs, all_active=all_active,
                count=count, tighten=tighten, field_step=field_step,
                energy=float(derivatives.energy), overlap=minimum,
                gradient=derivatives.gradient.tolist(), dipole=derivatives.dipole.tolist(),
                residual=derivatives.root_residual, errors=errors)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name', choices=ATOMS)
    p.add_argument('--basis', default='sto-3g')
    p.add_argument('--frozen', type=int, default=0)
    p.add_argument('--ncvs', type=int, default=0)
    p.add_argument('--all-active', action='store_true')
    p.add_argument('--fit', action='store_true')
    p.add_argument('--index', type=int, default=0)
    p.add_argument('--roots', type=int, default=4)
    p.add_argument('--all', dest='full', action='store_true')
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--tighten', action='store_true')
    p.add_argument('--field-step', type=float, default=.0002)
    print(json.dumps(check(**vars(p.parse_args())), allow_nan=False))
