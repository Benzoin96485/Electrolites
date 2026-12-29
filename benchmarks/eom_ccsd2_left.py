"""Compare both EOM-CCSD(2) eigenproblems on an A100 and a PySCF host."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from numpy.testing import assert_allclose
from pyscf import cc, df, gto, scf
from pyscf.cc import ccsd, dfccsd

from .eom_ccsd2 import PYSCF, orbital_basis
from electrolites import bt_eom, cvs
from electrolites.eom_ccsd2 import EOMCCSD2


def ee_ket(row, no, nv):
    """Convert a packed covector to spin-adapted singlet amplitudes."""
    i, a = np.arange(no)[:, None], np.arange(nv)
    x, y = ccsd.vector_to_amplitudes(row, no + nv, no)
    y = (2*y + y.swapaxes(2, 3))/6
    y[i, i, a, a] *= 2.
    return x/2, y


def host_left_ee(ref, eris):
    """PySCF Lambda update, corrected for nonstationarity at T_MP2."""
    action, _, z = bt_eom._left_cpu(ref, eris)
    no, nv = ref.t1.shape

    def apply(row):
        v = ccsd.amplitudes_to_vector(*ee_ket(row, no, nv))
        return cvs._singlet_dual(action(v[None]), no, nv)[0]

    return apply, z


def residual(action, rows, w):
    return max(np.linalg.norm(action(x) - a*x)/np.linalg.norm(x) for x, a in zip(rows, w))


def printed_ee(name, case, roots, shape):
    path = Path(__file__).with_name('data') / 'eom_ccsd2_left_orca7.json'
    table = json.loads(path.read_text()).get(name)
    if table is None:
        return
    no, nv = shape
    k = case['frozen']
    # Express the right ket at unit spin-adapted norm. The reciprocal
    # rescaling applies to the left ket after M^-1.
    right = roots.right
    scale = np.sqrt((right * cvs._singlet_dual(right, no, nv)).sum(axis=1))
    for side, rows, energy in [('RHS', right, roots.energies),
                               ('LHS', roots.left, roots.left_energies)]:
        ref = table[side]
        delta = max(abs(energy[i]-root['energy']) for i, root in enumerate(ref))
        errors = []
        for n, root in enumerate(ref):
            if side == 'LHS':
                x, y = ee_ket(rows[n]*scale[n], no, nv)
            else:
                x, y = ccsd.vector_to_amplitudes(rows[n]/scale[n], no+nv, no)
            # Independent SCF orbital and state phases.
            for i, a, val in root['singles']:
                errors.append(abs(abs(x[i-k, a-k-no])-abs(val)))
            for i, a, j, b, val in root['doubles']:
                errors.append(abs(abs(y[i-k, j-k, a-k-no, b-k-no])-abs(val)))
        print(name, side, 'ORCA EE energies', delta,
              'amplitudes', len(errors), 'max error', max(errors), flush=True)
        assert delta < 2e-6 and max(errors) < 5e-5


def run(name, case, fitted):
    mol = gto.M(atom=case['atom'], basis=orbital_basis(case), verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-11, conv_tol_grad=1e-9, max_cycle=150)
    frozen = case['frozen'] or None
    # cc-pVDZ-RI in the PySCF library does not cover Zn.
    aux = ('def2-tzvp-ri' if name == 'znh2' else 'cc-pvdz-ri') if fitted else None
    model = EOMCCSD2(mf, frozen=frozen, density_fit=fitted, auxbasis=aux)
    ref = (dfccsd.RCCSD if fitted else cc.CCSD)(mf, frozen=frozen)
    if fitted:
        ref.with_df = df.DF(mol, auxbasis=aux)
    eris = ref.ao2mo()
    ref.e_corr, ref.t1, ref.t2 = ref.init_amps(eris)
    ref.t1[:] = 0.
    assert_allclose(model.e_corr, ref.e_corr, atol=1e-8, rtol=0)
    label = f"{name}/{'DF' if fitted else 'exact'}"
    print(label, 'MP2 GPU-CPU', model.e_corr-ref.e_corr, 'aux', aux, flush=True)
    for sector, cls in PYSCF.items():
        ranks = [1, 2, 3]
        if sector == 'EA':
            ranks = {'hf': [1, 4, 5], 'water': [1, 2, 5]}.get(name, ranks)
        # Include satellites even when comparing a subset against ORCA.
        n = 5 if sector == 'EA' else 3
        t = perf_counter()
        roots = model.solve(sector, nroots=n, left=True)
        elapsed = perf_counter()-t
        w = roots.energies
        obj = cls(ref)
        h = obj.make_imds(eris)
        obj.conv_tol, obj.max_cycle = 1e-12, 150
        cpu_w, _ = obj.kernel(nroots=max(len(w), 10 if sector == 'EA' else 5), imds=h)
        assert np.all(obj.converged)
        r = residual(lambda x: obj.matvec(x, h), roots.right, w)
        if sector == 'EE':
            apply, z = host_left_ee(ref, eris)
            print(label, 'CCSD singles residual at MP2', z, flush=True)
            lerr = residual(apply, roots.left, w)
        else:
            lerr = residual(lambda x: obj.l_matvec(x, h), roots.left, w)
        err = dict(cpu_energy=np.max(abs(w-cpu_w[:len(w)])),
                   pair=np.max(abs(w-roots.left_energies)),
                   overlap=np.max(abs(roots.overlap-np.eye(len(w)))),
                   cpu_r=r, cpu_l=lerr, gpu_r=max(roots.right_residual),
                   gpu_l=max(roots.left_residual))
        if not fitted:
            err['orca'] = max(abs(w[np.array(ranks)-1] - case['energy'][sector]))
        print(label, sector, 'n', len(w), 'dim', obj.vector_size(),
              'groups', roots.groups, 'gpu_s', round(elapsed, 3),
              *(f'{k}={v:.5e}' for k, v in err.items()), flush=True)
        assert roots.converged.all()
        assert err['cpu_energy'] < 1e-7 and err['pair'] < 2e-8
        assert err['overlap'] < 1e-9
        assert max(r, lerr) < 1e-7 and max(err['gpu_r'], err['gpu_l']) < 1e-8
        if not fitted:
            assert err['orca'] < 2e-6
            if sector == 'EE':
                printed_ee(name, case, roots, ref.t1.shape)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names', nargs='*', help='defaults to hf and water')
    parser.add_argument('--integrals', choices=['exact', 'df', 'both'], default='both')
    args = parser.parse_args()
    path = Path(__file__).with_name('data') / 'eom_ccsd2_orca7.json'
    data = json.loads(path.read_text())
    for name in args.names or ('hf', 'water'):
        for fitted in ([False, True] if args.integrals == 'both' else [args.integrals == 'df']):
            run(name, data[name], fitted)
    print('all passed')
