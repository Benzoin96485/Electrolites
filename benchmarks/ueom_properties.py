"""Compare open-shell EOM-EE spectra with ORCA 7 AUTOCI.

The conventional reference uses PySCF on CPU and a transpose derived
from the standard affine Lambda update. See docs/M3_UEOM_PROPERTIES.md.
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf import cc, df, gto, lib, scf
from pyscf.cc import eom_uccsd, uccsd_lambda, uccsd_rdm
from pyscf.data.nist import HARTREE2EV

from electrolites.ueom_dyson import _pair
from electrolites.ueom_properties import _densities


def cpu_spectrum(mc, n):
    """CPU problem. Undo the Jacobi update to obtain A.T."""
    eris = mc.ao2mo()
    mc.solve_lambda(eris=eris)
    assert mc.converged_lambda
    obj = eom_uccsd.EOMEESpinKeep(mc)
    h = obj.make_imds(eris)
    diagonal = obj.get_diag(h)[0]
    imds = uccsd_lambda.make_intermediates(mc, mc.t1, mc.t2, eris)
    a, b = [e[:o, None] - e[None, o:] for e, o in zip(eris.mo_energy, mc.nocc)]
    denom = mc.amplitudes_to_vector((a, b), tuple(
        lib.direct_sum('ia+jb->ijab', x, y) for x, y in ((a, a), (a, b), (b, b))))

    def jacobi(v):
        y = uccsd_lambda.update_lambda(mc, mc.t1, mc.t2, *mc.vector_to_amplitudes(v),
                                       eris, imds)
        return mc.amplitudes_to_vector(*y)

    offset = jacobi(np.zeros_like(denom))

    def solve(guess, op):
        conv, w, vec = lib.davidson_nosym1(
            lambda xs: [op(x) for x in xs], guess, diagonal, nroots=n,
            tol=1e-11, tol_residual=3e-8, lindep=1e-22, max_cycle=150, max_space=48, verbose=0)
        assert np.all(conv), (conv, w)
        return np.asarray(w), np.asarray(vec)

    x0 = obj.get_init_guess(n+4, False, diagonal)
    er, right = solve(x0, lambda x: obj.matvec(x, h))
    el, left = solve(list(right), lambda x: denom*(jacobi(x) - offset - x))
    left = _pair(er, right, el, left)
    lam = mc.amplitudes_to_vector(mc.l1, mc.l2)

    def gamma(*args):
        blocks = uccsd_rdm._gamma1_intermediates(mc, *args)
        return [np.block([[oo, ov], [vo, vv]]) for oo, ov, vo, vv in zip(*blocks)]

    mol = mc.mol
    q = mol.atom_charges()
    with mol.with_common_orig(q @ mol.atom_coords()/q.sum()):
        dip = mol.intor_symmetric('int1e_r', comp=3)
    mu = [c.T @ dip @ c for c in mc.mo_coeff]

    def moment(ds):
        return sum(np.einsum('xpq,qp->x', x, d) for x, d in zip(mu, ds))

    f = []
    for w, r, lvec in zip(er, right, left):
        g, k = _densities(mc.t1, mc.t2, mc.l1, mc.l2, *mc.vector_to_amplitudes(r),
                          *mc.vector_to_amplitudes(lvec), -lam @ r, gamma, np.einsum)
        f.append(2*w/3 * (moment(g) @ moment(k)))
    return er * HARTREE2EV, np.asarray(f)


def spectrum(case, n, gpu=False, auxbasis=None):
    mol = gto.M(**case, basis='cc-pvdz', verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1e-13)
    assert mf.converged
    if gpu:
        from electrolites.dfuccsd import DFUCCSD
        mc = DFUCCSD(mf.to_gpu(), auxbasis=auxbasis)
    elif auxbasis is not None:
        from pyscf.cc import dfuccsd
        mc = dfuccsd.UCCSD(mf)
        mc.with_df = df.DF(mol, auxbasis=auxbasis)
    else:
        mc = cc.UCCSD(mf)
    mc.conv_tol, mc.conv_tol_normt, mc.max_cycle = 1e-12, 1e-10, 160
    mc.kernel()
    assert mc.converged
    if gpu:
        p = mc.eomee_properties(n)
        return p['e'] * HARTREE2EV, p['f']
    return cpu_spectrum(mc, n)


def extract(folder):
    """Read complete length-gauge, left-right spectra from AUTOCI runs."""
    data = {}
    for path in sorted(Path(folder).glob('*/calc.inp')):
        label = path.parent.name
        inp = path.read_text()
        out = path.with_name('control.out').read_text()
        flags = ('UHF cc-pVDZ AUTOCI-EOM-CCSD', 'NoFrozenCore', 'DoUV true')
        if not all(s in inp for s in flags):
            raise ValueError(f'{label} has different input settings')
        flags = ('ORCA TERMINATED NORMALLY', 'Program Version 7.0.0',
                 'EOM-CCSD converged', 'EOM-CCSD LHS converged')
        if not all(s in out for s in flags):
            raise ValueError(f'{label} has no converged pair of spectra')
        n = int(re.search(r'NRoots\s*=\s*(\d+)', inp)[1])
        charge, mult, xyz = re.search(r'\* xyz (-?\d+) (\d+)\n([^*]+)', inp).groups()
        # The preceding two spectra square a single transition direction.
        section = out.split('SPECTRUM FOR LEFT-RIGHT TRANSITION MOMENTS')[1]
        table = section.split('fosc(D2)', 1)[1].split('\n----', 1)[1]
        rows = [line.split() for line in table.splitlines() if '->' in line][:n]
        if len(rows) != n or {int(r[2].split('-')[0]) for r in rows} != set(range(1, n+1)):
            raise ValueError(f'{label} has an incomplete spectrum')
        values = np.array([(float(r[3]), float(r[6])) for r in rows])
        if not np.isfinite(values).all() or np.any(values[:, 0] <= 0):
            raise ValueError(f'{label} has invalid excitation energies or moments')
        data[label] = dict(atom=xyz.strip(), charge=int(charge), spin=int(mult)-1,
                           guess='ORBEDIFF' if 'ORBEDIFF' in inp else 'CIS',
                           energy_ev=values[:, 0].tolist(), f=values[:, 1].tolist())
    if not data:
        raise ValueError('no AUTOCI examples found')
    return data


def differences(case, energies, f):
    """Compare sorted energies and invariant sums over degenerate groups."""
    e0 = np.asarray(case['energy_ev'])
    order = np.argsort(energies)
    e, f = np.asarray(energies)[order], np.asarray(f)[order]
    if e.shape != e0.shape or f.shape != e.shape:
        raise ValueError('compare complete root sets')
    starts = np.r_[0, 1+np.flatnonzero(np.diff(e0) > 1e-5)]
    dfosc = np.add.reduceat(f - case['f'], starts)
    return abs(e-e0).max(), abs(dfosc).max()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extract', type=Path, help='folder with one subdirectory per case')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--auxbasis', help='use this fit on CPU or GPU')
    parser.add_argument('names', nargs='*')
    args = parser.parse_args()
    if args.extract:
        print(json.dumps(extract(args.extract), indent=2))
        return
    records = Path(__file__).with_name('data') / 'ueom_autoci_orca7.json'
    data = json.loads(records.read_text())
    for name in args.names or data:
        case = data[name]
        geometry = {k: case[k] for k in ('atom', 'charge', 'spin')}
        e, f = spectrum(geometry, len(case['f']), args.gpu, args.auxbasis)
        de, dfosc = differences(case, e, f)
        print(name, len(f), 'dE_eV', f'{de:.5e}', 'df', f'{dfosc:.5e}', flush=True)
        if not args.gpu and args.auxbasis is None:
            assert de < 5e-6 and dfosc < 5e-7
        elif args.auxbasis is None:
            assert de < .02 and dfosc < .001
        elif args.auxbasis.lower() == 'cc-pv5z-ri':
            assert de < .001 and dfosc < 5e-5


if __name__ == '__main__':
    main()
