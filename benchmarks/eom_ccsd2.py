"""RHF EOM-CCSD(2) controls. Run python -m benchmarks.eom_ccsd2."""
import argparse
import json
from pathlib import Path
import re
from time import perf_counter

import numpy as np
from numpy.testing import assert_allclose
from pyscf import cc, gto, scf
from pyscf.cc import eom_rccsd

from electrolites.eom_ccsd2 import EOMCCSD2


PYSCF = {'IP': eom_rccsd.EOMIP, 'EA': eom_rccsd.EOMEA, 'EE': eom_rccsd.EOMEESinglet}


def extract(folder):
    cases = {}
    for d in sorted(Path(folder).glob('*-*')):
        name, kind = d.name.rsplit('-', 1)
        inp = (d/'calc.inp').read_text()
        out = (d/'control.out').read_text()
        if not (f'RHF {kind}-EOM-CCSD cc-pVDZ' in inp and 'CCSD2 true' in inp
                and 'NRoots 3' in inp):
            raise ValueError(f'{d.name} has different input settings')
        flags = ('Program Version 7.0.0', 'RHF CCSD(2)  is done',
                 'The EOM iterations have converged', 'ORCA TERMINATED NORMALLY')
        if not all(s in out for s in flags):
            raise ValueError(f'{d.name} lacks converged ORCA 7.0.0 results')
        atom = inp.split('* xyz 0 1')[1].split('*')[0].strip()
        fc = re.search(r'chemical core \((\d+) el\)', out)
        frozen = int(fc[1])//2 if fc else 0
        assert frozen or 'NO frozen core' in out
        mp2 = float(re.search(r'E\(MP2\)\s+\.\.\.\s+(-[\d.]+)', out)[1])
        row = cases.setdefault(name, dict(atom=atom, frozen=frozen, mp2=mp2, energy={}))
        assert row['atom'] == atom and row['frozen'] == frozen and abs(row['mp2']-mp2) < 1e-8
        if 'Mg ' in atom:
            # ORCA 7 and PySCF use different polarization exponents on Mg.
            # Read the ORCA value from PrintBasis before any energy comparison.
            basis = out.split('NewGTO Mg')[-1].split('end;')[0]
            match = re.search(r'\n D 1\s+1\s+([\d.]+)', basis)
            if match is None or 'NewGTO Mg' not in out:
                raise ValueError(f'{d.name} requires PrintBasis for Mg')
            exp = float(match[1])
            assert row.setdefault('mg_d_exponent', exp) == exp
        w = re.findall(r'^IROOT=\s+(\d+):\s+([-\d.]+) au', out, re.MULTILINE)
        if [k for k, _ in w[:3]] != ['1', '2', '3']:
            raise ValueError(f'incomplete roots for {d.name}')
        row['energy'][kind] = [float(e) for _, e in w[:3]]
    if not cases or not all(set(r['energy']) == set(PYSCF) for r in cases.values()):
        raise ValueError('each molecule requires converged IP, EA and EE controls')
    return cases


def orbital_basis(case):
    if 'mg_d_exponent' not in case:
        return 'cc-pvdz'
    shells = gto.basis.load('cc-pvdz', 'Mg')
    d, = [shell for shell in shells if shell[0] == 2]
    assert len(d) == 2 and d[1][1:] == [1.]
    return {'Mg': [s for s in shells if s[0] != 2] + [[2, [case['mg_d_exponent'], 1.]]],
            'H': 'cc-pvdz'}


def run(name, case, cpu_only=False):
    start = perf_counter()
    mol = gto.M(atom=case['atom'], basis=orbital_basis(case), verbose=0)
    # 1e-13 Eh is below the spacing of double precision total energies
    # for ZnH2. Check stationarity separately from the change in energy.
    mf = scf.RHF(mol).run(conv_tol=1e-11, conv_tol_grad=1e-9, max_cycle=150)
    if not mf.converged:
        raise RuntimeError(f'{name} RHF did not converge')
    frozen = case['frozen'] or None
    if not cpu_only:
        t = perf_counter()
        gpu = EOMCCSD2(mf, frozen=frozen)
        print(name, 'SCF_s', t-start, 'MP2_s', perf_counter()-t, 'MP2_ORCA_Eh',
              abs(gpu.e_corr-case['mp2']), flush=True)
    ref = cc.CCSD(mf, frozen=frozen)
    eris = ref.ao2mo()
    ref.e_corr, ref.t1, ref.t2 = ref.init_amps(eris)
    ref.t1[:] = 0.
    assert_allclose(ref.e_corr, case['mp2'], rtol=0, atol=2e-7)
    if not cpu_only:
        assert_allclose(gpu.e_corr, ref.e_corr, rtol=0, atol=1e-8)
        assert_allclose(gpu.e_corr, case['mp2'], rtol=0, atol=2e-7)
    for kind, cls in PYSCF.items():
        # The CPU control fixes the EA root assignment before the GPU run.
        # Two predominantly 2p1h states intervene for HF and water.
        ranks = [1, 2, 3]
        if kind == 'EA':
            ranks = {'hf': [1, 4, 5], 'water': [1, 2, 5]}.get(name, ranks)
        n = 10 if kind == 'EA' else 5
        obj = cls(ref)
        obj.conv_tol, obj.max_cycle = 1e-12, 150
        h = obj.make_imds(eris)
        w, vectors = obj.kernel(nroots=n, imds=h)
        assert np.all(obj.converged)
        if kind == 'EA' and ranks[-1] > 3:
            nv = ref.nmo - ref.nocc
            unseen = sorted(set(range(1, ranks[-1])) - set(ranks))
            weights = [np.linalg.norm(vectors[i-1][:nv])**2 for i in unseen]
            print(name, 'intervening EA roots', unseen, '1p weights', np.array(weights))
            assert max(weights) < 1e-4
        if cpu_only:
            error = max(abs(w[np.array(ranks)-1] - case['energy'][kind]))
            print(name, kind, 'roots', n, 'ORCA', error, 'ranks', ranks, flush=True)
            assert error < 2e-6
            continue
        t = perf_counter()
        roots = gpu.solve(kind, nroots=n)
        elapsed = perf_counter() - t
        assert roots.converged.all(), (name, kind, roots.converged)
        e = roots.energies
        assert e.shape == (n,) and roots.vectors.shape == (n, obj.vector_size())
        assert np.all(np.linalg.norm(roots.vectors, axis=1) > 1e-8)
        residual = max(np.linalg.norm(obj.matvec(x, h) - wi*x)
                       / np.linalg.norm(x)
                       for wi, x in zip(e, roots.vectors))
        delta = e[np.array(ranks)-1] - case['energy'][kind]
        print(name, kind, 'roots', n, 'residual', residual, 'CPU', max(abs(w-e)),
              'ORCA', max(abs(delta)), 'ranks', ranks, 'GPU_s', elapsed, flush=True)
        assert residual < 2e-6
        assert_allclose(e, w, atol=1e-7, rtol=0)
        assert max(abs(delta)) < 2e-6


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extract', type=Path)
    parser.add_argument('--cpu', action='store_true', help='run the PySCF control alone')
    parser.add_argument('names', nargs='*')
    args = parser.parse_args()
    if args.extract:
        print(json.dumps(extract(args.extract), indent=2))
    else:
        path = Path(__file__).with_name('data') / 'eom_ccsd2_orca7.json'
        data = json.loads(path.read_text())
        for label in args.names or data:
            run(label, data[label], args.cpu)
        print('all passed')
