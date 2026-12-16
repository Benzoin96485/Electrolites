"""NH2 IP controls against conventional ORCA 7.0.0 (DoDyson).

Run with no arguments on GPU or with --exact on CPU. --extract DIR reads
the four ORCA runs described in docs/M3_UEOM_DYSON.md on CPU. It prints
the small reference fixture to stdout.
"""
import json
from pathlib import Path
import re
import sys

import numpy as np
from pyscf import cc, gto, scf
from pyscf.cc import eom_uccsd

DATA = Path(__file__).with_name('data') / 'ueom_dyson_orca7.json'


def molecule():
    return gto.M(atom='N 0 0 0; H .03 .8 .62; H 0 -.82 .59',
                 basis='cc-pvdz', spin=1, verbose=0)


def extract(root):
    from pyscf.tools import molden

    mol = molecule()
    ov = mol.intor_symmetric('int1e_ovlp')
    cases = {}
    for mode in ('all', 'frozen'):
        for s, name in enumerate(('Alpha', 'Beta')):
            key = f'nh2-{name}-{mode}'
            d = Path(root) / key
            log = (d / 'calc.out').read_text()
            assert 'ORCA TERMINATED NORMALLY' in log
            assert 'Making Dyson orbitals at second order' in log
            energies = re.findall(r'IROOT=\s+\d+:\s+([\d.]+) au', log)
            main = re.findall(r'^ *-?[\d.]+ +([0-9]+)[ab] -> x *$', log, re.M)
            assert len(energies) == len(main) == 3

            def coeff(stem):
                return molden.load(str(d / (stem + '.molden.input')), verbose=0)[2][s]

            mo = coeff('calc')
            dy = coeff('calc_IP' + name[0].lower() + '_Dyson')[:, :3]
            # Check the imported columns with the actual PySCF cc-pVDZ
            # metric. No dependence on Molden primitive normalization.
            assert np.max(abs(mo.T @ ov @ mo - np.eye(mol.nao))) < 5e-8
            raw = np.linalg.solve(mo, dy).T
            no = mol.nelec[s]
            assert np.max(abs(raw[:, no:])) < 1e-9
            cases[key] = dict(energy=list(map(float, energies)), main=list(map(int, main)),
                              occupied_ao=mo[:, :no].T.tolist(), raw_mo=raw[:, :no].round(11).tolist())
    return cases


def cosine(x, y, ov):
    xy = (x @ ov @ y.T).diagonal()
    return abs(xy) / np.sqrt((x @ ov @ x.T).diagonal() * (y @ ov @ y.T).diagonal())


def run(exact=False):
    cases = json.loads(DATA.read_text())
    mol = molecule()
    mf = scf.UHF(mol).run(conv_tol=1e-13)
    assert mf.converged
    ov = mf.get_ovlp()
    for mode, frozen in [('all', None), ('frozen', 1)]:
        if exact:
            mc = cc.UCCSD(mf, frozen=frozen)
        else:
            from electrolites.dfuccsd import DFUCCSD
            mc = DFUCCSD(mf.to_gpu(), frozen=frozen)
        mc.conv_tol, mc.conv_tol_normt, mc.max_cycle = 1e-12, 1e-10, 180
        mc.kernel()
        assert mc.converged
        ip = eom_uccsd.EOMIP(mc) if exact else mc.EOMIP()
        beta = np.zeros((3, ip.vector_size()))
        beta[np.arange(3), sum(mc.nocc)-np.arange(1, 4)] = 1
        for s, name in enumerate(('Alpha', 'Beta')):
            key = f'nh2-{name}-{mode}'
            ref = cases[key]
            # Include the weak third alpha line. Target the deeper beta
            # ionization directly with the three occupied beta orbitals.
            guess = list(beta) if s else None
            if exact:
                w, vecs = ip.kernel(3 if s else 8, guess=guess)
                assert np.all(ip.converged)
                r1 = np.stack([ip.vector_to_amplitudes(x)[0][s] for x in vecs])
                ix = np.flatnonzero(np.linalg.norm(r1, axis=1) > 1e-4)[:3]
                peak = np.argmax(abs(r1[ix]), axis=1) + (frozen or 0)
            else:
                d = mc.dyson_orbitals('IP', 3 if s else 6, guess=guess)
                w = d.energies
                ix = np.flatnonzero(abs(d.spin_residue[:, s]) > 1e-4)[:3]
                peak = np.argmax(abs(d.ground_mo[s][ix]), axis=1)
            assert len(ix) == 3 and np.array_equal(peak, ref['main'])
            de = abs(w[ix] - ref['energy'])
            print(key, 'energy errors (Eh)', de)
            assert max(de) < (1e-6 if exact else 1e-4)
            if exact:
                continue
            raw = np.array(ref['raw_mo'])
            occ = np.array(ref['occupied_ao'])
            assert np.max(abs(occ @ ov @ occ.T - np.eye(len(occ)))) < 5e-8
            assert np.array_equal(np.argmax(abs(raw), axis=1), peak - (frozen or 0))
            for side in ('charged', 'ground'):
                x = getattr(d, side + '_ao')[s][ix]
                score = cosine(x, raw @ occ, ov)
                print(side, 'raw overlaps', score)
                if not frozen:
                    assert min(score) > .998
                else:
                    # Record the raw mismatch. Moving the columns here is
                    # a diagnostic specific to this export, never a solver step.
                    assert max(score) < .002 and np.max(abs(raw[:, -1])) < 1e-9
                    aligned = cosine(x, raw[:, :-1] @ occ[1:], ov)
                    print(side, 'offset diagnostic', aligned)
                    assert min(aligned) > .998


if __name__ == '__main__':
    if '--extract' in sys.argv:
        print(json.dumps(extract(sys.argv[-1]), indent=2))
    else:
        run('--exact' in sys.argv)
