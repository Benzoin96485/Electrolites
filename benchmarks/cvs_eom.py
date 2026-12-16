"""ORCA 7.0.0 CVS-IP controls with conventional CPU and GPU EOM-CCSD.

Run python -m benchmarks.cvs_eom [--gpu]. See docs/M3_CVS.md for the
input template and for the difference between the two UHF projectors.
"""
from pathlib import Path
import argparse
import json
import re

import numpy as np
from pyscf import cc, gto, scf
from pyscf.cc import eom_rccsd, eom_uccsd

from electrolites import cvs


DATA = Path(__file__).with_name('data') / 'cvs_ip_orca7.json'


def extract(folder):
    """Collect only the specified, normally terminated single-root jobs."""
    cases = {}
    for d in sorted(Path(folder).glob('*-IP*')):
        name, suffix, column = re.fullmatch(r'(.+)-IP(Alpha|Beta)?(\d+)', d.name).groups()
        inp = (d / 'calc.inp').read_text()
        out = (d / 'calc.out').read_text()
        assert 'ORCA TERMINATED NORMALLY' in out and 'DoCVS true' in inp
        charge, mult, xyz = re.search(r'\* xyz (-?\d+) (\d+)\n([^*]+)', inp).groups()
        (energy,) = re.findall(r'IROOT=\s+1:\s+([\d.]+) au', out)
        (weight,) = re.findall(r'Percentage singles character=\s+([\d.]+)', out)
        assert float(energy) > 0 and 0 <= float(weight) <= 100
        key = suffix.lower() if suffix else 'restricted'
        core = int(column)
        assert f'CoreOrb[0]={core},{core}' in inp
        if key != 'restricted':
            assert f'CoreOrb[1]={core},{core}' in inp
            assert 'Do' + key.capitalize() + ' true' in inp
        data = dict(charge=int(charge), spin=int(mult)-1, atom=xyz.strip())
        case = cases.setdefault(name, dict(**data, roots=[]))
        assert all(case[k] == v for k, v in data.items())
        case['roots'].append(dict(core=core, channel=key, eh=float(energy),
                                  singles_percent=float(weight)))
    if not cases:
        raise ValueError(f'no CVS-IP controls found under {folder}')
    return cases


def cpu_root(ip, h, p):
    """Dense principal submatrix of the unmodified PySCF right action."""
    matrix = np.column_stack([p.restrict(ip.matvec(p.expand(v), h))
                              for v in np.eye(p.size)])
    vals, vectors = np.linalg.eig(matrix)
    k = vals.real.argmin()
    assert abs(vals[k].imag) < 1e-9
    return vals[k].real, p.expand(vectors[:, k].real)


def run(name, case, gpu=False):
    mol = gto.M(atom=case['atom'], basis='cc-pvdz', charge=case['charge'],
                spin=case['spin'], verbose=0)
    mf = (scf.UHF if mol.spin else scf.RHF)(mol).run(conv_tol=1e-13)
    assert mf.converged
    if gpu:
        from gpu4pyscf.cc import ccsd_incore
        from electrolites.dfuccsd import DFUCCSD
        mc = (DFUCCSD if mol.spin else ccsd_incore.CCSD)(mf.to_gpu())
    else:
        mc = (cc.UCCSD if mol.spin else cc.CCSD)(mf)
    mc.conv_tol, mc.conv_tol_normt, mc.max_cycle = 1e-12, 1e-10, 160
    mc.kernel()
    assert mc.converged
    if not gpu:
        ip = (eom_uccsd if mol.spin else eom_rccsd).EOMIP(mc)
        h = ip.make_imds(mc.ao2mo())

    def root(core, spin):
        if gpu:
            r = cvs.solve(mc, core, spin=spin)
            assert r.converged.all()
            return r.energies[0], r.vectors[0]
        return cpu_root(ip, h, cvs.space(mc, core, spin=spin))

    for row in case['roots']:
        k = row['core']
        spin = row['channel'] if mol.spin else None
        both, rv = root(k, spin)
        if spin:
            # Restrict the core to the net removed spin. Keeping an
            # opposite-spin spectator core hole is a different projection.
            w, rv = root({spin: k}, spin)
            weight = 100 * np.sum(rv[:sum(mc.nocc)]**2)
            dw = weight - row['singles_percent']
        else:
            w, dw = both, None
        de = w - row['eh']
        print(name, k, row['channel'], 'energy', f'{w:.10f}', 'error', f'{de:.3e}',
              'both', f'{both:.10f}', 'singles_pp', dw, flush=True)
        if spin:
            assert abs(de) < (1e-5 if gpu else 2e-6)
            assert abs(dw) < .01
        else:
            assert abs(de) < 5e-5


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extract', help='directory of ORCA runs')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('names', nargs='*')
    args = parser.parse_args()
    if args.extract:
        print(json.dumps(extract(args.extract), indent=2))
    else:
        cases = json.loads(DATA.read_text())
        for label in args.names or cases:
            run(label, cases[label], args.gpu)
