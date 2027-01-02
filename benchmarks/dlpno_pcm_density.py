"""Orbital-unrelaxed dipole moments of DLPNO-CCSD in C-PCM against ORCA 7.0.0.

    python -m benchmarks.dlpno_pcm_density                # compare with stored values
    python -m benchmarks.dlpno_pcm_density --write DIR    # ORCA inputs, run calc.inp > calc.out
    python -m benchmarks.dlpno_pcm_density --read DIR     # store the ORCA dipoles

Settings, geometries and the reconstructed cavity are those of benchmarks.dlpno_pcm.
ORCA 7.0.0 has no relaxed density or analytic gradient for DLPNO-CCSD.
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from electrolites import dlpno_pcm, dlpno_pcm_grad
from . import dlpno_pcm as energies

PATH = Path(__file__).with_name('data')/'dlpno_pcm_density_orca7.json'


def cases():
    for key, text in energies.cases():
        if key.startswith(('h2o-', 'h2o2-')) and not key.endswith('vac'):
            yield key, (text.replace('DLPNO-CCSD(T1)', 'DLPNO-CCSD')
                        .replace('%mdci\n', '%mdci\n Density unrelaxed\n'))


def write(folder):
    for key, text in cases():
        d = folder/key
        d.mkdir(parents=True, exist_ok=True)
        (d/'calc.inp').write_text(text)


def read(folder):
    out = {}
    for key, text in cases():
        d = folder/key
        if (d/'calc.inp').read_text() != text:
            raise ValueError(f'{key}: input mismatch')
        log = (d/'calc.out').read_text()
        if ('ORCA TERMINATED NORMALLY' not in log or 'iterations have converged' not in log
                or not re.search(r'Program Version\s+7\.0\.0', log)):
            raise RuntimeError(f'{key}: needs a completed and converged ORCA 7.0.0 output')
        dipoles = re.findall(r'^Total Dipole Moment\s*:\s*(\S+)\s+(\S+)\s+(\S+)', log, re.M)
        out[key] = dict(scf=[float(x) for x in dipoles[0]], ccsd=[float(x) for x in dipoles[-1]],
                        densities=len(dipoles))
    return out


def compare():
    data = json.loads(PATH.read_text())
    print('Dipole moments (e bohr) of the component with the largest value, and the largest\n'
          'difference from ORCA over the components in 1e-6 e bohr.')
    for name in ('h2o', 'h2o2'):
        mf = energies.reference(name, True)
        for level in energies.LEVELS:
            c_lmo = None
            for scheme, number in energies.SCHEMES.items():
                opts = dict(E_CONVERGENCE=1e-11, R_CONVERGENCE=1e-10, MAXITER=150)
                opts.update(energies.FULL if level == 'full' else {})
                r = dlpno_pcm.kernel(mf, scheme, pno='tight', frozen_core=False, c_lmo=c_lmo,
                                     auxbasis='def2-svp-ri', **opts)
                c_lmo = r.solver.orb.C_lmo
                p = dlpno_pcm_grad.kernel(r)
                x = data[f'{name}-{level}-{number}']
                scf_mu = mf.dip_moment(unit='AU', verbose=0)
                mu, orca = p.dipole_unrelaxed, np.array(x['ccsd'])
                k = int(np.argmax(abs(mu)))
                print(f'{name:5s} {level:5s} {scheme:9s} this work {mu[k]:11.7f} ORCA {orca[k]:11.7f}'
                      f' | diff {1e6*abs(mu-orca).max():8.2f} SCF diff '
                      f'{1e6*abs(scf_mu-x["scf"]).max():6.2f} | relaxed {p.dipole[k]:11.7f}',
                      flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--write', type=Path)
    mode.add_argument('--read', type=Path)
    args = parser.parse_args()
    if args.write:
        write(args.write)
    elif args.read:
        PATH.write_text(json.dumps(read(args.read), indent=1)+'\n')
    else:
        compare()


if __name__ == '__main__':
    main()
