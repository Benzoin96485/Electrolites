"""Change only the virtual localization start on a fixed DLPNO-CCSD wavefunction."""
import argparse
import json
from pathlib import Path

from benchmarks.hfld_led import two_fragment_input
from electrolites.dlpno import led
from electrolites.dlpno.ref_rhf import RefDLPNO


DATA = json.loads((Path(__file__).parent / 'data/led_orca7.json').read_text())
CASES = DATA['small_cutoffs']


def run(name, gpu=False):
    ref = CASES[name]
    mf, groups, opts = two_fragment_input(name, ref['input'])
    opts.update(fragments=groups, triples=None, F_CUT=1e-12, pno='tight',
                E_CONVERGENCE=1e-12, R_CONVERGENCE=1e-10, R_CONVERGENCE_MAX=1e-10)
    if gpu:
        from electrolites.dlpno_ccsd_t import DLPNO_CCSD_T
        driver = DLPNO_CCSD_T(mf, led=True, **opts)
        driver.kernel()
        s = driver.solver
    else:
        s = RefDLPNO(mf, **opts)
        s.kernel()
    with mf.mol.with_common_orig(mf.mol.atom_coords().mean(axis=0)):
        dipoles = mf.mol.intor_symmetric('int1e_r', comp=3)
    controls = {'original': ref}
    controls.update((k, v) for k, v in DATA['localization_controls'].items() if v['base'] == name)
    for start in ('boys', 'boys_scdm'):
        x = led._strong(s, dipoles, led_localizer=start)
        terms = dict(ccsd=float(s.e['ccsd']), strong_disp=float(x.dispersion.sum()),
                     strong_intra=x.intra.tolist(), ct=x.charge_transfer[[0, 1], [1, 0]].tolist())
        errors = {}
        for key, case in controls.items():
            errors[key] = {k: [a-b for a, b in zip(t, case[k])] if isinstance(t, list)
                           else t-case[k] for k, t in terms.items()}
        yield dict(system=name, gpu=gpu, localizer=start, terms=terms, errors=errors,
                   pno_counts=[int(x.shape[1]) for x in s.X])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('systems', nargs='*')
    args = parser.parse_args()
    for name in args.systems or CASES:
        if name not in CASES:
            parser.error(f'unknown case {name!r}')
        for row in run(name, args.gpu):
            print('RESULT', json.dumps(row), flush=True)
