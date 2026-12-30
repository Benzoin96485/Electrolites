"""Closed-shell DLPNO-CCSD-F12 C/D vs ORCA 7.0.0, in hartree.

    python -m benchmarks.dlpno_ccsd_f12 --gpu
    python -m benchmarks.dlpno_ccsd_f12 --water
"""
import argparse
import json

from benchmarks.dlpno_f12 import DATA, OFF, OCCUPATION, correct, reference, solve


def compare_ccsd(data, basis, gpu, water):
    print('case      TCutPNO     CCSD     B - XF     2V     doubles   singles    F12   '
          '(Eh, minus ORCA)   F12 energy')
    for name in ('h2o', 'h2o_2', 'ch3oh'):
        if name not in data['ccsd'] or (water and name != 'h2o'):
            continue
        mf = reference(data['cases'][name], basis)
        for cut in ('0', '1e-9', '1e-8', '1e-7', '1e-6'):
            s = solve(mf, 'ccsd', gpu, T_CUT_PNO=.5 * float(cut), T_CUT_PNO_MP2=0.,
                      LMP2_MODE='semicanonical', **OFF, **OCCUPATION)
            for approximation in 'CD':
                if cut not in data['ccsd'][name][approximation]:
                    continue
                e = data['ccsd'][name][approximation][cut]
                f12 = correct(s, approximation)
                b, v, c = f12.e_b - f12.e_xf, f12.e_2v, f12.e_coupling
                t1, t2 = f12.e_singles, f12.e_doubles
                d = (s.e['ccsd'] - e['ccsd'], b - e['b'], v - e['v'], c + t2 - e['vd'] + e['v'],
                     t1 - e['vt'] + e['vd'], f12.e_f12 - e['f12'])
                print(f'{name:6s} {approximation} {cut:>5s} ' + ' '.join(f'{x:9.1e}' for x in d)
                      + f'   {f12.e_f12:.9f}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--water', action='store_true')
    args = parser.parse_args()
    data = json.loads((DATA / 'dlpno_ccsd_f12_orca7.json').read_text())
    data['cases'] = json.loads((DATA / 'dlpno_f12_orca7.json').read_text())['cases']
    basis = json.loads((DATA / 'mp2_f12_orca7.json').read_text())['basis']['D']
    compare_ccsd(data, basis, args.gpu, args.water)
