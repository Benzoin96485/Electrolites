"""Reproduce hyperfine EPR controls, including native isotope and HFC switches.

See docs/M3_ANISO_HYPERFINE_EPR.md for the data sources and approximations.
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from scipy.optimize import brentq

from electrolites import aniso_cw_epr as cw, aniso_hyperfine_epr as hf

DATA = Path(__file__).with_name('data')/'aniso_hyperfine_epr_orca7.json'
CASES = ('h', 'h2', 'h2_fixed', 'nh', 'nh_off', 'nh_n', 'nh_nucorb', 'nhrot', 'nh_tol', 'nh_rot',
         'nh-base', 'nh-iso', 'nh-labels', 'nh-reversed', 'nh-spin', 'nh-pref', 'nh-manual',
         'nh-qqq', 'nh-quad-zero', 'nh2', 'nh2_off', 'nh2_n', 'nh2_nucorb',
         'nh2-base', 'nh2-iso', 'nh2-labels', 'nh2-manual',
         'nh-only', 'nh2-only', 'nh_nucorb-only', 'nh2_nucorb-only')
GN = {1: 5.58569468, 2: .8574382, 14: .403761, 15: -.56637768}
SPIN = {1: .5, 2: 1., 14: 1., 15: .5}
Z = [0., 0., 1.]
DIRECTIONS = (Z, [1., 0., 0.], [1., -2., 3.])
FIELDS = (.07, .34, 2.3, 3.6)


def _matrices(text, key):
    return [[list(map(float, x.split()[1:])) for x in block.splitlines()[3:6]]
            for block in text.split('&'+key+' ')[1:]]


def _numbers(text, key):
    return [float(x.split(']')[1].split()[0]) for x in text.split('&'+key+' ')[1:]]


def _record(d):
    text = (d/'calc.out').read_text()
    status = int((d/'calc.status').read_text())
    if (status or 'ORCA TERMINATED NORMALLY' not in text or 'Program Version 7.0.0 ' not in text
            or 'SCF CONVERGED AFTER' not in text):
        raise ValueError(f'unexpected termination in {d.name}')
    prop = (d/'calc.property.txt').read_text()
    a = prop.split('$SCF_A_Tensor')[1].split('$End')[0]
    xyz = (d/'calc.inp').read_text()
    row = dict(input=xyz, status=status, spin=(int(re.search(r'\* xyz 0 (\d+)', xyz)[1])-1)/2)
    row.update(isotope=_numbers(a, 'Isotope'), I=_numbers(a, 'I'), prefactor=_numbers(a, 'PFAC'),
               A=_matrices(a, 'ARaw'), aiso=_numbers(a, 'AIso'))
    header = re.findall(r'Nucleus\s+\d+[NH] : A\s+: Isotope=\s*(\d+) I=\s*(\S+) P=\s*(\S+)', text)
    np.testing.assert_allclose(np.array(header, float).T, [row['isotope'], row['I'], row['prefactor']],
                               atol=5.1e-5, rtol=0.)
    row['orb'] = [s == 'YES' for s in re.findall(r'HFC:.*?orb=\s*(YES|NO)', text)]
    row['count'] = int(re.search(r'Number of nuclei to compute A\(orb\)\s*:\s*(\d+)', text)[1])
    if row['count']:
        row['method'] = re.search(r'Treatment of Aorb term\s*:\s*(\w+)', text)[1]
        for key in ('ORB', 'DIA'):
            row[key] = [float(line.split('A(PC) =')[1]) for line in text.splitlines()
                        if line.strip().startswith('A('+key+') ')]
            if len(row[key]) != row['count']:
                raise ValueError('incomplete orbital decomposition')
    if '$SCF_EFG_Tensor' in prop:
        q = prop.split('$SCF_EFG_Tensor')[1].split('$End')[0]
        freq = iter(re.findall(r'e\*\*2qQ\s*=\s*(\S+) MHz', text))
        eta = iter(re.findall(r'\beta\s*=\s*(\S+)', text))
        row['efg'] = []
        values = [_numbers(q, x) for x in ('NUC', 'Isotope', 'I', 'QFAC')]
        for i, iso, spin, moment, v in zip(*values, _matrices(q, 'V'), strict=True):
            record = dict(i=int(i), isotope=int(iso), I=spin, q=moment, V=v)
            if spin >= 1:
                record.update(cq=float(next(freq)), eta=float(next(eta)))
            row['efg'].append(record)
        if next(freq, None) or next(eta, None):
            raise ValueError('unexpected quadrupole lines')
    for key, propkey in [('g', 'g_matrix'), ('d', 'd_raw')]:
        if arrays := _matrices(prop, propkey):
            row[key], = arrays
    if 'd' in row:
        line = text.split('POPLE LINEAR EQUATION SOLVER')[-1].split('Solution vectors')[0]
        row['soc_iteration'] = int(re.findall(r'ITERATION\s+(\d+):', line)[-1])
        row['soc_converged_marker'] = 'THE CP-SCF HAS CONVERGED' in text
        if row['soc_iteration'] == 127:
            row['soc_last'] = float(line.splitlines()[-1].split()[-1])
    return row


def prepare(root):
    for name, row in json.loads(DATA.read_text()).items():
        d = root/'native'/name
        d.mkdir(parents=True)
        (d/'calc.inp').write_text(row['input'])


def _max(x):
    return np.abs(x).max()


def native(rows):
    """Tests of the A and EFG records independent of the spin diagonalization."""
    for name, row in rows.items():
        a = np.array(row['A'])
        result = dict(trace=_max(a.trace(axis1=1, axis2=2)/3-row['aiso']))
        if 'efg' in row:
            for record in row['efg']:
                if record['I'] < 1:
                    continue
                v, r = np.linalg.eigh(record['V'])
                r = r[:, np.argsort(abs(v))]
                raw = hf.quadrupole_from_efg(record['I'], record['V'], record['q'])
                pas = hf.quadrupole(record['I'], record['cq'], record['eta'], axes=r)
                result['Q'] = max(result.get('Q', 0.), _max(raw-pas))
        if name in ('nh', 'nh2'):
            off, switched, reverse = (rows[name+'_'+x] for x in ('off', 'n', 'nucorb'))
            only = np.array(rows[name+'-only']['A'])
            result.update(only_orbital=_max(a-off['A']-only),
                          reverse_only=_max(only-rows[name+'_nucorb-only']['A']),
                          soc0_vs_nucorb=_max(a-reverse['A']), off=_max(a-off['A']),
                          isotope_label=_max(a-rows[name+'-labels']['A']),
                          N_only=_max(np.array(switched['A'])-[a[0], *off['A'][1:]]),
                          orbital_sum=_max(np.array(row['aiso'])-off['aiso']-row['ORB']-row['DIA']))
        if name in ('nh-manual', 'nh2-manual', 'h2_fixed'):
            base = rows['h' if name == 'h2_fixed' else name.split('-')[0]+'-iso']
            scale = np.array(row['prefactor'])/base['prefactor']
            result['rescaled'] = _max(a-scale[:, None, None]*base['A'])
        yield name, result


def system(row):
    """Use only records whose nuclear data agree with the named H and N isotopes."""
    if not row.get('soc_converged_marker', True):
        raise ValueError('missing SOC convergence marker')
    q = {}
    for rec in row.get('efg', []):
        k = rec['i']
        if row['isotope'][k] != rec['isotope'] or row['I'][k] != rec['I']:
            raise ValueError('different isotopes for A and EFG')
        if rec['I'] >= 1:
            q[k] = hf.quadrupole_from_efg(rec['I'], rec['V'], rec['q'])
    nuclei = []
    for k, mass in enumerate(row['isotope']):
        ratio = row['prefactor'][k]/533.55139537259129
        if row['I'][k] != SPIN[mass] or abs(ratio-GN[mass]/GN[1]) > 1.e-7:
            raise ValueError('inconsistent nuclear spin or prefactor')
        nuclei.append(hf.Nucleus(SPIN[mass], GN[mass], row['A'][k], q.get(k)))
    if 'g' not in row:
        raise ValueError('no g matrix was requested')
    return hf.from_tensors(row['spin'], nuclei, g=row['g'], d_cm=row.get('d'))


def _gaps(system):
    return np.hstack([cw.lines(system.model, field, 20., orientation=direction).frequency_ghz
                      for direction in DIRECTIONS for field in FIELDS])


def scf(rows):
    """Actual unrestricted SCF response on the same inputs, evaluated independently."""
    from pyscf import gto, scf
    from benchmarks.epr_response import screened_gauge
    from electrolites import efg_hfc, epr_response as epr

    for name in ('nh', 'nh2', 'nh_rot', 'nh-manual', 'nh2-manual'):
        row = rows[name]
        xyz = row['input'].split('* xyz ')[1].split('*')[0].splitlines()
        mol = gto.M(atom='\n'.join(xyz[1:]), basis='def2-svp', spin=round(2*row['spin']),
                    unit='bohr', verbose=0)
        mf = scf.UHF(mol).run(conv_tol=1.e-12, conv_tol_grad=1.e-8)
        if not mf.converged:
            raise ValueError('reference SCF did not converge')
        g = epr.g_tensor(mf, origin=(0., 0., 0.))
        adjust = 1.e-6*(screened_gauge(mf, g.origin)-g.contributions['gauge_2e'])
        result = dict(g=_max(g.g-row['g']), g_screened=_max(g.g+adjust-row['g']))
        ours = dict(row, g=g.g)
        if 'd' in row:
            ours['d'] = epr.zfs(mf, spin_spin='direct').tensor_cm
            result['d'] = _max(ours['d']-row['d']+np.eye(3)*np.trace(row['d'])/3)
        factors = {k: GN[m] for k, m in enumerate(row['isotope'])}
        first = np.array([r['A'] for r in efg_hfc.hfc(mf, g_factors=factors)])
        ours['A'] = (first+epr.hyperfine_soc(mf, g_factors=factors).A
                     + epr.hyperfine_gauge(mf, g_factors=factors).A)
        result['A'] = _max(ours['A']-row['A'])
        result['A_transposed'] = _max(ours['A'].swapaxes(1, 2)-row['A'])
        efg = efg_hfc.efg(mf)
        ours['efg'] = [dict(v, V=efg[v['i']]['V']) for v in row['efg']]
        result['V'] = max(_max(rec['V']-v['V']) for rec, v in zip(ours['efg'], row['efg']))
        expected = _gaps(system(row))
        result['count'] = expected.size
        result['gap_MHz'] = 1000*_max(_gaps(system(ours))-expected)
        result['screened_MHz'] = 1000*_max(_gaps(system(dict(ours, g=g.g+adjust)))-expected)
        yield name, result


def hydrogen():
    """Stoll et al., JMR 2010, X band at 292 K, Fig. 2."""
    s = hf.from_tensors(.5, [hf.Nucleus(.5, GN[1], 1413.7)], g=2.00294)

    def resonances(b):
        return cw.lines(s.model, b, 292., orientation=Z)

    strong = np.where(resonances(.34).strength_mu_b2 > .5)[0]
    return np.sort([brentq(lambda b: resonances(b).frequency_ghz[k]-9.4801, .3, .4)
                    for k in strong])


# Observed frequencies in Hz, arXiv:2107.01453, supplement, Table I.
NV_HZ = np.array([
    [5097548.2, 4787536.2, 7268654.8, 2624453.8, 2937641.1, 6958621.7],
    [5097539.5, 4787516.5, 7268649.0, 2624464.4, 2937640.7, 6958622.2],
    [5097546.6, 4787514.0, 7268659.1, 2624454.4, 2937655.9, 6958630.9],
    [5097548.2, 4787509.1, 7268660.4, 2624458.1, 2937645.0, 6958638.1],
    [5097543.9, 4787498.7, 7268665.4, 2624449.3, 2937639.1, 6958633.1],
    [5098570.9, 4786620.5, 7269770.0, 2623505.9, 2938655.6, 6957812.8],
    [5097675.4, 4787466.4, 7268776.6, 2624430.5, 2937799.0, 6958568.8],
])


def nv_center(transverse=True):
    """Table III, center 2 parameters held fixed for all seven centers."""
    ge = 28.033/cw.MUB_GHZ
    gn = ge/hf.MU_N_OVER_MU_B/9114.05
    a_perp = -2.6315 if transverse else 0.
    nucleus = hf.Nucleus(1., gn, [a_perp, a_perp, -2.1646861], hf.quadrupole(1., -4.9457530*4/3))
    return hf.from_tensors(1., [nucleus], g=ge, d_cm=[0., 0., 2870./hf.MHZ_PER_CM])


def nv_frequencies(s, b):
    """Transverse nuclear lines ordered by (mS,mI) as in Table I."""
    sticks = cw.lines(s.model, b, 293., orientation=Z, drive=s.nuclear[0])
    allowed = (sticks.frequency_ghz < .01) & (sticks.strength_mu_b2 > 1.e-12)
    np.testing.assert_array_equal(sticks.initial[allowed], [0, 1, 3, 4, 6, 7])
    np.testing.assert_array_equal(sticks.final[allowed], [2, 2, 5, 5, 8, 8])
    return sticks.frequency_ghz[allowed][[0, 1, 4, 5, 3, 2]]*1.e9


def nv_measurements():
    s = nv_center()
    for k, obs in enumerate(NV_HZ, 1):
        nominal = .0512 if k == 6 else .0509
        raw = nv_frequencies(s, nominal)-obs
        field = brentq(lambda b: nv_frequencies(s, b)[0]-obs[0], .05, .052)
        yield k, raw, field, nv_frequencies(s, field)-obs


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    group = ap.add_mutually_exclusive_group()
    group.add_argument('--prepare', type=Path)
    group.add_argument('--collect', type=Path)
    ap.add_argument('--scf', action='store_true')
    args = ap.parse_args()
    if args.prepare:
        prepare(args.prepare)
        raise SystemExit(0)
    if args.collect:
        collected = {name: _record(args.collect/'native'/name) for name in CASES}
        DATA.write_text(json.dumps(collected, separators=(',', ':'), allow_nan=False)+'\n')
    cases = json.loads(DATA.read_text())
    for compare in ([native, scf] if args.scf else [native]):
        for name, result in compare(cases):
            print(compare.__name__, name, ' '.join(f'{k}={v:.9g}' for k, v in result.items()))
    h = hydrogen()*1000
    print('H@iBuT8', h, 'separation (mT)', h[1]-h[0])
    for i, raw, field, residual in nv_measurements():
        print(f'NV {i}, nominal max {_max(raw):.6g} Hz, calibrated {1000*field:.9g} mT, Hz', residual)
