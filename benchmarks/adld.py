"""Atomic dispersion energies (ADLD) against stored ORCA 7.0.0 output.

    python benchmarks/adld.py            # D3, D4, VV10 and EDA-NOCV on the CPU
    python benchmarks/adld.py --led      # HFLD and DLPNO-CCSD(T) (needs a GPU)
"""
import argparse
import json
from pathlib import Path

import numpy as np
from pyscf import dft, gto

from electrolites import adld, eda_nocv

DATA = Path(__file__).parent/'data/adld_orca7.json'


def show(name, value, ref, extra=''):
    value, ref = np.asarray(value), np.asarray(ref)
    print(f'{name:36s} sum {ref.sum():14.9f}  d(sum) {value.sum()-ref.sum():9.1e}  '
          f'max d(atom) {abs(value-ref).max():8.1e}  {extra}', flush=True)


def pbe_nl(mol, nl):
    mf = dft.RKS(mol, xc='pbe')
    mf.grids.level, mf.nlcgrids.level = 5, 3
    if nl:
        mf.nlc = 'vv10'                                 # self-consistent, PBE-NL parameters
        mf._numint.nlc_coeff = lambda *args: [(tuple(nl), 1.)]
    return mf.run(conv_tol=1e-11)


def density_functionals(data):
    from pyscf.dispersion import dftd3, dftd4
    for system, ref in data['dft_d'].items():
        mol = gto.M(atom=ref['geometry'], basis='def2-svp', verbose=0)
        for name, atoms in ref['atoms'].items():
            version, _, atm = name.partition('+')
            cls = dftd4.DFTD4Dispersion if version == 'd4' else dftd3.DFTD3Dispersion
            d = adld.library_model(mol, cls(mol, 'pbe', version=version, atm=bool(atm)))
            show(f'{system} {name}', d.atoms, atoms)
        mf = pbe_nl(mol, None)
        for label, radii in (('radii-adjusted cells', dft.radi.treutler_atomic_radii_adjust),
                             ('plain Becke cells', None)):
            grid = mf.nlcgrids.copy()
            grid.radii_adjust = radii
            d = adld.nonlocal_vv10(mf, params=data['nl_parameters'], grids=grid)
            show(f'{system} NL', d.atoms, ref['nl'], label)
        show(f'{system} ORCA SCNL, larger grid', ref['scnl_fine'], ref['scnl'], 'ORCA - ORCA')


def eda(data):
    ref = data['eda']
    frag = ref['fragments']
    mol = gto.M(atom=ref['geometry'], basis='def2-svp', verbose=0)
    mf = pbe_nl(mol, None)
    parts = [adld.dispersion(m, atm=True) for m in _with_d4(eda_nocv.eda(mf, frag), mf)]
    show('EDA water D4', adld.difference(parts[0], parts[1:], frag).atoms, ref['d4'])
    res = eda_nocv.eda(pbe_nl(mol, data['nl_parameters']), frag, adld=True)
    show('EDA water SCNL', res['adld'].atoms, ref['scnl'])


def _with_d4(res, mf):
    out = [mf] + [f['mf_own'] for f in res['fragments']]
    for m in out:
        m.disp = 'd4'
    return out


def run_local(ref):
    """The GPU calculation that corresponds to a stored HFLD or DLPNO-CCSD(T) input."""
    from benchmarks.hfld_led import two_fragment_input
    from electrolites.dlpno_ccsd_t import DLPNO_CCSD_T
    from electrolites.hfld import HFLD
    mf, groups, opts = two_fragment_input('ADLD', ref['input'])
    loc = 'pipek_mezey' if '  LED 1' in ref['input'] else 'boys_scdm'
    if ref['method'] == 'hfld':
        d = HFLD(mf, groups, strong_model='pair_domain', led_localizer=loc,
                 uhf_stability=None, **opts)
    else:
        for key in ('ORCA_COMPAT', 'MIN_PNOS', *(() if 'TCutPairs 0' in ref['input']
                                                 else ('T_CUT_PAIRS',))):
            opts.pop(key)
        if 'TCutTNO 1e-14' in ref['input']:             # all domain and TNO cutoffs switched off
            opts.update(T_CUT_TNO=1e-14, T_CUT_TNO_STRONG_SCALE=1., T_CUT_TNO_WEAK_SCALE=1.,
                        T_CUT_TNO_PRE=1e-14, T_CUT_MKN_TRIPLES_PRE=0., T_CUT_DO_TRIPLES_PRE=0.,
                        T_CUT_TRIPLES_WEAK=0., T_CUT_MKN_TRIPLES=0., T_CUT_DO_TRIPLES=0.)
        d = DLPNO_CCSD_T(mf, fragments=groups, led=True, led_localizer=loc, pno='tight',
                         triples='t0' if ref['method'] == 'ccsd(t)' else None, **opts)
    d.kernel()
    return d


def local(data):
    for name, ref in data['led'].items():
        d = run_local(ref)
        for pop in ('mulliken', 'loewdin'):
            for cutoff in (.1, 0.):
                x = adld.local(d, population=pop, cutoff=cutoff, weak=False,
                               triples='scaled' if ref['method'] == 'ccsd(t)' else None)
                show(f'{name} {pop}', x.atoms, ref[pop], f'cutoff {cutoff}')
        if name in data['did']:
            did = data['did'][name]
            v = np.array(did['values'])
            x = adld.interaction_density(d, did['coords_bohr'], weak=False)
            print(f'{name} DID, relative norm {np.linalg.norm(x - v)/np.linalg.norm(v):.1e}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--led', action='store_true')
    args = parser.parse_args()
    reference = json.loads(DATA.read_text())
    if args.led:
        local(reference)
    else:
        density_functionals(reference)
        eda(reference)
