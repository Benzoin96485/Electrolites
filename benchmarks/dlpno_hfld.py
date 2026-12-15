"""Time HFLD, HF/LED and fixed-geometry subsystem HF subtraction."""
import argparse
import gc
import json
from pathlib import Path
from time import perf_counter

import cupy as cp
import numpy as np

from dlpno_led import reference
from electrolites.dlpno import led
from electrolites.hfld import HFLD


CASES = json.loads((Path(__file__).parent / 'data/hfld_orca7.json').read_text())['cases']


def compare_host(d, options):
    """Use the independent unbatched CC implementation on identical LMOs."""
    from electrolites.dlpno.ref_rhf import RefDLPNO
    from electrolites.dlpno.ref_uhf2 import RefUDLPNO2

    s = d.solver
    kw = dict(options, triples=None, c_lmo=s.orb.C_lmo, fragments=d.fragments,
              pno=s.opt['PNO'], T_CUT_PAIRS=s.opt['T_CUT_PAIRS'], LMP2_MODE=s.opt['LMP2_MODE'])
    cls = RefDLPNO
    if hasattr(s, 'reference'):
        cls = RefUDLPNO2
        kw['reference'] = s.reference
    t = perf_counter()
    h = cls(s.mf, **kw)
    h.fragment_plan.restrict_doubles(d.subsystems, strong_model=d.strong_model)
    h.kernel()
    if h.fragment_plan.weak_only:
        x = led.Excitations({}, np.zeros(len(d.fragments)))
    else:
        x = led.decompose(h, led_localizer=d.led_localizer).strong
    terms = x.terms
    gpu = d.excitations.terms
    err = dict(energy=abs(s.e['corr']-h.e['corr']),
               weak=float(np.max(np.abs(h.fragment_plan.weak_dispersion-d.weak))),
               excitations=max((abs(terms.get(k, 0.)-gpu.get(k, 0.)) for k in terms.keys() | gpu.keys()),
                               default=0.))
    for key in ('local_dipole', 'cross', 'charge_transfer', 'singles'):
        err[key] = float(np.max(np.abs(getattr(x, key)-getattr(d.excitations, key))))
    print('HOST', json.dumps(dict(wall=perf_counter()-t, errors=err)), flush=True)
    if max(err.values()) > 1e-8:
        raise RuntimeError('HFLD differs from the matched host solution')


def run(name, repeats, host, strong_model='projected', led_localizer='boys'):
    mf, groups, charges, scf_time = reference('trimer' if name == 'two' else name)
    subsystems = None
    if name == 'two':
        charges, subsystems = [0, 0], [[0, 1], [2]]
    case = CASES.get('oh' if name == 'qro' else name) if name != 'oh' else None
    options = dict(auxbasis='def2-svp-ri', E_CONVERGENCE=1e-10,
                   R_CONVERGENCE=1e-8, MAXITER=100)
    if strong_model == 'pair_domain':
        options.update(ORCA_COMPAT=True, MIN_PNOS=1)
    for rep in range(repeats):
        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()
        cp.cuda.Device().synchronize()
        start = perf_counter()
        d = HFLD(mf, groups, subsystems=subsystems, led=True, uhf_stability=None,
                 strong_model=strong_model, led_localizer=led_localizer, **options)
        d.kernel()
        cp.cuda.Device().synchronize()
        t1 = perf_counter()
        x = d.interaction(charges)
        t2 = perf_counter()
        s = d.solver
        p = s.fragment_plan
        idx = np.triu_indices(len(groups), 1)
        if abs(x.e_int-(d.e_tot-x.isolated.sum())) > 1e-8:
            raise RuntimeError('interaction components do not sum')
        result = dict(system=name, strong_model=strong_model, nao=mf.mol.nao, rep=rep,
                      led_localizer=led_localizer,
                      local_dipole=d.excitations.local_dipole[idx].tolist(),
                      cross=d.excitations.cross[idx].tolist(),
                      scf=scf_time, complex=t1-start,
                      isolated=t2-t1, e_int=x.e_int, delta_hf=x.hf, electrons=d.electrons.tolist(),
                      active=int((s.doubles_mask & (p.i < p.j)).sum()),
                      strong_count=int((s.strong & s.doubles_mask & (p.i < p.j)).sum()),
                      dispersion=d.dispersion[idx].tolist(), **d.e)
        if case is not None and led_localizer != 'pipek_mezey':
            result['delta_orca'] = dict(hf=d.e['ref']-case['hf'], ld=d.e_corr-case['dispersion'],
                                        total=d.e_tot-case['total'])
        print('RESULT', json.dumps(result), flush=True)
        if rep == 0:
            first = x.e_int
            if host:
                compare_host(d, options)
        elif abs(x.e_int-first) > 1e-8:
            raise RuntimeError('interaction energy changed across repeats')
        del d, s, p, x


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('system', choices=['he2', 'hydrogen', 'water', 'trimer', 'two',
                                           'nehe', 'qro', 'oh', 'cucl2', 'cucl2_minus'])
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('--host', action='store_true')
    parser.add_argument('--strong-model', choices=['projected', 'pair_domain'], default='projected')
    parser.add_argument('--led-localizer', choices=['boys', 'boys_scdm', 'pipek_mezey'], default='boys')
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('Choose positive repeats')
    run(args.system, args.repeats, args.host, args.strong_model, args.led_localizer)
