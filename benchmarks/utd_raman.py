"""Independent reoptimizations for UHF and UKS Raman and hyperpolarizability."""
import argparse
import json

from electrolites import utd_response
from electrolites.xc_threshold import density_threshold
from .tda_raman import ORIGIN, _max, differences, invariants
from .utd_hessian import reference


def benchmark(case, *, fd=None, records=None, basis='sto-3g', point=False, state=1, step=None,
              threshold=None, **kwargs):
    if threshold is not None:
        with density_threshold(threshold) as prepare:
            return dict(benchmark(case, fd=fd, records=records, basis=basis, point=point,
                                  state=state, step=step, prepare=prepare, **kwargs), threshold=threshold)
    td, options = reference(case, state, basis, point, kwargs)
    result = utd_response.raman_derivative(td, state, origin=ORIGIN, step=step)
    ref = utd_response.vibrational(td, state, origin=ORIGIN)
    d = result['derivative']
    out = dict(case=case, state=state, backend=result['backend'], basis=basis, gap=result['separation'],
               energy=result['energy'], gradient=result['gradient'].tolist(), derivative=d.tolist(),
               maximum=_max(d), symmetry=result['derivative_asymmetry'],
               beta=result['hyperpolarizability'].tolist(), beta_symmetry=result['beta_asymmetry'],
               **invariants(td.mol, ref['dipole_dipole'], d))
    for key in ('gradient', 'dipole_dipole', 'dipole_derivative'):
        out[key+'_error'] = _max(result[key]-ref[key])
    for key in ('method', 'field_solves', 'beta_correction', 'derivative_correction',
                'scf_residual', 'adjoint_residual', 'cptd_residual', 'cpscf_residual',
                'minimum_overlap', 'field_separation', 'cpcm'):
        if key in result:
            out['field_overlap' if key == 'minimum_overlap' else key] = result[key]
    if fd:
        out.update(differences(td, state, options, result, fd, records, unrestricted=True))
    return out


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('cases', nargs='+')
    cli.add_argument('--basis', default='sto-3g')
    cli.add_argument('--state', type=int, default=1)
    cli.add_argument('--step', type=float)
    cli.add_argument('--threshold', type=float)
    cli.add_argument('--fd', choices=['axis', 'all'])
    cli.add_argument('--point', action='store_true')
    cli.add_argument('--gpu', action='store_true')
    cli.add_argument('--level', type=int, default=0)
    cli.add_argument('--order', type=int, default=11)
    kw = vars(cli.parse_args())
    for case in kw.pop('cases'):
        print(json.dumps(benchmark(case, **kw)), flush=True)
