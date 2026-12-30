"""CCSD dispersion slopes of water compared with Beaujean and Champagne (2016)."""
import argparse
import json
import re
from time import perf_counter

import numpy as np
from pyscf import gto, scf

from benchmarks.ccsd_quadratic import model
from benchmarks.ccsd_quadratic_water import atoms, basis, parallel
from electrolites import cc_polarizability as lr
from electrolites.ccsd_quadratic import hyperpolarizability

YZ = (1.450286023505892, 1.0876697305037901)  # independently optimized bohr
CM = 219474.6313632
W = 9400/CM


def figure(path):
    """Read Fig. 3a in the authors' University of Namur repository PDF."""
    from pypdf import PdfReader
    page = PdfReader(path).pages[8]
    stream = page['/Resources']['/XObject']['/Im3'].get_object().get_data().decode('latin-1')
    # The graph has ticks [0,1] in steps of 0.1. Coordinates are plotted
    # relative to its origin with 15 intervals of 2e8 cm^-2 along x.
    y = np.array(re.findall(r'^q 1 0 0 1 25\.896 ([\d.]+) cm 0 0 m', stream, re.M)[:11], float)
    if len(y) != 11 or not np.allclose(np.diff(y), 12.813, atol=.025):
        raise ValueError('unexpected Fig. 3 axes')
    traces = {}
    for color, name in [('1 0 0', 'pockels'), ('0 0 .5451', 'shg')]:
        data = stream.split('\n'+color+' RG\n', 1)[1].split('\nS\nQ', 1)[0]
        x, signal = np.array(re.findall(r'^([\d.]+) ([\d.]+) l$', data, re.M), float).T[:, 1:]
        if not np.allclose(x, np.arange(1, 16)*208.751/15, atol=.025):
            raise ValueError('unexpected Fig. 3 data')
        traces[name] = {int(2*i): v/(y[-1]-y[0]) for i, v in enumerate(signal, 1)}
    return traces


def fit_coordinates(traces):
    """Differentiate independent fits to Fig. 3a with P(0) from Table I."""
    for name, k in [('shg', 6), ('pockels', 2)]:
        rows = traces[name]
        # Scale X to [0,1] and constrain D(0) = 0. Plot coordinates
        # have limited precision. Report order sensitivity explicitly.
        t = np.array(list(rows))/30
        y = np.array(list(rows.values()))
        incident = k*(W*CM)**2/3.e9
        for degree in (5, 6, 7):
            powers = np.arange(1, degree+1)
            design = t[:, None]**powers
            coef, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
            slope = (powers*incident**(powers-1)) @ coef
            yield dict(kind=name+'_fit', degree=degree, coefficient=coef[0]/3.e9,
                       slope=-15.03*slope*2*incident/W, max_error=abs(design@coef-y).max())


def calculate(*, gpu=False, frozen=0, verify=False, low=False, grid=(), pdf=None, pockels=False):
    traces = figure(pdf) if pdf else None
    mol = gto.M(atom=atoms(*YZ), basis=basis(), unit='bohr', verbose=0, max_memory=10000)
    mf = scf.RHF(mol).run(conv_tol=1.e-12, conv_tol_grad=1.e-9)
    mc = model(mf, frozen=frozen, gpu=gpu)
    lr._lambda(mc)
    z = np.array([0., W])
    alpha = lr.polarizability(mc, z, derivatives=True, eom=True, tol=1.e-9)
    yield dict(kind='alpha', method=alpha['backend'], frozen=frozen, nao=mol.nao,
               values=alpha['isotropic'].tolist(), slopes=alpha['disotropic_dz'].tolist(),
               tensor=alpha['dalpha_dz'].tolist(), eom=alpha['dalpha_eom_dz'].tolist(),
               residual=alpha['residual'])

    def beta(w, name='shg', slope=True, tol=1.e-8):
        return hyperpolarizability(mc, (w, w if name == 'shg' else 0.),
                                   derivatives=slope, tol=tol)

    def along(q, name):
        return q['dbeta_du']+q['dbeta_dv'] if name == 'shg' else q['dbeta_du']

    for w, target in ((0., -15.03), (W, -16.50)):
        start = perf_counter()
        q = beta(w)
        b = parallel(q['beta'])
        slope = along(q, 'shg')
        if not w:
            static = b
        yield dict(kind='shg', method=q['backend'], frozen=frozen, frequency=w,
                   parallel=b, published=target, slope=parallel(slope), tensor=slope.tolist(),
                   beta=q['beta'].tolist(), seconds=perf_counter()-start, residual=q['residual'],
                   derivative_residual=q['derivative_residual'], defect=q['lambda_error'])
    if verify:
        estimates = []
        # Frequency differences amplify the iterative solve error by 1/h.
        for h in (.0005, .00025):
            plus = beta(W+h, slope=False, tol=1.e-11)['beta']
            minus = beta(W-h, slope=False, tol=1.e-11)['beta']
            estimates.append((plus-minus)/(2*h))
        estimates.append((4*estimates[1]-estimates[0])/3)
        yield dict(kind='field_free_fd', errors=[abs(slope-s).max() for s in estimates],
                   shg_slopes=[parallel(s) for s in estimates])
    if pockels:
        start = perf_counter()
        q = beta(W, 'pockels')
        yield dict(kind='pockels', method=q['backend'], frozen=frozen, frequency=W,
                   parallel=parallel(q['beta']), slope=parallel(q['dbeta_du']),
                   seconds=perf_counter()-start, residual=q['residual'])
    for name, k in [('shg', 6), ('pockels', 2)]:
        if low:
            values = []
            for w in (.002, .001):
                q = beta(w, name)
                values.append(parallel(along(q, name))/(2*k*w*static*CM**2))
            yield dict(kind=name+'_low', values=values, extrapolated=(4*values[1]-values[0])/3,
                       published=1.70e-10, uncertainty=1.e-12)
        for x in grid:
            w = np.sqrt(x*1.e8/k)/CM
            q = beta(w, name, slope=False)
            row = dict(kind=name+'_curve', x=x, w=w, dispersion=parallel(q['beta'])/static-1)
            if traces is not None:
                row.update(figure=traces[name][x], difference=row['dispersion']-traces[name][x])
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('gpu', 'verify', 'low', 'pockels'):
        parser.add_argument('--'+key, action='store_true')
    parser.add_argument('--pdf', help='local 2016 article PDF for reading the Fig. 3a ordinates')
    parser.add_argument('--fit-only', action='store_true',
                        help='fit and differentiate the two PDF curves without running CCSD')
    parser.add_argument('--grid', type=int, nargs='+', choices=range(2, 31, 2), default=[])
    parser.add_argument('--frozen', type=int, default=0)
    args = vars(parser.parse_args())
    if args.pop('fit_only'):
        if not args['pdf']:
            parser.error('--fit-only requires --pdf')
        rows = fit_coordinates(figure(args['pdf']))
    else:
        rows = calculate(**args)
    for row in rows:
        print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
