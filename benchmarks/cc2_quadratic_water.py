"""CC2/d-aug-cc-pVDZ water vs Beaujean and Champagne Tables I and II."""
import argparse
import json
import time

from pyscf import gto, scf

from benchmarks.ccsd_quadratic_water import atoms, basis, geometry, parallel
from electrolites.cc2_quadratic import hyperpolarizability
from electrolites.cc2_response import CC2


def check(yz, frozen, gpu=False, derivatives=False, solver='direct', max_memory=16000,
          verify=False):
    mol = gto.M(atom=atoms(*yz), basis=basis(), verbose=0, unit='bohr', max_memory=max_memory)
    mf = scf.RHF(mol).run(conv_tol=1.e-12, conv_tol_grad=1.e-9)
    start = time.perf_counter()
    model = CC2(mf, frozen=frozen, device='gpu' if gpu else 'cpu', solver=solver,
                max_memory=max_memory, tol=1.e-9)
    setup = time.perf_counter()-start
    for w, target in ((0., -21.28), (9400/219474.6313632, -23.61)):
        start = time.perf_counter()
        result = hyperpolarizability(model, (w, w), derivatives=derivatives or verify)
        b = parallel(result['beta'])
        row = dict(nao=mol.nao, frozen=frozen, method=result['backend'], solver=result['solver'],
                   frequency=w, parallel=b, published=target, delta=b-target, setup=setup,
                   seconds=time.perf_counter()-start, residual=result['residual'],
                   defect=result['adjoint_residual'], tensor=result['beta'].tolist())
        if derivatives or verify:
            db = result['dbeta_du']+result['dbeta_dv']
            row.update(shg_derivative=parallel(db), slope=db.tolist())
            if verify and w:
                steps = [.0002, .0001]
                probes = [hyperpolarizability(model, [(w+h,)*2, (w-h,)*2])['beta']
                          for h in steps]
                slopes = [(x-y)/(2*h) for (x, y), h in zip(probes, steps)]
                slopes.append((4*slopes[1]-slopes[0])/3)
                row.update(steps=steps, slope_error=[abs(s-db).max() for s in slopes])
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--yz', type=float, nargs=2, help='skip optimization, give Y and Z in bohr')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--derivatives', action='store_true')
    parser.add_argument('--verify', action='store_true', help='also check SHG slopes numerically')
    parser.add_argument('--frozen', type=int, nargs='+', default=[0])
    parser.add_argument('--solver', choices=('direct', 'krylov', 'auto'), default='direct')
    parser.add_argument('--max-memory', type=float, default=16000)
    args = parser.parse_args()
    yz = args.yz
    if yz is None:
        yz, grad = geometry()
        print(json.dumps(dict(yz=yz.tolist(), gradient=grad)), flush=True)
    for frozen in args.frozen:
        for row in check(yz, frozen, args.gpu, args.derivatives, args.solver,
                         args.max_memory, args.verify):
            print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
