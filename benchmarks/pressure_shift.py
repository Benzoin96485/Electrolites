"""Isolate CPHF level shifts in vacuum and under pure cavity pressure.

python -m benchmarks.pressure_shift
python -m benchmarks.pressure_shift --gpu

The two vacuum solves and all displaced vacuum gradients use plain
PySCF/GPU4PySCF objects. A separate SCF uses the pV pressure driver.
"""
import argparse

from pyscf import gto, lib, scf

from electrolites._population import host
from electrolites.pressure import GPA, attach

ATOMS = ['O 0 0 .12; H 0 .77 -.47; H .1 -.75 -.46',
         'N 0 0 .1; H .1 .8 -.52; H 0 -.82 -.5']


def run(spin, gpu, pressure=False, dy=0.):
    mol = gto.M(atom=ATOMS[spin], spin=spin, basis='6-31g', verbose=0)
    if dy:
        coords = mol.atom_coords()
        coords[1, 1] += dy
        mol.set_geom_(coords, unit='Bohr')
    mf = scf.HF(mol)
    if gpu:
        mf = mf.to_gpu()
    if pressure:
        mf = attach(mf, pv=10., lebedev_order=11)
    mf.conv_tol, mf.conv_tol_grad = (1.e-12, 2.e-9) if gpu else (1.e-13, 3.e-10)
    mf.conv_tol_cpscf = 1.e-10
    mf.max_cycle = 160
    mf.kernel()
    if not mf.converged:
        raise RuntimeError('SCF did not converge')
    return mf


def denominator_control(mf, shift=.3):
    """Diagnostic specific to GPU4PySCF 1.8.1 MO-space solve_mo1 output.

    Undo the predicted multiplier Delta/(Delta+shift) in the returned
    virtual rows only, leaving the Krylov solve and energy derivative intact.
    """
    h = mf.Hessian().set(level_shift=shift)
    original = h.solve_mo1

    def rescaled(energy, coeff, occ, *args, **kwargs):
        u, e1 = original(energy, coeff, occ, *args, **kwargs)
        channels = [(energy, occ, u)] if occ.ndim == 1 else zip(energy, occ, u)
        for e, w, x in channels:
            virt, eps = host(w) == 0, host(e)
            delta = eps[virt, None]-eps[~virt]
            x[:, :, virt, :] *= 1.+shift/delta
        return u, e1

    with lib.temporary_env(h, solve_mo1=rescaled):
        return host(h.kernel())


def compare(spin, gpu, check_denominator=False):
    print(('RHF water', 'UHF NH2')[spin], 'GPU' if gpu else 'CPU')
    vacuum = run(spin, gpu)
    pressure = run(spin, gpu, pressure=True)
    pv = 10.*GPA*pressure.with_pressure.volume_hessian()
    columns = []
    for label, mf in [('vacuum', vacuum), ('pV', pressure)]:
        pair = []
        for shift in (0., .3):
            h = mf.Hessian().set(level_shift=shift)
            curv = host(h.kernel())
            print(label, shift, 'H1-yy', curv[1, 1, 1, 1], 'residual',
                  getattr(h, 'response_residual', None))
            pair.append(curv)
            columns.append((curv if label == 'vacuum' else curv-pv)[1, :, 1])
        print(label, 'max change', abs(pair[1]-pair[0]).max())
        if label == 'vacuum' and check_denominator:
            corrected = denominator_control(mf)
            print('diagnostic change vs zero shift', abs(corrected-pair[0]).max())
    slopes = []
    for step in (.002, .001):
        up, down = (host(run(spin, gpu, dy=t).nuc_grad_method().kernel())
                    for t in (step, -step))
        slopes.append((up-down)/(2*step))
        print('vacuum gradient FD', step, 'H1-yy', slopes[-1][1, 1])
    exact = (4.*slopes[1]-slopes[0])/3.
    print('max extrapolated column differences (subtracting pV)', *[
        abs(v-exact).max() for v in columns])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--check-denominator', action='store_true',
                        help='isolate the virtual-row scaling on GPU4PySCF 1.8.1')
    args = parser.parse_args()
    if args.check_denominator and not args.gpu:
        parser.error('--check-denominator requires --gpu')
    for spin in (0, 1):
        compare(spin, args.gpu, args.check_denominator)
