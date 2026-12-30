"""Isolate CPHF level shifts in vacuum and under pure cavity pressure.

python -m benchmarks.pressure_shift
python -m benchmarks.pressure_shift --gpu

The two vacuum solves and all displaced vacuum gradients use plain
PySCF/GPU4PySCF objects. A separate SCF uses the pV pressure driver.
"""
import argparse

from pyscf import gto, scf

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


def compare(spin, gpu):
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
    args = parser.parse_args()
    for spin in (0, 1):
        compare(spin, args.gpu)
