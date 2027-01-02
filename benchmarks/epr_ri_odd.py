"""Audit the fitted Coulomb build for a real antisymmetric density."""
import json

from pyscf import gto, scf

from electrolites import nmr
from .epr_ri import NH2


def check():
    import cupy as cp

    m = gto.M(atom=NH2, basis='sto-3g', spin=1, unit='bohr', verbose=0)
    cpu = scf.UHF(m).density_fit(auxbasis='weigend').run(conv_tol=1.e-12, conv_tol_grad=1.e-8)
    gpu = cpu.to_gpu()
    n = m.nao
    a = cp.arange(6*n*n, dtype=float).reshape(2, 3, n, n)
    d = (a-a.swapaxes(-1, -2))/(n*n)
    ref = cpu.gen_response(hermi=2)(d.get())
    old = gpu.gen_response(hermi=2)(d)
    direct, exchange = gpu.get_jk(m, d, hermi=2)
    corrected = nmr.magnetic_kernel(gpu)(d)

    def error(mat):
        return float(abs(mat-cp.asarray(ref)).max())

    return dict(max_response=float(abs(ref).max()), native=error(old),
                direct=float(abs(direct.sum(0)).max()),
                exchange=error(-exchange), corrected=error(corrected))


if __name__ == '__main__':
    print(json.dumps(check(), allow_nan=False))
