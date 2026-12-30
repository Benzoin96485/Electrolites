"""CH2 in cc-pVQZ, with a memory ceiling below the full derivative ERIs.

    python -m benchmarks.csf_ropt2_blocked --gpu
    python -m benchmarks.csf_ropt2_blocked --fd

The finite differences use the independent displaced energy implementation.
"""
import argparse
import json
from time import perf_counter

from pyscf import gto, scf

from benchmarks.csf_ropt2_gradient import torque
from electrolites import csf_rohf, csf_ropt2


def check(basis, gpu=False, finite=False, memory=3000, fitted=False):
    mol = gto.M(atom='C .03 .1 0; H .05 -.91 .45; H -.06 1.07 .49',
                basis=basis, spin=2, verbose=0, max_memory=memory)
    mf = scf.ROHF(mol).run(conv_tol=1.e-12, conv_tol_grad=1.e-9)
    assert mf.converged
    initial = csf_rohf.scf(mf, '++', conv_tol_grad=1.e-10, max_cycle=500)
    aux = basis+'-ri' if fitted else None
    opts = dict(nfrozen=1, auxbasis=aux)
    device = mf.to_gpu() if gpu else mf
    begin = perf_counter()
    out = csf_ropt2.gradient(device, initial, return_info=True, blocked=True, **opts)
    g = out['gradient']
    record = dict(backend=out['backend'], basis=basis, aux=aux, n=mol.nao,
                  energy=out['center']['e_tot'], gradient=g.tolist(), time=perf_counter()-begin,
                  full_ip1_mb=24.e-6*mol.nao**4, max_memory=memory,
                  estimate_mb=float(out['estimated_memory_mb']),
                  translation=float(abs(g.sum(axis=0)).max()), torque=float(torque(mol, g)),
                  reference=float(abs(out['reference_gradient']-csf_rohf.gradient(mf, initial)).max()),
                  stationarity=out['linearized_residual'])
    print(json.dumps(record), flush=True)
    assert max(record[k] for k in ('translation', 'torque', 'reference', 'stationarity')) < 1.e-8
    if finite:
        begin = perf_counter()
        fd = csf_ropt2.numerical_gradient(mf, initial, order=4, step=.003, conv_tol_grad=1.e-10,
                                          atmlst=[1], return_info=True, **opts)
        diff = {k: float(abs(out[k][1]-fd[k][0]).max())
                for k in ('gradient', 'reference_gradient', 'external_gradient')}
        diff['classes'] = max(float(abs(v[1]-fd['class_gradients'][k][0]).max())
                              for k, v in out['class_gradients'].items())
        print(json.dumps(dict(fd_time=perf_counter()-begin, error=diff)), flush=True)
        assert max(diff.values()) < 1.e-7
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--fd', action='store_true')
    parser.add_argument('--ri', action='store_true')
    parser.add_argument('--basis', default='cc-pvqz')
    parser.add_argument('--memory', type=int, default=3000, help='PySCF max_memory in MB')
    args = parser.parse_args()
    check(args.basis, args.gpu, args.fd, args.memory, args.ri)
