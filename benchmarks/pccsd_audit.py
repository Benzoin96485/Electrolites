"""Reproduce the ORCA 7.0.0 pCCSD, NCEPA and BCCD(T) diagnostics.

    python -m benchmarks.pccsd_audit --inputs DIR
    # In each new directory run: orca calc.inp > calc.out 2>&1
    python -m benchmarks.pccsd_audit --extract DIR > local.json
    python -m benchmarks.pccsd_audit --data local.json
    python -m benchmarks.pccsd_audit             # use the archived observations

No ORCA program is needed for the last command. Calculations are serial.
The UHF BCCD(T) cases include a check for a particular ORCA diagnostic.
"""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re

from benchmarks.cc_family import MOLECULES
from benchmarks.pccsd import BASIS, scaled_cubic_term

DATA = Path(__file__).with_name('data') / 'pccsd_orca7_audit.json'
WATER = MOLECULES['h2o'][3]


@dataclass(frozen=True)
class Case:
    key: str
    geometry: str
    method: str
    frozen: int = 0
    gamma: float | None = None
    ref: str = 'RHF'
    spin: int = 0

    def deck(self):
        keyword, options = self.method, ''
        if self.gamma is not None:
            keyword = 'pCCSD/1a'
            options = f' pCCSDAB -1 pCCSDCD 1 pCCSDEF {self.gamma}'
        elif keyword == 'ACPF/2':
            keyword, options = 'CISD', ' CIType ACPF_2'
        core = 'FrozenCore' if self.frozen else 'NoFrozenCore'
        return '\n'.join([
            f'! {self.ref} {keyword} {BASIS} VeryTightSCF {core}'
            + (' PrintBasis' if 'Li ' in self.geometry else ''),
            '%maxcore 1200', '%scf Thresh 1e-14 TCut 1e-15 end',
            f'%mdci STol 1e-9 MaxIter 100{options} end',
            f'* xyz 0 {self.spin+1}', *self.geometry.split('; '), '*', ''])


def cases():
    for label, geometry in [('h2', 'H 0 0 0; H 0 0 3'), ('lih', 'Li 0 0 0; H 0 0 2.7')]:
        for gamma in (-1., -.5, 0., .5, 1., 1.5):
            yield Case(f'{label}_g{gamma:g}', geometry, 'pCCSD', gamma=gamma)
    for method in ('ACPF/2', 'NACPF', 'NCEPA/1', 'NCEPA/2', 'NCEPA/3'):
        yield Case('h2_'+method.replace('/', ''), 'H 0 0 0; H 0 0 1.5', method)
    # Only the order/coordinate frame changes across the RHF water series.
    for key, geom, frozen in [
            ('water', WATER, 1),
            ('water_repeat', WATER, 1),
            ('water_swap', 'O 0 0 0; H 0 -.8 .55; H .1 .76 .6', 1),
            ('water_hoh', 'H .1 .76 .6; O 0 0 0; H 0 -.8 .55', 1),
            ('water_invert', 'O 0 0 0; H -.1 -.76 -.6; H 0 .8 -.55', 1),
            ('water_cyclic', 'O 0 0 0; H .76 .6 .1; H -.8 .55 0', 1),
            ('water_z90', 'O 0 0 0; H -.76 .1 .6; H .8 0 .55', 1),
            ('hf', 'H 0 0 0; F 0 0 .92', 0),
            ('hf_swap', 'F 0 0 .92; H 0 0 0', 0),
            ('hf_x', 'H 0 0 0; F .92 0 0', 0),
            ('ne', 'Ne 0 0 0', 0),
            ('n2', 'N 0 0 0; N 0 0 1.1', 2),
            ('lih', 'Li 0 0 0; H 0 0 1.55', 0),
            ('lih_x', 'Li 0 0 0; H 1.55 0 0', 0),
            ('h2', 'H 0 0 0; H 0 0 .82', 0),
            ('h4', 'H 0 0 0; H 0 0 .82; H 100 0 0; H 100 0 1.18', 0)]:
        for method in ('BCCD(T)', 'CCSD(T)'):
            yield Case(f'{key}_{method[:4]}', geom, method, frozen)
    for key, geometry, spin in [('water', WATER, 0), ('nh2', MOLECULES['nh2'][3], 1)]:
        for method in ('BCCD(T)', 'CCSD(T)'):
            yield Case(f'{key}_u_{method[:4]}', geometry, method, 1, ref='UHF', spin=spin)


def parse(case, text):
    """Read the unscaled (T), pre-triples energy and final energy separately."""
    if ('Program Version 7.0.0' not in text or 'iterations have converged' not in text
            or 'not fully converged' in text or 'SCF CONVERGED' not in text):
        raise ValueError(f'{case.key}: version or convergence check failed')
    if case.gamma is not None and f'pCCSD(-1.0,1.0,{case.gamma:.1f}) ENERGY' not in text:
        raise ValueError(f'{case.key}: unexpected parameters')
    if case.method == 'BCCD(T)' and not re.search(r'Calculation of Brueckner orbitals .+ ON', text):
        raise ValueError(f'{case.key}: missing Brueckner step')
    if 'Li ' in case.geometry:
        li = text.split('NewGTO Li')[-1].split('end;')[0]
        if not re.search(r'\bD\s+1\s+1\s+0\.1144000000\s+1\.0000000000', li):
            raise ValueError(f'{case.key}: unexpected Li polarization exponent')

    def read(pattern):
        found = re.findall('^'+pattern+r' +(?:\.\.\. +)?(-?\d+\.\d+)', text, re.M)
        if len(found) != 1:
            raise ValueError(f'{case.key}: expected one {pattern} value')
        return float(found[0])

    row = {'hf': read(r'Total Energy +:'), 'base': read(r'E\(TOT\)')}
    if 'ORCA TERMINATED NORMALLY' not in text:
        if (case.method == 'BCCD(T)' and case.ref == 'UHF'
                and 'UHF TRIPLES CORRECTION (Algorithm 1)' in text
                and 'BLAS-ERROR' in text and 'INCOMPATIBLE MATRICES OR VECTORS FOUND' in text
                and 'error termination in MDCI' in text):
            return dict(row, error='UHF triples BLAS-ERROR')
        raise ValueError(f'{case.key}: abnormal termination')
    row['total'] = read('FINAL SINGLE POINT ENERGY')
    if case.method.endswith('(T)'):
        row['t'] = read(r'Triples Correction \(T\)')
    if abs(row['base']+row.get('t', 0)-row['total']) > 2e-9:
        raise ValueError(f'{case.key}: inconsistent SD, (T) and total')
    return row


def extract(root):
    rows = {}
    for item in cases():
        path = root / item.key
        if (path / 'calc.inp').read_text() != item.deck():
            raise ValueError(f'changed input: {path}')
        rows[item.key] = parse(item, (path / 'calc.out').read_text())
    print('{"program": "ORCA 7.0.0", "basis": "cc-pVDZ", "unit": "hartree", "rows": {')
    print(',\n'.join(f'  "{key}": {json.dumps(row)}' for key, row in rows.items()))
    print('}}')


def two_electron_shift(mf, singles, doubles):
    """Independent RHF H2 diagonal shifts in the complete |i alpha, j beta> space.

    At a canonical reference Ec is the reference projection. For one pair
    with shifts (s*Ec, d*Ec) the equations reduce to a generalized eigenvalue
    problem. The d=0 case has a singular metric, so keep finite roots only.
    """
    import numpy as np
    from pyscf import ao2mo
    from scipy.linalg import eigvals
    c = mf.mo_coeff
    n = c.shape[1]
    h = c.T @ mf.get_hcore() @ c
    eri = ao2mo.restore(1, ao2mo.kernel(mf.mol, c), n).transpose(0, 2, 1, 3)
    mat = np.kron(h, np.eye(n))+np.kron(np.eye(n), h)+eri.reshape(n*n, n*n)
    ref = mat[0, 0]+mf.energy_nuc()
    assert abs(ref-mf.e_tot) < 1e-10
    rank = np.arange(n) != 0
    metric = np.choose(rank[:, None].astype(int)+rank[None, :], [1, singles, doubles])
    roots = eigvals(mat-mat[0, 0]*np.eye(n*n), np.diag(metric.ravel()))
    return ref+min(x.real for x in roots if np.isfinite(x) and abs(x.imag) < 1e-10)


def evaluate(case, mf):
    from electrolites import cc_family, pccsd
    data = {'hf': float(mf.e_tot)}
    opts = dict(frozen=case.frozen, conv_tol=1e-11, conv_tol_normt=1e-9)
    if case.method == 'CCSD(T)':
        from pyscf import cc
        result = cc.CCSD(mf, frozen=case.frozen or None).run(conv_tol=1e-11, conv_tol_normt=1e-9)
        data['base'], data['t'] = result.e_tot, float(result.ccsd_t())
        data['total'] = result.e_tot+data['t']
    elif case.method == 'BCCD(T)':
        result = pccsd.kernel(mf, 'bccd(t)', **opts)
        if result.converged:
            data.update(base=result.e_hf+result.parts['sd'], t=result.parts['t'], total=result.e_tot)
    elif case.gamma is not None:
        parameters = (-1, 1, case.gamma)
        result = pccsd.kernel(mf, 'pccsd', parameters=parameters, **opts)
        data.update(total=result.e_tot, trial=scaled_cubic_term(mf, parameters),
                    max_t1=float(abs(result.t1[0]).max()))
    else:
        result = cc_family.kernel(mf, case.method, **opts)
        data['total'] = result.e_tot
        if case.method.startswith('NCEPA/'):
            # Table 3.47 if each spatial pair including the diagonal is counted once.
            d = {'NCEPA/1': .5, 'NCEPA/2': 1., 'NCEPA/3': 0.}[case.method]
            data['single_count'] = two_electron_shift(mf, 2, d)
            data['double_count'] = two_electron_shift(mf, 2, 1)
    if not result.converged:
        raise RuntimeError(f'{case.key}: correlation did not converge')
    return data


def molecule(case):
    """Match ORCA's Li d exponent, confirmed with PrintBasis."""
    from pyscf import gto
    basis = BASIS
    if 'Li ' in case.geometry:
        li = gto.basis.load(BASIS, 'Li')
        d, = [shell for shell in li if shell[0] == 2]
        d[1][0] = .1144
        basis = {'Li': li, 'H': BASIS}
    return gto.M(atom=case.geometry, spin=case.spin, basis=basis, verbose=0)


def compare(rows):
    from pyscf import fci, scf
    references = {}
    for item in cases():
        key = item.geometry, item.ref, item.spin
        if key not in references:
            mol = molecule(item)
            mf = getattr(scf, item.ref)(mol).run(conv_tol=1e-13, conv_tol_grad=1e-9)
            if not mf.converged:
                raise RuntimeError(f'{key}: SCF did not converge')
            references[key] = mf
        mf = references[key]
        data = evaluate(item, mf)
        if mf.mol.nelectron == 2:
            data['fci'] = fci.FCI(mf).kernel()[0]
        yield item.key, data, rows[item.key]


def devices():
    """Repeat selected cases with a fresh GPU4PySCF reference and device arrays."""
    from time import perf_counter
    import cupy as cp
    from pyscf import scf
    from electrolites import cc_family, pccsd

    selected = {'water_BCCD', 'water_swap_BCCD', 'water_z90_BCCD', 'nh2_u_BCCD',
                'h2_g-1', 'lih_g0.5', 'h2_NCEPA3', 'h2_ACPF2', 'h2_NACPF'}
    for case in cases():
        if case.key not in selected:
            continue
        mol = molecule(case)
        cpu = getattr(scf, case.ref)(mol).run(conv_tol=1e-13, conv_tol_grad=1e-9)
        gpu = getattr(scf, case.ref)(mol).to_gpu().run(conv_tol=1e-12, conv_tol_grad=1e-7)
        if not cpu.converged or not gpu.converged:
            raise RuntimeError(f'{case.key}: SCF did not converge')
        opts = dict(frozen=case.frozen, conv_tol=1e-11, conv_tol_normt=1e-9)
        engine = cc_family
        if case.method in ('pCCSD', 'BCCD(T)'):
            engine = pccsd
        if case.gamma is not None:
            opts['parameters'] = (-1, 1, case.gamma)
        row = dict(case=case.key)
        for label, mf in [('cpu', cpu), ('gpu', gpu)]:
            cp.cuda.get_current_stream().synchronize()
            start = perf_counter()
            result = engine.kernel(mf, case.method, **opts)
            cp.cuda.get_current_stream().synchronize()
            if not result.converged:
                raise RuntimeError(f'{case.key}: {label} correlation did not converge')
            if label == 'gpu':
                assert all(isinstance(x, cp.ndarray) for x in (*result.t1, *result.t2))
            row[label] = dict(seconds=perf_counter()-start, cycles=result.cycles, hf=result.e_hf,
                              total=result.e_tot, **result.parts)
        yield row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument('--inputs', type=Path)
    choice.add_argument('--extract', type=Path)
    choice.add_argument('--data', type=Path, default=DATA)
    choice.add_argument('--gpu', action='store_true', help='compare fresh GPU and CPU calculations')
    args = parser.parse_args()
    if args.inputs:
        for case in cases():
            directory = args.inputs / case.key
            directory.mkdir(parents=True)
            (directory / 'calc.inp').write_text(case.deck())
    elif args.extract:
        extract(args.extract)
    elif args.gpu:
        for row in devices():
            print(json.dumps(row), flush=True)
    else:
        for key, data, orca in compare(json.loads(args.data.read_text())['rows']):
            print(json.dumps(dict(case=key, computed=data, orca=orca)), flush=True)
