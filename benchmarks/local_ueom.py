"""Spin-resolved NH2 IP-EOM-DLPNO controls and independent QRO limit.

Use --orca /absolute/path/to/orca to include ORCA 7 IP and Dyson
calculations and the adjacent orca_2mkl utility. See docs/M3_LOCAL_EOM.md.
"""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import numpy as np
import pyscf
from pyscf import gto, scf
from pyscf.cc.dfuccsd import DFUCCSD
from pyscf.tools import molden
from scipy.optimize import linear_sum_assignment

from electrolites import local_ueom as le
from electrolites.dlpno.reference_cpu import CPUUDLPNO


ATOM = """N 0 0 0
H .03 .8 .62
H 0 -.82 .59"""
AUX = 'def2-svp-ri'
TIGHT = """TCutPNO 1e-12
  TCutPairs 1e-12
  TCutMKN 1e-12
  TCutDO 1e-12
  TCutCPAO 1e-12
  TCutCMO 1e-12"""
UNCUT = dict(T_CUT_DO=0., T_CUT_MKN=0., T_CUT_DO_IJ=0., T_CUT_DO_UV=0.,
             T_CUT_DO_PRE=0., T_CUT_PAIRS=0., T_CUT_PAIRS_MP2=0.,
             T_CUT_PNO=0., T_CUT_PNO_MP2=0., F_CUT=0.,
             T_CUT_CLMO=0., T_CUT_CPAO=0.)


def values(x):
    return np.round(x, 10).tolist()


def solve(mf, options):
    d = CPUUDLPNO(mf, reference='qro', triples=None, auxbasis=AUX,
                  E_CONVERGENCE=1e-11, R_CONVERGENCE=1e-10, **options)
    d.kernel()
    ref = le.back_transform(d)
    out = dict(hf=round(d.e_ref, 11), reference=round(ref.e_reference, 11),
               corrected=round(ref.e_corrected, 11), strong=int(ref.strong.sum()))
    exact = None
    if not options['T_CUT_PNO']:
        c = DFUCCSD(ref.cc._scf, frozen=1)
        c.with_df.auxbasis = AUX
        c.run(conv_tol=1e-12, conv_tol_normt=1e-10, max_cycle=120)
        if not c.converged:
            raise RuntimeError('independent DF-UCCSD failed')
        out['canonical'] = round(c.e_tot, 11)
        exact = le.Problem(c)
    p = le.Problem(ref)
    roots = {}
    for spin in ('alpha', 'beta'):
        s = ref.local_space(spin)
        r = p.solve(s, 6, method='dense', dyson='fixed_t')
        roots[spin] = r
        out[spin] = dict(dim=s.size, sector=s.sector_size, energy=values(r.energies),
                         residue=values(r.dyson.residue), strength=values(r.dyson.pole_strength),
                         max_projected=float(f'{r.projected_residual.max():.4g}'),
                         residual=values(r.full_residual))
        if exact:
            q = exact.solve(le.full_space(c, spin), 6, method='dense', dyson=True)
            err = max(abs(r.energies-q.energies))
            residue = max(abs(r.dyson.residue-q.dyson.residue))
            out[spin].update(canonical_error=float(f'{err:.4g}'),
                             residue_error=float(f'{residue:.4g}'))
            if err > 1e-7 or residue > 1e-6:
                raise RuntimeError('untruncated QRO limit failed')
    return out, roots, d.C_ref


def _cosine(x, y, ov):
    norm = np.sqrt(np.diag(x @ ov @ x.T) * np.diag(y @ ov @ y.T))
    return values(abs(np.diag(x @ ov @ y.T))/norm)


def run_orca(binary, root, spin, tag, options, ov, c, roots):
    case = root / (spin+tag)
    case.mkdir()
    idx = int(spin == 'beta')
    ri, all_electrons = tag == 'ri', tag == 'all_electrons'
    method = 'IP-EOM-CCSD' if ri else 'IP-EOM-DLPNO-CCSD'
    core = ' NoFrozenCore' if all_electrons else ''
    inp = f"""! UHF {method} def2-SVP def2-SVP/C TightSCF NoRI NoAutoStart{core}
%maxcore 3200
%mdci
  NRoots 3
  DTol 1e-8
  {options}
  Do{spin.capitalize()} true
  DoDyson true
end
* xyz 0 2
{ATOM}
*
"""
    (case / 'test.inp').write_text(inp)
    with (case / 'test.out').open('w') as fd:
        subprocess.run([binary, 'test.inp'], cwd=case, stdout=fd,
                       stderr=subprocess.STDOUT, check=True)
    text = (case / 'test.out').read_text()
    w = np.array([float(x) for x in re.findall(r'IROOT=\s*\d+:\s*([-\d.]+) au', text)])
    if ('ORCA TERMINATED NORMALLY' not in text or len(w) != 3
            or 'Making Dyson orbitals at second order' not in text):
        raise RuntimeError(f'check {case}')

    def coeff(stem):
        with (case / (stem+'.out')).open('w') as fd:
            subprocess.run([binary.with_name('orca_2mkl'), stem, '-molden'],
                           cwd=case, stdout=fd, stderr=subprocess.STDOUT, check=True)
        return molden.load(str(case / (stem+'.molden.input')), verbose=0)[2]

    dy = coeff(f'test_IP{"" if ri else "DLPNO"}{spin[0]}_Dyson')
    # The unused spin in the Dyson GBW retains a complete orthonormal frame.
    other = dy[1-idx]
    if np.max(abs(other.T @ ov @ other - np.eye(len(ov)))) > 1e-7:
        raise RuntimeError('inconsistent Molden AO basis')
    dy = dy[idx][:, :3].T
    shutil.copyfile(case/'test.qro', case/'qro.gbw')
    external = np.asarray(coeff('qro'))
    if external.ndim == 3:
        external = external[0]
    if np.max(abs(external.T @ ov @ external - np.eye(len(ov)))) > 1e-7:
        raise RuntimeError('invalid QRO overlap')
    # Compare occupied spans including the frozen core, independently
    # for alpha (5 occupied) and beta (4 occupied).
    qro = [np.linalg.svd(c[:, :n].T @ ov @ external[:, :n], compute_uv=False).min()
           for n in (5, 4)]
    _, index = linear_sum_assignment(abs(w[:, None]-roots.energies))
    norm2 = np.diag(dy @ ov @ dy.T)

    charged, ground = [rows[idx][index] for rows in
                       (roots.dyson.charged_ao, roots.dyson.ground_ao)]
    out = dict(energy=values(w), hf=float(re.search(r'Reference energy\s+\.\.\.\s+([-\d.]+)', text)[1]),
               version=re.search(r'Program Version\s+([\d.]+)', text)[1],
               qro_min_overlap=values(qro), dyson_norm2=values(norm2),
               assigned=(index+1).tolist(), difference=values(roots.energies[index]-w),
               charged_cosine=_cosine(charged, dy, ov), ground_cosine=_cosine(ground, dy, ov))
    restored = None
    if not ri:
        out['pno_amplitudes'] = int(re.search(r'Number of PNO amplitudes to be optimized\s+\.\.\.\s+(\d+)', text)[1])
        out['canonical_amplitudes'] = int(re.search(r'Untruncated number of canonical amplitudes\s+\.\.\.\s+(\d+)', text)[1])
        out['mp2_truncation'] = float(re.search(r'Sum of total UMP2 truncation errors\s+\.\.\.\s+([-\d.]+)', text)[1])
        shutil.copyfile(case/'test.loc', case/'loc.gbw')
        loc = np.asarray(coeff('loc'))
        if loc.ndim == 3:
            loc = loc[idx]
        if np.max(abs(loc.T @ ov @ loc - np.eye(len(ov)))) > 1e-7:
            raise RuntimeError('invalid localized MO overlap')
        n = 5-idx
        raw = dy @ ov @ loc
        out['occupied_lmo'] = values(raw[:, :n])
        out['virtual_norm'] = round(float(np.linalg.norm(raw[:, n:])), 10)
        if not all_electrons:
            # Diagnostic only. Keep the original coefficients and scores.
            restored = raw[:, :n-1] @ loc[:, 1:n].T
            out['restored_charged'] = _cosine(charged, restored, ov)
            out['restored_ground'] = _cosine(ground, restored, ov)
    return out, dy, restored


def run(binary=None, scratch=None):
    mol = gto.M(atom=ATOM, basis='def2-svp', spin=1, verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1e-13)
    if not mf.converged:
        raise RuntimeError('UHF failed')
    data = dict(atom=ATOM, basis='def2-SVP', aux=AUX, units='Eh', frozen=1,
                pyscf=pyscf.__version__)
    if binary:
        work = Path(tempfile.mkdtemp(prefix='local-ueom-', dir=scratch))
        print('ORCA working directory', work, flush=True)
    for tag, opt, controls in [('pno', dict(T_CUT_PNO=1e-7), 'TCutPNO 1e-7'),
                               ('limit', UNCUT, TIGHT)]:
        out, roots, qro = solve(mf, opt)
        data[tag] = dict(electrolites=out)
        if binary:
            ov = mf.get_ovlp()
            data[tag]['orca'] = {}
            for spin, r in roots.items():
                def run_case(name, opts):
                    return run_orca(binary, work, spin, name, opts, ov, qro, r)
                base, raw, shifted = run_case(tag, controls)
                data[tag]['orca'][spin] = base
                if tag == 'limit':
                    extra = data.setdefault('controls', {})[spin] = {}
                    extra['ri'] = run_case('ri', 'UseQROs true\n  TrafoType trafo_ri')[0]
                    extra['zero_pno'] = run_case('zero_pno', TIGHT.replace('PNO 1e-12', 'PNO 0.0'))[0]
                    extra['all_electrons'], all_dy, _ = run_case('all_electrons', TIGHT)
                    extra['frozen_to_all'] = _cosine(raw, all_dy, ov)
                    extra['restored_to_all'] = _cosine(shifted, all_dy, ov)
    return data


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--orca', type=Path)
    parser.add_argument('--scratch', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    values_out = run(args.orca.resolve() if args.orca else None, args.scratch)
    args.out.write_text(json.dumps(values_out, indent=2, allow_nan=False)+'\n')
