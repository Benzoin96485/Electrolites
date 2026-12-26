"""RHF water PNO cutoff and root-order checks. See docs/M3_LOCAL_EOM.md.

Run with --orca /absolute/path/to/orca to add independent ORCA 7 jobs.
The external outputs stay under a new subdirectory of --scratch.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
import pyscf
from pyscf import gto, scf
from pyscf.cc.dfccsd import DFCCSD

from electrolites import local_eom as le
from electrolites.dlpno.reference_cpu import CPUDLPNO

ATOM = """O  0 0 0
H  0 -0.757 0.587
H  0  0.757 0.587"""
AUX = 'def2-svp-ri'
CUTS = (1e-5, 1e-7, 1e-9)
TIGHT = """TCutPNO 1e-12
  TCutPairs 1e-12
  TCutMKN 1e-12
  TCutDO 1e-12
  TCutCPAO 1e-12
  TCutCMO 1e-12"""


def _values(x):
    return np.round(x, 10).tolist()


def _record(r, ref=None):
    d = dict(dim=r.space.size, energy=_values(r.energies),
             max_projected=float(f'{max(r.projected_residual):.4g}'),
             max_full=float(f'{max(r.full_residual):.4g}'))
    if ref is not None:
        m = le.track(r, ref)
        d.update(index=(m.order+1).tolist(), overlap=_values(m.scores),
                 accepted=m.accepted.tolist())
    return d


def _solve(c, sector):
    p = le.Problem(c, sector)
    n = 3 if sector == 'IP' else 12
    r = p.solve(le.full_space(c, sector), n, method='dense', dyson=True)
    d = _record(r)
    k = p.no if sector == 'IP' else p.nv
    d['one_body_weight'] = _values((r.right[:, :k]**2).sum(axis=1))
    d['residue'] = _values(r.dyson.residue)
    d['pno_series'] = {}
    for cut in [1e-4, 1e-5, 1e-6, 1e-7, 0.]:
        root = p.solve(le.pno_space(c, sector, cutoff=cut), 2, method='davidson')
        d['pno_series'][str(cut)] = _record(root, r)
    path = p.refine(le.pno_space(c, sector, cutoff=1e-4), 2, target=.02,
                    add=2, max_steps=12)
    d['refinement'] = [_record(q, r) for q in path.steps]
    d['target_reached'] = path.converged
    if not path.converged or np.max(abs(path.steps[-1].energies-r.energies[:2])) > .001:
        raise RuntimeError('refinement failed')
    return d, r


def run_host():
    mol = gto.M(atom=ATOM, basis='def2-svp', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    cc = DFCCSD(mf, frozen=1)
    cc.with_df.auxbasis = AUX
    cc.run(conv_tol=1e-12, conv_tol_normt=1e-10)
    if not mf.converged or not cc.converged:
        raise RuntimeError('ground state not converged')
    out = dict(pyscf=pyscf.__version__, reference=round(float(cc.e_tot), 11))
    roots = {}
    for sector in ('IP', 'EA'):
        out[sector], roots[sector] = _solve(cc, sector)
    occ = mf.mo_coeff[:, 1:5]
    lmo = occ @ le.boys(mol, occ)
    out['dlpno'] = {}
    for cut in (*CUTS, 0.):
        opts = {} if cut else dict(T_CUT_DO=0., T_CUT_MKN=0., T_CUT_DO_IJ=0.,
                                    T_CUT_DO_UV=0., T_CUT_DO_PRE=0., T_CUT_PAIRS=0.,
                                    F_CUT=0., T_CUT_CLMO=0., T_CUT_CPAO=0.)
        s = CPUDLPNO(mf, c_lmo=lmo, triples=None, auxbasis=AUX,
                     ORCA_COMPAT=True, T_CUT_PNO=cut, R_CONVERGENCE=1e-10,
                     E_CONVERGENCE=1e-11, **opts)
        s.kernel()
        ref = le.back_transform(s)
        d = dict(reference=round(ref.e_reference, 11), corrected=round(ref.e_corrected, 11),
                 strong=int(ref.strong.sum()), total=ref.strong.size,
                 t1_max=float(f'{np.max(abs(ref.cc.t1-cc.t1)):.4g}'),
                 t2_max=float(f'{np.max(abs(ref.cc.t2-cc.t2)):.4g}'))
        for sec in ('IP', 'EA'):
            p = le.Problem(ref, sec)
            d[sec] = {}
            for label, space in [('local', ref.local_space(sec)), ('bt', ref.full_space(sec))]:
                q = p.solve(space, 2)
                d[sec][label] = _record(q, roots[sec])
                if cut == 0. and np.max(abs(q.energies-roots[sec].energies[:2])) > 1e-7:
                    raise RuntimeError('untruncated PNO limit failed')
        out['dlpno'][str(cut)] = d
    return out


def run_orca(binary, root, name, method, controls, nroots):
    case = root / name
    case.mkdir()
    inp = f"""! {method} def2-SVP def2-SVP/C TightSCF NoRI NoAutoStart
%maxcore 3200
%mdci
  NRoots {nroots}
  DTol 1e-8
  {controls}
end
* xyz 0 1
{ATOM}
*
"""
    (case / 'test.inp').write_text(inp)
    with (case / 'test.out').open('w') as fd:
        subprocess.run([binary, 'test.inp'], cwd=case, stdout=fd,
                       stderr=subprocess.STDOUT, check=True)
    text = (case / 'test.out').read_text()
    energy = [float(x) for x in re.findall(r'IROOT=\s*\d+:\s*([-\d.]+) au', text)]
    if 'ORCA TERMINATED NORMALLY' not in text or len(energy) != nroots:
        raise RuntimeError(f'check {case}')
    d = dict(energy=energy)
    match = re.search(r'Reference state energy for EOM-DLPNO-CCSD\s+\.\.\.\s+([-\d.]+)', text)
    if match:
        d['reference'] = float(match[1])
    formation = re.search(r'K\(R\) Formation\s+\.\.\.\s+([^\n]+)', text)
    if formation:
        d['K(R)'] = formation[1].strip()
    d['version'] = re.search(r'Program Version\s+([\d.]+)', text)[1]
    return d


def external(binary, scratch):
    work = Path(tempfile.mkdtemp(prefix='local-eom-', dir=scratch))
    print('ORCA working directory', work, flush=True)
    result = {}
    for sec in ('IP', 'EA'):
        result[sec] = d = {}
        for n in ([3] if sec == 'IP' else [3, 8]):
            for home in (['true'] if sec == 'IP' else ['true', 'false']):
                key = f'RI_{n}_{home}'
                d[key] = run_orca(binary, work, sec+key, sec+'-EOM-CCSD',
                                  f'TrafoType trafo_ri\n  RootHoming {home}', n)
        for cut in CUTS:
            for tag, method in [('local', sec+'-EOM-DLPNO-CCSD'),
                                ('bt', f'bt-PNO-{sec}-EOM-CCSD')]:
                key = f'{tag}_{cut}'
                d[key] = run_orca(binary, work, sec+key, method, f'TCutPNO {cut}', 3)
        d['local_tight'] = run_orca(binary, work, sec+'local_tight',
                                    sec+'-EOM-DLPNO-CCSD', TIGHT, 3)
        d['bt_tight'] = run_orca(binary, work, sec+'bt_tight',
                                 f'bt-PNO-{sec}-EOM-CCSD', TIGHT, 3)
        switches = '\n  DoCOSXEOM false\n  DoAOX3e false\n  TrafoType trafo_ri'
        d['bt_switches'] = run_orca(binary, work, sec+'bt_switches',
                                    f'bt-PNO-{sec}-EOM-CCSD', TIGHT+switches, 3)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--orca', type=Path)
    parser.add_argument('--scratch', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    data = dict(atom=ATOM, basis='def2-SVP', aux=AUX, units='Eh', frozen=1,
                electrolites=run_host())
    if args.orca:
        data['orca'] = external(args.orca.resolve(), args.scratch)
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
