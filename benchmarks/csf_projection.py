"""Large CSF-ROPT2 projection checks. See docs/M5_CSF_ROPT2.md.

    python -m benchmarks.csf_projection
    python -m benchmarks.csf_projection --gpu
    python -m benchmarks.csf_projection --dense
    python -m benchmarks.csf_projection --hydrogen 8 10 12
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from pyscf import gto, mcscf, scf
from pyscf.fci import direct_spin1

from benchmarks.csf_ropt2 import collect, reference
from electrolites import csf_rohf, csf_ropt2
from electrolites._population import host

DATA = Path(__file__).with_name('data')/'csf_projection_orca7.json'


def collect_large(folder):
    """Include the original seed coefficients for the low-spin cases."""
    data = collect(folder)
    data['seed'] = {}
    for name in ('c2loc', 'n2tenloc'):
        source = json.loads((folder/name/'seed.json').read_text())
        mos = source['Molecule']['MolecularOrbitals']['MOs']
        data['seed'][name] = [mo['MOCoefficients'] for mo in mos]
    return data


def write_seeds(folder, data):
    """Rebuild each low-spin starting space in the ORCA high-spin basis."""
    for name, item in data['cases'].items():
        if 'MORead' not in item['deck']:
            continue
        key = name.split('_')[0]
        high = key.replace('loc', 'high')
        doc = json.loads((folder/high/'calc.json').read_text())
        mol = doc['Molecule']
        mol['BaseName'] = 'seed'
        mol['Multiplicity'] = 1
        for atom in mol['Atoms']:
            atom.pop('BasisAuxC', None)
        mos = mol['MolecularOrbitals']['MOs']
        for mo, column in zip(mos, data['seed'][key], strict=True):
            mo['MOCoefficients'] = column
        (folder/name/'seed.json').write_text(json.dumps(doc))


def residual(mf, ref, out):
    """Full-space H action and transition densities from PySCF.

    A projected residual must be orthogonal to the reference and all
    spin-free singles and doubles. Its full FCI norm can be nonzero.
    """
    path = ref['csf']
    n = len(path)
    ne = path.count('+'), path.count('-')
    mc = mcscf.CASCI(scf.ROHF(mf.mol), n, ne)
    c = host(out['mo_coeff'])
    h, core = mc.get_h1eff(c)
    g = mc.get_h2eff(c)
    h2 = direct_spin1.absorb_h1e(h, g, n, ne, .5)
    u = csf_rohf.ci_vector(path)
    e0 = ref['e_tot']-core
    if out['internal'] == 'cepa0':
        x = u+out['cepa0_first_order']
        r = direct_spin1.contract_2e(h2, x, n, ne)-e0*x-out['e_cepa0']*u
    else:
        x = out['cisd_ci']
        r = direct_spin1.contract_2e(h2, x, n, ne)-(e0+out['e_cisd'])*x
    one, two = direct_spin1.trans_rdm12(u, r, n, ne, reorder=False)
    return max(abs(float(np.vdot(u, r))), float(abs(one).max()), float(abs(two).max()))


def replay(data, gpu=False, dense=False):
    """ORCA fixed-orbital comparisons, including explicit root fallback cases."""
    print('case                 seconds   dimension    weight      min gap     max class'
          '       dTotal    residual')
    for name, item in data['cases'].items():
        mf, ref, kw = reference(data, name, gpu)
        start = perf_counter()
        out = csf_ropt2.kernel(mf, ref, **kw)
        dt = perf_counter()-start
        err = max(abs(item['e_class'][k]-e) for k, e in out['e_class'].items())
        total = out['e_tot']-item['e_tot']
        resid = residual(mf, ref, out)
        print(f"{name:20} {dt:7.2f} {out['cisd_dimension']:11} {out['cisd_weight']:9.6f} "
              f"{out['min_gap']:12.6f} {err:13.3g} {total:12.3g} {resid:11.3g}", flush=True)
        tol = 1.e-7 if kw['cisd_density'] else 1.e-9
        if (max(err, abs(total)) > tol or resid > 1.e-8 or out['projector'] != 'sparse'
                or out['cisd_fallback_used'] != item['fallback']):
            raise AssertionError(name)
        if kw['cisd_density']:
            alt = csf_ropt2.kernel(mf, ref, **kw, metric_thresh=1.e-6)
            print(f"    Va dimension {out['dimensions']['Va']} -> {alt['dimensions']['Va']}, "
                  f"dTotal at metric threshold 1e-6 = {alt['e_tot']-item['e_tot']:.3g} Eh")
            if abs(alt['e_tot']-item['e_tot']) > 1.e-9:
                raise AssertionError('CISD density sensitivity')
        if dense and name.startswith('c2loc'):
            start = perf_counter()
            other = csf_ropt2.kernel(mf, ref, **kw, projector='dense')
            err = max(abs(other['e_class'][k]-e) for k, e in out['e_class'].items())
            print(f'    dense {perf_counter()-start:.2f} s, max class difference {err:.3g} Eh')
            if (err > 1.e-10 or abs(other['e_tot']-out['e_tot']) > 1.e-10
                    or other['dimensions'] != out['dimensions']):
                raise AssertionError(f'dense comparison failed for {name}')


def hydrogen(n):
    """Weakly interacting stretched H2 pairs with a distant He closed shell."""
    atoms = [('H', (7.5*(i//2), .1*(i % 2), (2.6+.03*(i//2))*(i % 2))) for i in range(n)]
    mol = gto.M(atom=atoms+[('He', (-7.3, .4, 1.2))], spin=n, basis='6-31g', verbose=0)
    mf = scf.ROHF(mol).run(conv_tol=1.e-12)
    c = csf_rohf.fragment_orbitals(mf, [(i, 1) for i in range(n)])
    ref = csf_rohf.scf(mf, '+-'*(n//2), mo_coeff=c, conv_tol_grad=1.e-7)
    for internal in ('cisd', 'cepa0'):
        start = perf_counter()
        result = csf_ropt2.kernel(mf, ref, internal=internal)
        dt = perf_counter()-start
        resid = residual(mf, ref, result)
        dim = result[internal+'_dimension']
        print(f"H{n}/He {internal:5} {dt:7.2f} s, rank {dim}, E = {result['e_tot']:.12f} Eh, "
              f"min gap {result['min_gap']:.5f}, residual {resid:.3g} Eh, "
              f"weight {result.get('cisd_weight', 'n/a')}", flush=True)
        if resid > 1.e-8 or result['min_gap'] <= 0.:
            raise AssertionError((n, internal))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--write-inputs', type=Path)
    group.add_argument('--seed', type=Path)
    group.add_argument('--collect', type=Path)
    group.add_argument('--hydrogen', type=int, nargs='+', choices=(8, 10, 12))
    group.add_argument('--gpu', action='store_true')
    group.add_argument('--dense', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.collect:
        if not args.output:
            parser.error('--collect needs --output')
        args.output.write_text(json.dumps(collect_large(args.collect), separators=(',', ':'))+'\n')
        return
    if args.hydrogen:
        for n in args.hydrogen:
            hydrogen(n)
        return
    data = json.loads(DATA.read_text())
    if args.write_inputs:
        for name, item in data['cases'].items():
            folder = args.write_inputs/name
            folder.mkdir(parents=True, exist_ok=True)
            (folder/'calc.inp').write_text(item['deck'])
    elif args.seed:
        write_seeds(args.seed, data)
    else:
        replay(data, gpu=args.gpu, dense=args.dense)


if __name__ == '__main__':
    main()
