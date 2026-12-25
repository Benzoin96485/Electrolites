"""Compare electrolites.epr_response with stored ORCA 7.0.0 results.

    python benchmarks/epr_response.py [name ...]     # 'gauge': hyperfine gauge correction only

The data file holds the ORCA inputs. ORCA itself is not needed. ORCA replaces
the two-electron gauge correction by screened nuclear charges, so this term
is compared with Koseki's charges (as tabulated in pyscf-properties) and the
others directly. docs/M3_EPR_RESPONSE.md discusses the differences.
"""
import json
import sys
from pathlib import Path

import numpy as np
from pyscf import dft, gto, scf
from pyscf.data import nist

from electrolites import epr_response as epr
from electrolites import somf

DATA = Path(__file__).parent / 'data' / 'epr_response_orca7.json'
GAUGE = DATA.with_name('hyperfine_gauge_orca7.json')


def reference(entry, xc):
    mol = gto.M(atom=entry['atom'], unit='B', basis='def2-svp', charge=entry['charge'],
                spin=entry['multiplicity']-1, verbose=0)
    mf = scf.UHF(mol) if xc == 'HF' else dft.UKS(mol, xc=xc.lower())
    if xc != 'HF':
        mf.grids.atom_grid = (99, 590)
    return mf.run(conv_tol=1e-12, conv_tol_grad=1e-8)


def gauge_reference(case):
    """UHF/UKS of a case in the data file of the hyperfine gauge correction."""
    return reference(case, case['xc'])


def compare_gauge():
    """Hyperfine gauge correction and orbital part for P = 1e6 MHz bohr^3."""
    print('hyperfine tensors for P = 1e6 MHz bohr^3: largest gauge term and differences')
    for c in json.loads(GAUGE.read_text())['cases']:
        mf = gauge_reference(c)
        unit = 1e6/(epr._hyperfine_unit(nist.G_ELECTRON, .5*mf.mol.spin)*.5*mf.mol.spin)
        gn = dict.fromkeys(range(mf.mol.natm), unit)
        row = []
        for ours, key in ((epr.hyperfine_gauge(mf, g_factors=gn), 'gauge'),
                          (epr.hyperfine_soc(mf, g_factors=gn), 'orbital')):
            v = [np.array(o['axes']) for o in c['nuclei']]
            row.append(max(abs(np.diag(x.T @ a @ x) - o[key]).max()
                           for x, a, o in zip(v, ours.A, c['nuclei'])))
        size = max(abs(np.array(o['gauge'])).max() for o in c['nuclei'])
        print(f"{c['name']:12s} dE {mf.e_tot - c['energy']:8.1e}  largest {size:8.3f}  "
              f'gauge {row[0]:.1e}  orbital {row[1]:.1e}', flush=True)


def screened_gauge(mf, origin):
    """ORCA's substitute for the two-electron gauge term (ppm), Z up to 10."""
    def charge(z):
        return z if z <= 2 else z*(.3 + .05*z)

    mol = mf.mol
    z = mol.atom_charges()
    if z.max() > 10:
        return None
    dms = epr._densities(mf)[1]
    out = np.zeros((3, 3))
    giao = origin is None
    with mol.with_common_orig((0, 0, 0) if giao else origin):
        for k, q in enumerate(z):
            one = mol.copy()
            one.set_rinv_origin(mol.atom_coord(k))
            name = 'int1e_giao_a11part' if giao else 'int1e_cg_a11part'
            t = 2*epr._traceless(epr._contract(one.intor(name, comp=9), dms))
            if giao:
                t += epr._contract(one.intor('int1e_a01gp', comp=9), dms)
            out += (charge(q) - q)*t
    return 1e6*nist.G_ELECTRON/mol.spin*somf.BP_PREFACTOR*out


def main(names):
    data = json.loads(DATA.read_text())
    cache = {}
    print('largest absolute difference: energy (Eh), g terms (ppm), A_orb (MHz), D (cm^-1)')
    for c in data['cases']:
        if names and c['name'] not in names:
            continue
        key = c['molecule'], c['xc']
        if key not in cache:
            cache[key] = reference(data['geometry'][c['molecule']], c['xc'])
        mf = cache[key]
        origin = {'cgo': (.3, -.2, .5), 'el': 'charge', 'spin': 'spin'}.get(c['origin'], 'giao')
        r = epr.g_tensor(mf, origin, soc=c['soc'])
        v = np.array(c['axes'])
        ours = {k: np.diag(v.T @ t @ v) for k, t in r.contributions.items()}
        names_g = {'mass': 'gRMC', 'gauge_1e': 'gDSO(1el)', 'soc_1e': 'gPSO(1el)',
                   'soc_2e': 'gPSO(2el)'}
        line = [f"{c['name']:24s} dE {mf.e_tot - c['energy']:9.1e}"]
        line += [f'{k} {abs(ours[k] - c["ppm"][o]).max():7.2f}' for k, o in names_g.items()]
        zeff = screened_gauge(mf, r.origin)
        if zeff is not None and c['origin'] != 'giao2':
            line.append('screened gauge '
                        f"{abs(np.diag(v.T @ zeff @ v) - c['ppm']['gDSO(2el)']).max():6.2f}")
        if 'A_orb' in c:
            a = epr.hyperfine_soc(mf, soc=c['soc']).A
            line.append('A %.1e' % max(
                abs(np.diag(np.array(o['axes']).T @ t @ o['axes']) - o['value']).max()
                for t, o in zip(a, c['A_orb'])))
        if 'D' in c:
            z = epr.zfs(mf, spin_spin=c['dss'],
                        formula={'cp': 'neese', 'pk': 'pederson-khanna'}[c['dsoc']])
            ref = {k: np.array(x) for k, x in c['D'].items()}
            pairs = {'soc_0': ref['alpha'] + ref['beta'], 'soc_-1': ref['alpha_beta'],
                     'soc_+1': ref['beta_alpha'], 'spin_spin': ref['spin_spin']}
            line += [f'{k} {abs(z.contributions[k] - x).max():.1e}' for k, x in pairs.items()]
            line.append(f"D {z.D_cm:.6f} ORCA {c['D_cm']:.6f}")
        print('  '.join(line), flush=True)
    if not names or 'gauge' in names:
        compare_gauge()


if __name__ == '__main__':
    main(sys.argv[1:])
