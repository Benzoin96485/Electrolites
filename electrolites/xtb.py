"""Molecular GFN-xTB on PySCF geometries, native, tblite or the xtb program.

See docs/M6_XTB.md and docs/M6_GFN.md for distinct continuum
models, state conventions, and gradient checks. No basis functions are read.
"""
from dataclasses import dataclass, replace
import json
import math
from numbers import Integral, Real
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import numpy as np
from pyscf.data import elements, nist
from scipy.constants import physical_constants

from ._gfn_sites import PointCharges

_KB = physical_constants['Boltzmann constant in eV/K'][0] / nist.HARTREE2EV
_STATES = {'gsolv': 'gsolv', 'bar1mol': 'bar1M', 'reference': 'reference'}


@dataclass(frozen=True)
class Result:
    """A checked energy (Eh), optional gradient (Eh/Bohr) and xTB properties.

    Charges and occupations in e, dipole in e Bohr, orbital energies in Eh.
    For applied pressure, pv is in GPa, volume in bohr^3 and pv_energy in Eh.
    gostshyp and gostshyp_energy use GPa and Eh respectively.
    moist_energy is the self-consistent MOIST polarization energy in Eh.
    field (au), field_origin (bohr) and field_energy (Eh) describe the
    uniform external field and its solute coupling at the final density.
    For an explicit qfield the result also reports its energy (Eh)
    and the raw quadrupole (e bohr²) about the field origin.
    point_charge_gradient is the optional site derivative in Eh/bohr.
    Native GFN also reports the embedding energy and site potentials.
    CPCM-X is a post-SCF energy, with no final-state orbital properties.
    """
    energy: float
    gradient: np.ndarray | None
    charges: np.ndarray | None
    dipole: np.ndarray | None
    orbital_energies: np.ndarray | None
    occupations: np.ndarray | None
    method: str
    backend: str
    version: str
    model: str | None
    solvent: str | float | None
    state: str | None
    gradient_method: str | None
    pv: float | None = None
    volume: float | None = None
    pv_energy: float | None = None
    gostshyp: float | None = None
    gostshyp_energy: float | None = None
    moist_energy: float | None = None
    field: tuple[float, float, float] | None = None
    field_origin: tuple[float, float, float] | None = None
    field_energy: float | None = None
    qfield: tuple[float, ...] | None = None
    qfield_energy: float | None = None
    quadrupole: np.ndarray | None = None
    point_charge_energy: float | None = None
    point_charge_gradient: np.ndarray | None = None
    point_charge_potential: np.ndarray | None = None


def _integer(name, x, low, high=2**31-1):
    if isinstance(x, bool) or not isinstance(x, Integral) or not low <= x <= high:
        raise ValueError(f'{name} must be an integer in [{low}, {high}]')
    return int(x)


def _positive(name, x):
    if isinstance(x, bool) or not isinstance(x, Real) or not math.isfinite(x) or x <= 0:
        raise ValueError(f'{name} must be finite and positive')
    return float(x)


def _molecule(mol):
    if getattr(mol, 'dimension', 0) or getattr(mol, '_ecp', {}) or getattr(mol, '_pseudo', {}):
        raise ValueError('GFN-xTB requires an isolated molecule without ECPs or pseudopotentials')
    z = np.asarray(mol.atom_charges())
    xyz = np.ascontiguousarray(mol.atom_coords(unit='Bohr'), dtype=np.float64)
    if (z.ndim != 1 or not len(z) or z.dtype.kind not in 'iu' or
            np.any(z < 1) or np.any(z > 86)):
        raise ValueError('GFN-xTB needs real atoms with integer Z from 1 to 86')
    if xyz.shape != (len(z), 3) or not np.isfinite(xyz).all():
        raise ValueError('expected finite (natm, 3) Cartesian coordinates')
    if len(np.unique(xyz, axis=0)) != len(z):
        raise ValueError('coincident nuclei')
    q = _integer('charge', mol.charge, -int(z.sum()), int(z.sum())-1)
    n = int(z.sum()) - q
    spin = _integer('spin', mol.spin, 0, n)
    if (n - spin) % 2:
        raise ValueError('charge and number of unpaired electrons are inconsistent')
    return np.ascontiguousarray(z, dtype=np.int32), xyz, q, spin


_STATIC_SURFACE_KEYS = frozenset({'cavity', 'radii_table', 'lebedev_order', 'wleb_prune',
                                  'drop_tolerance', 'cut_f', 'cut_a', 'cfc', 'blend'})


def _solvation(backend, gfn, model, solvent, state):
    if model is None:
        if solvent is not None or state != 'gsolv':
            raise ValueError('a solvent or solution state requires a model')
        return None, None
    if isinstance(model, str) and model.startswith('moist-'):
        if backend != 'native' or gfn == 0 or state != 'gsolv':
            raise ValueError("MOIST requires GFN1/2, backend='native' and the default state")
        from ._gfn_moist import resolve
        return resolve(model, solvent), None
    choices = {'tblite': ('alpb', 'ddcosmo'), 'xtb': ('alpb', 'cosmo', 'cpcmx'),
               'native': ('alpb', 'xtb-cosmo')}
    if model not in choices[backend]:
        raise ValueError(f'{backend} supports {choices[backend]}. See docs/M6_XTB.md')
    if model == 'cpcmx' and gfn != 2:
        raise ValueError('CPCM-X was parameterized for GFN2-xTB')
    if state not in _STATES or (model != 'alpb' and state != 'gsolv'):
        raise ValueError('only ALPB accepts a choice of gsolv, bar1mol or reference')
    if model == 'xtb-cosmo':
        from .gfn0_data import xtb_cosmo_name
        solvent = xtb_cosmo_name(solvent)
    elif backend == 'native':
        from .gfn_data import alpb_name
        solvent = alpb_name(solvent)
    elif model in ('ddcosmo', 'cosmo') and isinstance(solvent, Real):
        solvent = _positive('dielectric constant', solvent)
        if solvent <= 1:
            raise ValueError('dielectric constant must exceed one')
    elif isinstance(solvent, str) and re.fullmatch(r'[a-zA-Z][a-zA-Z0-9,-]*', solvent):
        solvent = solvent.lower()
    else:
        raise ValueError('supply a single solvent name or a COSMO dielectric constant')
    return solvent, state if model == 'alpb' else None


def _checked(name, x, shape):
    a = np.asarray(x, dtype=float)
    if a.shape != shape or not np.isfinite(a).all():
        raise RuntimeError(f'invalid xTB {name}, expected finite data of shape {shape}')
    return a


def _result(energy, gradient, charges, dipole, eps, occ, meta, n, q, spin, grad):
    e = float(_checked('energy', energy, ()))
    g = _checked('gradient', gradient, (n, 3)) if grad else None
    if meta['model'] == 'cpcmx':
        charges = dipole = eps = occ = None
    else:
        charges = _checked('charges', charges, (n,))
        if abs(charges.sum() - q) > max(1e-6, n*1.e-8):
            raise RuntimeError('xTB returned inconsistent total charge')
        if dipole is not None:
            dipole = _checked('dipole', dipole, (3,))
        eps = np.asarray(eps, dtype=float)
        polarized = meta['method'].startswith('sp')
        if (not eps.size or (not polarized and eps.ndim != 1) or
                (polarized and (eps.ndim != 2 or eps.shape[0] != 2))):
            raise RuntimeError('invalid xTB orbital energies')
        eps = _checked('orbital energies', eps, eps.shape)
        occ = _checked('occupations', occ, eps.shape)
        nel = round(occ.sum())
        if (abs(occ.sum() - nel) > max(1e-6, occ.size*1.e-8) or
                occ.min() < -1.e-8 or occ.max() > (1 if polarized else 2)+1.e-8 or
                nel < spin or (nel-spin) % 2 or 2*occ.shape[-1]-nel < spin or
                (polarized and abs(occ[0].sum() - occ[1].sum() - spin) > 1.e-6)):
            raise RuntimeError('invalid xTB orbital occupations or spin')
    return Result(e, g, charges, dipole, eps, occ, **meta,
                  gradient_method='analytic' if grad else None)


def _tblite(z, xyz, q, spin, meta, grad, accuracy, max_cycle, temperature):
    try:
        from tblite import library
        from tblite.interface import Calculator
    except ImportError as error:
        raise ImportError('Install electrolites[xtb] for the in-process tblite backend') from error
    version = library.get_version()
    model = meta['model']
    if version < (0, 4, 0) or (version < (0, 8, 0) and (model or meta['method'].startswith('sp'))):
        raise RuntimeError('Use tblite >= 0.4 for gas or >= 0.8 for spGFN and parameterized solvation')
    c = Calculator(meta['method'].removeprefix('sp'), z, xyz, charge=float(q), uhf=spin)
    c.set('verbosity', 0)
    c.set('accuracy', accuracy)
    c.set('max-iter', max_cycle)
    c.set('temperature', temperature * _KB)
    if meta['method'].startswith('sp'):
        c.add('spin-polarization', 1.)
    if model == 'alpb':
        c.add('alpb-solvation', meta['solvent'], meta['state'])
    if model == 'ddcosmo':
        if not library.get_feature('ddx'):
            raise RuntimeError('ddCOSMO requires a tblite build with ddX support')
        c.add('ddX-solvation', meta['solvent'], 'cosmo')
    res = c.singlepoint()
    # 0.4 prints all multipole and bond-order matrices when querying the dipole.
    dipole = res.get('dipole') if version >= (0, 8, 0) else None
    return _result(res.get('energy'), res.get('gradient') if grad else None,
                   res.get('charges'), dipole, res.get('orbital-energies'),
                   res.get('orbital-occupations'),
                   dict(meta, version='.'.join(map(str, version))), len(z), q, spin, grad)


def _engrad(path, z, xyz, energy):
    lines = [line.strip() for line in path.read_text().splitlines()
             if line.strip() and not line.lstrip().startswith('#')]
    n = len(z)
    if (len(lines) != 2 + 4*n or int(lines[0]) != n or
            not math.isclose(float(lines[1]), energy, rel_tol=0, abs_tol=1.e-9)):
        raise ValueError('inconsistent engrad size or energy')
    geom = np.array([row.split() for row in lines[2 + 3*n:]], dtype=float)
    if (geom.shape != (n, 4) or not np.array_equal(geom[:, 0], z) or
            not np.allclose(geom[:, 1:], xyz, rtol=0, atol=6.e-8)):
        raise ValueError('engrad geometry mismatch')
    return np.array(lines[2:2 + 3*n], dtype=float).reshape(n, 3)


def _parse(path, output, z, xyz, q, spin, meta, grad):
    if not re.search(r'(?m)^\s*normal termination of xtb\s*$', output):
        raise RuntimeError('xtb did not terminate normally')
    if meta['method'] != 'GFN0-xTB' and not re.search(
            r'convergence criteria satisfied after\s+\d+ iterations?', output):
        raise RuntimeError('xtb SCC convergence was not confirmed')
    model = meta['model']
    if model == 'cpcmx' and 'solvation free energy (dG_solv)' not in output:
        raise RuntimeError('CPCM-X post-SCF evaluation missing')
    if model in ('cosmo', 'alpb'):
        if not re.search(r'Solvation model:\s+' + model.upper() + r'\b', output):
            raise RuntimeError('xtb solvation model mismatch')
        if model == 'alpb':
            tag = {'gsolv': 'gsolv [1 M gas/solution]', 'bar1mol': 'gsolv [1 bar gas/1 M solution]',
                   'reference': 'gsolv=reference [X=1]'}[meta['state']]
            if tag not in output:
                raise RuntimeError('xtb ALPB reference state mismatch')
    try:
        info = json.loads((path / 'xtbout.json').read_text())
        # Only the 6.8.0 legacy GFN1/2 COSMO SCC path has been audited
        # for both direct and adjoint potentials. See docs/M6_GFN_COSMO.md.
        if model == 'cosmo' and grad and str(info['xtb version']).partition(' ')[0] != '6.8.0':
            raise ValueError("analytic COSMO gradients require xtb 6.8.0, use grad='central'")
        # JSON energy is rounded to 8 places. CPCM-X prints an intermediate
        # COSMO energy as well as the final corrected total.
        total, = re.findall(r'\|\s+TOTAL ENERGY\s+([-\d.Ee+]+)\s+Eh\s*\|', output)
        energy = float(total)
        if (not math.isclose(float(info['total energy']), energy, rel_tol=0, abs_tol=6.e-9) or
                info['method'] != meta['method'] or info['number of unpaired electrons'] != spin):
            raise ValueError('inconsistent energy, method or spin')
        gradient = _engrad(path / 'coord.engrad', z, xyz, energy) if grad else None
        occ = np.asarray(info['fractional occupation'], dtype=float)
        eps = np.asarray(info['orbital energies / eV'], dtype=float) / nist.HARTREE2EV
        if (eps.size != info['number of molecular orbitals'] or
                abs(occ.sum() - info['number of electrons']) > max(1.e-6, occ.size*1.e-8)):
            raise ValueError('inconsistent orbital or electron count')
        return _result(energy, gradient, info['partial charges'], info['dipole / a.u.'],
                       eps, occ, dict(meta, version=info['xtb version']), len(z), q, spin, grad)
    except (KeyError, ValueError, TypeError, OSError) as error:
        raise RuntimeError(f'invalid xtb output: {error}') from error


def _external(z, xyz, q, spin, meta, grad, accuracy, max_cycle, temperature,
              executable, scratch, timeout, sites=None):
    exe = shutil.which(executable or 'xtb')
    if not exe:
        raise FileNotFoundError('specify executable= or put xtb on PATH')
    cmd = [os.path.abspath(exe), 'coord', '--gfn', meta['method'][3],
           '--chrg', str(q), '--uhf', str(spin), '--etemp', str(temperature),
           '--iterations', str(max_cycle), '--acc', str(accuracy),
           '--norestart', '--parallel', '1', '--json']
    if grad:
        cmd.append('--grad')
    if meta['model']:
        cmd.extend(['--' + meta['model'], str(meta['solvent'])])
        if meta['model'] == 'alpb':
            cmd.append(_STATES[meta['state']])
    # xtb reads and writes fixed names, including restart and charge files.
    # One fresh directory per invocation also isolates displaced geometries.
    with tempfile.TemporaryDirectory(dir=scratch, prefix='electrolites-xtb-') as tmp:
        path = Path(tmp)
        coord = ''.join(f'{x:.16g} {y:.16g} {w:.16g} {elements.ELEMENTS[i].lower()}\n'
                        for i, (x, y, w) in zip(z, xyz))
        (path / 'coord').write_text('$coord\n' + coord + '$end\n')
        if sites is not None:
            sites.write_xtb(path/'charges.pc')
            (path/'control').write_text('$embedding\n input=charges.pc\n gradient=pcgrad\n$end\n')
            cmd.extend(['--input', 'control'])
        env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        job = subprocess.run(cmd, cwd=tmp, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, errors='replace', timeout=timeout)
        if job.returncode:
            raise RuntimeError(f'xtb failed (exit {job.returncode})\n{job.stdout[-900:]}')
        result = _parse(path, job.stdout, z, xyz, q, spin, meta, grad)
        if sites is not None:
            output = job.stdout
            counts = re.findall(r'# point charges\s+(\d+)', output)
            total = re.findall(r'sum of PC\s+([-\d.Ee+]+)\s+e\b', output)
            if (not re.search(r'PC potential\s+true\b', output) or counts != [str(sites.size)]
                    or len(total) != 1 or not math.isclose(float(total[0]), sites.charges.sum(),
                                                            abs_tol=6.e-8)):
                raise RuntimeError('xTB did not confirm the requested point charges')
            if grad:
                try:
                    values = np.loadtxt(path/'pcgrad', ndmin=2)
                except (OSError, ValueError) as exc:
                    raise RuntimeError('invalid xTB pcgrad') from exc
                g = _checked('pcgrad', values, (sites.size, 3))
                result = replace(result, point_charge_gradient=g)
        return result


def run(mol, gfn=2, *, backend='tblite', spin_polarized=False, model=None, solvent=None, state='gsolv',
        grad=False, step=2.e-4, accuracy=.01, max_cycle=250, temperature=300.,
        executable=None, scratch=None, timeout=None, device='cpu', pv=None, gostshyp=None,
        pressure_options=None, moist_options=None, field=None, field_origin=None, qfield=None,
        point_charges=None):
    """Run GFN0/1/2-xTB at the coordinates, charge and spin of a PySCF Mole.

    backend='native' supports GFN0/1/2 on CPU or CUDA.
    For GFN1/2, the shell-charge and multipole tolerance is accuracy*1e-8
    (capped at 1e-6). GFN0 uses a direct charge and orbital solve.
    backend='tblite' supports GFN1/2 in process. backend='xtb' runs a
    separately installed executable. All three support a named ALPB solvent.
    Use 'ddcosmo' for tblite/ddX and 'cosmo' for the legacy xtb continuum
    used by ORCA 7. Native 'xtb-cosmo' reproduces the level-specific
    xTB --cosmo model (GFN0 P16, GFN1/2 domain decomposition).
    For external COSMO, analytic gradients require GFN1/2 and xtb 6.8.0.
    CPCM-X requires the executable and GFN2. Electronic temperature
    is in K. spin_polarized=True adds the spGFN on-site spin term with tblite or native
    and returns separate alpha and beta orbitals. grad=True requests analytic
    derivatives, grad='central' an explicit two-sided energy difference
    with a step in Bohr. Native GFN1/2 support static cavity work via
    pv (GPa) and optional density compression via gostshyp (GPa).
    Native GFN1/2 also take model='moist-cpcm' and related MOIST
    methods with a solvent name or dielectric constant and moist_options.
    See docs/M6_XTB.md, docs/M6_GFN_PV.md, docs/M6_GFN_GOSTSHYP.md
    and docs/M6_GFN_MOIST.md. Native GFN1/2 also accept a uniform
    electric field in au about a fixed field_origin in bohr. For a
    quadratic potential add qfield in XX, YY, ZZ, XY, XZ, YZ order.
    For GFN1/2 with the native or xtb backend, use a PointCharges
    object to include fixed external sites. With grad='central' each
    site coordinate is also displaced independently.
    """
    gfn = _integer('gfn', gfn, 0, 2)
    if backend not in ('tblite', 'xtb', 'native'):
        raise ValueError("backend must be 'tblite', 'xtb' or 'native'")
    if point_charges is not None:
        if not isinstance(point_charges, PointCharges):
            raise ValueError('use a PointCharges object for point_charges')
        if backend == 'tblite' or gfn == 0 or model == 'cpcmx':
            raise ValueError('point charges require native or external GFN1/2 without CPCM-X')
    if moist_options is not None and not (isinstance(model, str) and model.startswith('moist-')):
        raise ValueError('moist_options require a native GFN MOIST model')
    electric = field is not None or field_origin is not None or qfield is not None
    if electric and (backend != 'native' or gfn == 0):
        raise ValueError("field, qfield and field_origin require GFN1/2 and backend='native'")
    pressure = pv is not None or gostshyp is not None or pressure_options is not None
    if pressure and (backend != 'native' or gfn == 0):
        raise ValueError("GOSTSHYP or pV work requires GFN1/2 and backend='native'")
    if device != 'cpu' and backend != 'native':
        raise ValueError("device selection requires backend='native'")
    if backend != 'xtb' and any(x is not None for x in (executable, scratch, timeout)):
        raise ValueError("executable, scratch and timeout require backend='xtb'")
    if gfn == 0 and (backend == 'tblite' or spin_polarized):
        raise ValueError("GFN0 requires native or xtb, without spin polarization")
    if not isinstance(spin_polarized, bool) or (spin_polarized and backend == 'xtb'):
        raise ValueError("spin_polarized is a bool and requires tblite or native when enabled")
    if not isinstance(grad, bool) and grad != 'central':
        raise ValueError("grad must be False, True or 'central'")
    solvent, state = _solvation(backend, gfn, model, solvent, state)
    if grad is True and (model == 'cpcmx'
                         or (backend == 'xtb' and gfn == 0 and model)):
        raise ValueError("no reliable analytic gradient for this model, use grad='central'")
    accuracy = _positive('accuracy', accuracy)
    max_cycle = _integer('max_cycle', max_cycle, 1)
    temperature = _positive('temperature', temperature)
    step = _positive('step', step)
    if timeout is not None:
        timeout = _positive('timeout', timeout)
    z, xyz, q, spin = _molecule(mol)
    method = ('sp' if spin_polarized else '') + f'GFN{gfn}-xTB'
    meta = dict(method=method, backend=backend, model=model, solvent=solvent, state=state)

    def evaluate(coords, analytic=False, sites=point_charges):
        args = (z, coords, q, spin, meta, analytic, accuracy, max_cycle, temperature)
        if backend == 'tblite':
            return _tblite(*args)
        if backend == 'native':
            system = mol if coords is xyz else mol.set_geom_(coords, unit='Bohr',
                                                            symmetry=False, inplace=False)
            if gfn == 0:
                from .gfn0 import GFN0
                mf = GFN0(system, device=device, temperature=temperature, model=model,
                          solvent=solvent, state=state or 'gsolv').run()
            else:
                from .gfn import GFN
                mf = GFN(system, gfn, device=device, spin_polarized=spin_polarized,
                         model=model, solvent=solvent, state=state or 'gsolv',
                         temperature=temperature, max_cycle=max_cycle,
                         pv=pv, gostshyp=gostshyp, pressure_options=pressure_options,
                         moist_options=moist_options, field=field, field_origin=field_origin,
                         qfield=qfield, point_charges=sites, conv_tol=min(accuracy*1.e-8, 1.e-6)).run()
            info = dict(meta, version='native')
            if sites is not None:
                pc = mf.point_charge_properties()
                info.update(point_charge_energy=pc.energy, point_charge_potential=pc.potential,
                            point_charge_gradient=pc.gradient if analytic else None)
            if electric:
                info.update(field=mf.field, field_origin=mf.field_origin,
                            field_energy=mf.components.get('field'))
            if qfield is not None:
                info.update(qfield=mf.qfield, qfield_energy=mf.components['qfield'],
                            quadrupole=mf.moments()['quadrupole'])
            if model and model.startswith('moist-'):
                info['moist_energy'] = mf.components['moist']
                info['volume'] = mf.with_solvent._host.volume()
            if pressure:
                load = mf.with_pressure
                info['volume'] = load.volume()
                if pv is not None:
                    info.update(pv=load.pv, pv_energy=load.e_pv)
                if gostshyp is not None:
                    info.update(gostshyp=load.gostshyp, gostshyp_energy=load.e_gostshyp)
            return _result(mf.e_tot, mf.gradient() if analytic else None,
                           mf.charges, mf.dipole(), mf.mo_energy, mf.mo_occ,
                           info, len(z), q, spin, analytic)
        return _external(*args, executable, scratch, timeout, sites)

    result = evaluate(xyz, grad is True)
    if grad != 'central':
        return result
    gradient = np.empty_like(xyz)
    for idx in np.ndindex(xyz.shape):
        plus, minus = xyz.copy(), xyz.copy()
        plus[idx] += step
        minus[idx] -= step
        gradient[idx] = (evaluate(plus).energy - evaluate(minus).energy) / (2*step)
    site_gradient = None
    if point_charges is not None:
        def site_energy(x):
            sites = PointCharges(x, point_charges.charges, point_charges.hardness)
            return evaluate(xyz, sites=sites).energy

        site_gradient = np.empty_like(point_charges.coords)
        for idx in np.ndindex(site_gradient.shape):
            plus, minus = point_charges.coords.copy(), point_charges.coords.copy()
            plus[idx] += step
            minus[idx] -= step
            site_gradient[idx] = (site_energy(plus)-site_energy(minus))/(2*step)
    return replace(result, gradient=gradient, gradient_method='central',
                   point_charge_gradient=site_gradient)


@dataclass(frozen=True)
class Solvation:
    """Fixed-geometry solution minus gas, retaining both calculations."""
    energy: float
    gradient: np.ndarray | None
    solution: Result
    gas: Result
    point_charge_gradient: np.ndarray | None = None


def solvation(mol, gfn=2, *, model='alpb', solvent, state='gsolv', **kwargs):
    """Compute E(solution) - E(gas) in Eh and optionally the gradient difference.

    This includes electronic relaxation in the specified model. Both calculations
    use the same geometry, backend, temperature, charge and spin.
    """
    solution = run(mol, gfn, model=model, solvent=solvent, state=state, **kwargs)
    # Remove solvent-only settings while preserving the geometry of any
    # pressure contribution in the independently relaxed reference.
    options = kwargs.pop('moist_options', None)
    if options and (kwargs.get('pv') is not None or kwargs.get('gostshyp') is not None):
        pressure = dict(kwargs.get('pressure_options') or {})
        pressure.update((k, v) for k, v in options.items() if k in _STATIC_SURFACE_KEYS)
        kwargs['pressure_options'] = pressure
    gas = run(mol, gfn, **kwargs)
    dg = None if gas.gradient is None else solution.gradient - gas.gradient
    dpc = (None if gas.point_charge_gradient is None
           else solution.point_charge_gradient-gas.point_charge_gradient)
    return Solvation(solution.energy - gas.energy, dg, solution, gas, dpc)


def as_pyscf_method(mol, gfn=2, *, grad=True, **kwargs):
    """Adapter for PySCF geometry optimizers and gradient scanners."""
    from pyscf.geomopt.addons import as_pyscf_method as wrap

    if grad is not True and grad != 'central':
        raise ValueError("optimization needs grad=True or grad='central'")

    def scan(current):
        result = run(current, gfn, grad=grad, **kwargs)
        return result.energy, result.gradient

    return wrap(mol, scan)
