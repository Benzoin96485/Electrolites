"""Spin-forbidden reaction kinetics from a starting geometry: the whole
SPINKS chain (JCTC 2026, doi:10.1021/acs.jctc.6c01615, steps 1-12) on
GPU4PySCF + Electrolites instead of ORCA + NAST.

Steps, each checkpointed in ``workdir`` and skipped on a rerun whose
inputs have not changed:

``minimum_low``, ``minimum_high``
    each state optimised (geomeTRIC, ORCA ``TightOpt`` criteria), checked
    for a lower SCF solution at the minimum, analytic Hessian, harmonic
    frequencies (an imaginary mode is followed downhill and the geometry
    re-optimised), ZPE, principal moments, point group;
``scan``
    single points of both states along the linear path between the two
    minima (aligned); the point of smallest gap, or the interpolated sign
    change, is the MECP guess;
``mecp``
    :func:`electrolites.isc.mecp.optimize` from the scan's guess and from
    any ``mecp_guesses`` (the lowest crossing is kept), restartable from
    its last geometry, with a stability check of both SCF solutions at the
    end; a saddle on the seam (an imaginary transverse frequency of the
    effective Hessian) is stepped off along its mode and the search
    continued, so the result is a minimum on the seam;
``mecp_refined`` (with ``refine`` and ``refine_mecp``, SI8)
    the MECP at the refine level, on DFT surfaces shifted by the refine -
    DFT difference at the current point, iterated until the refine-level
    gap is below ``refine_mecp_tol_cm1``; crossing, SOC and refine then
    use this point;
``crossing``
    both states' gradients and analytic Hessians at the MECP (where ORCA's
    ``SurfCrossNumFreq`` takes 6N gradients per state), and the seam
    analysis (:func:`electrolites.isc.seam.analyze`): effective Hessian,
    transverse frequencies, reduced mass, gradient quantities;
``soc``
    the high-spin ROHF at the MECP, CASCI of both spins in its SOMOs and
    the M_S-resolved SOMF coupling (:func:`electrolites.isc.soc.soc_between`,
    ``method='exact'`` by default);
``refine`` (optional, SI8)
    single-point energies of each state at its minimum and of both at the
    MECP at a higher level -- ``'nevpt2'`` (state-specific CASSCF +
    SC-NEVPT2, on the GPU; ``refine_active='avas'``: one balanced CAS(N, N)
    at every point and for both states), ``'fic-nevpt2'`` or ``'caspt2'``
    (the same CASSCF, then FIC-NEVPT2 / FIC-CASPT2 of
    :mod:`electrolites.fic_nevpt2_gpu` / :mod:`electrolites.caspt2_gpu`)
    or ``'command'``
    (any program through a JSON in / JSON out command, e.g.
    ``refine_dlpno.py`` for DLPNO-CCSD(T)); the kinetics then take their
    barrier from these energies and the ZPEs from the DFT frequencies;
``kinetics``
    LZ, WC and Zhu-Nakamura (the crossing's linear model,
    :mod:`electrolites.isc.zhu_nakamura`) probabilities, k(E) and k(T) for
    the effective, intermediate and M_S-channel couplings
    (:mod:`electrolites.isc.kinetics`), plus the
    same rates in NAST's conventions for comparison with SPINKS/NAST;
    optionally in magnetic fields (Zeeman-split crossings) -- and, after
    the run, :meth:`Workflow.isotopologue` gives the rates and KIEs of
    isotopologues from the stored Hessians.

Then ``report.txt``, ``results.json``, the NAST inputs SPINKS exports
(``nast_zpe0.inp`` with the ZPE-corrected barrier, ``nast_zpe1.inp`` with
the electronic one), and the minimum and MECP geometries as xyz.

    from electrolites.isc import workflow
    spec = workflow.Spec.from_input({'xyz': 'mn.xyz', 'charge': 0,
                                     'low': 0, 'high': 2,
                                     'method': {'xc': 'b3lyp5',
                                                'basis': 'def2-tzvp'}})
    workflow.Workflow(spec, '/pscratch/.../mn').run()

or ``python -m electrolites.isc.workflow input.json workdir``.
"""
import hashlib
import json
import math
import os
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass, field, asdict, replace, fields

import numpy as np

from electrolites.isc import electronic as el
from electrolites.isc import kinetics as K
from electrolites.isc import mecp as M
from electrolites.isc import nast_io, seam

HARTREE_KCAL = 627.509474
AUTOCM = K.AUTOCM
SOC_UNO_MAX = 16       # largest UNO active space taken without being asked

STEPS = ('minimum_low', 'minimum_high', 'scan', 'mecp', 'mecp_refined', 'crossing',
         'soc', 'refine', 'kinetics')
#: the refine step's points: (step whose geometry, the states computed there)
#: above this a^2 (weak coupling) the sloped ZN probability (NAST's formulas)
#: falls short of the exact linear model -- 0.4x a little below the crossing
#: at a^2 = 450, 0.01-0.6x at 1e6 -- while WC is exact to first order there
ZN_SLOPED_A2_MAX = 10.0

# |gap| at the DFT MECP (cm-1) above which refine() warns that E_X is rough
REFINE_GAP_WARN_CM1 = 1000.

REFINE_POINTS = (('minimum_low', ('low',)), ('minimum_high', ('high',)),
                 ('mecp', ('low', 'high')))


# ---------------------------------------------------------------------------
# input
# ---------------------------------------------------------------------------

@dataclass
class Spec:
    """Everything the workflow depends on.  ``coords`` in bohr."""
    symbols: list
    coords: np.ndarray
    low: el.State
    high: el.State
    method: el.Method = field(default_factory=el.Method)
    coords_high: np.ndarray = None      # separate start for the high spin
    opt_criteria: object = 'tight'
    opt_maxsteps: int = 200
    stability: bool = True
    imag_tol_cm1: float = 20.0          # |imaginary| below this is noise
    n_interp: int = 10
    mecp_conv: dict = None
    mecp_maxsteps: int = 150
    mecp_trust: float = 0.15
    mecp_hess0: object = 0.5            # times the identity, or 'minima'
    mecp_follow: int = 3                # imaginary transverse modes followed
    mecp_guesses: list = None           # extra MECP starts (bohr), lowest kept
    mecp_parallel: bool = False         # high-spin state on a second GPU
    mecp_gpu: str = None                # its CUDA_VISIBLE_DEVICES entry
    hessian_grid_response: bool = True  # see electronic.hessian
    hessian_sum_rule: bool = False      # the older fix without grid response
    heff_weights: str = 'lagrange'
    soc_method: str = 'exact'
    soc_active: object = 'somo'         # 'uno', 'avas', or (ncas, nelecas) on ROHF
    soc_avas_labels: list = None        # AVAS AO labels; default the metals' d shells
    soc_avas_thresh: float = 0.2        # AVAS projection threshold
    soc_uno_thresh: float = 0.02        # UNO active: thresh < n < 2 - thresh
    soc_orbitals: str = 'scf'           # 'sa-casscf': optimise them (SI8)
    soc_sa_weights: list = None         # SA-CASSCF weights (low, high); equal
    soc_device: str = 'auto'            # CASCI + SOMF integrals: cpu / gpu / auto
    soc_xc: str = 'hf'                  # SPINKS: HF-level ROHF orbitals
    reference: str = None               # 'low', 'high' or lower E + ZPE
    temperatures: list = field(default_factory=lambda: [300.0, 310.0, 320.0,
                                                        330.0, 340.0, 350.0])
    estep: float = 1.0
    nbins: int = None
    sigma: object = 1.0                 # reaction-path degeneracy or 'auto'
    kinetics: K.Options = field(default_factory=K.Options)
    refine: str = None                  # 'nevpt2', 'fic-nevpt2', 'caspt2', 'command'
    refine_command: str = None          # with {input} {output} ({isc}: this dir)
    refine_options: dict = None         # passed to the command / CASSCF + PT2
    refine_active: object = 'somo'      # PT2: 'somo', 'avas', ('avas', nelecas, ncas)
                                        # or (ncas, nelecas)
    refine_basis: object = None         # default: method.basis
    refine_mecp: bool = False           # the MECP again at the refine level
    refine_mecp_tol_cm1: float = 50.0   # (shifted DFT surfaces) until |gap| < this
    refine_mecp_maxiter: int = 6
    field_tesla: list = None            # LZ rates in these magnetic fields (SI8)
    field_g: float = K.G_ELECTRON
    field_passage: str = 'double'       # 'single': NAST's LZM
    patch: bool = True                  # electrolites.patch_all() on the GPU
    plots: bool = False                 # figures in workdir/plots (plots.py)

    def __post_init__(self):
        self.coords = np.asarray(self.coords, dtype=float).reshape(-1, 3)
        if self.coords_high is not None:
            self.coords_high = np.asarray(self.coords_high, float).reshape(-1, 3)
        if self.mecp_guesses:
            self.mecp_guesses = [np.asarray(g, float).reshape(-1, 3)
                                 for g in self.mecp_guesses]
        if len(self.symbols) != len(self.coords):
            raise ValueError('symbols and coordinates disagree')
        if self.low.charge != self.high.charge:
            raise ValueError('the two states must have the same charge')
        if self.low.spin >= self.high.spin:
            raise ValueError('low.spin must be below high.spin')
        if (self.high.spin - self.low.spin) % 2:
            raise ValueError('the two spins must differ by an integer S')
        if self.low.label == self.high.label:
            self.high = replace(self.high, label=self.high.label + '_high')

    def to_dict(self):
        d = {}
        for f in fields(self):
            v = getattr(self, f.name)
            if hasattr(v, 'to_dict'):
                v = v.to_dict()
            elif isinstance(v, K.Options):
                v = asdict(v)
            elif isinstance(v, np.ndarray):
                v = v.tolist()
            elif f.name == 'mecp_guesses' and v:
                v = [np.asarray(g).tolist() for g in v]
            d[f.name] = v
        d['kinetics'] = asdict(self.kinetics)
        return d

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        d['low'] = el.State(**d['low'])
        d['high'] = el.State(**d['high'])
        d['method'] = el.Method(**d.get('method', {}))
        d['kinetics'] = K.Options(**d.get('kinetics', {}))
        return cls(**d)

    @classmethod
    def from_input(cls, inp, base_dir='.'):
        """From a user input dict (JSON/TOML): ``xyz`` (file, angstrom) or
        ``atoms`` ([[symbol, x, y, z], ...] angstrom), ``charge``, ``low``
        and ``high`` (2S, or a dict of :class:`~electrolites.isc.electronic.State`
        fields), ``method`` (dict of :class:`~electrolites.isc.electronic.Method`
        fields), ``xyz_high`` (optional), ``mecp_guesses`` (optional list of
        xyz files) and any other :class:`Spec` field."""
        inp = dict(inp)
        charge = inp.pop('charge', 0)
        if inp.get('mecp_guesses'):
            inp['mecp_guesses'] = [
                read_xyz(p if os.path.isabs(p) else os.path.join(base_dir, p))[1]
                if isinstance(p, str) else p for p in inp['mecp_guesses']]

        def geom(key, atoms_key):
            if key in inp:
                path = inp.pop(key)
                path = path if os.path.isabs(path) else os.path.join(base_dir, path)
                return read_xyz(path)
            if atoms_key in inp:
                rows = inp.pop(atoms_key)
                return [r[0] for r in rows], np.array([r[1:4] for r in rows], float) / el.BOHR
            return None, None

        sym, x = geom('xyz', 'atoms')
        if sym is None:
            raise ValueError('give the geometry as "xyz" or "atoms"')
        _, xh = geom('xyz_high', 'atoms_high')

        def state(v):
            if isinstance(v, dict):
                return el.State(**dict({'charge': charge}, **v))
            return el.State(spin=int(v), charge=charge)

        low, high = state(inp.pop('low')), state(inp.pop('high'))
        method = el.Method(**inp.pop('method', {}))
        kin = K.Options(**inp.pop('kinetics', {}))
        return cls(symbols=sym, coords=x, low=low, high=high, method=method,
                   coords_high=xh, kinetics=kin, **inp)


#: isotope masses (daltons; AME2020 via NIST) for Workflow.isotopologue
ISOTOPE_MASSES = {
    ('H', '1H'): 1.00782503223, ('H', 'D'): 2.01410177812,
    ('H', '2H'): 2.01410177812, ('H', 'T'): 3.0160492779,
    ('H', '3H'): 3.0160492779, ('C', '12C'): 12.0, ('C', '13C'): 13.00335483507,
    ('N', '14N'): 14.00307400443, ('N', '15N'): 15.00010889888,
    ('O', '16O'): 15.99491461957, ('O', '17O'): 16.99913175650,
    ('O', '18O'): 17.99915961286, ('S', '32S'): 31.9720711744,
    ('S', '34S'): 33.967867004, ('Cl', '35Cl'): 34.968852682,
    ('Cl', '37Cl'): 36.965902602, ('Br', '79Br'): 78.9183376,
    ('Br', '81Br'): 80.9162897, ('Fe', '54Fe'): 53.9396090,
    ('Fe', '56Fe'): 55.9349363, ('Fe', '57Fe'): 56.9353928,
}


def isotope_mass(symbol, iso):
    """A mass in daltons: ``iso`` itself if it is a number, else its
    entry in :data:`ISOTOPE_MASSES` for the element ``symbol``."""
    if isinstance(iso, (int, float, np.floating)):
        return float(iso)
    key = (symbol.capitalize(), str(iso))
    if key not in ISOTOPE_MASSES:
        raise KeyError(f'no mass for {iso!r} of {symbol}: give it in daltons')
    return ISOTOPE_MASSES[key]


def read_xyz(path):
    """(symbols, coords bohr) from an xyz file (angstrom)."""
    with open(path) as f:
        lines = f.read().splitlines()
    n = int(lines[0].split()[0])
    sym, xyz = [], []
    for line in lines[2:2 + n]:
        p = line.split()
        sym.append(p[0])
        xyz.append([float(v) for v in p[1:4]])
    return sym, np.array(xyz) / el.BOHR


def write_xyz(path, symbols, coords_bohr, comment=''):
    x = np.asarray(coords_bohr).reshape(-1, 3) * el.BOHR
    with open(path, 'w') as f:
        f.write(f'{len(symbols)}\n{comment}\n')
        for s, c in zip(symbols, x):
            f.write(f'{s:<3s} {c[0]:17.10f} {c[1]:17.10f} {c[2]:17.10f}\n')


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _jsonable(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, complex):
        return [v.real, v.imag]
    if hasattr(v, 'to_dict'):
        return v.to_dict()
    raise TypeError(f'not JSON serialisable: {type(v)}')


def _fingerprint(obj):
    text = json.dumps(obj, sort_keys=True, default=_jsonable)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _lowest_mode(h, masses, coords):
    """Cartesian direction (unit max-atom displacement) of the lowest
    projected normal mode."""
    m3 = np.repeat(masses, 3)
    sq = np.sqrt(m3)
    z = seam.trans_rot_basis(coords, masses)
    q, _ = np.linalg.qr(np.column_stack([z, np.eye(m3.size)]))
    q = q[:, z.shape[1]:]
    hq = q.T @ (h / np.outer(sq, sq)) @ q
    w, v = np.linalg.eigh(0.5 * (hq + hq.T))
    d = (q @ v[:, 0]) / sq
    d = d.reshape(-1, 3)
    return d / np.max(np.linalg.norm(d, axis=1))


def metal_d_labels(symbols):
    """AVAS labels of the open d shells of the transition metals among
    ``symbols``: 3d for Sc-Zn, 4d for Y-Cd, 5d for Hf-Hg (and La)."""
    from pyscf.data.elements import charge as nuc_charge
    out = []
    for sym in dict.fromkeys(symbols):
        z = nuc_charge(sym)
        shell = ('3d' if 21 <= z <= 30 else '4d' if 39 <= z <= 48
                 else '5d' if z == 57 or 72 <= z <= 80 else None)
        if shell:
            out.append(f'{sym} {shell}')
    return out


def _group_channels(channels, rtol=1e-6):
    """Symmetry-equivalent M_S channels ((M, M') ~ (-M, -M')) grouped:
    [{'label', 'members', 'soc_cm1'}], strongest first."""
    groups = {}
    for m, mp, h in channels:
        key = max((m, mp), (-m, -mp))
        g = groups.setdefault(key, {'members': [], 'values': []})
        g['members'].append((m, mp))
        g['values'].append(h)
    out = []
    for (m, mp), g in groups.items():
        vals = np.array(g['values'])
        if vals.max() - vals.min() > rtol * max(vals.max(), 1e-30):
            for (a, b), v in zip(g['members'], vals):
                out.append({'label': f'{a:+g}->{b:+g}', 'members': [(a, b)],
                            'soc_cm1': float(v)})
            continue
        lab = ', '.join(f'{a:+g}->{b:+g}' for a, b in g['members'])
        out.append({'label': lab, 'members': g['members'],
                    'soc_cm1': float(vals.mean())})
    out.sort(key=lambda c: -c['soc_cm1'])
    return out


class _Shifted:
    """A state callable (:func:`mecp.scanner`) with a constant added to its
    energy: the shifted surfaces of :meth:`Workflow.mecp_refined`."""

    def __init__(self, f, shift):
        self.f, self.shift = f, float(shift)

    def __call__(self, x):
        e, g = self.f(x)
        return e + self.shift, g

    @property
    def last(self):
        return getattr(self.f, 'last', None)


#: refine levels done in-process: CASSCF + this second-order theory
REFINE_MRPT2 = ('nevpt2', 'fic-nevpt2', 'caspt2')


def _refine_mrpt2(how):
    return (how or '').lower() in REFINE_MRPT2


def _refine_avas(a):
    """refine_active 'avas' or ('avas', nelecas, ncas)?"""
    if isinstance(a, str):
        return a.lower() == 'avas'
    return (isinstance(a, (list, tuple)) and len(a) == 3 and isinstance(a[0], str)
            and a[0].lower() == 'avas')


#: active natural occupations beyond these mark an orbital that is active in
#: name only (Mn(CO)5Br's singlet in AVAS CAS(8,6): 1.9993, no metal weight):
#: its rotations with the core barely change the energy, and the CASSCF
#: wanders (see :meth:`Workflow._refine_mrpt2`)
REFINE_OCC_WARN = (0.002, 1.998)


def crossing_analysis(mf_low, mf_high, symbols, coords, masses,
                      weights='lagrange', log=None, grid_response=True,
                      sum_rule=False):
    """SI5, the crossing point's vibrational data: both states' gradients
    and analytic Hessians at the MECP ``coords`` (converged ``mf_low``,
    ``mf_high`` there), the seam analysis
    (:func:`electrolites.isc.seam.analyze`), principal moments and point
    group.  Returns (data, arrays) as the workflow stores them."""
    say = log or (lambda s: None)
    t0 = time.time()
    g = {'low': el.gradient(mf_low), 'high': el.gradient(mf_high)}
    h, viol = {}, {}
    for role, mf in (('low', mf_low), ('high', mf_high)):
        t1 = time.time()
        info = {}
        h[role] = el.hessian(mf, grid_response=grid_response,
                             sum_rule=sum_rule, info=info)
        viol[role] = info['translational_violation']
        say(f'{role}-spin Hessian {time.time() - t1:.1f} s'
            + (' (grid response)' if grid_response else '')
            + f', translational sum rule off by {viol[role]:.1e} Eh/bohr^2'
            + (' (imposed)' if sum_rule else ''))
    sa = seam.analyze(h['low'], h['high'], g['low'], g['high'], masses, coords,
                      weights=weights)
    g1, g2 = g['low'].ravel(), g['high'].ravel()
    group = el.point_group(symbols, coords)
    sigma, chiral = el.symmetry_number(group)
    data = dict(energy=0.5 * float(mf_low.e_tot + mf_high.e_tot),
                gap_cm1=float(mf_low.e_tot - mf_high.e_tot) * AUTOCM,
                grad=sa.grad, gradmean=sa.gradmean,
                gradmean_norms=sa.gradmean_norms, redmass_amu=sa.redmass_amu,
                kind=sa.kind, lam=sa.lam, grad_norms=list(sa.norms),
                cos_g=float(g1 @ g2 / np.linalg.norm(g1) / np.linalg.norm(g2)),
                frequencies_cm1=sa.frequencies_cm1, imaginary_cm1=sa.imaginary_cm1,
                zpe_cm1=0.5 * float(sa.frequencies_cm1[sa.frequencies_cm1 > 0].sum()),
                inertia_amu_bohr2=seam.principal_moments(coords, masses),
                point_group=group, symmetry_number=sigma, chiral=chiral,
                weights=weights, translational_violation=viol,
                grid_response=grid_response, sum_rule=sum_rule,
                seconds=time.time() - t0)
    arrays = {'g_low': g['low'], 'g_high': g['high'], 'h_low': h['low'],
              'h_high': h['high'], 'rc_cart': sa.rc_cart,
              'mode_lowest': _lowest_transverse_mode(sa, masses)}
    return data, arrays


def _lowest_transverse_mode(sa, masses):
    """Cartesian direction (unit max-atom displacement) of the lowest
    transverse mode of a :class:`~electrolites.isc.seam.SeamAnalysis`."""
    q, hmw = sa.extra['transverse_basis'], sa.extra['heff_mw']
    hq = q.T @ hmw @ q
    w, v = np.linalg.eigh(0.5 * (hq + hq.T))
    d = ((q @ v[:, 0]) / np.sqrt(np.repeat(masses, 3))).reshape(-1, 3)
    return d / np.max(np.linalg.norm(d, axis=1))


# ---------------------------------------------------------------------------
# the workflow
# ---------------------------------------------------------------------------

class Workflow:
    """Run or resume the chain in ``workdir`` (see the module docstring).

    ``results[step]`` holds each step's data (dicts of plain values and
    numpy arrays), whether computed now or read from the checkpoint."""

    def __init__(self, spec, workdir, log=True):
        self.spec = spec
        self.workdir = os.path.abspath(workdir)
        os.makedirs(self.workdir, exist_ok=True)
        self.results = {}
        self._fps = {}
        self._mf = {}
        self._echo = log
        self.masses = None
        if spec.method.device == 'gpu' and spec.patch:
            import electrolites
            electrolites.patch_all()
        with open(self._path('spec.json'), 'w') as f:
            json.dump(spec.to_dict(), f, indent=1, default=_jsonable)

    # -- bookkeeping --------------------------------------------------------

    def _path(self, name):
        return os.path.join(self.workdir, name)

    @property
    def _hkw(self):
        """The Hessian options of :func:`electrolites.isc.electronic.hessian`."""
        return dict(grid_response=self.spec.hessian_grid_response,
                    sum_rule=self.spec.hessian_sum_rule)

    def log(self, msg):
        line = f'[{time.strftime("%H:%M:%S")}] {msg}'
        if self._echo:
            print(line, flush=True)
        with open(self._path('workflow.log'), 'a') as f:
            f.write(line + '\n')

    def fingerprint(self, step):
        """Hash of the spec fields and upstream steps ``step`` depends on."""
        if step in self._fps:
            return self._fps[step]
        sp = self.spec
        common = dict(symbols=sp.symbols, method=sp.method.to_dict())
        if step in ('minimum_low', 'minimum_high'):
            role = step.split('_')[1]
            st = sp.low if role == 'low' else sp.high
            x0 = sp.coords_high if (role == 'high' and sp.coords_high is not None) \
                else sp.coords
            parts = dict(common, state=st.to_dict(), coords=np.round(x0, 10),
                         crit=sp.opt_criteria, maxsteps=sp.opt_maxsteps,
                         stab=sp.stability, imag=sp.imag_tol_cm1,
                         **self._hkw)
        elif step == 'scan':
            parts = dict(up=[self.fingerprint('minimum_low'),
                             self.fingerprint('minimum_high')], n=sp.n_interp)
        elif step == 'mecp':
            parts = dict(up=self.fingerprint('scan'), conv=sp.mecp_conv,
                         maxsteps=sp.mecp_maxsteps, trust=sp.mecp_trust,
                         stab=sp.stability, hess0=sp.mecp_hess0,
                         follow=sp.mecp_follow,
                         guesses=[np.round(g, 10) for g in sp.mecp_guesses or []])
            if sp.mecp_follow:
                parts.update(imag=sp.imag_tol_cm1, w=sp.heff_weights, **self._hkw)
        elif step == 'mecp_refined':
            parts = dict(up=self.fingerprint('mecp'), how=sp.refine,
                         cmd=sp.refine_command, opt=sp.refine_options,
                         act=sp.refine_active, basis=sp.refine_basis,
                         tol=sp.refine_mecp_tol_cm1, it=sp.refine_mecp_maxiter)
            if _refine_mrpt2(sp.refine) and _refine_avas(sp.refine_active):
                parts['avas'] = [sp.soc_avas_labels, sp.soc_avas_thresh, 'fixed']
        elif step == 'crossing':
            parts = dict(up=self.fingerprint(self._mecp_step()), w=sp.heff_weights,
                         **self._hkw)
        elif step == 'soc':
            parts = dict(up=self.fingerprint(self._mecp_step()), m=sp.soc_method,
                         act=sp.soc_active, xc=sp.soc_xc, stab=sp.stability)
            if self._soc_uno():
                parts['uno'] = sp.soc_uno_thresh
            if sp.soc_active == 'avas':
                parts['avas'] = [sp.soc_avas_labels, sp.soc_avas_thresh]
            if sp.soc_orbitals != 'scf':
                parts.update(orb=sp.soc_orbitals, saw=sp.soc_sa_weights)
        elif step == 'refine':
            parts = dict(up=[self.fingerprint(s) for s in
                             ('minimum_low', 'minimum_high', self._mecp_step())],
                         how=sp.refine, cmd=sp.refine_command,
                         opt=sp.refine_options, act=sp.refine_active,
                         basis=sp.refine_basis)
            if _refine_mrpt2(sp.refine) and _refine_avas(sp.refine_active):
                # 'fixed': one CAS(N, N) for every point and state (since
                # 2026-12-03; before, AVAS ran per point on the high-spin ROHF)
                parts['avas'] = [sp.soc_avas_labels, sp.soc_avas_thresh, 'fixed']
        elif step == 'kinetics':
            parts = dict(up=[self.fingerprint(s) for s in
                             ('minimum_low', 'minimum_high', 'crossing', 'soc')]
                         + ([self.fingerprint('refine')] if sp.refine else []),
                         ref=sp.reference, t=list(sp.temperatures),
                         estep=sp.estep, nbins=sp.nbins, sigma=sp.sigma,
                         opt=asdict(sp.kinetics), imag=sp.imag_tol_cm1)
            if sp.field_tesla:
                parts.update(field=[float(b) for b in sp.field_tesla],
                             g=sp.field_g, passage=sp.field_passage)
        else:
            raise KeyError(step)
        self._fps[step] = _fingerprint(parts)
        return self._fps[step]

    def _save(self, step, data, arrays=None):
        fp = self.fingerprint(step)
        arrays = arrays or {}
        tmp = self._path(f'.{step}.npz')
        np.savez(tmp, **arrays)
        os.replace(tmp, self._path(f'{step}.npz'))
        tmp = self._path(f'.{step}.json')
        with open(tmp, 'w') as f:
            json.dump({'step': step, 'fingerprint': fp, 'data': data,
                       'arrays': sorted(arrays)}, f, indent=1,
                      default=_jsonable)
        os.replace(tmp, self._path(f'{step}.json'))
        prog = self._path(f'{step}.progress.json')
        if os.path.exists(prog):
            os.remove(prog)
        out = dict(data)
        out.update(arrays)
        self.results[step] = out
        return out

    def _load(self, step):
        path = self._path(f'{step}.json')
        if not os.path.exists(path):
            return None
        with open(path) as f:
            rec = json.load(f)
        if rec.get('fingerprint') != self.fingerprint(step):
            self.log(f'{step}: checkpoint is for other inputs, recomputing')
            return None
        out = dict(rec['data'])
        if rec['arrays']:
            with np.load(self._path(f'{step}.npz')) as z:
                out.update({k: z[k] for k in z.files})
        self.results[step] = out
        return out

    def _progress(self, step, coords=None, info=None, with_info=False):
        """Read (``coords`` None) or write an in-step restart point."""
        path = self._path(f'{step}.progress.json')
        if coords is None:
            rec = None
            if os.path.exists(path):
                with open(path) as f:
                    rec = json.load(f)
                if rec.get('fingerprint') != self.fingerprint(step):
                    rec = None
            if rec is None:
                return (None, None) if with_info else None
            x = np.array(rec['coords'])
            return (x, rec.get('info')) if with_info else x
        tmp = path + '.tmp'
        with open(tmp, 'w') as f:
            json.dump({'fingerprint': self.fingerprint(step),
                       'coords': np.asarray(coords).tolist(), 'info': info},
                      f, default=_jsonable)
        os.replace(tmp, path)

    def _scf(self, state, coords, dm0=None, stability=None, method=None):
        method = self.spec.method if method is None else method
        stab = self.spec.stability if stability is None else stability
        mol = el.build_mol(self.spec.symbols, coords, state, method)
        mf = el.make_scf(mol, state, method)
        info = el.run_scf(mf, dm0=dm0, stability=stab, log=self.log)
        if not info['converged']:
            raise RuntimeError(f'{state.label}: SCF did not converge')
        if self.masses is None:
            self.masses = el.masses(mol)
        mf.info = info
        return mf

    def _state(self, role):
        return self.spec.low if role == 'low' else self.spec.high

    # -- steps --------------------------------------------------------------

    def run(self, until=None):
        t0 = time.time()
        if until is None or STEPS.index(until) >= STEPS.index('soc'):
            self._check_soc_ecp()
        for step in STEPS:
            getattr(self, step)()
            if step == until:
                break
        if until is None or until == 'kinetics':
            self.write_outputs()
        self.log(f'done in {time.time() - t0:.1f} s')
        return self.results

    def minimum_low(self):
        return self._minimum('low')

    def minimum_high(self):
        return self._minimum('high')

    def _minimum(self, role):
        step = f'minimum_{role}'
        r = self._load(step)
        if r is not None:
            return r
        sp, st = self.spec, self._state(role)
        x = sp.coords_high if (role == 'high' and sp.coords_high is not None) \
            else sp.coords
        back = self._progress(step)
        if back is not None:
            self.log(f'{step}: resuming from the last optimisation step')
            x = back
        t0 = time.time()
        dm = None
        nsteps = 0
        for attempt in range(4):
            mf = self._scf(st, x, dm0=dm)
            self.log(f'{step}: {st.label} E {mf.e_tot:.10f} <S^2> '
                     f'{mf.info["s2"]:.4f}; optimising')
            conv, x, n, last = el.optimize(
                mf, sp.opt_criteria, sp.opt_maxsteps,
                callback=lambda c, e: self._progress(step, c, {'energy': e}),
                logfile=self._path(f'{step}.geometric.log'))
            nsteps += n
            if not conv:
                raise RuntimeError(f'{step}: geometry optimisation did not '
                                   f'converge in {sp.opt_maxsteps} steps')
            mf = self._scf(st, x, dm0=last.make_rdm1())
            if mf.info.get('restarts') and attempt < 3:
                self.log(f'{step}: a lower SCF solution at the optimised '
                         'geometry; re-optimising from it')
                dm = mf.make_rdm1()
                continue
            t1 = time.time()
            hinfo = {}
            h = el.hessian(mf, info=hinfo, **self._hkw)
            freqs = seam.harmonic_frequencies(h, self.masses, x)
            self.log(f'{step}: {n} gradients, Hessian {time.time() - t1:.1f} s '
                     f'(translational sum rule off by '
                     f'{hinfo["translational_violation"]:.1e}), '
                     f'lowest frequencies {np.round(freqs[:3], 1)}')
            if freqs[0] < -sp.imag_tol_cm1 and attempt < 3:
                d = _lowest_mode(h, self.masses, x)
                self.log(f'{step}: imaginary mode {freqs[0]:.1f} cm-1; '
                         'displacing 0.1 bohr along it and re-optimising')
                x = x + 0.1 * d
                dm = mf.make_rdm1()
                continue
            break
        real = freqs[freqs > 0]
        group = el.point_group(sp.symbols, x)
        sigma, chiral = el.symmetry_number(group)
        data = dict(label=st.label, spin=st.spin, energy=float(mf.e_tot),
                    s2=mf.info['s2'], scf=mf.info, nsteps=nsteps,
                    frequencies_cm1=freqs, n_imaginary=int(np.sum(freqs < -sp.imag_tol_cm1)),
                    zpe_cm1=0.5 * float(real.sum()),
                    inertia_amu_bohr2=seam.principal_moments(x, self.masses),
                    point_group=group, symmetry_number=sigma, chiral=chiral,
                    translational_violation=hinfo['translational_violation'],
                    seconds=time.time() - t0, **self._hkw)
        data['zpe_eh'] = data['zpe_cm1'] / AUTOCM
        self.log(f'{step}: E {data["energy"]:.10f}, ZPE {data["zpe_cm1"]:.1f} cm-1, '
                 f'{group}, {time.time() - t0:.1f} s')
        write_xyz(self._path(f'{step}.xyz'), sp.symbols, x,
                  f'{st.label} minimum E = {data["energy"]:.10f}')
        return self._save(step, data, {'coords': x, 'hessian': h,
                                       'dm': np.asarray(el._np(mf.make_rdm1()))})

    def scan(self):
        r = self._load('scan')
        if r is not None:
            return r
        sp = self.spec
        lo, hi = self.minimum_low(), self.minimum_high()
        if self.masses is None:
            self.masses = el.masses(el.build_mol(sp.symbols, lo['coords'], sp.low, sp.method))
        xa = lo['coords']
        xb = el.kabsch(xa, hi['coords'], self.masses)
        lams = np.linspace(0.0, 1.0, sp.n_interp)
        t0 = time.time()
        e = np.zeros((sp.n_interp, 2))
        s2 = np.zeros((sp.n_interp, 2))
        dms = {}
        # each state walks away from its own minimum
        for col, (role, order) in enumerate((('low', range(sp.n_interp)),
                                             ('high', range(sp.n_interp - 1, -1, -1)))):
            st = self._state(role)
            dm = (lo if role == 'low' else hi)['dm']
            for i in order:
                x = (1.0 - lams[i]) * xa + lams[i] * xb
                mf = self._scf(st, x, dm0=dm, stability=False)
                dm = mf.make_rdm1()
                e[i, col], s2[i, col] = mf.e_tot, mf.info['s2']
                dms[(role, i)] = np.asarray(el._np(dm))
        gap = e[:, 0] - e[:, 1]
        best = int(np.argmin(np.abs(gap)))
        guess = (1.0 - lams[best]) * xa + lams[best] * xb
        how = f'smallest |gap| at lambda {lams[best]:.4f}'
        cross = np.nonzero(np.sign(gap[:-1]) * np.sign(gap[1:]) < 0)[0]
        if cross.size:
            i = int(cross[np.argmin(np.abs(gap[cross]) + np.abs(gap[cross + 1]))])
            t = gap[i] / (gap[i] - gap[i + 1])
            lam = lams[i] + t * (lams[i + 1] - lams[i])
            guess = (1.0 - lam) * xa + lam * xb
            best = i if t < 0.5 else i + 1
            how = f'gap changes sign: lambda {lam:.4f} (linear in the gap)'
        self.log(f'scan: {sp.n_interp} points, {time.time() - t0:.1f} s; {how}; '
                 f'gap there {gap[best] * AUTOCM:.1f} cm-1 at the nearest point')
        write_xyz(self._path('mecp_guess.xyz'), sp.symbols, guess, how)
        data = dict(lambdas=lams, e_low=e[:, 0], e_high=e[:, 1], gap_cm1=gap * AUTOCM,
                    s2_low=s2[:, 0], s2_high=s2[:, 1], best=best, how=how)
        return self._save('scan', data, {'guess': guess, 'dm_low': dms[('low', best)],
                                         'dm_high': dms[('high', best)],
                                         'xa': xa, 'xb': xb})

    def mecp(self):
        r = self._load('mecp')
        if r is not None:
            return r
        sp = self.spec
        sc = self.scan()
        starts = [('scan', sc['guess'], {'low': sc['dm_low'], 'high': sc['dm_high']})]
        for i, g in enumerate(sp.mecp_guesses or []):
            starts.append((f'guess {i + 1}', g, {'low': None, 'high': None}))
        back, info = self._progress('mecp', with_info=True)
        info = info or {}
        done = list(info.get('done', []))
        t0 = time.time()
        self._cand = {}
        for k, (name, x, dm) in enumerate(starts):
            if k < len(done):
                continue
            if back is not None and info.get('start', 0) == k:
                self.log(f'mecp: resuming the search from {name} at its last step')
                x, dm = back, {'low': None, 'high': None}
            done.append(self._mecp_from(name, k, x, dm, done))
        best = min(range(len(done)), key=lambda i: done[i]['energy'])
        x = np.asarray(done[best]['coords'])
        if best in self._cand:
            mfs, cross, hist = self._cand[best]
        else:       # found before a restart: SCF there again
            mfs = {role: self._scf(self._state(role), x) for role in ('low', 'high')}
            cross, hist = None, []
        self._mf['mecp'] = mfs
        self._cross_cache = (x, cross) if cross is not None else None
        e_lo, e_hi = mfs['low'].e_tot, mfs['high'].e_tot
        data = dict(e_low=float(e_lo), e_high=float(e_hi),
                    gap_cm1=float(e_lo - e_hi) * AUTOCM,
                    s2_low=mfs['low'].info['s2'], s2_high=mfs['high'].info['s2'],
                    scf_low=mfs['low'].info, scf_high=mfs['high'].info,
                    nsteps=done[best]['nsteps'], converged=True, start=done[best]['name'],
                    seam_saddles=done[best]['saddles'],
                    candidates=[{k: v for k, v in c.items() if k != 'coords'}
                                for c in done],
                    history=[{k: v for k, v in h.items()} for h in hist],
                    seconds=time.time() - t0)
        if len(done) > 1:
            self.log('mecp: lowest from ' + done[best]['name'] + '; ' + ', '.join(
                f'{c["name"]} {(c["energy"] - done[best]["energy"]) * AUTOCM:+.1f} cm-1'
                for c in done))
        self.log(f'mecp: E {e_lo:.10f} / {e_hi:.10f}, gap {data["gap_cm1"]:.2e} cm-1, '
                 f'{data["nsteps"]} steps, {data["seconds"]:.1f} s')
        if mfs['low'].info.get('stable_external') is False:
            self.log(f'mecp: note -- the closed-shell {sp.low.label} is RHF -> UHF '
                     'unstable at the MECP (a broken-symmetry determinant lies lower)')
        # a crossing below a minimum: that state's surface goes lower than its
        # optimised "minimum", which is then not the lowest one
        data['below_minimum'] = [
            role for role in ('low', 'high')
            if data[f'e_{role}'] < self._minimum(role)['energy'] - 1e-6]
        for role in data['below_minimum']:
            self.log(f'mecp: WARNING the crossing lies below the {self._state(role).label} '
                     'minimum -- that minimum is not the lowest; optimise the state again '
                     f'from mecp.xyz (xyz_high / xyz) and rerun')
        write_xyz(self._path('mecp.xyz'), sp.symbols, x,
                  f'MECP E = {e_lo:.10f} {e_hi:.10f}')
        return self._save('mecp', data, {
            'coords': x, 'dm_low': np.asarray(el._np(mfs['low'].make_rdm1())),
            'dm_high': np.asarray(el._np(mfs['high'].make_rdm1()))})

    def _mecp_from(self, name, k, x, dm, done):
        """One MECP search from ``x``: optimise, check the SCF solutions,
        and (``mecp_follow``) step off a saddle on the seam -- an imaginary
        transverse frequency -- 0.1 bohr along its mode, downhill in the mean
        energy, and optimise again.  Returns the plain-JSON record kept in
        the progress file; the SCF objects and the crossing analysis stay in
        ``self._cand[k]``."""
        sp = self.spec
        tag = 'mecp: ' if not sp.mecp_guesses else f'mecp ({name}): '
        hess0 = self._mecp_hess0(self.scan())
        t0 = time.time()
        total, restarts, saddles = 0, 0, []
        while True:
            mfs = {role: self._scf(self._state(role), x, dm0=dm[role])
                   for role in ('low', 'high')}
            scanners = {role: M.scanner(mf) for role, mf in mfs.items()}
            remote = self._remote('high', x, mfs['high']) if sp.mecp_parallel else None
            if remote is not None:
                scanners['high'] = remote
            try:
                res = M.optimize(scanners['low'], scanners['high'], x,
                                 maxsteps=sp.mecp_maxsteps, conv=sp.mecp_conv,
                                 trust=sp.mecp_trust, hess0=hess0,
                                 log=lambda m: self.log(tag + m),
                                 callback=lambda c, rec: self._progress(
                                     'mecp', c, {'start': k, 'done': done, 'step': rec}))
                dm = {role: (sc.make_rdm1() if sc is remote
                             else sc.scanner.base.make_rdm1())
                      for role, sc in scanners.items()}
            finally:
                if remote is not None:
                    remote.close()
            total += res.nsteps
            x = res.coords
            if not res.converged:
                raise RuntimeError(f'MECP ({name}) not converged in '
                                   f'{sp.mecp_maxsteps} steps')
            mfs = {role: self._scf(self._state(role), x, dm0=dm[role])
                   for role in ('low', 'high')}
            if any(mf.info.get('restarts') for mf in mfs.values()) and restarts < 3:
                restarts += 1
                self.log(tag + 'a lower SCF solution at the MECP; re-optimising')
                dm = {role: mf.make_rdm1() for role, mf in mfs.items()}
                continue
            cross = None
            if sp.mecp_follow:
                cross = crossing_analysis(mfs['low'], mfs['high'], sp.symbols, x,
                                          self.masses, sp.heff_weights, **self._hkw)
                imag = np.asarray(cross[0]['imaginary_cm1'])
                if (imag.size and imag.min() < -sp.imag_tol_cm1
                        and len(saddles) < sp.mecp_follow):
                    e = 0.5 * float(mfs['low'].e_tot + mfs['high'].e_tot)
                    saddles.append(dict(energy=e, imaginary_cm1=imag.tolist(),
                                        point_group=cross[0]['point_group'],
                                        nsteps=total))
                    self.log(tag + f'a saddle on the seam: E {e:.10f}, imaginary '
                             f'transverse {np.round(imag, 1).tolist()} cm-1, '
                             f'{cross[0]["point_group"]}; stepping off it')
                    x, dm = self._downhill(x, cross[1]['mode_lowest'], mfs)
                    continue
            break
        e = 0.5 * float(mfs['low'].e_tot + mfs['high'].e_tot)
        self._cand[k] = (mfs, cross, res.history)
        if sp.mecp_guesses:
            self.log(tag + f'E {e:.10f}, {total} steps, {time.time() - t0:.1f} s')
        return dict(name=name, energy=e, e_low=float(mfs['low'].e_tot),
                    e_high=float(mfs['high'].e_tot), nsteps=total, saddles=saddles,
                    imaginary_cm1=(list(cross[0]['imaginary_cm1'])
                                   if cross is not None else None),
                    coords=np.asarray(x).tolist(), seconds=time.time() - t0)

    def _remote(self, role, x, mf):
        """``role``'s state as a :class:`~electrolites.isc.remote.RemoteState`
        on the second GPU (``mecp_gpu``, else the second this process sees),
        converged at ``x`` from ``mf``'s density; ``None`` without one."""
        from electrolites.isc import remote as R
        sp = self.spec
        gpus = R.visible_gpus()
        gpu = sp.mecp_gpu if sp.mecp_gpu is not None else (
            gpus[1] if len(gpus) > 1 else None)
        if gpu is None or sp.method.device != 'gpu':
            self.log('mecp: mecp_parallel needs a second GPU; both states here')
            return None
        if R.local_gpu_count() > 1:
            self.log(f'mecp: warning -- this process works on '
                     f'{R.local_gpu_count()} GPUs, so the remote state shares one '
                     'of them; start through the CLI (--mecp-parallel) or call '
                     'electrolites.isc.remote.claim_first_gpu() before any GPU work')
        t = time.time()
        st = R.RemoteState(sp.symbols, x, self._state(role), sp.method,
                           dm0=mf.make_rdm1(), gpu=gpu, patch=sp.patch)
        self.log(f'mecp: {role}-spin state on GPU {gpu} (started in '
                 f'{time.time() - t:.1f} s, E {st.start_info["energy"]:.10f})')
        return st

    def _downhill(self, x, mode, mfs, step=0.1):
        """``x`` moved ``step`` bohr (largest atom) along ``mode``, in the
        direction of lower mean energy of the two states; with the
        displaced densities."""
        best = None
        for sgn in (1.0, -1.0):
            xs = x + sgn * step * mode
            ms = {role: self._scf(self._state(role), xs, dm0=mf.make_rdm1(),
                                  stability=False) for role, mf in mfs.items()}
            e = 0.5 * float(ms['low'].e_tot + ms['high'].e_tot)
            if best is None or e < best[0]:
                best = (e, xs, {role: mf.make_rdm1() for role, mf in ms.items()})
        return best[1], best[2]

    def _mecp_hess0(self, sc):
        """The MECP optimiser's starting Hessian: with ``mecp_hess0 =
        'minima'`` the two minima's analytic Hessians (the high-spin one
        rotated into the scan's frame), mixed by the scan position of the
        guess, eigenvalues made positive (at least 0.01 Eh/bohr^2) -- the
        soft ligand modes of a complex then start with their own curvature
        instead of the identity's 0.5."""
        sp = self.spec
        if sp.mecp_hess0 != 'minima':
            return float(sp.mecp_hess0)
        lo, hi = self.minimum_low(), self.minimum_high()
        if self.masses is None:
            self.masses = el.masses(el.build_mol(sp.symbols, lo['coords'],
                                                 sp.low, sp.method))
        _, r = el.kabsch(lo['coords'], hi['coords'], self.masses,
                         return_rotation=True)
        lam = float(sc['lambdas'][int(sc['best'])])
        h = (1.0 - lam) * lo['hessian'] + lam * el.rotate_hessian(hi['hessian'], r)
        w, v = np.linalg.eigh(0.5 * (h + h.T))
        return (v * np.maximum(np.abs(w), 1e-2)) @ v.T

    def _mecp_step(self):
        """The step whose crossing point the crossing, SOC and refine steps
        use: 'mecp_refined' with ``refine_mecp``, else 'mecp'."""
        sp = self.spec
        return 'mecp_refined' if (sp.refine and sp.refine_mecp) else 'mecp'

    def _mecp_point(self):
        return getattr(self, self._mecp_step())()

    def _mecp_scf(self):
        step = self._mecp_step()
        if step not in self._mf:
            m = self._mecp_point()
            self._mf[step] = {
                role: self._scf(self._state(role), m['coords'], dm0=m[f'dm_{role}'],
                                stability=False) for role in ('low', 'high')}
        return self._mf[step]

    def mecp_refined(self):
        """With ``refine`` and ``refine_mecp``: the MECP at the refine level,
        approximated on shifted DFT surfaces.  At the current point x_k the
        refine level gives E_s(x_k) for both states; the shifts d_s = E_s -
        E_s^DFT(x_k) are taken as constant nearby, and the MECP of E_s^DFT(x)
        + d_s (the seam where the DFT gap equals d_high - d_low) is x_{k+1}.
        Repeated until the refine-level gap at the point is below
        ``refine_mecp_tol_cm1`` (``refine_mecp_maxiter`` searches at most).
        Each iteration is one DFT MECP search from the last point and two
        refine-level single points; no refine-level gradient is needed.  The
        crossing (Hessians, gradients), SOC and refine steps then use this
        point; without ``refine_mecp`` this step is the DFT MECP."""
        sp = self.spec
        if not (sp.refine and sp.refine_mecp):
            return self.mecp()
        r = self._load('mecp_refined')
        if r is not None:
            return r
        m = self.mecp()
        x = np.asarray(m['coords'], dtype=float)
        x_dft = x.copy()
        dm = {'low': m['dm_low'], 'high': m['dm_high']}
        e_dft = {'low': float(m['e_low']), 'high': float(m['e_high'])}
        tol = float(sp.refine_mecp_tol_cm1)
        hess0 = self._mecp_hess0(self.scan())
        t0 = time.time()
        hist, converged = [], False
        for k in range(int(sp.refine_mecp_maxiter) + 1):
            pts = {role: self._refine_one(f'mecp_it{k}', role, x) for role in ('low', 'high')}
            e_hl = {role: float(pts[role]['energy']) for role in pts}
            gap = (e_hl['high'] - e_hl['low']) * AUTOCM
            shift = {role: e_hl[role] - e_dft[role] for role in pts}
            moved = float(np.max(np.linalg.norm(x - x_dft, axis=1)))
            hist.append(dict(iteration=k, coords=x.tolist(), e_dft=dict(e_dft), e_refined=e_hl,
                             gap_cm1=gap, gap_dft_cm1=(e_dft['high'] - e_dft['low']) * AUTOCM,
                             shift=shift, max_displacement_bohr=moved, points=pts))
            self.log(f'mecp_refined: point {k}: {sp.refine} gap (high - low) {gap:.1f} cm-1, '
                     f'DFT gap {hist[-1]["gap_dft_cm1"]:.1f} cm-1, shifts {shift["low"]:.6f} / '
                     f'{shift["high"]:.6f} Eh, {moved:.3f} bohr from the DFT MECP')
            if abs(gap) < tol:
                converged = True
                break
            if k == int(sp.refine_mecp_maxiter):
                self.log(f'mecp_refined: WARNING the {sp.refine} gap is still {gap:.0f} cm-1 '
                         f'after {k} searches: the constant-shift model does not hold here; '
                         'the last point is used')
                break
            mfs = {role: self._scf(self._state(role), x, dm0=dm[role]) for role in ('low', 'high')}
            sc = {role: _Shifted(M.scanner(mf), shift[role]) for role, mf in mfs.items()}
            res = M.optimize(sc['low'], sc['high'], x, maxsteps=sp.mecp_maxsteps,
                             conv=sp.mecp_conv, trust=sp.mecp_trust, hess0=hess0,
                             log=lambda msg: self.log('mecp_refined: ' + msg))
            if not res.converged:
                # the point is still on the shifted seam if the gap closed; the
                # refine-level gap there decides whether another search runs
                self.log(f'mecp_refined: WARNING the shifted-surface MECP search {k + 1} '
                         f'stopped after {sp.mecp_maxsteps} steps unconverged (gap '
                         f'{res.gap * AUTOCM:.2f} cm-1); going on from its last point')
            x = np.asarray(res.coords, dtype=float)
            dm = {role: s_.f.scanner.base.make_rdm1() for role, s_ in sc.items()}
            e_dft = {'low': float(res.e1 - shift['low']), 'high': float(res.e2 - shift['high'])}
        mfs = {role: self._scf(self._state(role), x, dm0=dm[role]) for role in ('low', 'high')}
        self._mf['mecp_refined'] = mfs
        last = hist[-1]
        data = dict(e_low=float(mfs['low'].e_tot), e_high=float(mfs['high'].e_tot),
                    gap_cm1=float(mfs['low'].e_tot - mfs['high'].e_tot) * AUTOCM,
                    s2_low=mfs['low'].info['s2'], s2_high=mfs['high'].info['s2'],
                    scf_low=mfs['low'].info, scf_high=mfs['high'].info,
                    method=sp.refine, e_refined=last['e_refined'],
                    gap_refined_cm1=last['gap_cm1'], converged=converged,
                    iterations=hist, max_displacement_bohr=last['max_displacement_bohr'],
                    seconds=time.time() - t0)
        self.log(f'mecp_refined: {len(hist)} points, {sp.refine} gap {last["gap_cm1"]:.1f} '
                 f'cm-1, {last["max_displacement_bohr"]:.3f} bohr (largest atom) from the DFT '
                 f'MECP, {data["seconds"]:.1f} s')
        write_xyz(self._path('mecp_refined.xyz'), sp.symbols, x,
                  f'MECP at the {sp.refine} level (shifted DFT surfaces); E({sp.refine}) = '
                  f'{last["e_refined"]["low"]:.10f} {last["e_refined"]["high"]:.10f}')
        return self._save('mecp_refined', data, {
            'coords': x, 'dm_low': np.asarray(el._np(mfs['low'].make_rdm1())),
            'dm_high': np.asarray(el._np(mfs['high'].make_rdm1()))})

    def crossing(self):
        r = self._load('crossing')
        if r is not None:
            return r
        sp = self.spec
        m = self._mecp_point()
        cache = getattr(self, '_cross_cache', None)
        if cache is not None and np.allclose(cache[0], m['coords'], atol=1e-12):
            data, arrays = cache[1]     # computed at the end of the MECP search
            self.log('crossing: Hessians from the end of the MECP search')
        else:
            mfs = self._mecp_scf()
            data, arrays = crossing_analysis(mfs['low'], mfs['high'], sp.symbols,
                                             m['coords'], self.masses,
                                             sp.heff_weights,
                                             log=lambda s: self.log('crossing: ' + s),
                                             **self._hkw)
        if data['imaginary_cm1'].size and data['imaginary_cm1'].min() < -sp.imag_tol_cm1:
            self.log(f'crossing: WARNING transverse imaginary frequencies '
                     f'{np.round(data["imaginary_cm1"], 1)} cm-1 -- not a minimum on '
                     'the seam; they are left out of the density of states')
        self.log(f'crossing: |dg| {data["grad"]:.6f}, gbar {data["gradmean"]:.6f} Eh/bohr, '
                 f'mu {data["redmass_amu"]:.4f} amu, {data["kind"]}, lambda '
                 f'{data["lam"]:.4f}, ZPE_X {data["zpe_cm1"]:.1f} cm-1, '
                 f'{data["seconds"]:.1f} s')
        return self._save('crossing', data, arrays)

    def soc(self):
        r = self._load('soc')
        if r is not None:
            return r
        from pyscf import scf as cpu_scf
        from electrolites.isc import soc as S
        sp = self.spec
        m = self._mecp_point()
        x = m['coords']
        hs = sp.high
        uno = self._soc_uno()
        st = el.State(spin=hs.spin, charge=hs.charge, kind='u' if uno else 'ro',
                      label=f'{hs.label} {"UHF" if uno else "ROHF"}')
        meth = replace(sp.method, xc=sp.soc_xc, disp=None)
        t0 = time.time()
        mf = self._scf(st, x, dm0=m['dm_high'], method=meth)
        extra = {}
        if uno:
            # UHF natural orbitals (Pulay & Hamilton 1988); the active space
            # is every orbital with soc_uno_thresh < n < 2 - soc_uno_thresh
            occ, mo = S.natural_orbitals(el._np(mf.make_rdm1()),
                                         mf.mol.intor('int1e_ovlp'))
            ncore, ncas, nelecas = S.uno_active_space(occ, mf.mol.nelectron,
                                                      sp.soc_uno_thresh)
            if ncas < hs.spin:
                raise RuntimeError(f'UNO active space of {ncas} orbitals, fewer than '
                                   f'the {hs.spin} unpaired electrons')
            if ncas > SOC_UNO_MAX:
                raise RuntimeError(
                    f'UNO active space CAS({nelecas},{ncas}) is larger than '
                    f'{SOC_UNO_MAX} orbitals: raise soc_uno_thresh or give '
                    f'soc_active = [ncas, nelecas] on the ROHF orbitals')
            lo, hi = max(ncore - 3, 0), min(ncore + ncas + 3, len(occ))
            extra = dict(ncore=ncore, uno_thresh=sp.soc_uno_thresh,
                         uno_occupations=occ[ncore:ncore + ncas].tolist(),
                         uno_occupations_window=[lo, occ[lo:hi].tolist()],
                         uhf_s2=mf.info.get('s2'))
        else:
            mo, occ = el._np(mf.mo_coeff), el._np(mf.mo_occ)
            order = np.concatenate([np.nonzero(occ == 2)[0], np.nonzero(occ == 1)[0],
                                    np.nonzero(occ == 0)[0]])
            nsomo = int(np.sum(occ == 1))
            if nsomo != hs.spin:
                raise RuntimeError(f'ROHF has {nsomo} singly occupied orbitals, '
                                   f'expected {hs.spin}')
            mo, occ = mo[:, order], occ[order]
            ncore = None
            if sp.soc_active == 'somo':
                ncas = nelecas = nsomo
            elif sp.soc_active == 'avas':
                ncas, nelecas, mo, ncore, labels = self._avas(mf.mol, mo, occ)
                extra = dict(ncore=ncore, avas_labels=list(labels),
                             avas_thresh=sp.soc_avas_thresh)
            else:
                ncas, nelecas = (int(v) for v in sp.soc_active)
        # a CPU ROHF shell around the orbitals: the CASCI takes only the
        # molecule, the orbitals and (density fitting) the auxiliary basis
        cpu = cpu_scf.ROHF(mf.mol)
        cpu.mo_coeff, cpu.mo_occ = mo, occ
        cpu.e_tot, cpu.converged = float(mf.e_tot), True
        if meth.density_fit:
            cpu = cpu.density_fit(auxbasis=meth.auxbasis)
        backend, somf_dev = self._soc_devices()
        if somf_dev == 'auto':
            somf_dev = 'gpu' if cpu.mol.nao >= S.SOMF_GPU_NAO_MIN else 'cpu'
        t1 = time.time()
        orbitals = 'UHF natural' if uno else 'ROHF'
        if sp.soc_active == 'avas':
            orbitals = 'ROHF AVAS'
        weights = (0.5, 0.5)
        if sp.soc_orbitals.lower() == 'sa-casscf' and abs(sp.high.s - sp.low.s) <= 1:
            # one state of each spin, state-averaged CASSCF from these
            # orbitals (ORCA's CASSCF+SOC iterated to convergence); the
            # CASCI below on its orbitals gives back its states, and the
            # SOMF density is its state-averaged one
            weights = tuple(sp.soc_sa_weights or (0.5, 0.5))
            mo, ncore, e_sa, conv = S.sa_casscf(cpu, ncas, nelecas, (sp.low.s, sp.high.s),
                                                weights, ncore=ncore, mo_coeff=mo,
                                                backend=backend)
            if not conv:
                self.log('soc: WARNING the SA-CASSCF did not converge')
            orbitals += ' -> SA-CASSCF'
            extra.update(ncore=ncore, sa_casscf_energies=e_sa, sa_casscf_converged=conv,
                         sa_weights=list(weights), seconds_sa_casscf=time.time() - t1)
            self.log(f'soc: SA-CASSCF({nelecas},{ncas}) weights {list(weights)}: '
                     f'E {e_sa[0]:.10f} / {e_sa[1]:.10f}, '
                     f'{"converged" if conv else "NOT converged"}, {time.time() - t1:.1f} s')
        elif sp.soc_orbitals.lower() not in ('scf', 'sa-casscf'):
            raise ValueError(f'soc_orbitals {sp.soc_orbitals!r}: scf or sa-casscf')
        res = S.soc_between(cpu, ncas, nelecas, sp.low.s, sp.high.s,
                            method=sp.soc_method, weights=weights, mo_coeff=mo,
                            ncore=ncore, backend=backend, somf_device=somf_dev)
        rep = res.representations
        data = dict(method=sp.soc_method, ncas=ncas, nelecas=nelecas,
                    orbitals=orbitals,
                    casci_backend=backend, somf_device=somf_dev,
                    scf_energy=float(mf.e_tot), scf=mf.info,
                    casci_energies=list(res.energies), ms_low=res.ms_low,
                    ms_high=res.ms_high, effective_cm1=rep['effective'],
                    intermediate_cm1={str(k): v for k, v in rep['intermediate'].items()},
                    channels=[list(c) for c in rep['channels']],
                    seconds_scf=t1 - t0, seconds_soc=time.time() - t1, **extra)
        self.log(f'soc: CAS({nelecas},{ncas}) on {orbitals} orbitals'
                 + (f' ({ncore} core; active occupations '
                    f'{np.round(extra["uno_occupations"], 4).tolist()})' if uno else '')
                 + f', {sp.soc_method} SOMF (integrals on the {somf_dev}, CASCI on '
                 f'the {backend}): effective '
                 f'{rep["effective"]:.3f} cm-1; {"UHF" if uno else "ROHF"} '
                 f'{t1 - t0:.1f} s, SOC {time.time() - t1:.1f} s')
        if abs(sp.high.s - sp.low.s) > 1:
            self.log(f'soc: |dS| = {abs(sp.high.s - sp.low.s):g}: no first-order '
                     'spin-orbit coupling (one-electron operator, |dS| <= 1), so '
                     'the rates below are zero; a second-order (spin-vibronic or '
                     'via an intermediate state) coupling is not computed')
        return self._save('soc', data, {'matrix_re': res.matrix.real,
                                        'matrix_im': res.matrix.imag})

    def _check_soc_ecp(self):
        """Fail before any SCF if an ECP atom lacks spin-orbit terms (the
        SOC step would stop on it at the end)."""
        from electrolites.isc import soc as S
        sp = self.spec
        S._ecp_atoms(el.build_mol(sp.symbols, sp.coords, sp.high, sp.method))

    def _soc_uno(self):
        a = self.spec.soc_active
        if isinstance(a, str):
            if a.lower() not in ('somo', 'uno', 'avas'):
                raise ValueError(f'soc_active {a!r}: somo, uno, avas or [ncas, nelecas]')
            return a.lower() == 'uno'
        return False

    def _soc_devices(self):
        """(CASCI backend, SOMF integral device) for ``soc_device``: on a
        GPU method, 'auto' runs the CASCI on the GPU and the exact SOMF
        integrals there from soc.SOMF_GPU_NAO_MIN AOs on.  Either way the
        numbers agree to ~1e-10 cm-1, so neither is in the fingerprint."""
        b = (self.spec.soc_device or 'auto').lower()
        if b == 'auto':
            gpu = self.spec.method.device == 'gpu'
            return ('gpu', 'auto') if gpu else ('cpu', 'cpu')
        if b not in ('cpu', 'gpu'):
            raise ValueError(f'soc_device {b!r}: auto, cpu or gpu')
        return b, b

    def reference_role(self, refined=False):
        """``spec.reference``, else the state of lower E + ZPE at its
        minimum (``refined``: E from the refine step when there is one)."""
        sp = self.spec
        if sp.reference in ('low', 'high'):
            return sp.reference
        lo, hi = self.minimum_low(), self.minimum_high()
        e_lo, e_hi = lo['energy'], hi['energy']
        rf = self.results.get('refine') if refined and sp.refine else None
        if rf:
            e_lo = rf['energies']['minimum_low']['low']
            e_hi = rf['energies']['minimum_high']['high']
        return 'low' if e_lo + lo['zpe_eh'] <= e_hi + hi['zpe_eh'] else 'high'

    def _avas(self, mol, mo, occ):
        """AVAS (Sayfutyarova et al., JCTC 13, 4063 (2017)) on high-spin ROHF
        orbitals ``mo`` (ordered doubly | singly | empty): the orbitals with
        weight above ``soc_avas_thresh`` on ``soc_avas_labels``, the metals'
        d shells by default -- the whole d manifold, whichever d orbital the
        ROHF fills.  Returns (ncas, nelecas, mo core|active|virtual, ncore,
        labels)."""
        from pyscf import scf as cpu_scf
        from pyscf.mcscf import avas
        sp = self.spec
        hs = sp.high
        labels = sp.soc_avas_labels or metal_d_labels(sp.symbols)
        if not labels:
            raise ValueError("AVAS: no transition metal; give soc_avas_labels")
        shell = cpu_scf.ROHF(mol)
        shell.mo_coeff, shell.mo_occ = mo, occ
        ncas, nelecas, mo = avas.kernel(shell, labels, threshold=sp.soc_avas_thresh,
                                        canonicalize=False, verbose=0)
        ncas, nelecas = int(ncas), int(nelecas)
        ncore = (mol.nelectron - nelecas) // 2
        if ncas > SOC_UNO_MAX or ncas < hs.spin or (nelecas - hs.spin) % 2:
            raise RuntimeError(f'AVAS active space CAS({nelecas},{ncas}) from '
                               f'{labels} (threshold {sp.soc_avas_thresh}) does '
                               'not fit: change soc_avas_thresh or the labels')
        return ncas, nelecas, mo, ncore, labels

    # -- SI8: single-point refinement -----------------------------------------

    def refine(self):
        """Higher-level energies of each state at its minimum and of both
        states at the MECP (:data:`REFINE_POINTS`), at the DFT geometries.
        ``spec.refine``: ``'nevpt2'`` -- for each state its own CASSCF
        (``refine_active``: 'somo' = the high-spin SOMOs, from the high-spin
        ROHF orbitals at the point; 'avas' = one balanced CAS(N, N) at every
        point and for both states -- N the larger AVAS (``soc_avas_labels``,
        ``soc_avas_thresh``) active-electron count of the two states' own
        ROHF/RHF at the MECP, or ('avas', nelecas, ncas) -- each state's
        CASSCF starting from fixed-count AVAS orbitals of its own ROHF/RHF;
        density-fitted when the method is; an S^2 penalty only if it lands
        on another spin or does not converge; ``refine_options`` casscf_conv_tol (1e-10),
        casscf_max_cycle (100)) and SC-NEVPT2
        (:mod:`electrolites.nevpt2_gpu` on a GPU method); ``'fic-nevpt2'``,
        ``'caspt2'`` -- the same CASSCF, then FIC-NEVPT2 or FIC-CASPT2 on the
        GPU (``refine_options`` caspt2_ipea, caspt2_shift, caspt2_imag_shift:
        default 0, ORCA's defaults; caspt2_nfrozen / nevpt2_nfrozen: core
        orbitals left uncorrelated, default 0); ``'command'`` -- ``refine_command`` run once per
        point and state, ``{input}`` / ``{output}`` replaced by JSON paths
        (input: symbols, coords_bohr, charge, spin = 2S, basis, ecp, point,
        state, options = ``refine_options``; output: ``energy`` in Eh and
        anything else, kept), ``{isc}`` by this package's directory (for
        ``refine_dlpno.py``).  Finished points are kept in
        ``refine.partial.json``, so an interrupted step resumes.

        The kinetics then use E_X = the mean of the two states' energies at
        the MECP (their difference, the MECP's gap at the higher level, is
        reported: the DFT MECP is not a crossing there; above
        :data:`REFINE_GAP_WARN_CM1` a warning says E_X is rough) and E_R the
        reference's at its minimum, with the DFT ZPEs and frequencies."""
        sp = self.spec
        if not sp.refine:
            return None
        r = self._load('refine')
        if r is not None:
            return r
        how = sp.refine.lower()
        if how not in REFINE_MRPT2 + ('command',):
            raise ValueError(f'refine {sp.refine!r}: one of '
                             f'{", ".join(REFINE_MRPT2)} or command')
        if how == 'command' and not sp.refine_command:
            raise ValueError("refine='command' needs refine_command")
        geo = {'minimum_low': self.minimum_low(), 'minimum_high': self.minimum_high(),
               'mecp': self._mecp_point()}
        fp = self.fingerprint('refine')
        part_path = self._path('refine.partial.json')
        done = {}
        if os.path.exists(part_path):
            with open(part_path) as f:
                rec = json.load(f)
            if rec.get('fingerprint') == fp:
                done = rec['points']
                if done:
                    self.log(f'refine: {len(done)} points from {part_path}')
        if self._mecp_step() == 'mecp_refined':
            # the last refined-MECP point is this one: its energies are done
            for role, out in geo['mecp']['iterations'][-1]['points'].items():
                done.setdefault(f'mecp/{role}', out)
        t0 = time.time()
        for point, roles in REFINE_POINTS:
            x = np.asarray(geo[point]['coords'])
            for role in roles:
                key = f'{point}/{role}'
                if key in done:
                    continue
                out = self._refine_one(point, role, x)
                done[key] = out
                with open(part_path + '.tmp', 'w') as f:
                    json.dump({'fingerprint': fp, 'points': done}, f, indent=1,
                              default=_jsonable)
                os.replace(part_path + '.tmp', part_path)
                self.log(f'refine: {point} {self._state(role).label}: E '
                         f'{out["energy"]:.10f} ({sp.refine}), {out["seconds"]:.1f} s')
        en = {p: {r: float(done[f'{p}/{r}']['energy']) for r in roles}
              for p, roles in REFINE_POINTS}
        mx = geo['mecp']
        dft = {'minimum_low': {'low': float(geo['minimum_low']['energy'])},
               'minimum_high': {'high': float(geo['minimum_high']['energy'])},
               'mecp': {'low': float(mx['e_low']), 'high': float(mx['e_high'])}}
        gap = lambda e: (e['mecp']['high'] - e['mecp']['low']) * AUTOCM
        adia = lambda e: (e['minimum_high']['high'] - e['minimum_low']['low']) * AUTOCM
        data = dict(method=sp.refine, command=sp.refine_command,
                    options=sp.refine_options, energies=en, dft_energies=dft,
                    points=done, mecp_gap_cm1=gap(en), mecp_gap_dft_cm1=gap(dft),
                    adiabatic_gap_cm1=adia(en), adiabatic_gap_dft_cm1=adia(dft),
                    seconds=time.time() - t0)
        where = (f'the {sp.refine}-level MECP' if self._mecp_step() == 'mecp_refined'
                 else 'the DFT MECP')
        self.log(f'refine: {sp.refine}: adiabatic gap (high - low) '
                 f'{data["adiabatic_gap_cm1"]:.1f} cm-1 (DFT '
                 f'{data["adiabatic_gap_dft_cm1"]:.1f}); at {where} the states are '
                 f'{data["mecp_gap_cm1"]:.1f} cm-1 apart; {data["seconds"]:.1f} s')
        if abs(data['mecp_gap_cm1']) > REFINE_GAP_WARN_CM1:
            self.log(f'refine: WARNING at this level {where} is not near a crossing '
                     f'({data["mecp_gap_cm1"]:.0f} cm-1 apart): E_X = the mean of the two '
                     'states is only a rough estimate of the crossing energy'
                     + ('' if sp.refine_mecp else ' (refine_mecp=True finds the crossing '
                        'at this level)'))
        bad = [k for k, v in done.items() if v.get('casscf_converged') is False]
        if bad:
            self.log(f'refine: WARNING CASSCF not converged at {", ".join(bad)}')
        cas = {tuple(v['cas']) for v in done.values() if v.get('cas')}
        if len(cas) > 1:
            self.log('refine: WARNING the points have different active spaces '
                     f'{sorted(cas)}: their energies are not comparable')
        r = self._save('refine', data)
        if os.path.exists(part_path):
            os.remove(part_path)
        return r

    def _refine_one(self, point, role, x):
        t1 = time.time()
        if _refine_mrpt2(self.spec.refine):
            out = self._refine_mrpt2(role, x, self.spec.refine.lower())
        else:
            out = self._refine_command(point, role, x)
        out['seconds'] = time.time() - t1
        return out

    def _refine_mol(self, role, x):
        sp = self.spec
        meth = replace(sp.method, xc='hf', disp=None,
                       basis=sp.refine_basis or sp.method.basis)
        return el.build_mol(sp.symbols, x, self._state(role), meth), meth

    def _refine_command(self, point, role, x):
        sp = self.spec
        mol, _ = self._refine_mol(role, x)
        d = self._path('refine')
        os.makedirs(d, exist_ok=True)
        inp, out = (os.path.join(d, f'{point}_{role}.{k}.json') for k in ('in', 'out'))
        st = self._state(role)
        with open(inp, 'w') as f:
            json.dump(dict(symbols=list(sp.symbols), coords_bohr=np.asarray(x).tolist(),
                           charge=st.charge, spin=st.spin, basis=mol.basis, ecp=mol.ecp,
                           point=point, state=role, label=st.label,
                           options=sp.refine_options or {}), f, indent=1,
                      default=_jsonable)
        cmd = sp.refine_command.format(input=inp, output=out,
                                       isc=os.path.dirname(os.path.abspath(__file__)))
        logf = os.path.join(d, f'{point}_{role}.log')
        with open(logf, 'w') as log:
            proc = subprocess.run(shlex.split(cmd), cwd=d, stdout=log,
                                  stderr=subprocess.STDOUT)
        if proc.returncode != 0 or not os.path.exists(out):
            raise RuntimeError(f'refine: {cmd!r} failed (exit {proc.returncode}); see {logf}')
        with open(out) as f:
            res = json.load(f)
        if not isinstance(res.get('energy'), (int, float)):
            raise RuntimeError(f'refine: {out} has no "energy"')
        return res

    def _refine_scf(self, role, x):
        """ROHF (RHF for a singlet) of ``role``'s spin at ``x`` at the refine
        level, orbitals ordered doubly | singly | empty; cached per point."""
        key = (role, np.asarray(x).tobytes())
        cache = self.__dict__.setdefault('_refine_scf_cache', {})
        if key not in cache:
            st = self._state(role)
            _, meth = self._refine_mol(role, x)
            kind = 'ro' if st.spin else 'r'
            mf = self._scf(el.State(spin=st.spin, charge=st.charge, kind=kind,
                                    label=f'{st.label} {"ROHF" if st.spin else "RHF"}'),
                           x, method=meth)
            mo, occ = el._np(mf.mo_coeff), el._np(mf.mo_occ)
            order = np.concatenate([np.nonzero(occ == 2)[0], np.nonzero(occ == 1)[0],
                                    np.nonzero(occ == 0)[0]])
            cache[key] = (mf, meth, mo[:, order], occ[order])
        return cache[key]

    def _refine_cas(self):
        """(nelecas, ncas) of refine_active 'avas', the same at every point
        and for both states: given (``('avas', nelecas, ncas)``), or CAS(N, N)
        with N the larger of the two states' AVAS active-electron counts
        (``soc_avas_labels``, ``soc_avas_thresh``) on their own ROHF at the
        MECP.  N orbitals for N electrons give every active doubly occupied
        orbital a weakly occupied partner; with fewer (Mn(CO)5Br's singlet in
        AVAS CAS(10,7) or (8,6): the eg* virtuals turn into CO pi* partners
        of two t2g orbitals) the active doubly occupied orbitals left without
        one have occupations ~1.9995, the energy hardly depends on their
        rotations with the core, and the CASSCF wanders without converging."""
        sp = self.spec
        a = sp.refine_active
        if not isinstance(a, str):
            return int(a[1]), int(a[2])
        got = self.__dict__.get('_refine_nn')
        if got is None:
            from electrolites.isc import active
            labels = sp.soc_avas_labels or metal_d_labels(sp.symbols)
            if not labels:
                raise ValueError("refine_active 'avas': no transition metal; give "
                                 "soc_avas_labels")
            x = np.asarray(self.mecp()['coords'])
            nel = {}
            for role in ('low', 'high'):
                mf, _, mo, occ = self._refine_scf(role, x)
                nel[role] = active.avas(mf.mol, mo, occ, labels,
                                        threshold=sp.soc_avas_thresh)['nelecas']
            n = max(nel.values())
            self.log(f'refine: AVAS {labels} (threshold {sp.soc_avas_thresh}) at the '
                     f'MECP: {nel["low"]} ({self.spec.low.label}) and {nel["high"]} '
                     f'({self.spec.high.label}) active electrons: CAS({n},{n}) '
                     'at every point')
            got = self._refine_nn = (n, n)
        return got

    def _refine_mrpt2(self, role, x, how='nevpt2'):
        """State-specific CASSCF + SC-NEVPT2 (``how`` 'nevpt2'), FIC-NEVPT2
        ('fic-nevpt2') or FIC-CASPT2 ('caspt2') of ``role``'s state at
        ``x``."""
        from pyscf import fci, mcscf, mrpt
        from pyscf import scf as cpu_scf
        from electrolites.isc import active
        sp = self.spec
        hs = sp.high
        st = self._state(role)
        a = sp.refine_active
        avas_fixed = _refine_avas(a)
        labels = None
        if avas_fixed:
            # each state on its own ROHF, the same CAS(nelecas, ncas) everywhere
            nelecas, ncas = self._refine_cas()
            mf, meth, mo, occ = self._refine_scf(role, x)
            labels = sp.soc_avas_labels or metal_d_labels(sp.symbols)
            n_occ, n_vir = active.counts_for(nelecas, ncas, int((occ == 1).sum()))
            sel = active.avas(mf.mol, mo, occ, labels, n_occ=n_occ, n_vir=n_vir)
            mo = sel['mo']
            margin = sel['margin']
        else:
            mf, meth, mo, occ = self._refine_scf('high', x)
            margin = None
            if isinstance(a, str) and a.lower() == 'somo':
                ncas = nelecas = hs.spin
            elif isinstance(a, str):
                raise ValueError(f"refine_active {a!r}: somo, avas, ('avas', nelecas, "
                                 "ncas) or [ncas, nelecas]")
            else:
                ncas, nelecas = (int(v) for v in a)
        na = (nelecas + st.spin) // 2
        nb = nelecas - na
        cpu = cpu_scf.ROHF(mf.mol)
        cpu.mo_coeff, cpu.mo_occ = mo, occ
        cpu.e_tot, cpu.converged = float(mf.e_tot), True
        if meth.density_fit:
            cpu = cpu.density_fit(auxbasis=meth.auxbasis)
        gpu = meth.device == 'gpu'
        opts = dict(sp.refine_options or {})
        if gpu:
            from electrolites import casscf_gpu, nevpt2_gpu
        s = st.spin / 2.0
        ss_want = s * (s + 1)

        def casscf(penalty):
            mc = (casscf_gpu.CASSCF if gpu else mcscf.CASSCF)(cpu, ncas, (na, nb))
            if penalty:
                mc.fcisolver = fci.addons.fix_spin_(mc.fcisolver, ss=ss_want)
            # the CI solver keeps its own tolerance: at 1e-12 the CASSCF of
            # Mn(CO)5Br's triplet (AVAS CAS(8,6)) oscillates and never
            # converges, at the default it converges in 75 macro iterations
            mc.conv_tol = opts.get('casscf_conv_tol', 1e-10)
            mc.max_cycle_macro = opts.get('casscf_max_cycle', 100)
            mc.verbose = 0
            mc.kernel(mo)
            ss = fci.spin_op.spin_square0(el._np(mc.ci), ncas, (na, nb))[0]
            return mc, float(ss)

        # without the S^2 penalty first; the penalty only when the lowest
        # root of this M_S = S sector has another spin, or when the CASSCF
        # does not converge: near a crossing the M_S = 0 root of the low spin
        # can flip between the two spins from one macro iteration to the next
        # (CH2 at the MECP: unconverged in 100 iterations, then 5400 cm-1 off)
        penalty = False
        mc, ss = casscf(False)
        if abs(ss - ss_want) > 1e-3 or not mc.converged:
            why = (f'reached <S^2> {ss:.4f}' if abs(ss - ss_want) > 1e-3
                   else f'did not converge in {mc.max_cycle_macro} macro iterations')
            self.log(f'refine: the {st.label} CASSCF({nelecas},{ncas}) {why}; again with '
                     'an S^2 penalty')
            mc2, ss2 = casscf(True)
            if mc2.converged or abs(ss - ss_want) > 1e-3:
                mc, ss, penalty = mc2, ss2, True
        if not mc.converged:
            self.log(f'refine: WARNING the {st.label} CASSCF({nelecas},{ncas}) did not '
                     f'converge in {mc.max_cycle_macro} macro iterations (conv_tol '
                     f'{mc.conv_tol:g}): raise refine_options casscf_max_cycle or '
                     'loosen casscf_conv_tol')
        dm1 = el._np(mc.fcisolver.make_rdm1(mc.ci, ncas, (na, nb)))
        nat = np.sort(np.linalg.eigvalsh(dm1))[::-1]
        lo, hi = REFINE_OCC_WARN
        idle = [float(n) for n in nat if n < lo or n > hi]
        if idle:
            self.log(f'refine: WARNING the {st.label} CASSCF({nelecas},{ncas}) has active '
                     f'orbitals with natural occupations {", ".join(f"{n:.4f}" for n in idle)}: '
                     'active in name only, so the energy is nearly flat in their '
                     'rotations with the core/virtual space (slow or no convergence); '
                     "use a balanced space (refine_active 'avas' = CAS(N, N))")
        extra = {}
        if how == 'nevpt2':
            pt = nevpt2_gpu.NEVPT(mc) if gpu else mrpt.NEVPT(mc)
            pt.verbose = 0
            e2 = float(pt.kernel())
            extra['e_nevpt2'] = e2
        elif how == 'fic-nevpt2':
            from electrolites import fic_nevpt2_gpu
            pt = fic_nevpt2_gpu.FICNEVPT2(
                mc, nfrozen=opts.get('nevpt2_nfrozen', 0))
            pt.verbose = 0
            e2 = float(pt.kernel())
            extra['e_sc_nevpt2'] = float(pt.e_corr_sc)
        else:
            from electrolites import caspt2_gpu
            pt = caspt2_gpu.CASPT2(mc, nfrozen=opts.get('caspt2_nfrozen', 0))
            pt.verbose = 0
            pt.ipea = opts.get('caspt2_ipea', 0.)
            pt.shift = opts.get('caspt2_shift', 0.)
            pt.imag_shift = opts.get('caspt2_imag_shift', 0.)
            e2 = float(pt.kernel())
            extra.update(reference_weight=1 / (1 + pt.norm),
                         ipea=pt.ipea, shift=pt.shift,
                         imag_shift=pt.imag_shift)
        e_cas = float(el._np(mc.e_tot))
        out = dict(energy=e_cas + e2, e_casscf=e_cas, e_pt2=e2, pt2=how,
                   **extra,
                   cas=[nelecas, ncas], casscf_converged=bool(mc.converged),
                   s2=ss, s2_penalty=penalty, rohf_energy=float(mf.e_tot),
                   natural_occupations=nat.tolist())
        if avas_fixed:
            mo_a = el._np(mc.mo_coeff)[:, mc.ncore:mc.ncore + ncas]
            _, w = active.active_report(mf.mol, mo_a, labels, dm1)
            out.update(avas_margin=margin, active_weights=w.tolist(),
                       orbitals=f'{st.label} ROHF')
        return out

    def kinetics(self):
        r = self._load('kinetics')
        if r is not None:
            return r
        self.refine()
        role = self.reference_role(refined=True)
        mr = self.results.get(f'minimum_{role}') or getattr(self, f'minimum_{role}')()
        cx, so = self.crossing(), self.soc()
        data, arrays = self._kinetics(role, mr, cx, so)
        thr, temps, eff = data['threshold_cm1'], data['temperatures'], data['rates'][0]
        if max(abs(q) for q in data['q_r_grid_vs_harmonic']) > 1e-2:
            self.log('kinetics: WARNING the grid Q_R is '
                     f'{max(abs(q) for q in data["q_r_grid_vs_harmonic"]):.1e} off the '
                     'harmonic value: raise nbins')
        self.log(f'kinetics: reference {self._state(role).label}, threshold '
                 f'{thr:.1f} cm-1 ({data["threshold_kcal"]:.2f} kcal/mol), '
                 f'{data["nbins"]} bins, k_LZ({temps[0]:g} K) {eff["k_lz"][0]:.3e} s-1, '
                 f'k_WC {eff["k_wc"][0]:.3e} s-1'
                 + (f', k_ZN {eff["k_zn"][0]:.3e} s-1' if 'k_zn' in eff else '')
                 + f', {data["seconds"]:.1f} s')
        for row in data.get('field') or []:
            self.log(f'kinetics: B = {row["field_t"]:g} T: k_LZ({temps[0]:g} K) '
                     f'{row["k_lz"][0]:.3e} s-1 ({row["passage"]} passage)')
        return self._save('kinetics', data, arrays)

    def _sigma(self, mr, cx):
        sp = self.spec
        if sp.sigma == 'auto':
            n_r = 2 if mr['chiral'] else 1
            n_x = 2 if cx['chiral'] else 1
            return mr['symmetry_number'] * n_x / (cx['symmetry_number'] * n_r)
        return float(sp.sigma)

    def _kinetics(self, role, mr, cx, so, sigma=None, nast=True, mp=None):
        """The rates from a reference minimum ``mr``, the crossing ``cx`` and
        the couplings ``so`` (the steps' data), ``mp`` the product minimum
        (default: the other state's): (data, arrays)."""
        sp = self.spec
        other = 'high' if role == 'low' else 'low'
        if mp is None:
            mp = self.results.get(f'minimum_{other}') or self._stored(f'minimum_{other}')
        fr = np.asarray(mr['frequencies_cm1'])
        fr = fr[fr > 0]
        fx = np.asarray(cx['frequencies_cm1'])
        fx = fx[fx > 0]
        fp = np.asarray(mp['frequencies_cm1'])
        fp = fp[fp > 0]
        e_r, e_x, e_p, level = mr['energy'], cx['energy'], mp['energy'], sp.method.xc
        if sp.refine:
            rf = self.results.get('refine')
            if rf is None:
                raise RuntimeError('refine: no energies (run the refine step first)')
            e_r = rf['energies'][f'minimum_{role}'][role]
            e_p = rf['energies'][f'minimum_{other}'][other]
            e_x = 0.5 * (rf['energies']['mecp']['low'] + rf['energies']['mecp']['high'])
            level = sp.refine
        # the product's lowest level above the reactant's: no product states
        # below it (an uphill crossing), so no transitions there
        floor = (e_p - e_r) * AUTOCM + 0.5 * (fp.sum() - fr.sum())
        base = K.Crossing(barrier_eh=e_x - e_r, soc_cm1=0.0,
                          grad=cx['grad'], gradmean=cx['gradmean'],
                          redmass_amu=cx['redmass_amu'],
                          zpe_r_cm1=0.5 * fr.sum(), zpe_x_cm1=0.5 * fx.sum(),
                          kind=cx.get('kind'), floor_cm1=max(floor, 0.0))
        thr = base.threshold_cm1
        if thr <= 0:
            raise RuntimeError(f'the ZPE-corrected MECP lies {thr:.1f} cm-1 below '
                               'the reference minimum: no barrier to cross')
        temps = np.asarray(sp.temperatures, float)
        opt = sp.kinetics
        nbins = sp.nbins or K.grid_bins(fr, fx, thr, temps.max(), sp.estep,
                                        solution=opt.solution)
        sigma = self._sigma(mr, cx) if sigma is None else float(sigma)
        binx = math.ceil(thr / sp.estep)
        t0 = time.time()
        dens = K.Densities(fr, fx, mr['inertia_amu_bohr2'], cx['inertia_amu_bohr2'],
                           nbins, binx, sp.estep, opt)
        couplings = [('effective', 'effective', so['effective_cm1'])]
        for mlo, v in sorted(so['intermediate_cm1'].items(), key=lambda kv: float(kv[0])):
            couplings.append(('intermediate', f'|M|={float(mlo):g}', v))
        for ch in _group_channels([tuple(c) for c in so['channels']]):
            couplings.append(('channel', ch['label'], ch['soc_cm1']))
        rows, arrays = [], {}
        for kind, label, h in couplings:
            res = dens.rates(replace(base, soc_cm1=h), temps, sigma)
            rows.append(dict(kind=kind, label=label, soc_cm1=h,
                             k_lz=res.kt_lz, k_wc=res.kt_wc,
                             arrhenius_lz=K.arrhenius(temps, res.kt_lz),
                             arrhenius_wc=K.arrhenius(temps, res.kt_wc),
                             wc_sqrt_a=res.wc_a))
            if res.kt_zn is not None:
                rows[-1].update(k_zn=res.kt_zn, arrhenius_zn=K.arrhenius(temps, res.kt_zn),
                                zn=res.extra.get('zn'))
            if kind == 'effective':
                arrays.update(energies_cm1=res.energies_cm1, p_lz=res.p_lz,
                              p_wc=res.p_wc, k_lz_e=res.k_lz, k_wc_e=res.k_wc,
                              dos_r=res.dos_r, dos_x=res.dos_x)
                if res.p_zn is not None:
                    arrays.update(p_zn=res.p_zn, k_zn_e=res.k_zn)
        q_check = [K.grid_partition(dens.dos_r, t, sp.estep) /
                   K.harmonic_partition(fr, mr['inertia_amu_bohr2'], t, opt.solution) - 1.0
                   for t in temps]
        data = dict(reference=role, reference_label=self._state(role).label,
                    barrier_electronic_eh=base.barrier_eh, barrier_level=level,
                    barrier_electronic_dft_eh=cx['energy'] - mr['energy'],
                    zpe_r_cm1=base.zpe_r_cm1, zpe_x_cm1=base.zpe_x_cm1,
                    threshold_cm1=thr, threshold_kcal=thr / AUTOCM * HARTREE_KCAL,
                    product_level_cm1=float(floor), zpe_p_cm1=0.5 * float(fp.sum()),
                    nbins=int(nbins), estep=sp.estep, sigma=sigma,
                    temperatures=temps, options=asdict(opt), rates=rows,
                    q_r_grid_vs_harmonic=q_check)
        if sp.field_tesla:
            ms_r = so['ms_low'] if role == 'low' else so['ms_high']
            data['field'] = []
            for b in sp.field_tesla:
                by = K.zeeman_crossings(so['channels'], ms_r, b, sp.field_g, role)
                zr = K.zeeman_rates(dens, base, by, temps, b, sigma, sp.field_g,
                                    sp.field_passage)
                data['field'].append(dict(
                    field_t=float(b), g=sp.field_g, passage=sp.field_passage,
                    k_lz=zr['k'], components={f'{m:+g}': v
                                              for m, v in zr['components'].items()},
                    arrhenius_lz=K.arrhenius(temps, zr['k'])))
        if nast:     # the same, in NAST's conventions (what SPINKS/NAST report)
            nd = K.Densities(fr, fx, mr['inertia_amu_bohr2'], cx['inertia_amu_bohr2'],
                             nbins, binx, sp.estep, K.Options(vib='nast', parity='nast'))
            rn = nd.rates(replace(base, soc_cm1=so['effective_cm1']), temps, sigma)
            data['nast_parity'] = dict(k_lz=rn.kt_lz, k_wc=rn.kt_wc)
        data['seconds'] = time.time() - t0
        return data, arrays

    # -- SI8: isotopologues ---------------------------------------------------

    def _stored(self, step):
        """A finished step's data from memory or its checkpoint; never runs
        the step (post-processing must not start electronic structure)."""
        r = self.results.get(step) or self._load(step)
        if r is None:
            raise RuntimeError(f'{step}: no checkpoint matching this spec in '
                               f'{self.workdir}; run the workflow first')
        return r

    def isotopologue(self, isotopes, label=None, sigma='auto'):
        """The rates of an isotopologue and the kinetic isotope effect, from
        the stored Hessians: no new electronic structure (Born-Oppenheimer
        surfaces, gradients and couplings do not depend on the masses).

        ``isotopes``: {atom index: mass in daltons, or a label of
        :data:`ISOTOPE_MASSES` such as ``'D'``, ``'13C'``, ``'18O'``}.  The
        reference minimum's frequencies and moments of inertia, the crossing
        point's transverse frequencies, reduced mass and moments, and the
        point groups (substituted atoms tagged so that symmetry they break
        is lost) are recomputed with the new masses; the rates are the
        kinetics step's, with the same grid.  ``sigma='auto'`` takes the
        symmetry numbers of the isotopologue's point groups (the spec's own
        ``sigma`` when that is a number).  The weak-coupling rate carries
        the tunnelling below the crossing (the Airy probability), the LZ
        rate does not, so their KIEs differ by the tunnelling's.

        Needs the finished steps' checkpoints (it raises rather than run a
        step).  Writes ``isotopologue_<label>.json`` and returns its data, with
        ``kie_lz``, ``kie_wc`` and ``kie_zn`` = k(parent) / k(isotopologue) per
        temperature for the effective coupling."""
        sp = self.spec
        kin = self._stored('kinetics')
        role = kin['reference']
        if sp.refine:
            self._stored('refine')
        mr = self._stored(f'minimum_{role}')
        mp = self._stored(f'minimum_{"high" if role == "low" else "low"}')
        cx, so = self._stored('crossing'), self._stored('soc')
        mx = self._stored(self._mecp_step())
        m0 = el.masses(el.build_mol(sp.symbols, mr['coords'], self._state(role),
                                    sp.method))
        m = m0.copy()
        tags = list(sp.symbols)
        names = {}
        for i, iso in sorted(isotopes.items()):
            i = int(i)
            m[i] = isotope_mass(sp.symbols[i], iso)
            k = names.setdefault(round(float(m[i]), 6), len(names) + 1)
            tags[i] = f'{sp.symbols[i]}{k}'
        label = label or '_'.join(f'{sp.symbols[int(i)]}{int(i)}-{v}'
                                  for i, v in sorted(isotopes.items()))
        xr = np.asarray(mr['coords'])
        xx = np.asarray(mx['coords'])
        fr = seam.harmonic_frequencies(mr['hessian'], m, xr)
        mp2 = dict(mp, frequencies_cm1=seam.harmonic_frequencies(
            mp['hessian'], m, np.asarray(mp['coords'])))
        sa = seam.analyze(cx['h_low'], cx['h_high'], cx['g_low'], cx['g_high'], m,
                          xx, weights=cx['weights'])
        g_r, g_x = el.point_group(tags, xr), el.point_group(tags, xx)
        s_r, c_r = el.symmetry_number(g_r)
        s_x, c_x = el.symmetry_number(g_x)
        mr2 = dict(mr, frequencies_cm1=fr,
                   inertia_amu_bohr2=seam.principal_moments(xr, m),
                   point_group=g_r, symmetry_number=s_r, chiral=c_r)
        cx2 = dict(cx, frequencies_cm1=sa.frequencies_cm1,
                   imaginary_cm1=sa.imaginary_cm1, redmass_amu=sa.redmass_amu,
                   inertia_amu_bohr2=seam.principal_moments(xx, m),
                   point_group=g_x, symmetry_number=s_x, chiral=c_x)
        if sigma == 'auto' and sp.sigma != 'auto':
            sigma = float(sp.sigma)
        sig = None if sigma == 'auto' else float(sigma)
        old_nbins = sp.nbins
        try:
            sp.nbins = int(kin['nbins'])        # the parent's grid
            data, _ = self._kinetics(role, mr2, cx2, so, sigma=sig, nast=False, mp=mp2)
        finally:
            sp.nbins = old_nbins
        eff0, eff = kin['rates'][0], data['rates'][0]

        def kie(name):
            # nan where both rates are zero (e.g. k_WC truncated to nothing)
            if f'k_{name}' not in eff0 or f'k_{name}' not in eff:
                return None
            a, b = np.asarray(eff0[f'k_{name}']), np.asarray(eff[f'k_{name}'])
            with np.errstate(divide='ignore', invalid='ignore'):
                return np.where(b != 0.0, a / np.where(b != 0.0, b, 1.0), np.nan)

        data.update(label=label, isotopes={str(k): v for k, v in isotopes.items()},
                    masses=m, frequencies_r_cm1=fr,
                    frequencies_x_cm1=sa.frequencies_cm1,
                    redmass_amu=sa.redmass_amu,
                    point_groups=[g_r, g_x],
                    kie_lz=kie('lz'), kie_wc=kie('wc'), kie_zn=kie('zn'),
                    threshold_shift_cm1=data['threshold_cm1'] - kin['threshold_cm1'])
        with open(self._path(f'isotopologue_{label}.json'), 'w') as f:
            json.dump(data, f, indent=1, default=_jsonable)
        t = data['temperatures']
        self.log(f'isotopologue {label}: threshold {data["threshold_cm1"]:.1f} cm-1 '
                 f'({data["threshold_shift_cm1"]:+.1f}), mu {sa.redmass_amu:.4f} amu, '
                 f'{g_r}/{g_x}; KIE({t[0]:g} K) LZ {data["kie_lz"][0]:.4f}, '
                 f'WC {data["kie_wc"][0]:.4f}'
                 + (f', ZN {data["kie_zn"][0]:.4f}' if data.get('kie_zn') is not None else ''))
        return data

    # -- outputs ------------------------------------------------------------

    def nast_groups(self, zpe_corrected=True):
        """The NAST input SPINKS exports: ``zpe = 0`` with the ZPE-corrected
        barrier, or ``zpe = 1`` with the electronic one."""
        sp = self.spec
        kin = self.results['kinetics']
        role = kin['reference']
        mr, cx, so = (self.results[f'minimum_{role}'], self.results['crossing'],
                      self.results['soc'])
        fr = np.asarray(mr['frequencies_cm1'])
        fx = np.asarray(cx['frequencies_cm1'])
        enx = kin['barrier_electronic_eh']
        if zpe_corrected:
            enx = kin['threshold_cm1'] / AUTOCM
        temps = np.asarray(kin['temperatures'])
        return {
            'keys': {'zpe': 0 if zpe_corrected else 1, 'printmore': True},
            'inputdata': {'freR': [float(v) for v in fr[fr > 0]],
                          'freX': [float(v) for v in fx[fx > 0]],
                          'inertR': [float(v) for v in mr['inertia_amu_bohr2']],
                          'inertX': [float(v) for v in cx['inertia_amu_bohr2']],
                          'enR': 0.0, 'enX': float(enx),
                          'maxn': int(kin['nbins']), 'Estep': int(sp.estep),
                          'T1': int(round(temps.min())), 'T2': int(round(temps.max()))},
            'probability': {'redmass': float(cx['redmass_amu']),
                            'soc': float(so['effective_cm1']),
                            'grad': float(cx['grad']),
                            'gradmean': float(cx['gradmean'])}}

    def write_outputs(self):
        nast_io.write_input(self._path('nast_zpe0.inp'), self.nast_groups(True))
        nast_io.write_input(self._path('nast_zpe1.inp'), self.nast_groups(False))
        with open(self._path('results.json'), 'w') as f:
            json.dump({k: {kk: vv for kk, vv in v.items()
                           if not (isinstance(vv, np.ndarray) and vv.size > 2000)}
                       for k, v in self.results.items()},
                      f, indent=1, default=_jsonable)
        with open(self._path('report.txt'), 'w') as f:
            f.write(self.report())
        self.log(f'report: {self._path("report.txt")}')
        if self.spec.plots:
            from electrolites.isc import plots
            paths = plots.write_all(self.workdir)
            self.log(f'plots: {len(paths)} figures in {self._path("plots")}')

    def report(self):
        sp, R = self.spec, self.results
        out = []
        w = out.append
        w('Spin-forbidden reaction kinetics (electrolites.isc.workflow)')
        w('=' * 72)
        w(f'atoms {len(sp.symbols)}, charge {sp.low.charge}; states '
          f'{sp.low.label} (2S={sp.low.spin}, {sp.low.kind}) and '
          f'{sp.high.label} (2S={sp.high.spin}, {sp.high.kind})')
        m = sp.method
        w(f'method {m.xc}/{m.basis}' + (f'-{m.disp}' if m.disp else '')
          + (' DF' if m.density_fit else '') + f', grids {m.grids_level}, {m.device}')
        w('')
        w('Minima')
        for role in ('low', 'high'):
            r = R[f'minimum_{role}']
            f = np.asarray(r['frequencies_cm1'])
            w(f'  {r["label"]:10s} E {r["energy"]:.10f} Eh  ZPE {r["zpe_cm1"]:9.2f} cm-1  '
              f'<S^2> {r["s2"]:.4f}  {r["point_group"]} (sigma {r["symmetry_number"]})  '
              f'lowest {f[0]:.1f} cm-1  {r["nsteps"]} gradients')
            if r['scf'].get('stable_external') is False:
                w(f'  {"":10s} (the closed-shell solution is RHF -> UHF unstable: '
                  'a broken-symmetry determinant lies lower)')
        lo, hi = R['minimum_low'], R['minimum_high']
        d = (hi['energy'] + hi['zpe_eh'] - lo['energy'] - lo['zpe_eh']) * HARTREE_KCAL
        w(f'  E+ZPE({hi["label"]}) - E+ZPE({lo["label"]}) = {d:.3f} kcal/mol')
        sc = R['scan']
        w('')
        w(f'Interpolation scan ({len(sc["lambdas"])} points): {sc["how"]}')
        for lam, a, b, gp in zip(sc['lambdas'], sc['e_low'], sc['e_high'], sc['gap_cm1']):
            w(f'  {lam:7.4f}  {a:.10f}  {b:.10f}  gap {gp:12.2f} cm-1')
        mc = R['mecp']
        w('')
        w(f'MECP: {mc["nsteps"]} steps, E {mc["e_low"]:.10f} / {mc["e_high"]:.10f} Eh, '
          f'gap {mc["gap_cm1"]:.2e} cm-1, <S^2> {mc["s2_low"]:.4f} / {mc["s2_high"]:.4f}')
        for s in mc.get('seam_saddles') or []:
            w(f'  stepped off a saddle on the seam at E {s["energy"]:.10f} ({s["point_group"]}, '
              f'imaginary transverse {np.round(s["imaginary_cm1"], 1).tolist()} cm-1)')
        cands = mc.get('candidates') or []
        if len(cands) > 1:
            e0 = min(c['energy'] for c in cands)
            w('  searches: ' + ', '.join(f'{c["name"]} {(c["energy"] - e0) * AUTOCM:+.1f} cm-1 '
                                         f'({c["nsteps"]} steps)' for c in cands)
              + f'; kept {mc["start"]}')
        for role in mc.get('below_minimum') or []:
            w(f'  WARNING: below the {self._state(role).label} minimum, which is therefore '
              'not the lowest one')
        if mc['scf_low'].get('stable_external') is False:
            w(f'  (the closed-shell {sp.low.label} is RHF -> UHF unstable here: a '
              'broken-symmetry determinant lies lower)')
        cx = R['crossing']
        if self._mecp_step() == 'mecp_refined':
            w(f'  crossing analysis and SOC below: at the {sp.refine} MECP (the shifted '
              f'{sp.method.xc} surfaces, so {sp.method.xc} gradients and Hessians)')
        w(f'  |dg| {cx["grad"]:.8f} Eh/bohr, mean gradient {cx["gradmean"]:.8f} '
          f'(sqrt|g1||g2| {cx["gradmean_norms"]:.8f}), {cx["kind"]}, '
          f'cos(g1,g2) {cx["cos_g"]:.6f}')
        w(f'  reduced mass {cx["redmass_amu"]:.6f} amu, lambda {cx["lam"]:.6f} '
          f'({cx["weights"]} effective Hessian), {cx["point_group"]} '
          f'(sigma {cx["symmetry_number"]})')
        fx = np.asarray(cx['frequencies_cm1'])
        w(f'  {fx.size} transverse frequencies, lowest {fx[:3].round(1).tolist()} cm-1, '
          f'ZPE_X {cx["zpe_cm1"]:.2f} cm-1')
        if np.size(cx['imaginary_cm1']):
            w(f'  imaginary transverse: {np.round(cx["imaginary_cm1"], 1).tolist()} cm-1')
        viol = [R['minimum_low'].get('translational_violation'),
                R['minimum_high'].get('translational_violation')] + \
            list(cx.get('translational_violation', {}).values())
        viol = [v for v in viol if v is not None]
        if viol:
            grid = cx.get('grid_response', False) or sp.method.is_hf
            note = ('(HF)' if sp.method.is_hf else '(with grid response)' if grid
                    else '(no grid response in the DFT Hessian)')
            w(f'Hessians: translational sum rule off by up to {max(viol):.1e} Eh/bohr^2 '
              + note + ('; sum rule imposed' if cx.get('sum_rule', not grid) else
                        ('' if grid else '; NOT imposed')))
        so = R['soc']
        w('')
        if so.get('orbitals', '').startswith('ROHF AVAS'):
            where = (f'the {sp.high.label} ROHF AVAS orbitals of '
                     + ', '.join(so['avas_labels']) + f' ({so["ncore"]} core)')
        elif so.get('orbitals', 'ROHF').startswith('ROHF'):
            where = f'the {sp.high.label} ROHF ' + ('SOMOs' if sp.soc_active == 'somo'
                                                     else 'orbitals')
        else:
            where = (f'the {sp.high.label} UHF natural orbitals ({so["ncore"]} core; '
                     'active occupations '
                     + ' '.join(f'{v:.4f}' for v in so['uno_occupations']) + ')')
        if 'sa_casscf_energies' in so:
            where += (', then SA-CASSCF over both spins (weights '
                      + '/'.join(f'{v:g}' for v in so['sa_weights']) + ')'
                      + ('' if so.get('sa_casscf_converged', True) else ', NOT converged'))
        w(f'SOC: CAS({so["nelecas"]},{so["ncas"]}) on {where}, {so["method"]} SOMF')
        mat = R['soc']['matrix_re'] + 1j * R['soc']['matrix_im']
        for i, a in enumerate(so['ms_low']):
            for j, b in enumerate(so['ms_high']):
                if abs(mat[i, j]) > 1e-6:
                    w(f'  <{sp.low.s:g},{a:+g}|H_SO|{sp.high.s:g},{b:+g}> = '
                      f'{mat[i, j].real:+.4f} {mat[i, j].imag:+.4f}i cm-1')
        w(f'  effective {so["effective_cm1"]:.4f} cm-1; intermediate '
          + ', '.join(f'|M|={float(k):g}: {v:.4f}' for k, v in so['intermediate_cm1'].items()))
        if abs(sp.high.s - sp.low.s) > 1:
            w(f'  |dS| = {abs(sp.high.s - sp.low.s):g}: zero at first order (SOMF is a '
              'one-electron operator); the rates below are zero')
        rf = R.get('refine')
        if rf:
            w('')
            w(f'Refined single points ({rf["method"]}'
              + (f', {rf["options"]}' if rf.get('options') else '') + '), Eh:')
            w('  point          state       ' + f'{rf["method"]:>18s}  {sp.method.xc:>18s}')
            for p, roles in REFINE_POINTS:
                for r in roles:
                    w(f'  {p:14s} {self._state(r).label:10s}  '
                      f'{rf["energies"][p][r]:18.10f}  {rf["dft_energies"][p][r]:18.10f}')
            where = (f'{rf["method"]} MECP (shifted {sp.method.xc} surfaces)'
                     if self._mecp_step() == 'mecp_refined' else f'{sp.method.xc} MECP')
            w(f'  adiabatic gap (high - low) {rf["adiabatic_gap_cm1"]:.1f} cm-1 '
              f'({sp.method.xc}: {rf["adiabatic_gap_dft_cm1"]:.1f}); the two states at the '
              f'{where} are {rf["mecp_gap_cm1"]:.1f} cm-1 apart '
              f'({sp.method.xc}: {rf["mecp_gap_dft_cm1"]:.1f}); E_X = their mean')
            mr = R.get('mecp_refined') if self._mecp_step() == 'mecp_refined' else None
            if mr:
                w(f'  MECP at the {rf["method"]} level: {len(mr["iterations"])} points, '
                  f'{mr["max_displacement_bohr"]:.3f} bohr (largest atom) from the '
                  f'{sp.method.xc} MECP' + ('' if mr['converged'] else ' -- NOT converged'))
                for it in mr['iterations']:
                    w(f'    point {it["iteration"]}: gap {it["gap_cm1"]:10.1f} cm-1 '
                      f'({sp.method.xc} {it["gap_dft_cm1"]:10.1f}), shifts '
                      f'{it["shift"]["low"]:.6f} / {it["shift"]["high"]:.6f} Eh, '
                      f'{it["max_displacement_bohr"]:.3f} bohr')
            if abs(rf['mecp_gap_cm1']) > REFINE_GAP_WARN_CM1:
                w(f'  WARNING: |gap| > {REFINE_GAP_WARN_CM1:g} cm-1, the {sp.method.xc} MECP '
                  'is not near a crossing at this level; E_X is a rough estimate')
            bad = [k for k, v in rf['points'].items() if v.get('casscf_converged') is False]
            if bad:
                w(f'  WARNING: CASSCF not converged at {", ".join(bad)}')
            cas = {tuple(v['cas']) for v in rf['points'].values() if v.get('cas')}
            if len(cas) > 1:
                w(f'  WARNING: different active spaces {sorted(cas)}; not comparable')
        kin = R['kinetics']
        w('')
        lev = kin.get('barrier_level', sp.method.xc)
        w(f'Kinetics: reference {kin["reference_label"]}; electronic barrier ({lev}) '
          f'{kin["barrier_electronic_eh"] * HARTREE_KCAL:.3f} kcal/mol'
          + (f' ({sp.method.xc}: {kin["barrier_electronic_dft_eh"] * HARTREE_KCAL:.3f})'
             if lev != sp.method.xc else '')
          + f', ZPE-corrected {kin["threshold_kcal"]:.3f} kcal/mol '
          f'({kin["threshold_cm1"]:.1f} cm-1)')
        o = kin['options']
        pl = kin.get('product_level_cm1')
        if pl is not None and pl > 0:
            w(f'  uphill: the product\'s lowest level (E + ZPE) lies {pl:.1f} cm-1 above the '
              'reactant\'s'
              + (f', {pl - kin["threshold_cm1"]:.1f} cm-1 above the threshold'
                 if pl > kin['threshold_cm1'] else '')
              + ('; no transitions below it (no product states: LZ, WC and ZN are zero '
                 'there)' if o.get('floor', False) else '; tunnelling below it is unphysical '
                 '(kinetics.floor off)'))
            if (o.get('floor', False) and not np.any(np.asarray(kin['rates'][0]['k_wc']))
                    and np.any(np.asarray(kin['rates'][0]['k_lz']))):
                w(f'  k_WC is zero: P_WC reaches 1 (and is truncated, {o["wc_truncate"]}) '
                  'below the product level; the coupling is too strong for first order')
        w(f'  DOS {o["vib"]} (subdiv {o["subdiv"]}), WC truncation {o["wc_truncate"]}, '
          f'{kin["nbins"]} bins of {kin["estep"]:g} cm-1, sigma {kin["sigma"]:g}; '
          f'grid Q_R / harmonic - 1: {max(abs(q) for q in kin["q_r_grid_vs_harmonic"]):.1e}')
        temps = np.asarray(kin['temperatures'])
        zn = 'k_zn' in kin['rates'][0]
        head = '  coupling                         SOC/cm-1 ' + ''.join(
            f'  k_LZ({t:g}K)  k_WC({t:g}K)' + (f'  k_ZN({t:g}K)' if zn else '')
            for t in temps[[0, -1]])
        w(head)
        for row in kin['rates']:
            klz, kwc = np.asarray(row['k_lz']), np.asarray(row['k_wc'])
            kzn = np.asarray(row['k_zn']) if zn else None
            w(f'  {row["kind"] + " " + row["label"]:32s} {row["soc_cm1"]:9.4f} '
              + ''.join(f'  {klz[i]:10.3e}  {kwc[i]:10.3e}'
                        + (f'  {kzn[i]:10.3e}' if zn else '') for i in (0, -1)))
        eff = kin['rates'][0]
        w('')
        w('  T/K      k_LZ/s-1       k_WC/s-1     ' + ('k_ZN/s-1      ' if zn else '')
          + '(effective SOC)   NAST conventions: k_LZ  k_WC')
        for i, t in enumerate(temps):
            w(f'  {t:7.2f}  {eff["k_lz"][i]:.6e}  {eff["k_wc"][i]:.6e}'
              + (f'  {eff["k_zn"][i]:.6e}' if zn else '')
              + f'                  {kin["nast_parity"]["k_lz"][i]:.6e}  '
              f'{kin["nast_parity"]["k_wc"][i]:.6e}')
        for name in ('lz', 'wc', 'zn'):
            a = eff.get(f'arrhenius_{name}')
            if a:
                w(f'  Arrhenius {name.upper()}: Ea {a[0]:.3f} kcal/mol, A {a[1]:.3e} s-1')
        if zn and eff.get('zn'):
            z = eff['zn']
            a2 = z['a'] ** 2
            if z['kind'] == 'sloped' and a2 > ZN_SLOPED_A2_MAX:
                note = (f'sloped and a^2 > {ZN_SLOPED_A2_MAX:g}: NAST\'s sloped ZN formulas '
                        'fall short of the exact linear model here (tests/test_isc_zn.py); '
                        'k_WC is the one to use')
            elif a2 < 1.0:
                note = 'strong coupling: WC overestimates, k_ZN is the one to use'
            else:
                note = 'k_ZN covers the whole coupling range; WC is first order in H_SO'
            w(f'  ZN, {z["kind"]} linear model of the crossing: a^2 {a2:.4g}, gap '
              f'{z["gap_cm1"]:.1f} cm-1 -- {note}')
        if kin.get('field'):
            w('')
            w('  Magnetic field (Zeeman-split crossings, LZ, '
              f'{kin["field"][0]["passage"]} passage; g = {kin["field"][0]["g"]:.6f})')
            w('  B/T       ' + ''.join(f'  k_LZ({t:g}K)' for t in temps[[0, -1]])
              + '  per reactant M_S at the first T')
            for row in kin['field']:
                k = np.asarray(row['k_lz'])
                comp = ', '.join(f'{m}: {np.asarray(v)[0]:.3e}'
                                 for m, v in row['components'].items())
                w(f'  {row["field_t"]:9.3f} ' + ''.join(f'  {k[i]:11.4e}' for i in (0, -1))
                  + f'  {comp}')
        w('')
        return '\n'.join(out) + '\n'


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description='spin-forbidden reaction kinetics')
    ap.add_argument('input', help='JSON or TOML input (see Spec.from_input)')
    ap.add_argument('workdir')
    ap.add_argument('--until', choices=STEPS)
    ap.add_argument('--plots', action='store_true',
                    help='also write the figures (one panel per file) to WORKDIR/plots')
    ap.add_argument('--mecp-parallel', action='store_true',
                    help='run the high-spin state of the MECP search on a second '
                         'GPU (the second one this process sees)')
    a = ap.parse_args(argv)
    if a.input.endswith('.toml'):
        import tomllib
        with open(a.input, 'rb') as f:
            inp = tomllib.load(f)
    else:
        with open(a.input) as f:
            inp = json.load(f)
    spec = Spec.from_input(inp, os.path.dirname(os.path.abspath(a.input)))
    if a.plots:
        spec.plots = True
    if a.mecp_parallel:
        spec.mecp_parallel = True
    if spec.mecp_parallel and spec.method.device == 'gpu':
        from electrolites.isc import remote
        remote.claim_first_gpu()     # this process on one GPU, the rest kept
    Workflow(spec, a.workdir).run(until=a.until)


if __name__ == '__main__':
    sys.exit(main())
