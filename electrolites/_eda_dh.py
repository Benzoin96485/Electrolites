"""Non-orbital-optimized double hybrids in ETS-NOCV.

The scaled MP2 correction is an endpoint difference. NOCV orbitals,
occupations and transition-state matrix elements retain their KS definition.
"""

from dataclasses import dataclass
from math import fsum
from numbers import Integral, Real

import numpy as np
from pyscf import df
from pyscf.data.elements import chemcore

from ._population import array_module, host
from .dhdft import DoubleHybrid, PARAMETERS
from .solvent_corr import MP2


def _core(value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError("EDA-NOCV: frozen counts must be nonnegative integers")
    return int(value)


def parameters(name, orca7):
    names = {k.replace("-", ""): v for k, v in PARAMETERS.items()}
    key = name.upper().replace("-", "").replace("_", "")
    if key not in names:
        raise ValueError(f"EDA-NOCV: unknown double hybrid {name!r}")
    xc, os, ss = names[key]
    if orca7:
        # Keep the earlier ground-state library intact. ORCA 7.0 uses
        # PZ81 underneath P86 and rounded parameters on the two PBE forms.
        xc = xc.replace("GGA_C_P86VWN", "GGA_C_P86")
        if key == "PBEQIDH":
            return "0.69*HF + 0.31*PBE, 0.67*PBE", 0.33, 0.33
        if key == "PBE02":
            return "0.7937*HF + 0.2063*PBE, 0.5*PBE", 0.5, 0.5
    return xc, os, ss


def _scales(mf, spec):
    if isinstance(spec, str):
        # Only attach the scaling belonging to the actual SCF parent.
        for orca7 in (False, True):
            xc, os, ss = parameters(spec, orca7)
            if "".join(mf.xc.lower().split()) == "".join(xc.lower().split()):
                return spec, (os, ss)
        raise ValueError(f"EDA-NOCV: {spec} requires KS orbitals from double_hybrid_parameters")
    if not isinstance(spec, (tuple, list)) or len(spec) != 2:
        raise ValueError("EDA-NOCV: double_hybrid must be a name or (c_os,c_ss)")
    return "custom", spec


def _spin(dm, xp):
    return xp.stack((dm, dm)) * 0.5 if dm.ndim == 2 else dm


@dataclass
class _Contribution:
    os: float
    ss: float
    dm: object = None
    residual: float | None = None

    @property
    def energy(self):
        return self.os + self.ss


@dataclass(frozen=True)
class _Dispersion:
    method: str
    version: str
    atm: bool

    @classmethod
    def parse(cls, value, name):
        if isinstance(value, str) and name != "custom":
            value = (name, value)
        if not isinstance(value, (list, tuple)) or len(value) not in (2, 3):
            raise ValueError("EDA-NOCV: supply dh_dispersion=(method, version[, atm])")
        method, version = value[:2]
        if not all(isinstance(s, str) and s for s in (method, version)):
            raise ValueError("EDA-NOCV: expected a dispersion method and version")
        version = version.lower()
        if version not in ("d3bj", "d3zero", "d4"):
            raise ValueError("EDA-NOCV: expected d3bj, d3zero or d4")
        atm = value[2] if len(value) == 3 else version == "d4"
        if not isinstance(atm, bool):
            raise ValueError("EDA-NOCV: dispersion atm flag must be boolean")
        return cls(method, version, atm)

    def evaluate(self, mol):
        """Only real atoms enter a dispersion endpoint, even with counterpoise."""
        from pyscf.dispersion import dftd3, dftd4

        from .adld import library_model

        d4 = self.version == "d4"
        model_type = dftd4.DFTD4Dispersion if d4 else dftd3.DFTD3Dispersion
        name = self.method.lower().replace("_", "-")
        rev2021 = d4 and name.replace("-", "") == "revdsdpbep86/2021"
        model = model_type(
            mol, xc="revdsd-pbep86" if rev2021 else name, version=self.version, atm=self.atm
        )
        if rev2021:
            # The library lookup can silently return the older revDSD fit.
            # The 2021 parameters are explicit in ORCA 7 manual section 3.4.
            # PySCF's set_param creates a new handle, replacing the old one.
            import ctypes

            dftd4.libdftd4.dftd4_delete_param(ctypes.byref(model._param))
            model.set_param(s6=0.5917, s8=0.0, a1=0.371, a2=4.2014, s9=float(self.atm))
        label = self.version + ("+ATM" if self.atm else "")
        return library_model(mol, model, label)

    def add(self, res, adld):
        from .adld import difference

        info = res["fragments"]
        if any(f["mf_own"].do_disp() for f in info):
            raise ValueError("EDA-NOCV: a fragment already has a dispersion correction")
        whole = self.evaluate(res["mol"])
        parts = [self.evaluate(f["mf_own"].mol) for f in info]
        delta = difference(whole, parts, [f["atoms"] for f in info])
        for f, part in zip(info, parts):
            f["dispersion"] = part.energy
            f["energy"] += part.energy
            f["energy_own"] += part.energy
        res["dh_dispersion"] = (self.method, self.version, self.atm)
        res["dispersion_adduct"] = whole.energy
        res["dispersion"] = delta.energy
        res["interaction"] += delta.energy
        res["interaction_uncorrected"] += delta.energy
        if adld is not False:
            res["adld"] = delta


@dataclass
class Hybrid:
    name: str
    c_os: float
    c_ss: float
    auxbasis: object
    frozen: int
    cores: tuple
    density: str
    dispersion: _Dispersion | None = None

    def contribution(self, mf, nf, properties=False):
        """Scaled spin components and optional correlation-only AO densities."""
        xp = array_module(mf.mo_coeff)
        density = properties and self.density != "none"
        occ = np.atleast_2d(host(mf.mo_occ))
        no = np.count_nonzero(occ, axis=1)
        nv = occ.shape[1] - no
        if min(no) < nf:
            raise ValueError("EDA-NOCV: frozen count exceeds occupied pairs")
        # Count possible particle-hole excitations in each spin. Same-spin
        # pairs need two distinct holes *and* two distinct particles.
        pairs = np.minimum(no - nf, nv)
        alpha, beta = (pairs[0], pairs[0]) if len(pairs) == 1 else pairs
        if not ((self.c_os and alpha and beta) or (self.c_ss and max(alpha, beta) >= 2)):
            dm = xp.zeros((2, mf.mol.nao, mf.mol.nao)) if density else None
            residual = 0.0 if density and self.density == "relaxed" else None
            return _Contribution(0.0, 0.0, dm, residual)
        mp = MP2(mf, auxbasis=self.auxbasis, frozen=nf, c_os=self.c_os, c_ss=self.c_ss)
        dm = None
        if density:
            d = mp.make_rdm1(relaxed=self.density == "relaxed")
            dm = _spin(d - xp.asarray(mf.make_rdm1()), xp)
            trace = xp.einsum("sij,ji->s", dm, xp.asarray(mf.get_ovlp()))
            if not bool(xp.all(xp.isfinite(dm))) or float(abs(trace).max()) > 1e-7:
                raise ArithmeticError("EDA-NOCV: invalid MP2 difference density")
        else:
            mp.kernel()
        # The response driver skips its solve when the RHS is already zero.
        residual = getattr(mp, "z_residual", 0.0) if density and self.density == "relaxed" else None
        result = _Contribution(float(mp.e_os), float(mp.e_ss), dm, residual)
        if not np.isfinite(result.energy):
            raise ArithmeticError("EDA-NOCV: nonfinite MP2 correlation energy")
        return result

    def add(self, res, full):
        """Update interaction, counterpoise and preparation references."""
        adduct = self.contribution(full, self.frozen, True)
        xp = array_module(full.mo_coeff)
        dc = adduct.dm
        if dc is not None:
            dfrag = xp.zeros_like(dc)
            slices = full.mol.aoslice_by_atom()
        parts, own_energies = [], []
        for f, nf in zip(res["fragments"], self.cores):
            term = self.contribution(f["mf"], nf, True)
            own = self.contribution(f["mf_own"], nf) if res["counterpoise"] else term
            parts.append(term)
            own_energies.append(own.energy)
            f.update(
                energy_ks=f["energy"],
                energy_ks_own=f["energy_own"],
                mp2=term.energy,
                mp2_os=term.os,
                mp2_ss=term.ss,
                mp2_own=own.energy,
                mp2_frozen=nf,
                mp2_residual=term.residual,
            )
            f["energy"] += term.energy
            f["energy_own"] += own.energy
            if dc is None:
                continue
            # The fragment SCF takes |spin|. Flip both KS and MP2 contributions
            # consistently if the fragment is assigned negative signed spin.
            d = term.dm[::-1] if f["spin"] < 0 else term.dm
            d = host(d) if xp is np else xp.asarray(d)
            f["dm_mp2_correction"] = d
            if res["counterpoise"]:
                dfrag += d
            else:
                idx = xp.asarray(np.concatenate([np.arange(*slices[i, 2:]) for i in f["atoms"]]))
                dfrag[:, idx[:, None], idx] += d

        os = adduct.os - fsum(p.os for p in parts)
        ss = adduct.ss - fsum(p.ss for p in parts)
        raw = adduct.energy - fsum(own_energies)
        cp = os + ss - raw if res["counterpoise"] else None
        res.update(
            double_hybrid=self.name,
            ks_functional=full.xc,
            mp2_scale=(self.c_os, self.c_ss),
            ri_auxbasis=self.auxbasis,
            mp2_density=self.density,
            mp2_frozen=self.frozen,
            mp2_adduct=adduct.energy,
            mp2_adduct_os=adduct.os,
            mp2_adduct_ss=adduct.ss,
            mp2_residual=adduct.residual,
            mp2_os=os,
            mp2_ss=ss,
            mp2=os + ss,
            mp2_uncorrected=raw,
            mp2_bsse=cp,
            interaction_ks=res["interaction"],
            interaction_ks_uncorrected=res["interaction_uncorrected"],
            bsse_ks=res["bsse"],
        )
        res["interaction"] += os + ss
        res["interaction_uncorrected"] += raw
        if cp is not None:
            res["bsse"] += cp
        if dc is not None:
            res.update(dm_mp2_adduct=dc, dm_mp2_fragments=dfrag, dm_mp2_correction=dc - dfrag)


def reference(obj, spec, frozen, auxbasis):
    """Extract the converged KS reference and consistently scaled settings."""
    if isinstance(obj, (DoubleHybrid, MP2)):
        if spec is not None or frozen is not None or auxbasis is not None:
            raise ValueError("EDA-NOCV: settings come from the double-hybrid object")
        mf = obj._scf
        frozen = obj.frozen
        scales = obj.c_os, obj.c_ss
        if isinstance(obj, DoubleHybrid):
            name = obj.name
            auxbasis = obj.ri_auxbasis
            if obj.mp is not None:
                auxbasis = obj.mp.auxmol.basis
        else:
            if obj.reg.kind is not None:
                raise NotImplementedError("EDA-NOCV: regularized MP2")
            if obj.field is not None:
                raise ValueError("EDA-NOCV: pass the original PCM KS reference and double_hybrid")
            name, auxbasis = "custom", obj.auxbasis
    else:
        mf = obj
        if not hasattr(mf, "xc"):
            raise ValueError("EDA-NOCV: double hybrids require a KS reference")
        name, scales = _scales(mf, spec)
    if not hasattr(mf, "xc"):
        raise ValueError("EDA-NOCV: double hybrids require a KS reference")
    if any(isinstance(c, bool) or not isinstance(c, Real) or not np.isfinite(c) for c in scales):
        raise ValueError("EDA-NOCV: MP2 scale factors must be finite real numbers")
    return mf, (name, *map(float, scales), auxbasis, frozen)


def settings(options, mol, frags, charges, spins, fragment_frozen, density, dispersion=None):
    from .eda_nocv import _ghosted_mol

    name, c_os, c_ss, auxbasis, frozen = options
    density = "relaxed" if density is None else density
    if density not in ("none", "unrelaxed", "relaxed"):
        raise ValueError("EDA-NOCV: mp2_density must be 'none', 'unrelaxed' or 'relaxed'")
    if isinstance(frozen, str) and frozen == "auto":
        frozen = chemcore(mol)
    nf = 0 if frozen is None else _core(frozen)
    if fragment_frozen is None:
        cores = tuple(
            chemcore(_ghosted_mol(mol, atoms, q, abs(s))) if nf else 0
            for atoms, q, s in zip(frags, charges, spins)
        )
    else:
        try:
            cores = tuple(map(_core, fragment_frozen))
        except TypeError as exc:
            raise ValueError("EDA-NOCV: fragment_frozen needs one count per fragment") from exc
    if len(cores) != len(frags) or sum(cores) != nf:
        raise ValueError("EDA-NOCV: fragment_frozen needs one count per fragment summing to frozen")
    for atoms, q, s, n in zip(frags, charges, spins, cores):
        if 2 * n > sum(mol.atom_charges()[atoms]) - q - abs(s):
            raise ValueError("EDA-NOCV: frozen count exceeds occupied pairs on a fragment")
    # Resolve the default on the complete, named basis. Own-basis fragments
    # carry the explicit shell lists and could otherwise trigger a different
    # even-tempered fit, changing the uncorrected interaction and BSSE.
    if auxbasis is None:
        auxbasis = df.make_auxbasis(mol, mp2fit=True)
    correction = _Dispersion.parse(dispersion, name) if dispersion is not None else None
    return Hybrid(name, c_os, c_ss, auxbasis, nf, cores, density, correction)
