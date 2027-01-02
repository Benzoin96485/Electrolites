"""Frequency-dependent dipole response of two-step double hybrids (D04).

The adiabatic generalized Kohn-Sham quasienergy determines the orbitals.
The scaled second-order term follows both harmonic components of TD-MP2.
See docs/M3_DH_DYNAMIC.md for the definition, checks and pole restrictions.
"""
import numpy as np

from . import _td_grid, mp2_dynamic, mp2_polar
from ._london_tau import LondonTau
from ._population import host

__all__ = ['polarizability']

_CACHE_BYTES = 64 << 20


class _KSResponse:
    """Keep the nonsymmetric orbital kernel local to one property evaluation."""

    def __init__(self, st, kinetic):
        self.mf = st.mf
        self.mol, self.xc = st.mf.mol, st.mf.xc
        self.tau = LondonTau(st.mf, st.xp) if kinetic == 'dobson' else None
        self.kernel = None
        self.folds = []
        dm = st.xp.asarray(st.mf.make_rdm1())
        self.dm = dm[None] if st.restricted else dm
        self.dim = len(self.dm)*dict(LDA=1, GGA=4, MGGA=5)[st.kind]
        self.cache = 8*(self.dim**2+len(self.dm))*len(st.mf.grids.weights) <= _CACHE_BYTES

    def gen_response(self, hermi):
        if hermi != 0:
            return self.mf.gen_response(hermi=hermi)
        if self.kernel is None:
            self.kernel = self.mf.gen_response(hermi=0)
        if self.tau is None:
            return self.kernel

        def vind(dm):
            odd = .5*(dm-dm.swapaxes(-2, -1))
            return self.kernel(dm)+self.tau.response(odd)
        return vind

    def _fold(self, st, ao, weight, dm):
        """Contract the third derivative with P once per grid block."""
        xp, nspin, ng = st.xp, len(dm), len(weight)
        rho = xp.stack([_td_grid._density(ao, d, st.kind, xp) for d in self.dm])
        p = xp.stack([_td_grid._density(ao, d, st.kind, xp) for d in dm])
        ground = rho[:, 0] if st.kind == 'LDA' else rho
        v, f, k = self.mf._numint.eval_xc_eff(
            self.xc, ground[0] if st.restricted else ground, deriv=3,
            xctype=st.kind, spin=nspin-1)[1:4]
        # As for the static k_xc term, only discard nonfinite tails.
        total = rho[:, 0].sum(axis=0)
        k = xp.where(xp.isfinite(k) | (total > 1.e-12), k, 0.)
        pflat = p.reshape(self.dim, ng)
        kp = xp.einsum('abcg,cg->abg', k.reshape((self.dim,)*3+(ng,)), pflat)*weight
        qp = None
        if self.tau is not None:
            # q = v_tau / rho per spin, differentiated along the relaxed
            # correlation density. Include the derivative of the divisor.
            inv = xp.where(rho[:, 0] > 1.e-12, 1./xp.maximum(rho[:, 0], 1.e-12), 0.)
            v_tau = v.reshape(nspin, 5, ng)[:, 4]
            f_tau = f.reshape(nspin, 5, self.dim, ng)[:, 4]
            fp = xp.einsum('sbg,bg->sg', f_tau, pflat)
            qp = xp.where(inv > 0, weight*inv*(fp-v_tau*inv*p[:, 0]), 0.)
        return kp, qp

    def mixed(self, st, xs, dm, w, sig):
        """Contributions to alpha from derivatives of the orbital kernel.

        P is the static relaxed PT2 density. At zero current P couples
        either to two even density responses or to two odd currents.
        """
        xp = st.xp
        even, odd, p = [], [], []
        for s, (xe, xo) in enumerate(xs):
            n, o, v = st.nocc[s], st.co[s], st.cv[s]
            p.append(st.mo[s] @ dm[s] @ st.mo[s].T)
            d = st.fac*(v @ xe[:, n:, :n] @ o.T)
            even.append(d+d.swapaxes(1, 2))
            if self.tau is not None and w:
                d = st.fac*(v @ xo[:, n:, :n] @ o.T)
                odd.append(d-d.swapaxes(1, 2))
        even_term, current = xp.zeros((3, 3)), xp.zeros((3, 3))
        for block, (coords, weight, _, _) in enumerate(_td_grid._blocks(self.mf, xp, 4096, False)):
            ao = _td_grid._ao(self.mf, coords, int(st.kind != 'LDA'), xp)
            if block < len(self.folds):
                kp, qp = self.folds[block]
            else:
                kp, qp = self._fold(st, ao, weight, p)
                if self.cache and st.nfreq > 1:
                    self.folds.append((kp, qp))
            d = xp.concatenate([xp.stack([_td_grid._density(ao, row, st.kind, xp)
                                          for row in spin]) for spin in even], axis=1)
            even_term -= xp.einsum('xag,yag->xy', d, xp.einsum('abg,ybg->yag', kp, d))
            if odd:
                # j^- j^+ = sigma J_x J_y, where sigma = sign(z^2).
                for q, spin in zip(qp, odd):
                    j = self.tau._current(ao, spin)
                    current += sig*xp.einsum('xkg,ykg->xy', j*q, j)
        return dict(xc_third=host(even_term), current_third=host(current))


def polarizability(mf, freq=0., *, c_os=None, c_ss=None, frozen=None, auxbasis=None,
                   kinetic=None, tol=1.e-10, max_cycle=80):
    """Undamped real- or imaginary-frequency response in atomic units.

    Supply a converged RKS or UKS object and the two explicit spin weights,
    or a completed DoubleHybrid. For tau meta-GGAs the default 'dobson'
    subtracts the paramagnetic current term. Select kinetic='plain' for
    the ordinary kinetic density. Frequencies may be a scalar or vector.
    Molecular scalar ECPs give the length-gauge valence response.
    """
    freqs, scalar = mp2_dynamic._frequencies(freq)
    if not hasattr(mf, '_scf') and (c_os is None or c_ss is None):
        raise ValueError('a bare KS reference needs both c_os and c_ss')
    options = dict(c_os=c_os, c_ss=c_ss, frozen=frozen, auxbasis=auxbasis)
    st = mp2_polar._setup(mf, options, 3, tol, max_cycle, electric_dipole=True)
    if st.kind not in ('LDA', 'GGA', 'MGGA'):
        raise NotImplementedError('dynamic double hybrids require a KS reference')
    if st.xp is not np:
        from .xc_omega import check_device
        check_device(st.mf._numint, st.mf.xc, int(not st.restricted))
    if st.kind == 'MGGA':
        if kinetic is None:
            kinetic = 'dobson'
        if kinetic not in ('dobson', 'plain'):
            raise ValueError("kinetic must be 'dobson' or 'plain'")
    elif kinetic is not None:
        raise ValueError('kinetic applies only to tau meta-GGAs')
    response = _KSResponse(st, kinetic)
    r = mp2_dynamic._calculate(st, freqs, scalar, response_ref=response)
    r.update(kinetic=kinetic, model='adiabatic-gks-tdpt2')
    return r
