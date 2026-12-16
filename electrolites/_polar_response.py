"""Static SCF orbital response to electric fields on NumPy and CuPy."""
import numpy as np

from ._population import host


def static_response(mf, int_r, xp, tol, max_cycle):
    """Solve the three coupled field perturbations in virtual-occupied blocks."""
    mo_coeff = xp.asarray(mf.mo_coeff)
    mo_occ = host(mf.mo_occ)
    mo_energy = xp.asarray(mf.mo_energy)
    restricted = mo_coeff.ndim == 2
    if restricted:
        mo_coeff, mo_energy, mo_occ = (mo_coeff[None], mo_energy[None],
                                       mo_occ[None])
    nspin = len(mo_coeff)
    occ_fac = 2. if restricted else 1.
    co = [mo_coeff[s][:, mo_occ[s] > 0] for s in range(nspin)]
    cv = [mo_coeff[s][:, mo_occ[s] == 0] for s in range(nspin)]
    e_ai = [mo_energy[s][mo_occ[s] == 0][:, None]
            - mo_energy[s][mo_occ[s] > 0][None, :] for s in range(nspin)]
    h1 = [cv[s].T @ int_r @ co[s] for s in range(nspin)]
    sizes = [int(e.size) for e in e_ai]
    vresp = mf.gen_response(hermi=1)

    def dms_of(us):
        out = []
        for s in range(nspin):
            d = cv[s] @ us[s] @ co[s].T * occ_fac
            out.append(d + d.transpose(0, 2, 1))
        return out

    def resp(dms):
        if restricted:
            return xp.asarray(vresp(dms[0]))[None]
        return xp.asarray(vresp(xp.stack(dms)))

    def split(v):
        out, p = [], 0
        for s in range(nspin):
            out.append(v[:, p:p + sizes[s]].reshape(-1, *e_ai[s].shape))
            p += sizes[s]
        return out

    def aop(v):
        us = split(v.reshape(-1, sum(sizes)))
        v1 = resp(dms_of(us))
        return xp.hstack([((cv[s].T @ v1[s] @ co[s]) / e_ai[s]
                           ).reshape(len(us[s]), -1) for s in range(nspin)])

    b = xp.hstack([(-h1[s] / e_ai[s]).reshape(3, -1) for s in range(nspin)])
    if xp is np:
        from pyscf import lib
        # The block solver can drop a small direction during QR even
        # when another component still needs work. Refine those residuals
        # independently at unit norm, including symmetry-forbidden fields.
        solution = lib.krylov(aop, b, tol=tol, max_cycle=max_cycle, verbose=0)
        for _ in range(3):
            residual = b - solution - aop(solution)
            norms = np.linalg.norm(residual, axis=1)
            if norms.max() <= tol:
                break
            for i in np.flatnonzero(norms > tol):
                step = lib.krylov(aop, residual[i]/norms[i], tol=tol,
                                  max_cycle=max_cycle, verbose=0)
                solution[i] += step*norms[i]
    else:
        from .nmr_uks import krylov_refined
        solution = krylov_refined(aop, b, tol, max_cycle)
    us = split(solution)
    return dict(us=us, co=co, cv=cv, int_r=int_r, occ_fac=occ_fac,
                restricted=restricted, nspin=nspin, dms=dms_of(us),
                resp=resp)
