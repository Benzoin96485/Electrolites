"""Native GFN with nonlinear MOIST SLIC and independent material perturbations."""
from dataclasses import dataclass, replace
import json
import math
import re
from pathlib import Path

from benchmarks import gfn_moist_orca as ref

DATA = Path(__file__).with_name('data')/'gfn_slic_orca7.json'
STEPS = dict(eps=.1, alpha=.001, beta=.025, gamma=.001, mu=.001, phi_static=.01)
META = {**ref.META, 'parameter_steps': STEPS}


@dataclass(frozen=True)
class Case(ref.Case):
    model: str = 'slic'
    profile: str = 'water'
    parameter: str = ''
    k: int = 0

    @property
    def failed(self):
        return self.gfn == 2 and self.name == 'oh' and self.temperature in (300, 600)

    @property
    def static_shift(self):
        return self.base.geometry()[0]*self.params()['phi_static']

    def params(self):
        p = dict(eps=78.355, alpha=.5, beta=-17.1, gamma=-.5, phi_static=0.)
        if self.profile == 'custom':
            p.update(eps=25., alpha=.4, beta=-11., gamma=-.35, mu=-.18, phi_static=.01)
        elif self.profile == 'zero':
            p.update(alpha=0., beta=0., gamma=0.)
        elif self.profile == 'mu':
            p.update(mu=-.2)
        elif self.profile == 'phi':
            p.update(phi_static=.01)
        if self.parameter:
            p[self.parameter] = round(p[self.parameter]+self.k*STEPS[self.parameter], 12)
        return p

    def deck(self):
        kw = f'SLIC(water) {ref.CAVITIES[self.cavity]}'
        if self.joint:
            kw += ' GOSTSHYP(2GPa) PV(1GPa)'
        inp = self.base.deck().replace('PrintMOs', 'PrintMOs '+kw)
        if self.temperature != 300:
            inp = inp.replace('MaxIter 300 end', f'MaxIter 500 SmearTemp {self.temperature} end')
        p = self.params()
        extra = '' if self.point else ' ESP Gaussian'
        if self.profile == 'tight':
            extra += ' %pcm Newton_Tol 1e-13 Newton_MaxIter 40 end'
        if self.profile == 'custom' or self.parameter == 'eps':
            extra += ' Epsilon '+str(round(p['eps'], 12))
        params = ' '.join(f'{k.title()} {p[k]:.12g}' for k in ('alpha', 'beta', 'gamma', 'mu')
                          if k in p)
        if p['phi_static'] or self.parameter == 'phi_static':
            params += f" Phi_Static {p['phi_static']:.12g}"
        return inp.replace('* xyz', f'%moist{extra} %slic {params} end end\n* xyz')


def cases():
    for level in (1, 2):
        for name in ('water', 'formaldehyde', 'formate', 'ammonium', 'dimer', 'oh'):
            yield f'{level}/{name}', Case(level, name=name,
                                           temperature=600 if level == 2 and name == 'oh' else 300)
        for mode, params in [('cfc', dict(cavity='cfc')), ('iswig', dict(cavity='iswig')),
                             ('gaussian', dict(point=False)), ('mix', dict(joint=True))]:
            yield f'{level}/{mode}', Case(level, **params)
        for profile in ('phi', 'mu', 'tight', 'custom', 'zero'):
            name = 'water' if profile == 'tight' else 'formate'
            yield f'{level}/{profile}', Case(level, name=name, profile=profile)
    for t in (300, 1500):
        yield f'2/oh{t}', Case(2, name='oh', temperature=t)
    for mode in ('water', 'cfc', 'iswig', 'mix', 'gaussian'):
        for k in ref.pv.OFFSETS:
            case = {'water': Case(2), 'cfc': Case(2, cavity='cfc'),
                    'iswig': Case(2, cavity='iswig'), 'mix': Case(2, joint=True),
                    'gaussian': Case(2, point=False)}[mode]
            yield f'scan/{mode}{k:+d}', replace(case, offset=k)
    for profile in ('water', 'custom'):
        for name in STEPS:
            if profile == 'water' and name == 'mu':
                continue
            for k in ref.pv.OFFSETS:
                case = Case(2, name='formate', profile=profile, parameter=name, k=k)
                yield f'{profile}/{name}{k:+d}', case


CASES = dict(cases())


def settings(case):
    kw = ref.settings(case)
    params = case.params()
    options = kw['moist_options']
    kw['solvent'] = params.pop('eps')
    options['phi_static'] = params.pop('phi_static')
    options['slic'] = params
    if case.profile == 'tight':
        options.update(newton_tol=1.e-13, newton_maxiter=40)
    return kw


def _record(folder, key, exe):
    c = CASES[key]
    _, row = ref._record(folder, key, exe, CASES)
    text = (folder/key/'case.out').read_text()
    params = c.params()
    params.setdefault('mu', params['alpha']*math.tanh(params['gamma']))
    for name, expected in params.items():
        label = {'phi_static': 'Static potential', 'eps': 'Epsilon'}.get(name, name.title())
        value = re.search(r'^ +'+label+r' +\.\.\. +([-0-9.]+)', text, re.M)
        if not value or abs(float(value[1])-expected) > 5.01e-7:
            raise ValueError(f'unexpected {label} at {key}')
    return key, row


def generate(folder, exe=None, workers=1):
    with ref.ThreadPoolExecutor(workers) as pool:
        data = dict(pool.map(lambda k: _record(folder, k, exe), CASES))
    return ref._validate(dict(meta=META, rows=data), CASES, META)


def read(path=DATA):
    return ref._validate(json.loads(path.read_text()), CASES, META)


def compare(key, data, device='cpu'):
    return ref.compare(key, data, device, cases=CASES, settings_fn=settings)


def stencil(data, prefix, step):
    a, b, c, d = [data['rows'][f'{prefix}{k:+d}']['energy'] for k in ref.pv.OFFSETS]
    return (a-8*b+8*c-d)/(12*step)


if __name__ == '__main__':
    ref._cli(CASES, generate, read, compare, __doc__)
