import json,os

OPTIONS = json.loads(os.environ.get('DLPNO_READ_SCREEN_OPTIONS', '{}'))
if set(OPTIONS)-{'ri_fused', 'ri_plan', 'orbital_plan', 'overlap_replay'}:
    raise ValueError('Unknown local-read screening option')
