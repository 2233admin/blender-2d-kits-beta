"""Exercise the JSON contract using the checked-in study and a second authored shot."""
from copy import deepcopy
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from techniques import plan
from framing import _split_samples, simplify_box_keys

PACK = ROOT/'packs/editorial-motion/editorial_motion'


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def main():
    catalog = read(PACK/'techniques.json')
    study = read(PACK/'all-these-nights.json')
    rows = plan(catalog, study)
    assert len({(r['cue'], r['step']) for r in rows}) == len(rows)
    for f in range(study['source']['frames']):
        active = [r for r in rows if r['frames'][0] <= f < r['frames'][1]]
        assert active and plan(catalog, study, frame=f) == active
    by_step = {r['step']: r for r in plan(catalog, study, frame=76)}
    assert by_step['travel3']['evidence'][0]['samples'] == [[76,1358],[79,1224]]
    assert by_step['travel3']['parameters']['tolerance_px'] == .35
    assert by_step['rest']['role'] == 'page'
    assert by_step['rest']['bind'] == {'camera_keys': ['first-quote', 'page']}
    invalid = deepcopy(catalog)
    invalid['methods']['quote']['steps'][0]['bind'] = {'foreground': 'rest'}
    try:
        plan(invalid, study)
    except ValueError:
        pass
    else:
        raise AssertionError('A forward reference cannot supply an input')
    authored = read(HERE/'reading-handoff.json')
    r = plan(catalog, authored)
    assert len(r) == 3
    assert [x['frames'] for x in r if x['primitive']=='wipe'] == [[12,24],[19,31],[26,38]]
    for edit in [dict(frames=[0, 800]), dict(parameters={'typo': 1}),
                 dict(parameters={'direction': 2})]:
        bad = deepcopy(authored)
        bad['cues'][0]['steps']['row1'] = edit
        try:
            plan(catalog, bad, frame=0)
        except ValueError:
            pass
        else:
            raise AssertionError(edit)

    # Alternating 1 px jitter needs all poses at this tolerance.
    count = 0
    n = 1200
    def error(a, b, i):
        nonlocal count
        count += 1
        t = (i-a)/(b-a)
        return abs((1-t)*(a%2)+t*(b%2)-i%2)
    assert len(_split_samples(n-1, .35, error)) == n
    assert count < n*40, count
    assert len(simplify_box_keys([(i,i%2,0,10,10) for i in range(n)], tolerance_px=.35)) == n
    print(f'{len(catalog["methods"])} methods, {len(catalog["primitives"])} primitives, '
          f'{len(rows)} study steps, 497 frame queries; {count} jitter comparisons')


if __name__ == '__main__':
    main()
