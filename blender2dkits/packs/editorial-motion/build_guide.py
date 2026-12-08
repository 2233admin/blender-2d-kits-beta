"""Write the human-readable breakdown from the same catalog used by the planner."""
import json
from pathlib import Path
import sys

PACK = Path(__file__).resolve().parent
ROOT = PACK.parents[1]
sys.path.insert(0, str(ROOT))
from techniques import plan


def guide():
    def load(name):
        return json.loads((PACK/'editorial_motion'/name).read_text(encoding='utf8'))
    lib, study = load('techniques.json'), load('all-these-nights.json')
    rows = plan(lib, study)
    lines = ['# 《All These Nights》手法拆解', '',
             '原作 -Ethfe-，公开版 1920 × 1080、30 fps、497 帧。下文帧号从 0 开始，表中末帧包含在内。[原片](https://www.bilibili.com/video/BV18ZtHzwEFz/)',
             '', '时间表记录画面中可见的关系。各行给出的 Blender 实施路线供新作品复用；参数里的 `ink` 是原片取值（颜色标签），新作品请用 `editorial_motion.plan(..., palette={...})` 映射到自己的色板，不要照抄。原作者的图层、蒙版和曲线未知。复刻工程采用矢量转绘，画廊透视保存在采样几何里。',
             '', '参数来自三处：叶操作的默认值、手法步骤的覆盖值、镜头实例的覆盖值。实测值另列在证据栏。未单独量过的子手法使用所在镜头的观察区间。', '',
             '## 镜头索引', '', '| 视频帧 | 实例 | 手法 | 画面观察 |', '| --- | --- | --- | --- |']
    for cue in sorted(study['cues'], key=lambda c: c['frames'][0]):
        a, b = cue['frames']
        mid = cue['method']
        lines.append(f"| F{a:03}–{b-1:03} | `{cue['id']}` | [{lib['methods'][mid]['title']}](#{mid}) | {cue['observation']} |")
    for mid, method in lib['methods'].items():
        lines.extend(['', f'<a id="{mid}"></a>', '', f"## {method['title']} · `{mid}`", '', method['intent'],
                      '', '| 步骤 | 对象角色 | 子手法 | 实施入口 | 输入 → 产物 | 怎样验 |', '| --- | --- | --- | --- | --- | --- |'])
        for step in method['steps']:
            op = lib['primitives'][step['op']]
            ports = [port + (' ← ' + step['bind'][port] if port in step.get('bind', {}) else '')
                     for port in op['inputs']]
            lines.append(f"| `{step['id']}` | `{step['role']}` | {op['title']} · `{step['op']}` | "
                         f"`{op['backend']['target']}` | {', '.join(ports)} → {op['output']} | {op['check']} |")
        for cue in (c for c in study['cues'] if c['method']==mid):
            lines.extend(['',f"**{cue['id']}**", ''])
            for r in (row for row in rows if row['cue']==cue['id']):
                a,b = r['frames']
                params = ', '.join(f'{k}={v}' for k,v in r['parameters'].items())
                lines.append(f"- F{a:03}–{b-1:03}　`{r['step']}`　{r['recipe']}　`{params}`")
                for e in r['evidence']:
                    data = json.dumps(e.get('samples',e.get('model')),ensure_ascii=False)
                    coords = f"，测量画布 {e['canvas']}" if 'canvas' in e else ''
                    scope = f"，范围 {e['scope']}" if 'scope' in e else ''
                    lines.append(f"  实测 `{e['metric']}`，单位 {e['unit']}{coords}{scope}，数据 `{data}`。")
    return '\n'.join(lines)+'\n'


if __name__ == '__main__':
    (ROOT/'docs/editorial-motion-study.md').write_text(guide(),encoding='utf8')
