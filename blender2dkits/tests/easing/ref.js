// Dumps reference values from the REAL remotion package (read-only) to a JSON file.
// Usage: node ref.js <remotion/dist/cjs dir> <out.json>
const path = require('path');
const dir = process.argv[2], out = process.argv[3];
const {Easing} = require(path.join(dir, 'easing.js'));
const {interpolate} = require(path.join(dir, 'interpolate.js'));
const {spring, measureSpring} = require(path.join(dir, 'spring', 'index.js'));
const {interpolateColors} = require(path.join(dir, 'interpolate-colors.js'));
const cases = require('./cases.json');

function build(s) {
  const [n, ...a] = s;
  switch (n) {
    case 'in': return Easing.in(build(a[0]));
    case 'out': return Easing.out(build(a[0]));
    case 'in_out': return Easing.inOut(build(a[0]));
    case 'poly': return Easing.poly(a[0]);
    case 'elastic': return Easing.elastic(...a);
    case 'back': return Easing.back(...a);
    case 'bezier': return Easing.bezier(...a);
    case 'spring': return Easing.spring(a[0] || {});
    case 'spring_tail': return Easing.spring({allowTail: true, ...a[0]});
    default: return Easing[n];
  }
}
const ref = {version: require(path.join(dir, '..', '..', 'package.json')).version,
  easings: [], interpolate: [], springs: [], measure: [], colors: []};

const ts = [];
for (let i = -30; i <= 40; i++) ts.push(i / 20);
for (const t of [0, 0.5, 1, 1 / 3, 0.999999, 1e-9, 0.37, 0.8123]) ts.push(t);
ref.ts = ts;
for (const s of cases.easings) {
  const f = build(s);
  ref.easings.push({spec: s, y: ts.map(t => f(t))});
}
const frames = [];
for (let f = -12; f <= 80; f += 1.5) frames.push(f);
frames.push(0, 10, 20, 30, 40, 50, 17.25);
ref.frames = frames;
const eas = [['cubic'], ['out', ['cubic']], ['in_out', ['sin']], ['bezier', 0.16, 1, 0.3, 1], ['elastic'],
  ['spring_tail', {damping: 10}], ['spring', {damping: 10}], ['bounce']];
for (const c of cases.interpolate) {
  const base = {};
  if (c.output) base.output = c.output;
  if (c.posterize) base.posterize = c.posterize;
  const n = c.in.length;
  const variants = [];
  for (const el of ['extend', 'clamp', 'identity', 'wrap'])
    for (const er of ['extend', 'clamp', 'identity', 'wrap'])
      variants.push([el, er, null]);
  for (const e of eas) variants.push(['extend', 'extend', e], ['clamp', 'clamp', e], ['clamp', 'extend', e], ['extend', 'clamp', e]);
  if (n > 1) {
    const list = [];
    for (let i = 0; i < n - 1; i++) list.push(eas[i % eas.length]);
    variants.push(['clamp', 'clamp', {list}], ['extend', 'clamp', {list}]);
    const tail = [];
    for (let i = 0; i < n - 1; i++) tail.push(i % 2 ? ['linear'] : ['spring_tail', {damping: 12}]);
    variants.push(['clamp', 'clamp', {list: tail}], ['extend', 'extend', {list: tail}]);
  }
  for (const [el, er, e] of variants) {
    const o = {...base, extrapolateLeft: el, extrapolateRight: er};
    if (e) o.easing = e.list ? e.list.map(build) : build(e);
    let y;
    try { y = frames.map(f => interpolate(f, c.in, c.out, o)); } catch (err) { y = {error: String(err)}; }
    ref.interpolate.push({case: c, el, er, easing: e, y});
  }
}
for (const fps of cases.fps) {
  for (const sc of cases.springs) {
    const fr = [];
    for (let f = 0; f <= 120; f += 1) fr.push(f);
    for (const f of [0.5, 1.25, 7.75, 33.1, 60.5, -3, 200.5]) fr.push(f);
    const y = fr.map(f => {
      try {
        return spring({frame: f, fps, config: sc.config, from: sc.from, to: sc.to, durationInFrames: sc.duration,
          durationRestThreshold: sc.threshold, delay: sc.delay, reverse: sc.reverse});
      } catch (e) { return {error: String(e)}; }
    });
    ref.springs.push({fps, case: sc, frames: fr, y});
    let m;
    try { m = measureSpring({fps, config: sc.config, threshold: sc.threshold}); } catch (e) { m = {error: String(e)}; }
    ref.measure.push({fps, case: sc, m});
  }
}
for (const c of cases.colors) {
  const o = {};
  if (c.easing) o.easing = build(c.easing);
  if (c.posterize) o.posterize = c.posterize;
  const fr = [];
  for (let f = -3; f <= 25; f += 0.75) fr.push(f);
  ref.colors.push({case: c, frames: fr, rgba: fr.map(f => interpolateColors(f, c.in, c.c, o))});
}
require('fs').writeFileSync(out, JSON.stringify(ref));
console.log('remotion', ref.version, 'wrote', out, 'easings', ref.easings.length, 'interp', ref.interpolate.length,
  'springs', ref.springs.length, 'colors', ref.colors.length);
