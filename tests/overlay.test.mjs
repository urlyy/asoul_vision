// Run with node --test tests/overlay.test.mjs. Drive the overlay without a desktop.
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { runInNewContext } from 'node:vm';

const script = await readFile(new URL('../desktop/ui/overlay.js', import.meta.url), 'utf8');

async function overlay() {
  let listener, animation, time;
  const boxes = [];
  const draw = {
    clearRect() { boxes.length = 0; },
    strokeRect(x, y, w, h) { boxes.push([x, y, x + w, y + h]); },
    strokeText() {},
    fillText() {},
  };
  await runInNewContext(`(async () => { ${script} })()`, {
    window: { devicePixelRatio: 1, __TAURI__: { event: {
      listen(name, callback) {
        assert.equal(name, 'recognition-frame');
        listener = callback;
      },
    } } },
    document: { querySelector: () => ({ getContext: () => draw }) },
    performance: { now: () => time },
    requestAnimationFrame(callback) { animation = callback; return 1; },
  });
  return (ms, left, scene = 0, right = left + 180, id = 1, outfit = 'coat') => {
    time = ms;
    const people = Array.isArray(left) ? left : left === null ? [] : [
      { track_id: id, member: 'bella', outfit_id: outfit, box: [left, 10, right, 710] },
    ];
    listener({ payload: { people, scene_generation: scene, width: 1920, height: 1080 } });
    const paint = animation;
    animation = null;
    paint(time);
    return boxes;
  };
}

test('a unique same-outfit replacement follows the current frame without a confirmation delay', async () => {
  const frame = await overlay();
  frame(0, 150);
  assert.deepEqual(frame(16, 180, 0, 360, 2), [[180, 10, 360, 710]]);
  assert.deepEqual(frame(32, 205, 0, 385, 3, 'skirt'), [[180, 10, 360, 710]]);
  assert.deepEqual(frame(48, 220, 0, 400, 3, 'skirt'), [[220, 10, 400, 710]]);
});

test('nearby duplicates still need confirmation', async () => {
  const frame = await overlay();
  frame(0, 150);
  const people = [2, 3].map(id => ({
    track_id: id, member: 'bella', outfit_id: 'coat', box: [id * 20 + 110, 10, id * 20 + 290, 710],
  }));
  assert.equal(frame(16, people).length, 1);
  assert.equal(frame(32, people).length, 2);
});

test('a moving box follows the latest measurement with bounded smoothing', async () => {
  const frame = await overlay();
  for (let i = 0; i < 30; i++) {
    const x = 200 + 12 * i;
    assert.deepEqual(frame(i * 33, x), [[x, 10, x + 180, 710]]);
  }
  const [[x]] = frame(990, 551);
  assert.ok(x < 551 && x >= 549);
});

test('one noisy edge is damped without shifting the opposite side', async () => {
  const frame = await overlay();
  frame(0, 420, 0, 1200);
  const [[left, , right]] = frame(33, 598, 0, 1204);
  assert.ok(left > 420 && left < 480);
  assert.ok(right > 1200 && right <= 1204);
  const [[next]] = frame(66, 420, 0, 1200);
  assert.ok(next >= 420 && next < left);
});

test('motion during a zoom follows both measured edges, even after a damped resize', async () => {
  const frame = await overlay();
  frame(0, 200, 0, 420);
  frame(16, 160, 0, 460);
  assert.deepEqual(frame(32, 172, 0, 505), [[172, 10, 505, 710]]);
  assert.deepEqual(frame(48, 130, 0, 495), [[130, 10, 495, 710]]);
});

test('brief dropouts are tolerated but cuts and old boxes clear promptly', async () => {
  const frame = await overlay();
  frame(0, 200);
  assert.equal(frame(33, null).length, 1);
  assert.equal(frame(166, null).length, 0);
  frame(199, 240);
  assert.equal(frame(232, null, 1).length, 0);
  assert.deepEqual(frame(265, 800, 1), [[800, 10, 980, 710]]);
});
