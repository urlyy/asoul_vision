const members = {
  bella: ['贝拉', '#DB7D74'],
  diana: ['嘉然', '#E799B0'],
  eileen: ['乃琳', '#576690'],
  fiona: ['心宜', '#C93773'],
  gladys: ['思诺', '#7252C0'],
};

const canvas = document.querySelector('#boxes');
const draw = canvas.getContext('2d');

function render({ width, height, people }) {
  if (!(width > 0 && height > 0)) return;
  if (canvas.width !== width) canvas.width = width;
  if (canvas.height !== height) canvas.height = height;
  draw.clearRect(0, 0, width, height);

  const scale = window.devicePixelRatio || 1;
  const padding = 6 * scale;
  const textHeight = 15 * scale;
  draw.font = `600 ${15 * scale}px "Microsoft YaHei UI", system-ui, sans-serif`;
  draw.textBaseline = 'middle';
  for (const person of people) {
    if (!Object.hasOwn(members, person.member) || person.box?.length !== 4) continue;
    const [name, color] = members[person.member];
    draw.globalAlpha = person.opacity;
    const [x, y, right, bottom] = person.box;
    const label = `${name} · ${person.outfit || '未知'}`;
    draw.lineWidth = 2.5 * scale;
    draw.strokeStyle = color;
    draw.strokeRect(x, y, right - x, bottom - y);

    const left = Math.max(0, x) + padding;
    const top = Math.max(0, y) + padding + textHeight / 2;
    const textWidth = Math.min(right, width) - left - padding;
    if (textWidth <= 0 || top + textHeight / 2 > Math.min(bottom, height)) continue;
    draw.lineWidth = 3 * scale;
    draw.lineJoin = 'round';
    draw.strokeStyle = 'rgba(0,0,0,.85)';
    draw.strokeText(label, left, top, textWidth);
    draw.fillStyle = '#fff';
    draw.fillText(label, left, top, textWidth);
  }
  draw.globalAlpha = 1;
}

let tracks = new Map();
let pending = new Map();
let latestFrame;
let lastReceived = 0;
let lastPaint = 0;
let animation = null;

// When both edges travel together, follow the person. A sleeve or a hand
// can move just one edge by hundreds of pixels without moving the torso.
function followBox(box, target, elapsed, scale) {
  const dt = Math.min(elapsed, 34);
  const resize = 1 - Math.exp(-dt / 105);
  const result = box.slice();
  for (let axis = 0; axis < 2; axis++) {
    const near = target[axis] - box[axis];
    const far = target[axis + 2] - box[axis + 2];
    const shift = near * far > 0 ? Math.sign(near) * Math.min(Math.abs(near), Math.abs(far)) : 0;
    const travel = Math.abs(shift) >= 6 * scale ? shift : shift * (1 - Math.exp(-dt / 32));
    for (const i of [axis, axis + 2]) {
      const edge = box[i] + travel + (target[i] - box[i] - shift) * resize;
      result[i] = Math.abs(target[i] - edge) < 0.5 ? target[i] : edge;
    }
  }
  return result;
}

const missingMs = 120;

function startBox(previous, person) {
  if (previous?.person.member !== person.member) return person.box;
  // Compare successive measurements, since smoothing a resize can leave
  // the painted edges on opposite sides of a moving target.
  const box = previous.box.slice();
  const threshold = 6 * (window.devicePixelRatio || 1);
  for (const axis of [0, 1]) {
    const near = person.box[axis] - previous.person.box[axis];
    const far = person.box[axis + 2] - previous.person.box[axis + 2];
    if (near * far > 0 && Math.min(Math.abs(near), Math.abs(far)) >= threshold) {
      box[axis] = person.box[axis];
      box[axis + 2] = person.box[axis + 2];
    }
  }
  return box;
}

function nearbyTrack(person, now) {
  const [x, y, right, bottom] = person.box;
  const matches = [];
  for (const [id, track] of tracks) {
    if (track.person.member !== person.member ||
        now - (track.missingAt ?? now) >= missingMs) continue;
    const [a, b, r, s] = track.person.box;
    const intersection = Math.max(0, Math.min(right, r) - Math.max(x, a)) *
                         Math.max(0, Math.min(bottom, s) - Math.max(y, b));
    const smaller = Math.min((right - x) * (bottom - y), (r - a) * (s - b));
    const close = Math.abs(x + right - a - r) <= .6 * Math.max(right - x, r - a) &&
                  Math.abs(y + bottom - b - s) <= .6 * Math.max(bottom - y, s - b);
    if (intersection >= .55 * smaller && close) matches.push(id);
  }
  return matches.length === 1 ? matches[0] : null;
}

function paint(now) {
  const elapsedMs = Math.max(0, now - lastPaint);
  lastPaint = now;
  let moving = false;
  const people = [];
  const scale = window.devicePixelRatio || 1;
  for (const [id, track] of tracks) {
    const { person } = track;
    if (track.missingAt !== undefined) {
      const elapsed = now - track.missingAt;
      if (elapsed >= missingMs) {
        tracks.delete(id);
        continue;
      }
      moving = true;
      people.push({ ...person, box: track.box, opacity: Math.min(1, (missingMs - elapsed) / 60) });
      continue;
    }
    track.box = followBox(track.box, person.box, elapsedMs, scale);
    moving ||= track.box.some((edge, i) => edge !== person.box[i]);
    people.push({ ...person, box: track.box, opacity: 1 });
  }
  render({ ...latestFrame, people });
  animation = moving ? requestAnimationFrame(paint) : null;
}

await window.__TAURI__.event.listen('recognition-frame', ({ payload }) => {
  const now = performance.now();
  if (now - lastReceived > 500 || payload.width !== latestFrame?.width ||
      payload.height !== latestFrame?.height ||
      payload.scene_generation !== latestFrame?.scene_generation) {
    tracks.clear();
    pending.clear();
  }
  latestFrame = payload;
  lastReceived = now;
  const next = new Map();
  const waiting = new Map();
  const replaced = new Set();
  const visible = new Set(payload.people.map(person => person.track_id));
  const neighbors = new Map();
  for (const person of payload.people) {
    if (!tracks.has(person.track_id) && person.box?.length === 4) {
      neighbors.set(person.track_id, nearbyTrack(person, now));
    }
  }
  for (const person of payload.people) {
    if (!Object.hasOwn(members, person.member) || person.box?.length !== 4) continue;
    const previous = tracks.get(person.track_id);
    if (!previous) {
      const neighbor = neighbors.get(person.track_id);
      // An unchanged label with a unique replacement can move immediately.
      // Never retire a neighbor that still has its own detection.
      const sameOutfit = neighbor !== null && !visible.has(neighbor) && person.outfit_id &&
        tracks.get(neighbor).person.outfit_id === person.outfit_id &&
        [...neighbors.values()].filter(id => id === neighbor).length === 1;
      if (neighbor !== null && !sameOutfit && pending.get(person.track_id) !== neighbor) {
        waiting.set(person.track_id, neighbor);
        continue;
      }
      if (neighbor !== null && !visible.has(neighbor)) replaced.add(neighbor);
    }
    next.set(person.track_id, { person, box: startBox(previous, person) });
  }
  // Give visible results priority when the overlay is already at capacity.
  for (const [id, track] of tracks) {
    if (next.size >= 10) break;
    if (!next.has(id) && !replaced.has(id)) next.set(id, { ...track, missingAt: track.missingAt ?? now });
  }
  tracks = next;
  pending = waiting;
  if (animation === null) {
    animation = requestAnimationFrame(paint);
  }
});
