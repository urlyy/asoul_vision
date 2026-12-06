const members = {
  bella: ['贝拉', '#DB7D74'],
  diana: ['嘉然', '#E799B0'],
  eileen: ['乃琳', '#576690'],
  fiona: ['心宜', '#C93773'],
  gladys: ['思诺', '#7252C0'],
};

const canvas = document.querySelector('#boxes');
const draw = canvas.getContext('2d');
let aliases = {};
try { aliases = JSON.parse(localStorage.getItem('outfit-names') || '{}') || {}; } catch {}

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
    const [x, y, right, bottom] = person.box;
    const label = `${name} · ${aliases[person.outfit_id] || person.outfit || '衣服未知'}`;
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
}

await window.__TAURI__.event.listen('recognition-frame', ({ payload }) => render(payload));
