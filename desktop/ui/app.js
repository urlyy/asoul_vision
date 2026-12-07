const toggle = document.querySelector('#recognition');
let recognizing = false;
function setRecognizing(enabled) {
  recognizing = enabled;
  toggle.classList.toggle('running', enabled);
  toggle.textContent = enabled ? "停止识别" : "开启识别";
}
const display = document.querySelector('#display');
const device = document.querySelector('#device');
const status = document.querySelector('#status');
const alert = document.querySelector('#error');
const { core, event } = window.__TAURI__;
const updateButton = document.querySelector('#update');

function showAvailableUpdate(version) {
  const ready = '更新';
  updateButton.textContent = ready;
  updateButton.hidden = false;
  updateButton.onclick = async () => {
    updateButton.disabled = toggle.disabled = display.disabled = device.disabled = true;
    updateButton.textContent = '正在下载更新…';
    try {
      await core.invoke('install_update', { version });
    } catch (error) {
      alert.textContent = String(error);
      alert.hidden = false;
      updateButton.textContent = ready;
      updateButton.disabled = toggle.disabled = display.disabled = device.disabled = false;
      if (recognizing) void setRecognition();
    }
  };
}

void core.invoke('check_update').then(version => {
  if (version) showAvailableUpdate(version);
}).catch(error => console.warn('检查更新失败', error));

function showError(error) {
  setRecognizing(false);
  status.textContent = '识别未启动';
  alert.textContent = String(error);
  alert.hidden = false;
}

async function setRecognition() {
  alert.hidden = true;
  status.textContent = recognizing ? '正在启动识别…' : '识别已关闭';
  try {
    await core.invoke('set_recognition', { enabled: recognizing, display: JSON.parse(display.value || 'null'), device: device.value });
  } catch (error) {
    showError(error);
  }
}

await event.listen('recognition-status', ({ payload }) => {
  if (!recognizing) return;
  if (payload.stage === 'dependencies') status.textContent = '正在准备推理环境…';
  if (payload.stage === 'models') status.textContent = '正在加载识别模型…';
  if (payload.stage === 'ready') {
    status.textContent = ['识别中', payload.device, payload.deviceName].filter(Boolean).join(' · ');
  }
});

await event.listen('recognition-error', ({ payload }) => {
  if (recognizing) showError(payload);
});

toggle.addEventListener('click', () => {
  setRecognizing(!recognizing);
  void setRecognition();
});
device.addEventListener('change', () => { if (recognizing) void setRecognition(); });
display.addEventListener('change', () => { if (recognizing) void setRecognition(); });

try {
  const monitors = await core.invoke('list_displays');
  let secondary = 0;
  for (const monitor of monitors) {
    const name = monitor.primary ? '主显示器' : `副显示器 ${++secondary}`;
    display.add(new Option(`${name} · ${monitor.width} × ${monitor.height}`, JSON.stringify(monitor.area)));
  }
  if (!monitors.length) throw new Error('未找到显示器');
  display.disabled = false;
  toggle.disabled = false;
  setRecognizing(true);
  await setRecognition();
} catch (error) {
  showError(error);
}
