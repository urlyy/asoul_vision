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
const recognitionProgress = document.querySelector('#recognition-progress');
const { core, event } = window.__TAURI__;
const updateButton = document.querySelector('#update');
const updateStatus = document.querySelector('#update-status');
const updateProgress = document.querySelector('#update-progress');
const logsButton = document.querySelector('#logs');
let starting = false;
const recognitionStages = {
  dependencies: '正在准备运行环境…',
  resolving: '正在检查运行所需依赖…',
  download: '正在下载运行所需依赖…',
  installing: '正在安装运行所需依赖…',
  engine: '正在启动识别…',
  models: '正在加载识别模型…',
  capture: '正在读取屏幕画面…',
  cpu_fallback: '正在切换到 CPU 模式…',
};

function showAvailableUpdate(version) {
  updateButton.hidden = false;
  updateButton.disabled = starting;
  updateButton.onclick = async () => {
    updateButton.disabled = toggle.disabled = display.disabled = device.disabled = true;
    alert.hidden = true;
    updateStatus.hidden = updateProgress.hidden = false;
    updateProgress.removeAttribute('value');
    updateStatus.textContent = '正在连接更新服务器…';
    try {
      await core.invoke('install_update', { version });
    } catch (error) {
      updateStatus.hidden = updateProgress.hidden = true;
      updateButton.disabled = toggle.disabled = display.disabled = device.disabled = false;
      if (recognizing) await setRecognition();
      showAlert(error);
    }
  };
}

function showAlert(error) {
  alert.textContent = String(error);
  alert.hidden = false;
}

function setStarting(value) {
  starting = value;
  recognitionProgress.hidden = !value;
  updateButton.disabled = value;
}

function showError(error) {
  setRecognizing(false);
  setStarting(false);
  status.textContent = '识别未启动';
  showAlert(error);
}

async function setRecognition() {
  alert.hidden = true;
  setStarting(recognizing);
  status.textContent = recognizing ? '正在启动识别…' : '识别已关闭';
  try {
    await core.invoke('set_recognition', { enabled: recognizing, display: JSON.parse(display.value || 'null'), device: device.value });
  } catch (error) {
    showError(error);
  }
}

await event.listen('recognition-status', ({ payload }) => {
  if (!recognizing) return;
  const message = recognitionStages[payload.stage];
  if (message) status.textContent = message;
  if (payload.stage === 'ready') {
    setStarting(false);
    status.textContent = ['识别中', payload.device].filter(Boolean).join(' · ');
  }
});

await event.listen('recognition-error', ({ payload }) => {
  if (recognizing) showError(payload);
});

await event.listen('update-status', ({ payload }) => {
  if (payload.stage === 'download') {
    if (payload.total) {
      updateProgress.max = payload.total;
      updateProgress.value = payload.received;
      const percent = Math.floor(100 * payload.received / payload.total);
      updateStatus.textContent = `正在下载更新… ${percent}%`;
    } else {
      updateStatus.textContent = '正在下载更新…';
    }
    return;
  }
  updateProgress.removeAttribute('value');
  updateStatus.textContent = payload.stage === 'verifying' ? '正在检查更新文件…' : '正在安装更新…';
});

logsButton.addEventListener('click', async () => {
  try {
    await core.invoke('open_logs');
  } catch (error) {
    showAlert(`无法打开日志目录。系统错误：${error}`);
  }
});

void core.invoke('check_update').then(version => {
  if (version) showAvailableUpdate(version);
}).catch(error => console.warn('检查更新失败', error));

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
