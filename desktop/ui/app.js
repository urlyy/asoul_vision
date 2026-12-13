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
const cudaHelp = document.querySelector('#cuda-help');
const cudaMessage = document.querySelector('#cuda-message');
const cudaNotice = document.querySelector('#cuda-notice');
const modelHelp = document.querySelector('#model-help');
const modelInstructions = document.querySelector('#model-instructions');
const modelScope = document.querySelector('#modelscope');
const modelsFolder = document.querySelector('#models-folder');
const recognitionProgress = document.querySelector('#recognition-progress');
const recognitionMeter = document.querySelector('#recognition-meter');
const recognitionPercent = document.querySelector('#recognition-percent');
const { core, event } = window.__TAURI__;
const captureToggle = document.querySelector('#hide-overlay-in-capture');
const capturePreference = 'hide-overlay-in-capture';
let captureExcluded = true;

async function setCaptureExcluded(enabled) {
  captureToggle.disabled = true;
  try {
    await core.invoke('set_overlay_capture_excluded', { enabled });
    captureExcluded = enabled;
    localStorage.setItem(capturePreference, String(enabled));
  } catch (error) {
    showAlert(error);
  } finally {
    captureToggle.checked = captureExcluded;
    captureToggle.disabled = false;
  }
}

const { macos, autoStart } = await core.invoke('desktop_options');
if (macos) {
  device.querySelector('option[value="gpu"]').textContent = 'GPU（Core ML）';
  document.querySelector('#nvidia-drivers').hidden = true;
  captureToggle.closest('label').remove();
} else {
  captureToggle.addEventListener('change', () => void setCaptureExcluded(captureToggle.checked));
  void setCaptureExcluded(localStorage.getItem(capturePreference) !== 'false');
}
const updateButton = document.querySelector('#update');
const updateStatus = document.querySelector('#update-status');
const updateProgress = document.querySelector('#update-progress');
const logsButton = document.querySelector('#logs');
let starting = false;
let driverCudaVersion = '';
let recognitionRequest = 0;
let recognitionProgressTimer;
const initialRecognitionStage = ['正在启动识别…', 0];
let recognitionStage = initialRecognitionStage;
// These values mark startup milestones. Dependency downloads have no byte totals.
const recognitionStages = {
  dependencies: ['正在准备运行环境…', 10],
  resolving: ['正在检查运行所需依赖…', 10],
  download: ['正在下载运行所需依赖', 10],
  installing: ['正在安装运行所需依赖…', 10],
  cpu_fallback: macos ? ['Core ML 不可用，正在切换到 CPU…', 75] : ['正在切换到 CPU 模式…', 10],
  engine: ['正在启动识别…', 35],
  models: ['正在加载识别模型…', 60],
  coreml: ['正在准备 Core ML，首次启动可能需要较长时间…', 70],
  capture: ['正在读取屏幕画面…', 85],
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

function setRecognitionProgress(percent) {
  recognitionMeter.style.setProperty('--progress', percent / 100);
  recognitionMeter.setAttribute('aria-valuenow', percent);
  recognitionPercent.textContent = `${percent}%`;
}

function renderRecognitionStage() {
  const [message, percent] = recognitionStage;
  status.textContent = message;
  if (recognitionStage === recognitionStages.download) {
    const dots = document.createElement('span');
    dots.className = 'download-dots';
    dots.setAttribute('aria-hidden', 'true');
    dots.textContent = '...';
    status.append(dots);
  }
  setRecognitionProgress(percent);
}

function setStarting(value, completed = false) {
  clearTimeout(recognitionProgressTimer);
  starting = value;
  updateButton.disabled = value;
  if (value) {
    recognitionProgress.hidden = true;
    recognitionStage = initialRecognitionStage;
    recognitionProgressTimer = setTimeout(() => {
      renderRecognitionStage();
      recognitionProgress.hidden = false;
    }, 250);
  } else if (completed && !recognitionProgress.hidden) {
    setRecognitionProgress(100);
    recognitionProgressTimer = setTimeout(() => { recognitionProgress.hidden = true; }, 350);
  } else {
    recognitionProgress.hidden = true;
  }
}

async function showError(error) {
  setRecognizing(false);
  setStarting(false);
  cudaNotice.hidden = true;
  status.textContent = '识别未启动';
  if (macos && device.value === 'gpu' && /Core ?ML/i.test(String(error))) {
    cudaMessage.textContent = String(error);
    cudaHelp.hidden = false;
    return;
  }
  if (!macos && String(error).includes('模型文件缺失或校验失败')) {
    const request = recognitionRequest;
    const info = await core.invoke('lite_model_info').catch(() => null);
    if (request !== recognitionRequest) return;
    if (info) {
      cudaHelp.hidden = cudaNotice.hidden = alert.hidden = true;
      status.textContent = `Lite · v${info.version} 模型文件缺失或校验失败`;
      const source = info.configured
        ? `从魔搭下载 v${info.version} 目录中的文件。`
        : '本地试用版暂未配置魔搭仓库。';
      modelInstructions.textContent = source + '把 5 个 .onnx 文件和 review-policy.json 直接复制到 models 文件夹，再点「开启识别」校验并启动。';
      modelScope.disabled = !info.configured;
      modelHelp.hidden = false;
      return;
    }
  }
  if (cudaHelp.hidden) showAlert(error);
}

async function setRecognition() {
  const request = ++recognitionRequest;
  alert.hidden = true;
  cudaHelp.hidden = cudaNotice.hidden = modelHelp.hidden = true;
  driverCudaVersion = '';
  setStarting(recognizing);
  if (!recognizing) status.textContent = '识别已关闭';
  try {
    await core.invoke('set_recognition', { enabled: recognizing, display: JSON.parse(display.value || 'null'), device: device.value });
  } catch (error) {
    if (request === recognitionRequest) showError(error);
  }
}

function recognitionStatus(value) {
  if (!value) return '识别中';
  const details = value === 'CPU' || value === 'GPU'
    ? `检测模型(${value}) · 分类模型(${value})`
    : value;
  return `识别中 · ${details}`;
}

await event.listen('recognition-status', ({ payload }) => {
  if (payload.stage === 'device') {
    if (recognizing && !starting) status.textContent = recognitionStatus(payload.device);
    return;
  }
  if (!starting) return;
  if (payload.stage === 'ready') {
    setStarting(false, true);
    status.textContent = recognitionStatus(payload.device);
    if (macos && device.value === 'auto' && payload.device === 'CPU') {
      cudaNotice.textContent = 'Core ML 未能启动，已自动切换到 CPU。可在日志中查看原因。';
      cudaNotice.hidden = false;
    } else if (driverCudaVersion) {
      cudaNotice.textContent = `GPU识别需要CUDA 12。当前电脑的显卡驱动最高支持CUDA ${driverCudaVersion}，已切换到CPU识别。`;
      cudaNotice.hidden = false;
    } else {
      cudaNotice.hidden = true;
    }
  } else if (payload.stage === 'cuda_driver_incompatible') {
    cudaMessage.textContent = payload.message;
    cudaHelp.hidden = false;
  } else if (payload.stage === 'cuda_driver_cpu') {
    driverCudaVersion = payload.supportedCuda;
  } else if (Object.hasOwn(recognitionStages, payload.stage)) {
    recognitionStage = recognitionStages[payload.stage];
    if (!recognitionProgress.hidden) renderRecognitionStage();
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

modelScope.addEventListener('click', async () => {
  try {
    await core.invoke('open_modelscope');
  } catch (error) {
    showAlert(`无法打开魔搭下载页。${error}`);
  }
});

modelsFolder.addEventListener('click', async () => {
  try {
    await core.invoke('open_models_folder');
  } catch (error) {
    showAlert(`无法打开 models 文件夹。${error}`);
  }
});

if (!macos) {
  void core.invoke('check_update').then(version => {
    if (version) showAvailableUpdate(version);
  }).catch(error => console.warn('检查更新失败', error));
}

toggle.addEventListener('click', () => {
  setRecognizing(!recognizing);
  void setRecognition();
});
device.addEventListener('change', () => {
  if (recognizing) void setRecognition();
  else cudaHelp.hidden = alert.hidden = true;
});
document.querySelector('#continue-cpu').addEventListener('click', () => {
  device.value = 'cpu';
  setRecognizing(true);
  void setRecognition();
});
document.querySelector('#nvidia-drivers').addEventListener('click', async () => {
  try {
    await core.invoke('open_nvidia_drivers');
  } catch (error) {
    showAlert(`无法打开NVIDIA驱动下载页。系统错误：${error}`);
  }
});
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
  if (autoStart) {
    setRecognizing(true);
    await setRecognition();
  } else {
    status.textContent = '首次使用请点击「开启识别」，按系统提示允许录制屏幕。画面只在本机处理。';
  }
} catch (error) {
  showError(error);
}
