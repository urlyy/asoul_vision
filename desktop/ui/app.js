const toggle = document.querySelector('#recognition');
const display = document.querySelector('#display');
const alert = document.querySelector('#error');
const { core, event } = window.__TAURI__;
const updateButton = document.querySelector('#update');

function showAvailableUpdate(version) {
  const ready = '更新';
  updateButton.textContent = ready;
  updateButton.hidden = false;
  updateButton.onclick = async () => {
    updateButton.disabled = toggle.disabled = display.disabled = true;
    updateButton.textContent = '正在下载更新…';
    try {
      await core.invoke('install_update', { version });
    } catch (error) {
      alert.textContent = String(error);
      alert.hidden = false;
      updateButton.textContent = ready;
      updateButton.disabled = toggle.disabled = display.disabled = false;
      if (toggle.checked) void core.invoke('set_recognition', { enabled: true, display: JSON.parse(display.value) }).catch(showError);
    }
  };
}

void core.invoke('check_update').then(version => {
  if (version) showAvailableUpdate(version);
}).catch(error => console.warn('检查更新失败', error));

function showError(error) {
  toggle.checked = false;
  alert.textContent = String(error);
  alert.hidden = false;
}

async function setRecognition() {
  alert.hidden = true;
  try {
    await core.invoke('set_recognition', { enabled: toggle.checked, display: JSON.parse(display.value || 'null') });
  } catch (error) {
    showError(error);
  }
}

await event.listen('recognition-error', ({ payload }) => {
  if (toggle.checked) showError(payload);
});

toggle.addEventListener('change', setRecognition);
display.addEventListener('change', () => { if (toggle.checked) void setRecognition(); });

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
  toggle.checked = true;
  await setRecognition();
} catch (error) {
  showError(error);
}
