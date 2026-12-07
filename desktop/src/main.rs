#![windows_subsystem = "windows"]

use serde_json::{json, Value};
use std::{
    ffi::c_void,
    io::{BufRead, BufReader, Write},
    os::windows::process::CommandExt,
    process::{Child, ChildStdout, Command, Stdio},
    sync::{
        atomic::{AtomicU64, Ordering},
        mpsc::{self, Receiver, Sender},
        Arc,
    },
    time::Duration,
};
use tauri::{AppHandle, Emitter, Manager, Monitor, State, WebviewWindow, WindowEvent};
use tauri_plugin_updater::UpdaterExt;

#[link(name = "user32")]
unsafe extern "system" {
    fn SetPropW(window: *mut c_void, name: *const u16, value: *mut c_void) -> i32;
}

const FRAME_INTERVAL: Duration = Duration::from_micros(16_667);
const FRAME: &str = "recognition-frame";
const ERROR: &str = "recognition-error";

struct Worker {
    child: Child,
    output: BufReader<ChildStdout>,
}

impl Worker {
    fn start(app: &AppHandle, device: &str) -> Result<Self, String> {
        let stderr = app.path().app_log_dir().ok().and_then(|dir| {
            std::fs::create_dir_all(&dir).ok()?;
            std::fs::File::create(dir.join("recognition.log")).ok()
        });
        let root = app
            .path()
            .resource_dir()
            .map_err(|e| e.to_string())?
            .join("runtime");
        let mut child = Command::new(root.join("python.exe"))
            .arg(root.join("desktop_bootstrap.py"))
            .arg("worker")
            .current_dir(&root)
            .env("ZV_HOME", &root)
            .env_remove("ZV_CPU")
            .env("ZV_DEVICE", device)
            .env("PYTHONFAULTHANDLER", "1")
            .env("PYTHONIOENCODING", "utf-8")
            .creation_flags(0x08000000)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(stderr.map_or_else(Stdio::null, Stdio::from))
            .spawn()
            .map_err(|e| format!("推理服务启动失败 · {e}"))?;
        let output = BufReader::new(child.stdout.take().ok_or("无法打开推理输出")?);
        Ok(Self { child, output })
    }

    fn request(&mut self, action: &str, status: impl Fn(&str)) -> Result<Value, String> {
        writeln!(
            self.child.stdin.as_mut().ok_or("推理输入不可用")?,
            "{action}"
        )
        .map_err(|e| e.to_string())?;
        loop {
            let mut line = String::new();
            self.output
                .read_line(&mut line)
                .map_err(|e| e.to_string())?;
            if line.is_empty() {
                let status = self.child.try_wait().map_err(|e| e.to_string())?;
                return Err(match status {
                    Some(status) => format!("推理进程已退出 · {status}"),
                    None => "推理进程已关闭输出".into(),
                });
            }
            let frame: Value =
                serde_json::from_str(&line).map_err(|e| format!("推理响应中断 · {e}"))?;
            if let Some(error) = frame.get("error").and_then(Value::as_str) {
                return Err(error.to_owned());
            }
            if let Some(stage) = frame.get("status").and_then(Value::as_str) {
                status(stage);
                continue;
            }
            return Ok(frame);
        }
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        drop(self.child.stdin.take());
        for _ in 0..40 {
            if matches!(self.child.try_wait(), Ok(Some(_))) {
                return;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

struct Recognition {
    requested: Arc<AtomicU64>,
    controls: Sender<RecognitionRequest>,
}

type MonitorBounds = [i64; 4];
type RecognitionRequest = (u64, Option<MonitorBounds>, String, Option<Sender<()>>);

#[tauri::command]
async fn check_update(app: AppHandle) -> Result<Option<String>, String> {
    let updater = app.updater().map_err(|e| e.to_string())?;
    let update = updater.check().await.map_err(|e| e.to_string())?;
    if let (Some(update), Some(window)) = (&update, app.get_webview_window("main")) {
        window
            .set_title(&format!("asoul_vision · 有新版本 {}", update.version))
            .map_err(|e| e.to_string())?;
    }
    Ok(update.map(|update| update.version))
}

#[tauri::command]
async fn install_update(app: AppHandle, version: String) -> Result<(), String> {
    let updater = app.updater().map_err(|e| e.to_string())?;
    let update = updater
        .check()
        .await
        .map_err(|e| e.to_string())?
        .ok_or("没有可安装的更新")?;
    if update.version != version {
        return Err("更新版本已变化，请重新打开 App 检查。".into());
    }
    let bytes = update
        .download(|_, _| {}, || {})
        .await
        .map_err(|e| e.to_string())?;
    let (done, wait) = mpsc::channel();
    let state = app.state::<Recognition>();
    let revision = state.requested.fetch_add(1, Ordering::SeqCst) + 1;
    state
        .controls
        .send((revision, None, "auto".into(), Some(done)))
        .map_err(|_| "推理服务不可用")?;
    tauri::async_runtime::spawn_blocking(move || wait.recv_timeout(Duration::from_secs(30)))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|_| "等待推理进程停止超时")?;
    if let Some(overlay) = app.get_webview_window("overlay") {
        let _ = overlay.hide();
    }
    update.install(bytes).map_err(|e| e.to_string())
}

fn bounds(monitor: &Monitor) -> MonitorBounds {
    let left = i64::from(monitor.position().x);
    let top = i64::from(monitor.position().y);
    [
        left,
        top,
        left + i64::from(monitor.size().width),
        top + i64::from(monitor.size().height),
    ]
}

#[tauri::command]
fn list_displays(window: WebviewWindow) -> Result<Value, String> {
    let primary = window
        .primary_monitor()
        .map_err(|e| e.to_string())?
        .as_ref()
        .map(bounds);
    let mut monitors = window.available_monitors().map_err(|e| e.to_string())?;
    monitors.sort_by_key(|screen| (Some(bounds(screen)) != primary, bounds(screen)));
    monitors.dedup_by_key(|screen| bounds(screen));
    Ok(Value::Array(
        monitors
            .iter()
            .map(|monitor| {
                let area = bounds(monitor);
                json!({"area": area, "primary": Some(area) == primary,
               "width": monitor.size().width, "height": monitor.size().height})
            })
            .collect(),
    ))
}

fn place_overlay(window: &WebviewWindow, monitor: &Monitor) -> Result<(), String> {
    let hwnd = window.hwnd().map_err(|e| e.to_string())?;
    let non_fullscreen: Vec<u16> = "NonRudeHWND\0".encode_utf16().collect();
    if unsafe { SetPropW(hwnd.0, non_fullscreen.as_ptr(), std::ptr::dangling_mut()) } == 0 {
        return Err("无法设置识别层的窗口模式".into());
    }
    window
        .set_position(*monitor.position())
        .map_err(|e| e.to_string())?;
    window
        .set_size(*monitor.size())
        .map_err(|e| e.to_string())?;
    window
        .set_ignore_cursor_events(true)
        .map_err(|e| e.to_string())?;
    Ok(())
}

#[tauri::command]
fn set_recognition(
    app: AppHandle,
    state: State<'_, Recognition>,
    enabled: bool,
    display: Option<MonitorBounds>,
    device: String,
) -> Result<(), String> {
    if !matches!(device.as_str(), "auto" | "gpu" | "cpu") {
        return Err("无效的推理设备".into());
    }
    let overlay = app.get_webview_window("overlay").ok_or("识别层不可用")?;
    let revision = state.requested.fetch_add(1, Ordering::SeqCst) + 1;
    overlay.hide().map_err(|e| e.to_string())?;
    let selected: Result<Option<MonitorBounds>, String> = (|| {
        if !enabled {
            return Ok(None);
        }
        let area = display.ok_or("请选择显示器")?;
        let monitors = overlay.available_monitors().map_err(|e| e.to_string())?;
        let monitor = monitors
            .iter()
            .find(|m| bounds(m) == area)
            .ok_or("所选显示器已断开")?;
        place_overlay(&overlay, monitor)?;
        Ok(Some(area))
    })();
    if selected.is_err() {
        let _ = state.controls.send((revision, None, device.clone(), None));
    }
    state
        .controls
        .send((revision, selected?, device, None))
        .map_err(|_| "推理服务不可用".into())
}

fn capture(app: AppHandle, controls: Receiver<RecognitionRequest>, requested: Arc<AtomicU64>) {
    let mut worker: Option<Worker> = None;
    let mut device = String::from("auto");
    let (mut revision, mut action, mut showing) = (0, None, false);
    loop {
        let command = if action.is_some() {
            match controls.try_recv() {
                Ok(command) => Some(command),
                Err(mpsc::TryRecvError::Empty) => None,
                Err(mpsc::TryRecvError::Disconnected) => break,
            }
        } else {
            match controls.recv() {
                Ok(command) => Some(command),
                Err(_) => break,
            }
        };
        if let Some((next, display, next_device, stopped)) = command {
            if stopped.is_some() || device != next_device {
                worker = None;
            } else if let Some(sidecar) = &mut worker {
                if sidecar.request("pause", |_| {}).is_err() {
                    worker = None;
                }
            }
            device = next_device;
            action = display
                .map(|[left, top, right, bottom]| format!("overlay {left} {top} {right} {bottom}"));
            (revision, showing) = (next, false);
            if let Some(done) = stopped {
                let _ = done.send(());
            }
        }
        let Some(frame_command) = action.as_deref() else {
            continue;
        };

        let started = std::time::Instant::now();
        let result = (|| {
            if worker.is_none() {
                worker = Some(Worker::start(&app, &device)?);
            }
            worker.as_mut().unwrap().request(frame_command, |stage| {
                if revision == requested.load(Ordering::SeqCst) {
                    let _ = app.emit_to("main", "recognition-status", json!({"stage": stage}));
                }
            })
        })();
        if revision != requested.load(Ordering::SeqCst) {
            continue;
        }
        match result {
            Ok(frame) => {
                if !showing {
                    let _ = app.emit_to(
                        "main",
                        "recognition-status",
                        json!({"stage": "ready", "device": frame.get("device"), "deviceName": frame.get("device_name")}),
                    );
                }
                let _ = app.emit_to("overlay", FRAME, frame);
                if !showing {
                    let overlay = app.get_webview_window("overlay");
                    let check = requested.clone();
                    let _ = app.run_on_main_thread(move || {
                        if revision == check.load(Ordering::SeqCst) {
                            if let Some(window) = overlay {
                                let _ = window.show();
                            }
                        }
                    });
                    showing = true;
                }
                std::thread::sleep(FRAME_INTERVAL.saturating_sub(started.elapsed()));
            }
            Err(error) => {
                let _ = app.emit_to("main", ERROR, error);
                if let Some(window) = app.get_webview_window("overlay") {
                    let _ = window.hide();
                }
                action = None;
                worker = None;
            }
        }
    }
}

fn main() {
    let (controls, receiver) = mpsc::channel();
    let requested = Arc::new(AtomicU64::new(0));
    tauri::Builder::default()
        .plugin(tauri_plugin_updater::Builder::new().build())
        .manage(Recognition {
            requested: requested.clone(),
            controls,
        })
        .setup(move |app| {
            let handle = app.handle().clone();
            std::thread::spawn(move || capture(handle, receiver, requested));
            Ok(())
        })
        .on_window_event(|window, event| {
            if window.label() == "main" && matches!(event, WindowEvent::CloseRequested { .. }) {
                window.app_handle().exit(0);
            }
        })
        .invoke_handler(tauri::generate_handler![
            list_displays,
            set_recognition,
            check_update,
            install_update
        ])
        .run(tauri::generate_context!())
        .expect("启动失败");
}
