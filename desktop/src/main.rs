#![cfg_attr(windows, windows_subsystem = "windows")]

use serde_json::{json, Value};
#[cfg(windows)]
use std::{ffi::c_void, os::windows::process::CommandExt, time::Instant};
use std::{
    fs::{self, File, OpenOptions},
    io::{self, BufRead, BufReader, Write},
    path::PathBuf,
    process::{Child, ChildStdout, Command, Stdio},
    sync::{
        atomic::{AtomicU64, Ordering},
        mpsc::{self, Receiver, Sender},
        Arc,
    },
    time::Duration,
};
use tauri::{AppHandle, Emitter, Manager, Monitor, State, WebviewWindow, WindowEvent};
#[cfg(windows)]
use tauri_plugin_updater::UpdaterExt;

#[cfg(target_os = "macos")]
#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {
    fn CGPreflightScreenCaptureAccess() -> bool;
    fn CGRequestScreenCaptureAccess() -> bool;
}

#[tauri::command]
fn desktop_options() -> Value {
    #[cfg(target_os = "macos")]
    return json!({"macos": true, "autoStart": unsafe { CGPreflightScreenCaptureAccess() }});
    #[cfg(not(target_os = "macos"))]
    json!({"macos": false, "autoStart": true})
}

#[cfg(windows)]
#[link(name = "user32")]
unsafe extern "system" {
    fn SetPropW(window: *mut c_void, name: *const u16, value: *mut c_void) -> i32;
    fn SetWindowDisplayAffinity(window: *mut c_void, affinity: u32) -> i32;
}

#[cfg(windows)]
#[tauri::command]
fn set_overlay_capture_excluded(app: AppHandle, enabled: bool) -> Result<(), String> {
    const WDA_EXCLUDEFROMCAPTURE: u32 = 0x11;
    const WDA_NONE: u32 = 0;
    let overlay = app.get_webview_window("overlay").ok_or("识别层不可用")?;
    let hwnd = overlay.hwnd().map_err(|error| error.to_string())?;
    let affinity = if enabled {
        WDA_EXCLUDEFROMCAPTURE
    } else {
        WDA_NONE
    };
    if unsafe { SetWindowDisplayAffinity(hwnd.0, affinity) } == 0 {
        return Err(format!(
            "无法更改截图隐藏设置：{}",
            io::Error::last_os_error()
        ));
    }
    Ok(())
}

const FRAME_INTERVAL: Duration = Duration::from_micros(16_667);
const FRAME: &str = "recognition-frame";
const ERROR: &str = "recognition-error";

fn open_log(name: &str) -> io::Result<File> {
    let dir = log_dir()?;
    fs::create_dir_all(&dir)?;
    OpenOptions::new()
        .create(true)
        .append(true)
        .open(dir.join(name))
}

#[cfg(target_os = "macos")]
fn log_dir() -> io::Result<PathBuf> {
    let home = std::env::home_dir().ok_or_else(|| io::Error::other("找不到用户主目录"))?;
    Ok(home.join("Library/Logs/io.github.urlyy.asoul-vision"))
}

#[cfg(windows)]
fn log_dir() -> io::Result<PathBuf> {
    let root = std::env::var_os("LOCALAPPDATA")
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "LOCALAPPDATA 不可用"))?;
    Ok(PathBuf::from(root)
        .join("io.github.urlyy.asoul-vision")
        .join("logs"))
}

fn write_log(name: &str, message: &str) {
    if let Ok(mut file) = open_log(name) {
        let now = chrono::Local::now();
        let timestamp = now.format("%Y-%m-%d %H:%M:%S%.3f %:z");
        let _ = writeln!(file, "[{timestamp}] {message}");
    }
}

#[tauri::command]
fn open_logs() -> Result<(), String> {
    let dir = log_dir().map_err(|e| e.to_string())?;
    fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    #[cfg(windows)]
    let opener = "explorer.exe";
    #[cfg(target_os = "macos")]
    let opener = "/usr/bin/open";
    Command::new(opener)
        .arg(dir)
        .spawn()
        .map_err(|e| e.to_string())?;
    Ok(())
}

#[cfg(windows)]
#[tauri::command]
fn open_nvidia_drivers() -> Result<(), String> {
    Command::new("explorer.exe")
        .arg("https://www.nvidia.cn/drivers/")
        .spawn()
        .map_err(|e| e.to_string())?;
    Ok(())
}

#[cfg(any(windows, test))]
fn valid_model_repo(repo: &str) -> bool {
    let Some((owner, name)) = repo.split_once('/') else {
        return false;
    };
    [owner, name].into_iter().all(|part| {
        part.as_bytes()
            .first()
            .is_some_and(u8::is_ascii_alphanumeric)
            && part
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_' | b'.'))
    })
}

// Only use the edition installed alongside this executable. The webview never
// supplies a repository, target URL or local path to the shell.
#[cfg(windows)]
fn lite_edition(app: &AppHandle) -> Option<(String, String)> {
    let path = app.path().resource_dir().ok()?.join("runtime/edition.json");
    let info: Value = serde_json::from_slice(&fs::read(path).ok()?).ok()?;
    let version = app.package_info().version.to_string();
    if info["edition"].as_str()? != "lite" || info["version"].as_str()? != version {
        return None;
    }
    let repo = info["repo"]
        .as_str()
        .filter(|repo| valid_model_repo(repo))
        .unwrap_or_default();
    Some((repo.to_owned(), version))
}

#[cfg(windows)]
#[tauri::command]
fn lite_model_info(app: AppHandle) -> Option<Value> {
    let (repo, version) = lite_edition(&app)?;
    Some(json!({"version": version, "configured": !repo.is_empty()}))
}

#[cfg(windows)]
#[tauri::command]
fn open_modelscope(app: AppHandle) -> Result<(), String> {
    let (repo, version) = lite_edition(&app).ok_or("未找到与此版本匹配的 Lite 配置")?;
    if repo.is_empty() {
        return Err("本地试用版暂未配置魔搭仓库".into());
    }
    let url = format!("https://www.modelscope.cn/models/{repo}/tree/master/v{version}");
    Command::new("explorer.exe")
        .arg(url)
        .spawn()
        .map_err(|e| e.to_string())?;
    Ok(())
}

#[test]
fn model_repo_is_two_safe_path_components() {
    assert!(valid_model_repo("user-1/vision_v2.0"));
    for invalid in [
        "",
        "owner",
        "owner/",
        "owner/../other",
        "owner/..",
        "owner/模型",
        "owner/name?url=other",
        "owner/%2F",
        "https://example.org",
    ] {
        assert!(!valid_model_repo(invalid));
    }
}

#[cfg(windows)]
#[tauri::command]
fn open_models_folder(app: AppHandle) -> Result<(), String> {
    lite_edition(&app).ok_or("未找到与此版本匹配的 Lite 配置")?;
    let dir = app
        .path()
        .resource_dir()
        .map_err(|e| e.to_string())?
        .join("models");
    fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    Command::new("explorer.exe")
        .arg(dir)
        .spawn()
        .map_err(|e| e.to_string())?;
    Ok(())
}

struct Worker {
    child: Child,
    output: BufReader<ChildStdout>,
    phase: &'static str,
}

impl Worker {
    fn start(app: &AppHandle, device: &str) -> Result<Self, String> {
        let root = app
            .path()
            .resource_dir()
            .map_err(|e| e.to_string())?
            .join("runtime");
        write_log(
            "recognition.log",
            &format!(
                "App {} · 启动识别 · device={device} · {}",
                app.package_info().version,
                root.display()
            ),
        );
        let stderr = open_log("recognition.log").map_err(|e| format!("无法创建识别日志 · {e}"))?;
        #[cfg(windows)]
        let mut command = {
            let mut cmd = Command::new(root.join("python.exe"));
            cmd.arg(root.join("desktop_bootstrap.py"))
                .creation_flags(0x08000000)
                .env_remove("ZV_CPU");
            cmd
        };
        #[cfg(target_os = "macos")]
        let mut command = {
            let mut cmd = Command::new(root.join("bin/python3.12"));
            cmd.args(["-I", "-B", "-u", "-X", "faulthandler", "-m", "asoul_vision"])
                .env("ZV_DESKTOP", "1")
                .env_remove("ZV_REQUIRE_CUDA")
                .env_remove("ZV_WORKER_CUDA_PROBE");
            if device == "cpu" {
                cmd.env("ZV_CPU", "1");
            } else {
                cmd.env_remove("ZV_CPU");
            }
            cmd
        };
        let mut child = command
            .arg("worker")
            .current_dir(&root)
            .env("ZV_HOME", &root)
            .env("ZV_DEVICE", device)
            .env("PYTHONFAULTHANDLER", "1")
            .env("PYTHONIOENCODING", "utf-8")
            .env_remove("PYTHONHOME")
            .env_remove("PYTHONPATH")
            .env("PYTHONNOUSERSITE", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(stderr)
            .spawn()
            .map_err(|e| format!("无法启动随 App 提供的 Python。请重新安装 App。系统错误：{e}"))?;
        let output = BufReader::new(child.stdout.take().ok_or("无法打开推理输出")?);
        Ok(Self {
            child,
            output,
            phase: "启动 Python",
        })
    }

    fn request(&mut self, action: &str, status: impl Fn(Value)) -> Result<Value, String> {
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
                let detail =
                    status.map_or_else(|| "输出连接已断开".into(), |code| code.to_string());
                return Err(format!(
                    "{}时推理进程意外结束（{detail}）。详细原因见日志。",
                    self.phase
                ));
            }
            let mut frame: Value = serde_json::from_str(&line).map_err(|e| {
                write_log(
                    "recognition.log",
                    &format!("无效的推理响应 · {e} · {}", line.trim_end()),
                );
                format!("{}时收到无效的推理响应。详细原因见日志。", self.phase)
            })?;
            if let Some(error) = frame.get("error").and_then(Value::as_str) {
                return Err(error.to_owned());
            }
            if let Some(stage) = frame.get("status").and_then(Value::as_str) {
                self.phase = match stage {
                    "engine" => "加载识别组件",
                    "models" => "加载识别模型",
                    "coreml" => "初始化 Core ML",
                    "cpu_fallback" => "切换到 CPU",
                    "capture" => "采集显示器画面",
                    _ => "准备推理环境",
                };
                frame["stage"] = json!(stage);
                status(frame);
                continue;
            }
            if action != "pause" {
                self.phase = "运行识别";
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

#[cfg(windows)]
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

#[cfg(windows)]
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
    write_log("app.log", &format!("开始下载更新 {version}"));
    let mut received = 0u64;
    let mut last_report = Instant::now() - Duration::from_secs(1);
    let bytes = update
        .download(
            |chunk, total| {
                received += chunk as u64;
                if last_report.elapsed() >= Duration::from_millis(200) || total == Some(received) {
                    last_report = Instant::now();
                    let _ = app.emit_to(
                        "main",
                        "update-status",
                        json!({
                            "stage": "download", "received": received, "total": total
                        }),
                    );
                }
            },
            || {
                let _ = app.emit_to("main", "update-status", json!({"stage": "verifying"}));
            },
        )
        .await
        .map_err(|e| {
            write_log("app.log", &format!("更新下载或验签失败 · {e}"));
            "更新下载或签名校验失败。请检查网络后重试，详细原因见日志。".to_string()
        })?;
    let _ = app.emit_to("main", "update-status", json!({"stage": "installing"}));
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
    update.install(bytes).map_err(|e| {
        write_log("app.log", &format!("无法启动更新安装器 · {e}"));
        "无法启动更新安装器，详细原因见日志。".into()
    })
}

fn bounds(monitor: &Monitor) -> MonitorBounds {
    // CoreGraphics and ScreenCaptureKit use points, even for mixed-scale displays.
    #[cfg(target_os = "macos")]
    let (position, size) = (
        monitor.position().to_logical::<i32>(monitor.scale_factor()),
        monitor.size().to_logical::<u32>(monitor.scale_factor()),
    );
    #[cfg(windows)]
    let (position, size) = (*monitor.position(), *monitor.size());
    let left = i64::from(position.x);
    let top = i64::from(position.y);
    [
        left,
        top,
        left + i64::from(size.width),
        top + i64::from(size.height),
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
    #[cfg(windows)]
    {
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
    }
    #[cfg(target_os = "macos")]
    {
        let [left, top, right, bottom] = bounds(monitor);
        window
            .set_size(tauri::LogicalSize::new(
                (right - left) as f64,
                (bottom - top) as f64,
            ))
            .map_err(|e| e.to_string())?;
        window
            .set_position(tauri::LogicalPosition::new(left as f64, top as f64))
            .map_err(|e| e.to_string())?;
        window
            .set_visible_on_all_workspaces(true)
            .map_err(|e| e.to_string())?;
    }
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
        #[cfg(target_os = "macos")]
        if !unsafe { CGPreflightScreenCaptureAccess() || CGRequestScreenCaptureAccess() } {
            return Err("请在「系统设置 → 隐私与安全性 → 屏幕与系统音频录制」允许 asoul_vision 录制屏幕，然后退出并重新打开应用。".into());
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
    let mut last_device = String::new();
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
            // Several switches can queue up during the first Core ML compilation.
            if stopped.is_none() && next != requested.load(Ordering::SeqCst) {
                continue;
            }
            // Only switching displays needs a warm worker. Closing recognition
            // should release the process, including CUDA and ONNX allocations.
            if stopped.is_some() || display.is_none() || device != next_device {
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
            worker.as_mut().unwrap().request(frame_command, |status| {
                if revision == requested.load(Ordering::SeqCst) {
                    let _ = app.emit_to("main", "recognition-status", status);
                }
            })
        })();
        if let Err(error) = &result {
            write_log("recognition.log", error);
            worker = None;
        }
        if revision != requested.load(Ordering::SeqCst) {
            continue;
        }
        match result {
            Ok(frame) => {
                let active = frame["device"].as_str().unwrap_or_default();
                if showing && active != last_device {
                    let _ = app.emit_to(
                        "main",
                        "recognition-status",
                        json!({"stage": "device", "device": active}),
                    );
                }
                if active != last_device {
                    last_device = active.to_owned();
                }
                if !showing {
                    write_log(
                        "recognition.log",
                        &format!("首帧识别成功 · {}", frame["device"]),
                    );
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
            }
        }
    }
}

fn main() {
    let (controls, receiver) = mpsc::channel();
    let requested = Arc::new(AtomicU64::new(0));
    write_log(
        "app.log",
        &format!("App {} 正在启动", env!("CARGO_PKG_VERSION")),
    );
    let builder = tauri::Builder::default();
    #[cfg(windows)]
    let builder = builder.plugin(tauri_plugin_updater::Builder::new().build());
    let result = builder
        .manage(Recognition {
            requested: requested.clone(),
            controls,
        })
        .setup(move |app| {
            write_log("app.log", "桌面窗口已初始化");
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
            desktop_options,
            list_displays,
            set_recognition,
            #[cfg(windows)]
            set_overlay_capture_excluded,
            #[cfg(windows)]
            check_update,
            #[cfg(windows)]
            install_update,
            open_logs,
            #[cfg(windows)]
            open_nvidia_drivers,
            #[cfg(windows)]
            lite_model_info,
            #[cfg(windows)]
            open_modelscope,
            #[cfg(windows)]
            open_models_folder,
        ])
        .run(tauri::generate_context!());
    if let Err(error) = result {
        write_log("app.log", &format!("桌面启动失败 · {error:#}"));
        std::process::exit(1);
    }
}
