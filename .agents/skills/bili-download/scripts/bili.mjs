import { createWriteStream } from 'node:fs';
import { mkdir, mkdtemp, readFile, rename, rm, writeFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { homedir } from 'node:os';
import { join } from 'node:path';
import { pipeline } from 'node:stream/promises';
import { setTimeout as delay } from 'node:timers/promises';
import { pathToFileURL } from 'node:url';

const state = join(process.env.LOCALAPPDATA || process.env.XDG_STATE_HOME ||
  join(homedir(), '.local', 'state'), 'bili-download-cli');
const sessionPath = join(state, 'session.json');
export const runtime = join(state, 'runtime');
const require = createRequire(import.meta.url);
const site = 'https://www.bilibili.com/';
const browser = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36';

export async function loadDependency(name) {
  let entry;
  try {
    entry = require.resolve(join(runtime, 'node_modules', name));
  } catch (error) {
    if (error.code !== 'MODULE_NOT_FOUND') throw error;
    throw new Error(`缺少 ${name}。请按 SKILL.md 的命令安装到 ${runtime}。`);
  }
  return import(pathToFileURL(entry).href);
}

export async function login(signal) {
  const [{ TvQrcodeLogin }, { default: QRCode }] = await Promise.all([
    loadDependency('@renmu/bili-api'), loadDependency('qrcode'),
  ]);
  const tv = new TvQrcodeLogin();
  // The pinned SDK uses HTTP for these two TV endpoints. Keep credentials on TLS.
  tv.request.interceptors.request.use(config => {
    const url = new URL(config.url);
    url.protocol = 'https:';
    return { ...config, url: url.href, timeout: 15000, maxRedirects: 0, signal };
  });
  const qr = await tv.getQrcode();
  await mkdir(state, { recursive: true, mode: 0o700 });
  const temp = await mkdtemp(join(state, 'login-'));
  try {
    const png = join(temp, 'login.png');
    await QRCode.toFile(png, qr.url, { width: 400 });
    console.error(`请用哔哩哔哩 App 扫码并确认，二维码文件：${png}`);
    if (process.stderr.isTTY) {
      console.error(await QRCode.toString(qr.url, { type: 'terminal', small: true }));
    }
    const deadline = Date.now() + 180_000;
    let scanned = false;
    while (Date.now() < deadline) {
      await delay(2000, undefined, { signal });
      const result = await tv.poll(qr.auth_code);
      if (result.code === 0) {
        const cookies = result.data?.cookie_info?.cookies ?? [];
        const sessdata = cookies.find(({ name }) => name === 'SESSDATA')?.value;
        const uid = result.data?.token_info?.mid;
        if (!sessdata || !uid) throw new Error('登录响应缺少会话或 UID。');
        const pending = join(temp, 'session.json');
        await writeFile(pending, JSON.stringify({ uid, sessdata }), { mode: 0o600 });
        await rename(pending, sessionPath);
        return { uid };
      }
      if (result.code === 86038) break;
      if (![86039, 86090].includes(result.code)) {
        throw new Error(`扫码登录失败（B 站代码 ${result.code}）。`);
      }
      if (!scanned && result.code === 86090) {
        scanned = true;
        console.error('已扫码，请在 App 中确认登录。');
      }
    }
    throw new Error('二维码已过期，请重新运行 login。');
  } finally {
    await rm(temp, { recursive: true, force: true });
  }
}

export async function logout() {
  await rm(sessionPath, { force: true });
  return { loggedIn: false };
}

export async function connect(signal) {
  const { Client } = await loadDependency('@renmu/bili-api');
  const client = new Client();
  for (const api of [client.video, client.user]) {
    api.request.defaults.signal = signal;
    api.request.defaults.timeout = 20000;
    api.request.defaults.maxRedirects = 0;
  }
  const saved = await readFile(sessionPath, 'utf8').catch(error => {
    if (error.code !== 'ENOENT') throw error;
    return null;
  });
  if (saved === null) return { client, uid: null };
  const { uid, sessdata } = JSON.parse(saved);
  if (!uid || !sessdata) throw new Error('登录状态无效，请重新扫码登录。');
  await client.setAuth({ SESSDATA: sessdata }, uid);
  return { client, uid };
}

export async function getVideo(client, bvid) {
  const { View: info } = await client.video.detail({ bvid });
  if (!info?.pages?.length) throw new Error('该 BV 号没有可用分 P。');
  return {
    bvid,
    title: info.title,
    parts: info.pages.map(({ page, cid, part, duration }) => ({ page, cid, title: part, duration })),
  };
}

export async function tracks(client, bvid, cid) {
  // Ask for all DASH tiers. Advertised qualities may be unavailable to this session.
  const { dash, accept_quality, accept_description } = await client.video.playurl({
    bvid, cid, qn: 127, fnval: 4048, fourk: 1,
  });
  const video = bestTrack(dash?.video?.filter(item => item?.height > 0));
  const audio = bestTrack(dash?.flac?.audio ? [dash.flac.audio] : []) ??
    bestTrack(dash?.dolby?.audio ?? []) ?? bestTrack(dash?.audio ?? []);
  const index = accept_quality?.findIndex(id => Number(id) === Number(video?.id));
  const quality = accept_description?.[index] ?? video?.id ?? null;
  const videoInfo = video && {
    quality, qualityId: video.id, width: video.width, height: video.height,
    frameRate: video.frameRate ?? video.frame_rate, bandwidth: video.bandwidth, codecs: video.codecs,
  };
  return { video, audio, quality, videoInfo };
}

function bestTrack(items = []) {
  return items.filter(item => item && trackUrls(item).length)
    .sort((left, right) => right.id - left.id || (right.bandwidth ?? 0) - (left.bandwidth ?? 0))[0];
}

function trackUrls(track) {
  return [track.baseUrl ?? track.base_url, ...(track.backupUrl ?? track.backup_url ?? [])].filter(Boolean);
}

export async function subtitles(client, bvid, cid) {
  const info = await client.video.playerInfo({ bvid, cid });
  if (info.need_login_subtitle) throw new Error('当前会话看不到字幕，请重新扫码登录。');
  return (info.subtitle?.subtitles ?? [])
    .filter(item => item.subtitle_url || item.subtitle_url_v2)
    .map(item => ({
      id: String(item.id_str || item.id), language: item.lan, label: item.lan_doc,
      url: item.subtitle_url || item.subtitle_url_v2,
    }));
}

async function fetchAsset(raw, bvid, signal) {
  const url = new URL(raw, site);
  // CDN addresses may be returned with an HTTP or protocol-relative scheme.
  if (url.protocol === 'http:') url.protocol = 'https:';
  if (url.protocol !== 'https:' || url.username || url.password) throw new Error('无效的媒体地址。');
  const timeout = new AbortController();
  const timer = setTimeout(() => timeout.abort(), 30_000);
  try {
    const response = await fetch(url, {
      headers: { Referer: `${site}video/${bvid}/`, 'User-Agent': browser },
      signal: AbortSignal.any([signal, timeout.signal]),
    });
    if (response.status !== 200) {
      await response.body?.cancel();
      throw new Error(`CDN HTTP ${response.status}`);
    }
    return response;
  } finally {
    clearTimeout(timer);
  }
}

export async function saveTrack(track, destination, bvid, signal) {
  let lastError;
  for (const url of trackUrls(track)) {
    signal.throwIfAborted();
    try {
      const response = await fetchAsset(url, bvid, signal);
      await pipeline(response.body, createWriteStream(destination, { flags: 'wx' }), { signal });
      return;
    } catch (error) {
      lastError = error;
      await rm(destination, { force: true });
    }
  }
  signal.throwIfAborted();
  throw new Error(`媒体下载失败（${lastError?.code || lastError?.message || '缺少可用地址'}）。`);
}

export async function saveSubtitle(subtitle, destination, bvid, signal) {
  const { utils } = await loadDependency('@renmu/bili-api');
  const response = await fetchAsset(subtitle.url, bvid, signal);
  const srt = utils.subtitleJsonToSrt(await response.json());
  if (!srt.trim()) throw new Error('选定字幕没有内容。');
  await writeFile(destination, srt, { flag: 'wx' });
}
