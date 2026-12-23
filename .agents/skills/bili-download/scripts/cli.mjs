#!/usr/bin/env node
import { spawn, spawnSync } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { mkdir, mkdtemp, rename, rm, stat } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { connect, getVideo, loadDependency, login, logout, runtime, saveSubtitle, saveTrack, subtitles, tracks } from './bili.mjs';

const help = `bili-download login | status | logout
bili-download doctor [--for list|login|video|audio|subtitle]... [--ffmpeg 路径]
bili-download list BV号 [--part 分P]
bili-download download BV号 [--part 分P] --mode video|audio|subtitle [--subtitle 字幕ID或语言] [--out-dir 目录] [--ffmpeg 路径]

list 列出分 P，指定分 P 后检查可用画质、音频和字幕。单 P 视频自动检查。
download 总是选当前可用的最高画质或音质。video 和 audio 均可用 --subtitle 附带字幕。
字幕模式需要指定 --subtitle，下载目录默认为 ./downloads。`;

const options = {
  doctor: { for: { type: 'string', multiple: true }, ffmpeg: { type: 'string' } },
  list: { part: { type: 'string' } },
  download: {
    part: { type: 'string' }, mode: { type: 'string' }, subtitle: { type: 'string' },
    'out-dir': { type: 'string' }, ffmpeg: { type: 'string' },
  },
  login: {}, status: {}, logout: {},
};

function selectedPart(parts, requested) {
  if (requested === undefined && parts.length === 1) return parts[0];
  if (requested === undefined) return null;
  const part = /^\d+$/.test(requested) && parts.find(item => item.page === Number(requested));
  if (!part) throw new Error(`分 P 不存在：${requested}`);
  return part;
}

function selectSubtitle(available, selection) {
  const byId = available.find(item => item.id === selection);
  if (byId) return byId;
  const byLanguage = available.filter(item => item.language === selection);
  if (byLanguage.length === 1) return byLanguage[0];
  throw new Error('字幕选择无效或有多个匹配项，请用 list 查看并指定字幕 ID。');
}

function describeError(error) {
  if (error.code === -101) return 'B 站要求登录或当前会话已失效，请扫码登录后重试。';
  if (error.isAxiosError || error.response || typeof error.statusCode === 'number') {
    const code = error.response?.status ?? error.code ?? error.statusCode;
    return `B 站请求失败${code ? `（${code}）` : ''}。`;
  }
  return error.message;
}

function checkFfmpeg(ffmpeg) {
  const result = spawnSync(ffmpeg, ['-version'], {
    timeout: 5000, stdio: 'ignore', windowsHide: true,
  });
  if (result.error?.code === 'ENOENT') {
    throw new Error('找不到 FFmpeg，请将其加入 PATH 或用 --ffmpeg 指定可执行文件。');
  }
  if (result.status !== 0) {
    throw new Error(`FFmpeg 无法运行（${result.error?.code ?? result.status}），请检查可执行文件。`);
  }
}

async function doctor(values) {
  const tasks = values.for ?? ['list'];
  if (tasks.some(task => !['list', 'login', 'video', 'audio', 'subtitle'].includes(task))) {
    throw new Error('请用 --for 选择 list、login、video、audio 或 subtitle。');
  }
  const checks = [{ name: '@renmu/bili-api', run: () => loadDependency('@renmu/bili-api') }];
  if (tasks.includes('login')) checks.push({ name: 'qrcode', run: () => loadDependency('qrcode') });
  if (tasks.includes('video') || tasks.includes('audio')) {
    checks.push({ name: 'FFmpeg', run: () => checkFfmpeg(values.ffmpeg ?? 'ffmpeg') });
  }
  const dependencies = [];
  for (const { name, run } of checks) {
    try {
      await run();
      dependencies.push({ name, ok: true });
    } catch (error) {
      dependencies.push({ name, ok: false, error: describeError(error) });
    }
  }
  const ready = dependencies.every(dependency => dependency.ok);
  if (!ready) process.exitCode = 1;
  return { ready, runtime, dependencies };
}

async function listPart(client, uid, bvid, part) {
  const [media, captions] = await Promise.allSettled([
    tracks(client, bvid, part.cid),
    uid ? subtitles(client, bvid, part.cid) : Promise.resolve(null),
  ]);
  const results = media.value;
  const choices = [];
  if (results?.video) choices.push({ mode: 'video', quality: results.quality });
  if (results?.audio) choices.push({ mode: 'audio', qualityId: results.audio.id });
  for (const { id, language, label } of captions.value ?? []) {
    choices.push({ mode: 'subtitle', id, language, label });
  }
  return {
    ...part, choices,
    ...(media.status === 'rejected' && { mediaError: describeError(media.reason) }),
    ...(!uid && { subtitleStatus: '请扫码登录后查询字幕。' }),
    ...(captions.status === 'rejected' && { subtitleError: describeError(captions.reason) }),
    ...(captions.value?.length === 0 && { subtitleStatus: '该分 P 没有可用字幕。' }),
  };
}

function mux(ffmpeg, args, signal) {
  signal.throwIfAborted();
  return new Promise((done, fail) => {
    const proc = spawn(ffmpeg, ['-nostdin', '-loglevel', 'error', '-y', ...args], {
      signal, stdio: ['ignore', 'ignore', 'inherit'], windowsHide: true,
    });
    let spawnError;
    proc.once('error', error => { spawnError = error; });
    proc.once('close', code => {
      if (spawnError?.code === 'ENOENT') fail(new Error('找不到 FFmpeg，请将其加入 PATH 或指定 --ffmpeg。'));
      else if (spawnError) fail(spawnError);
      else if (code !== 0) fail(new Error(`FFmpeg 封装失败（退出状态 ${code}）。`));
      else done();
    });
  });
}

async function download(client, uid, bvid, part, values, signal) {
  const { mode, subtitle } = values;
  if (subtitle && !uid) throw new Error('请先运行 login 扫码，再用 list 查询字幕。');
  const caption = subtitle && selectSubtitle(await subtitles(client, bvid, part.cid), subtitle);
  const media = mode === 'subtitle' ? {} : await tracks(client, bvid, part.cid);
  if (mode === 'video' && !media.video) throw new Error('没有可下载的 DASH 视频。');
  if (mode === 'audio' && !media.audio) throw new Error('没有可下载的 DASH 音频。');

  const root = resolve(values['out-dir'] ?? 'downloads');
  await mkdir(root, { recursive: true });
  const work = await mkdtemp(join(root, '.bili-'));
  const files = [];
  try {
    if (caption) {
      await saveSubtitle(caption, join(work, 'subtitle.srt'), bvid, signal);
      files.push('subtitle.srt');
    }
    if (mode !== 'subtitle') {
      const args = [];
      const staged = [];
      for (const [type, track] of [['video', mode === 'video' && media.video], ['audio', media.audio]]) {
        if (!track) continue;
        console.error(`正在下载${type === 'video' ? '视频' : '音频'}…`);
        const input = join(work, `${type}.m4s`);
        await saveTrack(track, input, bvid, signal);
        staged.push(input);
        args.push('-i', input);
      }
      const file = mode === 'video' ? 'video.mp4' : media.audio.id === 30251 ? 'audio.flac' : 'audio.m4a';
      if (mode === 'video') args.push('-map', '0:v:0');
      if (media.audio) args.push('-map', `${mode === 'video' ? 1 : 0}:a:0`);
      args.push('-c', 'copy');
      if (!file.endsWith('.flac')) args.push('-strict', 'experimental', '-movflags', '+faststart');
      const output = join(work, file);
      console.error('正在封装文件…');
      await mux(values.ffmpeg ?? 'ffmpeg', [...args, output], signal);
      if (!(await stat(output)).size) throw new Error('FFmpeg 生成了空文件。');
      for (const input of staged) await rm(input);
      files.push(file);
    }
    signal.throwIfAborted();
    const destination = join(root, `${bvid}-P${part.page}-${randomUUID()}`);
    await rename(work, destination);
    return { bvid, part: part.page, mode, quality: mode === 'video' ? media.quality : undefined,
      subtitle: caption ? { id: caption.id, language: caption.language } : undefined,
      files: files.map(file => join(destination, file)) };
  } finally {
    await rm(work, { recursive: true, force: true });
  }
}

async function main(signal) {
  const [command, ...args] = process.argv.slice(2);
  if (!command || command === '--help' || args.includes('--help')) {
    console.log(help);
    return;
  }
  if (!Object.hasOwn(options, command)) throw new Error('未知命令，请查看 --help。');
  const { values, positionals } = parseArgs({ args, options: options[command], allowPositionals: true });
  if (command === 'doctor') {
    if (positionals.length) throw new Error('doctor 不接受位置参数。');
    return doctor(values);
  }
  if (['login', 'status', 'logout'].includes(command)) {
    if (positionals.length) throw new Error('该命令不接受位置参数。');
    if (command === 'login') return { loggedIn: true, ...await login(signal) };
    if (command === 'logout') return logout();
    const { client, uid } = await connect(signal);
    if (!uid) return { loggedIn: false };
    try {
      const user = await client.user.getMyInfo();
      return { loggedIn: true, uid, name: user.name };
    } catch (error) {
      if (error.code !== -101) throw error;
      return { loggedIn: false, reason: 'B 站会话已失效，请重新扫码登录。' };
    }
  }
  const [bvid] = positionals;
  if (positionals.length !== 1 || !/^BV[A-Za-z0-9]{10}$/.test(bvid)) {
    throw new Error('请提供一个完整的 BV 号。');
  }
  if (command === 'download') {
    if (!['video', 'audio', 'subtitle'].includes(values.mode)) throw new Error('请用 --mode 选择 video、audio 或 subtitle。');
    if (values.mode === 'subtitle' && !values.subtitle) throw new Error('请用 --subtitle 指定字幕 ID 或语言。');
    if (values.mode !== 'subtitle') checkFfmpeg(values.ffmpeg ?? 'ffmpeg');
  }
  const { client, uid } = await connect(signal);
  const info = await getVideo(client, bvid);
  const part = selectedPart(info.parts, values.part);
  if (command === 'list') {
    if (!part) return info;
    return { ...info, selected: await listPart(client, uid, bvid, part) };
  }
  if (!part) throw new Error('该视频有多个分 P，请先用 list 查看，再用 --part 选择。');
  return download(client, uid, bvid, part, values, signal);
}

const controller = new AbortController();
for (const signal of ['SIGINT', 'SIGTERM']) process.once(signal, () => controller.abort());
try {
  const result = await main(controller.signal);
  if (result !== undefined) console.log(JSON.stringify(result, null, 2));
} catch (error) {
  console.error(controller.signal.aborted ? '操作已取消。' : describeError(error));
  process.exitCode = controller.signal.aborted ? 130 : 1;
}
