import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { saveTrack, tracks } from '../.agents/skills/bili-download/scripts/bili.mjs';

const bvid = 'BV1234567890';
const stream = (id, height, bandwidth) => ({
  id, height, width: height * 16 / 9, bandwidth, baseUrl: 'https://example.test/' + id,
});

function select(video) {
  const client = { video: { playurl: async params => {
    assert.deepEqual(params, { bvid, cid: 42, qn: 127, fnval: 4048, fourk: 1 });
    return {
      accept_quality: [127, 120, 116, 80, 64],
      accept_description: ['8K', '4K', '1080P60', '1080P', '720P'],
      dash: { video },
    };
  } } };
  return tracks(client, bvid, 42);
}

test('use the highest accessible tier, then the highest bandwidth in that tier', async () => {
  const video = [stream(64, 720, 8000), stream(80, 1080, 7000), stream(116, 1080, 2000)];
  const best = { ...stream(116, 1080, 3000), frame_rate: '60', codecs: 'avc1' };
  video.push(best, stream(116, 1080, 1000));
  const result = await select(video);
  assert.equal(result.video, best);
  assert.deepEqual(result.videoInfo, {
    quality: '1080P60', qualityId: 116, width: 1920, height: 1080,
    frameRate: '60', bandwidth: 3000, codecs: 'avc1',
  });
  video.push(stream(120, 2160, 5000));
  assert.equal((await select(video)).quality, '4K');
  video.push(stream(127, 4320, 6000));
  assert.equal((await select(video)).quality, '8K');
});

test('ignore advertised tiers without a usable stream and allow backup-only URLs', async () => {
  const only = { id: 64, width: 1280, height: 720, backup_url: ['https://example.test/backup'] };
  const invalid = [null, stream(120, 0, 100), { id: 127, height: 4320 }];
  assert.equal((await select(invalid)).video, undefined);
  assert.equal((await select([...invalid, only])).quality, '720P');
});

test('failed download retries the same stream only', async t => {
  const dir = await mkdtemp(join(tmpdir(), 'bili-track-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const high = { ...stream(120, 2160, 5000), backupUrl: ['https://example.test/backup'] };
  const { video } = await select([stream(64, 720, 1000), high]);
  const urls = [];
  t.mock.method(globalThis, 'fetch', async url => {
    urls.push(url.href);
    return new Response(null, { status: 503 });
  });
  await assert.rejects(saveTrack(video, join(dir, 'video.m4s'), bvid, new AbortController().signal), /503/);
  assert.deepEqual(urls, [high.baseUrl, ...high.backupUrl]);
});
