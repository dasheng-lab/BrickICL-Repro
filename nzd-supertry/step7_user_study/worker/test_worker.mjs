// Checks worker.js without Cloudflare or a GitHub token: GitHub is replaced by a stand-in that records the call.
// Run:  node nzd-supertry/step7_user_study/worker/test_worker.mjs
import assert from 'node:assert/strict';
import { handle } from './worker.js';

const env = { GITHUB_TOKEN: 'test-token', GITHUB_REPO: 'owner/answers', GITHUB_BRANCH: 'main' };
const calls = [];
let githubStatus = [201];
globalThis.fetch = async (url, init) => {
  calls.push({ url, init });
  return new Response('{}', { status: githubStatus.length > 1 ? githubStatus.shift() : githubStatus[0] });
};
const post = (body, path = '/responses') => handle(new Request('https://worker.example' + path, { method: 'POST',
  headers: { 'Content-Type': 'text/plain;charset=UTF-8' }, body: typeof body === 'string' ? body : JSON.stringify(body) }), env);
const good = () => ({ schemaVersion: 1, version: 'brickicl-rating-v1-abc', participantId: '85df5b9a-ddb3-4d9b-a3a9-62bc0bd1f18d',
  startedAt: '2026-11-12T09:00:00.000Z', submittedAt: '2026-11-12T09:05:00.000Z', lang: 'zh', viewport: [1280, 860], order: ['Q01', 'Q02'],
  answers: [{ questionId: 'Q01', rating: 4, activeSeconds: 12.7, loaded3D: true, extra: '<script>' }, { questionId: 'Q02', rating: 1 }], junk: '中文' });

// a valid submission is committed as one file and answered with a matching receipt
let r = await post(good());
let receipt = await r.json();
assert.equal(r.status, 200);
assert.equal(r.headers.get('Access-Control-Allow-Origin'), '*');
assert.equal(receipt.status, 'saved');
assert.equal(receipt.participantId, good().participantId);
assert.match(receipt.receiptId, /^[0-9a-f]{12}$/);
assert.equal(calls.length, 1);
assert.match(calls[0].url, new RegExp(`^https://api\\.github\\.com/repos/owner/answers/contents/responses/\\d{8}T\\d{6}_85df5b9a_${receipt.receiptId}\\.json$`));
assert.equal(calls[0].init.method, 'PUT');
assert.equal(calls[0].init.headers.Authorization, 'Bearer test-token');
const sent = JSON.parse(calls[0].init.body);
assert.equal(sent.branch, 'main');
const stored = JSON.parse(Buffer.from(sent.content, 'base64').toString('utf8'));
assert.deepEqual(stored.answers, [{ questionId: 'Q01', rating: 4, activeSeconds: 12, loaded3D: true }, { questionId: 'Q02', rating: 1, activeSeconds: 0, loaded3D: false }]);
assert.equal(stored.receiptId, receipt.receiptId);
assert.equal(stored.receivedAt, receipt.receivedAt);
assert.ok(!('junk' in stored));

// the newer format: the lettered candidates ranked from best to worst
calls.length = 0;
const good2 = () => ({ ...good(), schemaVersion: 2, answers: [{ questionId: 'Q01', ranking: ['B', 'A', 'D', 'C'], activeSeconds: 30, loaded3D: true }] });
r = await post(good2());
assert.equal(r.status, 200);
assert.deepEqual(JSON.parse(Buffer.from(JSON.parse(calls[0].init.body).content, 'base64').toString('utf8')).answers,
  [{ questionId: 'Q01', ranking: ['B', 'A', 'D', 'C'], activeSeconds: 30, loaded3D: true }]);
for (const ranking of [[], ['A', 'A'], ['a'], ['A', '<x>'], [1, 2], 'AB', { A: 1 }, undefined]) {
  assert.equal((await post({ ...good2(), answers: [{ questionId: 'Q01', ranking }] })).status, 400);
}

// "all bad" answers a question without a ranking; only the literal true counts
calls.length = 0;
r = await post({ ...good2(), answers: [{ questionId: 'Q01', allBad: true, ranking: ['A', 'B'], activeSeconds: 9, loaded3D: true }, { questionId: 'Q02', ranking: ['B', 'A'] }] });
assert.equal(r.status, 200);
assert.deepEqual(JSON.parse(Buffer.from(JSON.parse(calls[0].init.body).content, 'base64').toString('utf8')).answers,
  [{ questionId: 'Q01', allBad: true, activeSeconds: 9, loaded3D: true }, { questionId: 'Q02', ranking: ['B', 'A'], activeSeconds: 0, loaded3D: false }]);
for (const allBad of [false, 'true', 1, null]) {
  assert.equal((await post({ ...good2(), answers: [{ questionId: 'Q01', allBad }] })).status, 400);
}
assert.equal((await post({ ...good(), answers: [{ questionId: 'Q01', allBad: true }] })).status, 400);   // not in the rating format

// bad input is refused and never reaches GitHub
calls.length = 0;
for (const bad of ['hello', '{}', { ...good(), participantId: '<b>x</b>' }, { ...good(), answers: [] }, { ...good(), answers: [{ questionId: 'Q01', rating: 99 }] },
  { ...good(), answers: [{ questionId: '../x', rating: 3 }] }, { ...good(), schemaVersion: 2 }]) {
  assert.equal((await post(bad)).status, 400);
}
assert.equal((await post('x'.repeat(300 * 1024))).status, 413);
assert.equal(calls.length, 0);

// other routes
assert.equal((await post(good(), '/elsewhere')).status, 404);
assert.equal((await handle(new Request('https://worker.example/health'), env)).status, 200);
r = await handle(new Request('https://worker.example/responses', { method: 'OPTIONS' }), env);
assert.equal(r.status, 204);
assert.equal(r.headers.get('Access-Control-Allow-Methods'), 'POST, OPTIONS');
assert.equal((await handle(new Request('https://worker.example/responses', { method: 'POST', body: '{}' }), {})).status, 503);

// a branch race (409) is retried; a wrong token (401) is not, and the participant is told to retry
calls.length = 0; githubStatus = [409, 201];
assert.equal((await post(good())).status, 200);
assert.equal(calls.length, 2);
calls.length = 0; githubStatus = [401];
r = await post(good());
assert.equal(r.status, 502);
assert.equal((await r.json()).status, 'unavailable');
assert.equal(calls.length, 1);

console.log('worker.js: all checks passed');
