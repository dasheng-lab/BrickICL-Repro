// Cloud collection endpoint for the questionnaire (Cloudflare Workers).
//
//   POST /responses   one JSON document per participant -> a new file in the answers repository, answered with a receipt
//   GET  /health
//
// It does what server/server.py does on a laptop, without a machine to keep running: each submission is
// checked, stamped with a receipt and committed to the answers repository through the GitHub API as
// responses/<time>_<participant>_<receipt>.json. The same file layout, so the results page reads both.
//
// Settings (wrangler.toml [vars], or the dashboard):
//   GITHUB_REPO    owner/name of the answers repository
//   GITHUB_BRANCH  branch to commit to
// Secret (never in a file):
//   GITHUB_TOKEN   a fine-grained token with "Contents: read and write" on that one repository

const MAX_BODY = 256 * 1024;
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;
const QID = /^Q\d{1,5}$/;
const STAMP = /^[0-9T:.Z+-]+$/;
const LETTER = /^[A-H]$/;

// Keep only the fields the page is expected to send, with their types checked. Mirrors clean() in server.py.
export function clean(doc) {
  const fail = why => { throw new TypeError(why); };
  if (!doc || typeof doc !== 'object' || Array.isArray(doc) || (doc.schemaVersion !== 1 && doc.schemaVersion !== 2)) fail('schema');
  const { version, participantId } = doc;
  if (typeof version !== 'string' || !version || version.length > 80 || typeof participantId !== 'string' || !UUID.test(participantId)) fail('ids');
  if (!Array.isArray(doc.answers) || !doc.answers.length || doc.answers.length > 2000) fail('answers');
  const score = x => Number.isInteger(x) && x >= 1 && x <= 9;
  const answers = doc.answers.map(a => {
    if (!a || typeof a !== 'object' || typeof a.questionId !== 'string' || !QID.test(a.questionId)) fail('answer');
    const item = { questionId: a.questionId };
    if (doc.schemaVersion === 1) {                         // one score per question
      if (!score(a.rating)) fail('rating');
      item.rating = a.rating;
    } else if (a.allBad === true) {                        // "all bad": the question is answered without a ranking
      item.allBad = true;
    } else {                                               // the lettered candidates, best first
      const r = a.ranking;
      if (!Array.isArray(r) || !r.length || r.length > 8 || new Set(r).size !== r.length ||
          !r.every(k => typeof k === 'string' && LETTER.test(k))) fail('ranking');
      item.ranking = [...r];
    }
    const sec = a.activeSeconds;
    return { ...item, activeSeconds: typeof sec === 'number' && sec >= 0 && sec < 86400 ? Math.trunc(sec) : 0, loaded3D: a.loaded3D === true };
  });
  const stamp = x => (typeof x === 'string' && x.length <= 40 && STAMP.test(x) ? x : null);
  const view = doc.viewport;
  return { schemaVersion: doc.schemaVersion, version, participantId, startedAt: stamp(doc.startedAt), submittedAt: stamp(doc.submittedAt),
    lang: doc.lang === 'zh' || doc.lang === 'en' ? doc.lang : null,
    viewport: Array.isArray(view) && view.length === 2 && view.every(v => Number.isInteger(v) && v > 0 && v < 20000) ? view : null,
    order: Array.isArray(doc.order) ? doc.order.filter(q => typeof q === 'string' && QID.test(q)).slice(0, 2000) : [],
    answers };
}

function base64(text) {
  const bytes = new TextEncoder().encode(text);
  let binary = '';
  for (let i = 0; i < bytes.length; i += 0x8000) binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(binary);
}

// Commit one new file. Every submission has its own path, so there is nothing to overwrite; GitHub can still
// answer 409 when two commits race for the branch, hence the retries.
async function commitFile(env, path, text) {
  const url = `https://api.github.com/repos/${env.GITHUB_REPO}/contents/${path}`;
  const body = JSON.stringify({ message: 'Add 1 file from the collection worker', content: base64(text), branch: env.GITHUB_BRANCH || 'main' });
  let status = 0;
  for (let attempt = 0; attempt < 4; attempt++) {
    if (attempt) await new Promise(r => setTimeout(r, 300 * attempt));
    const r = await fetch(url, { method: 'PUT', body, headers: {
      'Authorization': `Bearer ${env.GITHUB_TOKEN}`, 'Accept': 'application/vnd.github+json', 'X-GitHub-Api-Version': '2022-11-28',
      'User-Agent': 'brickicl-user-study-worker', 'Content-Type': 'application/json' } });
    status = r.status;
    if (r.ok) return true;
    if (status !== 409 && status < 500) break;           // a wrong token or repository will not get better by retrying
  }
  console.log(`GitHub answered ${status} for ${path}`);
  return false;
}

const CORS = { 'Access-Control-Allow-Origin': '*', 'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff' };
const json = (status, body) => new Response(JSON.stringify(body), { status, headers: { ...CORS, 'Content-Type': 'application/json' } });

export async function handle(request, env) {
  const { pathname } = new URL(request.url);
  if (request.method === 'OPTIONS') {
    return new Response(null, { status: 204, headers: { ...CORS, 'Access-Control-Allow-Methods': 'POST, OPTIONS',
      'Access-Control-Allow-Headers': 'Content-Type', 'Access-Control-Max-Age': '86400' } });
  }
  if (request.method === 'GET' && pathname === '/health') return json(200, { status: 'ok' });
  if (request.method !== 'POST' || pathname !== '/responses') return json(404, { status: 'not found' });
  if (!env.GITHUB_TOKEN || !env.GITHUB_REPO) return json(503, { status: 'not configured' });

  let record;
  try {
    const text = await request.text();
    if (!text || text.length > MAX_BODY) return json(413, { status: 'too large' });
    record = clean(JSON.parse(text));
  } catch {
    return json(400, { status: 'invalid' });
  }
  const now = new Date();
  const receiptId = [...crypto.getRandomValues(new Uint8Array(6))].map(b => b.toString(16).padStart(2, '0')).join('');
  const receivedAt = now.toISOString().slice(0, 19) + '+00:00';
  record = { ...record, receiptId, receivedAt };
  const stamp = now.toISOString().slice(0, 19).replace(/[-:]/g, '');          // 20261112T084055
  const path = `responses/${stamp}_${record.participantId.slice(0, 8)}_${receiptId}.json`;
  if (!await commitFile(env, path, JSON.stringify(record, null, 1) + '\n')) return json(502, { status: 'unavailable' });
  return json(200, { status: 'saved', participantId: record.participantId, version: record.version, receiptId, receivedAt });
}

export default { fetch: handle };
