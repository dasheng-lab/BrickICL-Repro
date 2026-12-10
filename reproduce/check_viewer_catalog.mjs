import assert from 'node:assert/strict';

const port = Number(process.argv[2]);
const base = 'http://127.0.0.1:18765';
const list = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
const page = list.find((target) => target.type === 'page');
const ws = new WebSocket(page.webSocketDebuggerUrl);
await new Promise((resolve, reject) => {
  ws.addEventListener('open', resolve, { once: true });
  ws.addEventListener('error', reject, { once: true });
});
let nextId = 0;
const messages = new Map();
ws.addEventListener('message', (event) => {
  const message = JSON.parse(event.data);
  const pending = messages.get(message.id);
  if (!pending) return;
  messages.delete(message.id);
  if (message.error) pending.reject(new Error(JSON.stringify(message.error)));
  else pending.resolve(message.result);
});
function request(method, params = {}) {
  const id = ++nextId;
  return new Promise((resolve, reject) => {
    messages.set(id, { resolve, reject });
    ws.send(JSON.stringify({ id, method, params }));
  });
}
async function evaluate(expression) {
  const outcome = await request('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
  if (outcome.exceptionDetails) throw Error(outcome.exceptionDetails.text);
  return outcome.result.value;
}
async function waitFor(expression, timeout = 15000) {
  const deadline = Date.now() + timeout;
  while (Date.now() < deadline) {
    try { if (await evaluate(expression)) return; } catch {}
    await new Promise((resolve) => setTimeout(resolve, 300));
  }
  throw Error(`Viewer condition timed out: ${expression}`);
}
try {
  await request('Page.enable');
  await request('Page.navigate', { url: base + '/index.html' });
  await waitFor("document.querySelectorAll('#taskNav button').length===5");
  await waitFor("document.querySelectorAll('#groupSelect option').length===13");
  await waitFor("document.querySelectorAll('#list .item').length===144");
  await evaluate("document.querySelector('#taskNav button[data-task=posttrain_icl]').click()");
  await waitFor("document.querySelectorAll('#groupSelect option').length===6");
  const data = await (await fetch(base + '/models/catalog.json')).json();
  const group = data.groups.find((g) => g.task === 'posttrain_icl' && g.count === 200);
  await evaluate(`(() => { const select=document.querySelector('#groupSelect'); select.value=${JSON.stringify(group.id)}; select.dispatchEvent(new Event('change')); })()`);
  await waitFor("document.querySelectorAll('#list .item').length===200");
  const hash = encodeURIComponent(group.files[0]);
  await request('Page.navigate', { url: base + '/paper.html#' + hash });
  await waitFor("location.pathname==='/paper.html' && document.querySelectorAll('#taskNav button').length===5");
  await waitFor("document.querySelectorAll('#list .item').length===200");
  const result = await evaluate(`({hash: decodeURIComponent(location.hash.slice(1)), count:document.querySelectorAll('#list .item').length, panels:document.querySelectorAll('#taskNav button').length})`);
  assert.equal(result.hash, group.files[0]);
  assert.equal(result.count, 200);
  console.log(JSON.stringify(result));
} finally {
  ws.close();
}
