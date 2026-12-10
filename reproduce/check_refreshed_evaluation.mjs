import assert from 'node:assert/strict';
import { pathToFileURL } from 'node:url';

const viewer = process.argv[2] ?? 'http://127.0.0.1:18765';
const gradio = process.argv[3] ?? 'http://127.0.0.1:17860';

async function request(base, path, parse = response => response.json()) {
  const response = await fetch(new URL(path, base), { signal: AbortSignal.timeout(45000) });
  assert.equal(response.status, 200, path);
  return parse(response);
}

const catalog = await request(viewer, '/models/catalog.json');
assert.equal(catalog.schema, 2);
assert.equal(catalog.groups.length, 59);
assert.equal(Object.keys(catalog.hidden_entries).length, 200);
assert.equal(catalog.groups.reduce((total, group) => total + group.count, 0), 4124);

for (const mode of ['index.html', 'paper.html']) {
  const html = await request(viewer, '/' + mode, response => response.text());
  assert.ok(html.includes("fetch('models/catalog.json'") && html.includes("fetch('models/' + group.file"));
  assert.ok(html.includes("fetch('models/' + entry.meta") && html.includes("fetch('models/' + entry.file"));
  assert.ok(html.includes('const evaluation = e.evaluation_metrics;'));
}

for (const model of ['frozen_sft', 'post_sft', 'fullg_sft']) {
  for (const [task, prefix, expected] of [
    ['completion_given_head', 'replayed_completion', 144],
    ['from_scratch', 'replayed_free', 8],
  ]) {
    const freshPrefix = prefix + '/' + model + '/';
    const group = catalog.groups.find(g => g.task === task && g.files.some(f => f.startsWith(freshPrefix)));
    assert.ok(group, model + '/' + task);
    const list = await request(viewer, '/models/' + group.file);
    const items = list.items.filter(r => r.file.startsWith(freshPrefix));
    assert.equal(items.length, expected);
    assert.ok(list.items.some(r => r.file.startsWith(freshPrefix.replace('replayed_', 'archived_'))));
    const item = items.find(r => r.n_parts > 0);
    const [meta, mpd] = await Promise.all([
      request(viewer, '/models/' + item.meta),
      request(viewer, '/models/' + item.file, response => response.text()),
    ]);
    assert.equal(meta.provenance, 'new_inference_on_restored_checkpoint');
    assert.equal(meta.file, item.file);
    assert.ok(Object.hasOwn(meta.evaluation_metrics, task === 'from_scratch' ? 'valid_length' : 'pose_f1'));
    assert.match(mpd, /^1 /m);
  }
}

const [config, health] = await Promise.all([request(gradio, '/config'), request(gradio, '/health')]);
assert.equal(health.status, 'ok');
assert.ok(config.components.some(c => c.type === 'accordion' && c.props.label.includes('完成评测')));
const table = config.components.find(c => c.type === 'markdown' && c.props.value?.includes('双模型参照评测'));
assert.ok(table);
assert.match(table.props.value, /Full-G 正则化网格（已完成 18\/18）/);
assert.match(table.props.value, /BrickNet SFT \+ OurData \(RMA\) \+ M-only \| 250 \| \+25.597/);
assert.match(table.props.value, /BrickNet SFT \+ OurData \(RMA\) \+ Full-G \| 250 \| \+26.494/);
console.log('Viewer routes, on-demand catalog and fresh sample files verified; Gradio table and health verified.');

if (process.env.BRICKICL_PLAYWRIGHT) {
  const { chromium } = await import(pathToFileURL(process.env.BRICKICL_PLAYWRIGHT).href);
  const browser = await chromium.launch({ executablePath: process.env.BRICKICL_CHROMIUM,
    args: ['--enable-webgl', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
  try {
    const page = await browser.newPage();
    const group = catalog.groups.find(g => g.files.some(f => f.startsWith('replayed_completion/post_sft/')));
    const file = group.files.find(f => f.startsWith('replayed_completion/post_sft/'));
    const reference = '/index.html#' + encodeURIComponent(file);
    await page.goto(new URL(reference, viewer).href, { timeout: 45000, waitUntil: 'domcontentloaded' });
    await page.locator('#infoContent').filter({ hasText: 'Pose F1' }).waitFor({ state: 'attached', timeout: 45000 });
    assert.ok(await page.locator('canvas').count());
    const paper = page.getByRole('button', { name: /渲染\/论文模式/ });
    if (await paper.count()) {
      await paper.click();
      await page.waitForURL('**/paper.html#*', { timeout: 45000 });
    } else {
      await page.goto(new URL(reference.replace('index.html', 'paper.html'), viewer).href,
                      { timeout: 45000, waitUntil: 'domcontentloaded' });
    }
    await page.locator('#infoContent').filter({ hasText: 'Pose F1' }).waitFor({ state: 'attached', timeout: 45000 });
    assert.equal(decodeURIComponent(new URL(page.url()).hash.slice(1)), file);
    await page.goto(gradio, { timeout: 45000, waitUntil: 'domcontentloaded' });
    await page.getByText('完成评测 · 给第一块（0.6B）', { exact: true }).click({ timeout: 45000 });
    await page.getByText('双模型参照评测', { exact: true }).waitFor({ timeout: 45000 });
    console.log('Both Viewer modes rendered the selected model; Gradio showed the refreshed results after opening the accordion.');
  } finally {
    await browser.close();
  }
}
