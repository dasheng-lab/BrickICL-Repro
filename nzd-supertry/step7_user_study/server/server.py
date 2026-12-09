"""Collect the questionnaire's answers and show the results. Python standard library only.

  POST /responses            the page submits one JSON document per participant; answered with a receipt
  GET  /admin?token=...      results page: who submitted, mean rank per model and per test row
  GET  /admin/ratings.csv    one line per (participant, question, model) with its rank, joined with the key
  GET  /admin/responses.jsonl  everything received, one submission per line
  GET  /health

Where the answers go: --answers is a folder, by default server/answers_repo, meant to be a clone of a
separate private repository. Every submission becomes one file, responses/<time>_<participant>_<receipt>.json,
and the current question key is copied to keys/<survey version>.json. If the folder is a git repository,
each new file is committed, and pushed when the repository has a remote; a failed push is retried with the
next submission and never loses an answer, since the file is already on disk.

Two ways to use it:
  - as the collection endpoint itself, on a machine that stays on (answers arrive here and are pushed);
  - as the results page only, when the cloud endpoint (worker/worker.js) collects: the answers reach the
    repository directly, and opening the results page pulls them first.

If a participant submits twice, the latest one counts. The admin token is read from --token-file
(server/admin_token.txt, created on first start); keep it to yourself and out of every repository.
The server listens on 127.0.0.1; put a tunnel or a reverse proxy in front of it to reach it from the page.

Usage (repo root):
  python nzd-supertry/step7_user_study/server/server.py            # http://127.0.0.1:8787
"""

import argparse
import csv
import hmac
import html
import io
import json
import re
import secrets
import shutil
import statistics
import subprocess
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
MAX_BODY = 256 * 1024            # one submission
MAX_FILES = 20000                # stop accepting when this many submissions are stored
UUID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
QID = re.compile(r"^Q\d{1,5}$")
LETTER = re.compile(r"^[A-H]$")
NAMES = {"frozen": "官方 PT（冻结）", "plain": "对照", "masked": "增强", "sunshq": "队友 M_only", "sunshq_fullg": "队友 full_G"}
LOCK = threading.Lock()


def clean(doc):
    """Keep only the fields the page is expected to send, with their types checked. Raises ValueError."""
    if not isinstance(doc, dict) or doc.get("schemaVersion") not in (1, 2):
        raise ValueError("schema")
    version, pid = doc.get("version"), doc.get("participantId")
    if not (isinstance(version, str) and 0 < len(version) <= 80 and isinstance(pid, str) and UUID.match(pid)):
        raise ValueError("ids")
    answers = doc.get("answers")
    if not (isinstance(answers, list) and 0 < len(answers) <= 2000):
        raise ValueError("answers")
    def score(x):
        return isinstance(x, int) and not isinstance(x, bool) and 1 <= x <= 9

    out = []
    for a in answers:
        if not (isinstance(a, dict) and isinstance(a.get("questionId"), str) and QID.match(a["questionId"])):
            raise ValueError("answer")
        sec = a.get("activeSeconds")
        item = {"questionId": a["questionId"]}
        if doc["schemaVersion"] == 1:             # one score per question
            if not score(a.get("rating")):
                raise ValueError("rating")
            item["rating"] = a["rating"]
        elif a.get("allBad") is True:             # "all bad": the question is answered without a ranking
            item["allBad"] = True
        else:                                     # the lettered candidates, best first
            r = a.get("ranking")
            if not (isinstance(r, list) and 0 < len(r) <= 8 and len(set(map(str, r))) == len(r)
                    and all(isinstance(k, str) and LETTER.match(k) for k in r)):
                raise ValueError("ranking")
            item["ranking"] = r
        out.append({**item, "activeSeconds": int(sec) if isinstance(sec, (int, float)) and 0 <= sec < 86400 else 0,
                    "loaded3D": a.get("loaded3D") is True})

    def stamp(x):
        return x if isinstance(x, str) and len(x) <= 40 and re.match(r"^[0-9T:.Z+-]+$", x) else None

    view = doc.get("viewport")
    return {"schemaVersion": doc["schemaVersion"], "version": version, "participantId": pid,
            "startedAt": stamp(doc.get("startedAt")), "submittedAt": stamp(doc.get("submittedAt")),
            "lang": doc.get("lang") if doc.get("lang") in ("zh", "en") else None,
            "viewport": view if isinstance(view, list) and len(view) == 2 and all(isinstance(v, int) and 0 < v < 20000 for v in view) else None,
            "order": [q for q in doc.get("order", []) if isinstance(q, str) and QID.match(q)][:2000]
            if isinstance(doc.get("order"), list) else [],
            "answers": out}


class Store:
    def __init__(self, root, key_path, token_file, push=True):
        self.root = Path(root)
        self.dir = self.root / "responses"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.key_path = Path(key_path)
        token_file = Path(token_file)
        if not token_file.exists():
            token_file.write_text(secrets.token_urlsafe(18) + "\n")
            token_file.chmod(0o600)
        self.token = token_file.read_text().strip()
        self.is_git = (self.root / ".git").exists()
        self.push = push and self.is_git and bool(self.git("remote").stdout.strip())
        self.wake = threading.Event()
        self.pulled_at, self.pull_note = 0.0, ""
        if self.is_git:
            threading.Thread(target=self.sync_loop, daemon=True).start()
        key = self.key()
        if key["version"]:                           # keep the key next to the answers it decodes
            copy = self.root / "keys" / f"{key['version']}.json"
            if not copy.exists():
                copy.parent.mkdir(exist_ok=True)
                shutil.copyfile(self.key_path, copy)
                self.wake.set()

    def git(self, *args, timeout=60):
        return subprocess.run(["git", "-C", str(self.root), *args], capture_output=True, text=True, timeout=timeout)

    def sync_loop(self):
        """Commit whatever is new and push it. Runs in its own thread, woken after each submission."""
        while True:
            self.wake.wait()
            self.wake.clear()
            try:
                with LOCK:
                    self.git("add", "responses", "keys")
                    if self.git("diff", "--cached", "--quiet").returncode:
                        n = len(self.git("diff", "--cached", "--name-only").stdout.split())
                        self.git("commit", "-q", "-m", f"Add {n} file{'s' if n != 1 else ''} from the collection server")
                if self.push:
                    r = self.git("push", "-q", "origin", "HEAD", timeout=120)
                    print("pushed" if r.returncode == 0 else f"push failed, will retry: {r.stderr.strip()[:200]}", flush=True)
            except Exception as err:                 # never let a git problem stop the collection
                print(f"git sync failed, will retry: {err}", flush=True)

    def pull(self):
        """Fetch answers that reached the repository some other way (the cloud endpoint); at most every 15 s."""
        if not self.push or time.monotonic() - self.pulled_at < 15:
            return
        self.pulled_at = time.monotonic()
        try:
            with LOCK:
                r = self.git("pull", "-q", "--rebase", "origin", "main", timeout=60)
            self.pull_note = "" if r.returncode == 0 else r.stderr.strip()[:200]
        except Exception as err:
            self.pull_note = str(err)[:200]

    def save(self, record):
        now = datetime.now(timezone.utc)
        record = {**record, "receiptId": secrets.token_hex(6), "receivedAt": now.isoformat(timespec="seconds")}
        name = f"{now:%Y%m%dT%H%M%S}_{record['participantId'][:8]}_{record['receiptId']}.json"
        with LOCK:
            self.dir.mkdir(parents=True, exist_ok=True)      # git removes the folder when its last file is deleted
            if sum(1 for _ in self.dir.glob("*.json")) >= MAX_FILES:
                raise OverflowError
            (self.dir / name).write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n")
        self.wake.set()
        return record

    def all(self):
        with LOCK:
            return [json.loads(f.read_text()) for f in sorted(self.dir.glob("*.json"))]

    def key(self):
        return json.loads(self.key_path.read_text()) if self.key_path.exists() else {"version": None, "models": [], "questions": {}}

    def latest(self):
        """The latest submission of each participant, in order of arrival."""
        latest = {}
        for r in sorted(self.all(), key=lambda r: r["receivedAt"]):
            latest[r["participantId"]] = r
        return sorted(latest.values(), key=lambda r: r["receivedAt"])

    def ratings(self):
        """One dict per (participant, question, model) of the latest submissions that match the current key.
        `rank` is the model's place, 1 = best. Models that share a candidate share its places: two models
        on the candidate ranked second of three take places 2 and 3, so each gets rank 2.5 and best_place 2.
        A question answered "all bad" gives one row per model with all_bad = 1 and no rank."""
        key = self.key()
        rows = []
        for r in self.latest():
            if r["version"] != key["version"]:
                continue
            for a in r["answers"]:
                k = key["questions"].get(a["questionId"])
                bad = a.get("allBad") is True
                if not k or not (bad or sorted(a.get("ranking", [])) == sorted(k["candidates"])):
                    continue                      # neither "all bad" nor a complete ranking of this question's candidates
                place = 1
                for letter in sorted(k["candidates"]) if bad else a["ranking"]:
                    group = k["candidates"][letter]
                    for model in group:
                        rows.append({"participant": r["participantId"], "received_at": r["receivedAt"], "lang": r["lang"] or "",
                                     "question": a["questionId"], "set": k["set"], "case": k["case"], "val_model": k["val_model"],
                                     "letter": letter, "variant": model, "all_bad": int(bad),
                                     "rank": "" if bad else place + (len(group) - 1) / 2, "best_place": "" if bad else place,
                                     "n_models": sum(len(g) for g in k["candidates"].values()), "k": k["k"] if k["k"] is not None else "",
                                     "jump": int(k["jump"]) if k["jump"] is not None else "",
                                     "n_added": k["n_added"][model],
                                     "active_seconds": a["activeSeconds"], "loaded_3d": int(a["loaded3D"])})
                    place += len(group)
        return rows


def mean_se(values):
    if not values:
        return "—"
    m = statistics.fmean(values)
    return f"{m:.2f}" if len(values) < 2 else f"{m:.2f} ± {statistics.stdev(values) / len(values) ** 0.5:.2f}"


def admin_page(store):
    store.pull()
    key, latest, everything = store.key(), store.latest(), store.all()
    rows = store.ratings()
    current = [r for r in latest if r["version"] == key["version"]]
    variants = key.get("models") or sorted({r["variant"] for r in rows})
    sets = sorted({r["set"] for r in rows})
    e = html.escape
    out = ["<!doctype html><html lang='zh-CN'><meta charset='utf-8'><meta name='viewport' content='width=device-width, initial-scale=1'>",
           "<meta name='robots' content='noindex'><title>问卷结果</title><style>",
           "body{font:15px/1.5 -apple-system,'PingFang SC',sans-serif;max-width:1000px;margin:28px auto;padding:0 18px;color:#1d1d1f}",
           "h1{font-size:24px}h2{font-size:17px;margin-top:30px}table{border-collapse:collapse;width:100%;font-size:14px}",
           "th,td{text-align:right;padding:6px 10px;border-bottom:1px solid #e5e5ea;white-space:nowrap}th:first-child,td:first-child{text-align:left}",
           "th{color:#6e6e73;font-weight:600}.q{color:#6e6e73;font-size:13px}.bar{display:inline-block;height:10px;background:#0071e3;border-radius:2px;vertical-align:middle}",
           "a{color:#0071e3}</style>",
           "<h1>问卷结果</h1>",
           f"<p style='color:#c9302c'>没能从答案仓库拉取最新的答案，下面可能不是最新的：{e(store.pull_note)}</p>" if store.pull_note else "",
           f"<p>当前问卷版本 <code>{e(str(key['version']))}</code>。共收到 {len(everything)} 次提交，来自 {len(latest)} 位参与者；"
           f"其中 {len(current)} 位答的是当前版本，下面只统计这些人各自最后一次提交。</p>",
           f"<p><a href='/admin/ratings.csv?token={e(store.token)}'>下载打分表 (CSV)</a> · "
           f"<a href='/admin/responses.jsonl?token={e(store.token)}'>下载原始提交 (JSONL)</a></p>"]

    out.append("<h2>每个模型的平均名次</h2><p class='q'>名次 1 最好。“平均名次 ± 标准误”先在每位参与者内部对题目取平均，再对参与者取平均。"
               "几个模型补出来的零件完全相同时合成一个结果：它们平分所占的名次（两个模型并列第 2、3 名，各记 2.5），"
               "下面“第 N 名”按并列里靠前的名次计数。答“都很差”的题没有排名，不计入名次，单独统计它占回答的比例。</p>")
    places = list(range(1, len(variants) + 1))
    for title, keep in [("全部题目", lambda r: True)] + [(f"题目来源：{e(name)}", lambda r, name=name: r["set"] == name) for name in sets if len(sets) > 1]:
        sub = [r for r in rows if keep(r)]
        replies = {(r["participant"], r["question"]): r["all_bad"] for r in sub}      # one per answered question
        by_variant, per_person = defaultdict(list), defaultdict(lambda: defaultdict(list))
        for r in sub:
            if r["all_bad"]:
                continue
            by_variant[r["variant"]].append(r["best_place"])
            per_person[r["variant"]][r["participant"]].append(r["rank"])
        top = max([by_variant[v].count(x) for v in variants for x in places] + [1])
        out.append(f"<h3 style='font-size:14px;margin:18px 0 6px'>{title}（{len({r['question'] for r in sub})} 题）</h3>")
        out.append("<table><tr><th>模型</th><th>排名条数</th><th>平均名次 ± 标准误</th><th>排第 1 的比例</th>"
                   + "".join(f"<th>第 {x} 名</th>" for x in places) + "</tr>")
        for v in variants:
            vals = by_variant[v]
            means = [statistics.fmean(x) for x in per_person[v].values()]
            first = f"{vals.count(1) / len(vals):.0%}" if vals else "—"
            cells = "".join(f"<td><span class='bar' style='width:{60 * vals.count(x) / top:.0f}px'></span> {vals.count(x)}</td>" for x in places)
            out.append(f"<tr><td>{e(NAMES.get(v, v))}</td><td>{len(vals)}</td><td>{mean_se(means)}</td><td>{first}</td>{cells}</tr>")
        out.append("</table>")
        n_bad = sum(replies.values())
        out.append(f"<p class='q'>答“都很差”：{n_bad} / {len(replies)} 次回答" + (f"（{n_bad / len(replies):.0%}）" if replies else "") + "</p>")

    out.append("<h2>每道题的平均名次</h2><table><tr><th>题目（来源/val 模型-序号）</th><th>缺几件</th><th>跳接</th>"
               + "".join(f"<th>{e(NAMES.get(v, v))}</th>" for v in variants) + "<th>答“都很差”</th></tr>")
    by_case = defaultdict(lambda: defaultdict(list))
    info, bad_by_case = {}, defaultdict(dict)
    for r in rows:
        by_case[r["case"]]                          # a question everyone called bad still gets its line
        if not r["all_bad"]:
            by_case[r["case"]][r["variant"]].append(r["rank"])
        bad_by_case[r["case"]][r["participant"]] = r["all_bad"]
        info[r["case"]] = r
    for case in sorted(by_case, key=lambda c: (c.split("/")[0], tuple(map(int, c.split("/")[-1].split("-"))))):
        out.append(f"<tr><td>{e(case)}</td><td>{info[case]['k']}</td><td>{ {1: '是', 0: '否'}.get(info[case]['jump'], '') }</td>"
                   + "".join(f"<td>{mean_se(by_case[case][v])}</td>" for v in variants)
                   + f"<td>{sum(bad_by_case[case].values())} / {len(bad_by_case[case])}</td></tr>")
    out.append("</table>")

    out.append("<h2>参与者</h2><table><tr><th>收到时间 (UTC)</th><th>编号</th><th>语言</th><th>题数</th><th>看过 3D 的题数</th>"
               "<th>答题用时</th><th>版本</th></tr>")
    for r in reversed(latest):
        a = r["answers"]
        secs = sum(x["activeSeconds"] for x in a)
        out.append(f"<tr><td>{e(r['receivedAt'][:19].replace('T', ' '))}</td><td>{e(r['participantId'][:8])}</td><td>{e(r['lang'] or '')}</td>"
                   f"<td>{len(a)}</td><td>{sum(x['loaded3D'] for x in a)}</td><td>{secs // 60} 分 {secs % 60} 秒</td>"
                   f"<td>{'当前' if r['version'] == key['version'] else '旧版'}</td></tr>")
    out.append("</table></html>")
    return "".join(out)


def handler(store):
    class Handler(BaseHTTPRequestHandler):
        server_version = "study"

        def send(self, code, body, ctype="application/json", extra=()):
            body = body if isinstance(body, bytes) else body.encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            for k, v in extra:
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self):
            self.send(204, b"", extra=(("Access-Control-Allow-Methods", "POST, OPTIONS"), ("Access-Control-Allow-Headers", "Content-Type"),
                                       ("Access-Control-Max-Age", "86400")))

        def do_POST(self):
            if urlparse(self.path).path != "/responses":
                return self.send(404, '{"status":"not found"}')
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if not 0 < n <= MAX_BODY:
                    return self.send(413, '{"status":"too large"}')
                record = store.save(clean(json.loads(self.rfile.read(n))))
            except OverflowError:
                return self.send(507, '{"status":"full"}')
            except (ValueError, TypeError):
                return self.send(400, '{"status":"invalid"}')
            self.send(200, json.dumps({"status": "saved", "participantId": record["participantId"], "version": record["version"],
                                       "receiptId": record["receiptId"], "receivedAt": record["receivedAt"]}))

        def do_GET(self):
            url = urlparse(self.path)
            if url.path == "/health":
                return self.send(200, '{"status":"ok"}')
            if not url.path.startswith("/admin"):
                return self.send(404, '{"status":"not found"}')
            token = parse_qs(url.query).get("token", [""])[0]
            if not hmac.compare_digest(token.encode(), store.token.encode()):
                return self.send(403, "需要管理口令：/admin?token=…", "text/plain; charset=utf-8")
            if url.path == "/admin":
                return self.send(200, admin_page(store), "text/html; charset=utf-8")
            store.pull()
            if url.path == "/admin/responses.jsonl":
                body = "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in store.all())
                return self.send(200, body, "application/x-ndjson", (("Content-Disposition", "attachment; filename=responses.jsonl"),))
            if url.path == "/admin/ratings.csv":
                rows, buf = store.ratings(), io.StringIO()
                fields = ["participant", "received_at", "lang", "question", "set", "case", "val_model", "letter", "variant", "all_bad", "rank",
                          "best_place", "n_models", "k", "jump", "n_added", "active_seconds", "loaded_3d"]
                w = csv.DictWriter(buf, fieldnames=fields)
                w.writeheader()
                w.writerows(rows)
                return self.send(200, buf.getvalue(), "text/csv; charset=utf-8", (("Content-Disposition", "attachment; filename=ratings.csv"),))
            self.send(404, '{"status":"not found"}')

        def log_message(self, fmt, *args):
            print(f"{datetime.now():%H:%M:%S} {self.command} {urlparse(self.path).path} {args[1] if len(args) > 1 else ''}", flush=True)

    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--answers", type=Path, default=HERE / "answers_repo", help="clone of the answers repository (or any folder)")
    ap.add_argument("--key", type=Path, default=HERE.parent / "private" / "key.json")
    ap.add_argument("--token-file", type=Path, default=HERE / "admin_token.txt")
    ap.add_argument("--no-push", action="store_true", help="commit new answers but do not push them")
    args = ap.parse_args()
    store = Store(args.answers, args.key, args.token_file, push=not args.no_push)
    mode = "not a git repository, files only" if not store.is_git else "commit and push" if store.push else "commit only"
    print(f"answers -> {store.dir} ({mode})")
    print(f"results page: http://{args.host}:{args.port}/admin?token=<the line in {args.token_file}>", flush=True)
    ThreadingHTTPServer((args.host, args.port), handler(store)).serve_forever()


if __name__ == "__main__":
    main()
