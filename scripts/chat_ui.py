"""Minimal web chat with the arms served by slurm/chat_server.sbatch. Standard library only.

Run on the login node (any python3), then open the printed link (VS Code forwards the port):

    python3 scripts/chat_ui.py            # http://127.0.0.1:7860/?token=...

The page lists the running chat servers ($HCI_OUTPUTS/chat_servers/*.json), keeps the conversation in the
browser, and streams replies through this process (the GPU node is not reachable from your laptop). The
login node is shared, so the page needs the token printed at start-up.
"""

from __future__ import annotations

import argparse
import http.cookies
import json
import os
import secrets
import subprocess
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
REG_DIR = Path(os.environ.get("HCI_OUTPUTS", ROOT / "outputs")) / "chat_servers"
TOKEN = secrets.token_urlsafe(16)
MAX_TOKENS = 2048


def registry() -> list[dict]:
    entries = []
    for p in sorted(REG_DIR.glob("*.json")):
        try:
            entries.append(json.loads(p.read_text()))
        except (OSError, json.JSONDecodeError):
            continue
    return entries


def servers() -> list[dict]:
    """Registered servers whose job is still running, with a readiness flag."""
    entries = registry()
    jobs = [e["job"] for e in entries if str(e["job"]).isdigit()]
    alive: set[str] = set()
    if jobs:
        try:
            out = subprocess.run(["squeue", "-h", "-o", "%i", "-j", ",".join(jobs)],
                                 capture_output=True, text=True, timeout=10).stdout
            alive = set(out.split())
        except (OSError, subprocess.SubprocessError):
            alive = set(jobs)
    result = []
    for e in entries:
        if str(e["job"]).isdigit() and e["job"] not in alive:
            (REG_DIR / f"{e['job']}.json").unlink(missing_ok=True)  # job ended without cleaning up
            continue
        e["ready"] = _ready(e)
        result.append(e)
    return result


def _ready(e: dict) -> bool:
    req = urllib.request.Request(f"http://{e['host']}:{e['port']}/v1/models",
                                 headers={"Authorization": f"Bearer {e['api_key']}"})
    try:
        with urllib.request.urlopen(req, timeout=3) as r:
            return r.status == 200
    except (OSError, urllib.error.URLError):
        return False


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # quieter console
        pass

    def _authed(self) -> bool:
        c = http.cookies.SimpleCookie(self.headers.get("Cookie", ""))
        return "chat_token" in c and secrets.compare_digest(c["chat_token"].value, TOKEN)

    def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/":
            tok = parse_qs(url.query).get("token", [""])[0]
            if tok and secrets.compare_digest(tok, TOKEN):
                cookie = f"chat_token={TOKEN}; HttpOnly; SameSite=Strict; Path=/"
                return self._send(302, b"", "text/plain", {"Set-Cookie": cookie, "Location": "/"})
            if not self._authed():
                return self._send(403, b"Open the link with ?token=... printed by chat_ui.py", "text/plain")
            return self._send(200, PAGE.encode(), "text/html; charset=utf-8")
        if url.path == "/api/servers":
            if not self._authed():
                return self._send(403, b"[]", "application/json")
            items = [{"job": e["job"], "name": e["name"], "ready": e["ready"]} for e in servers()]
            return self._send(200, json.dumps(items).encode(), "application/json")
        self._send(404, b"not found", "text/plain")

    def do_POST(self):
        if urlparse(self.path).path != "/api/chat" or not self._authed():
            return self._send(403, b"forbidden", "text/plain")
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        entry = next((e for e in registry() if e["job"] == body.get("job")), None)
        if entry is None:
            return self._send(404, b"server not running", "text/plain")
        messages = [m for m in body.get("messages", []) if m.get("role") in ("user", "assistant")]
        system = (body.get("system") or "").strip()
        if system:
            messages = [{"role": "system", "content": system}] + messages
        s = entry.get("sampling", {})
        payload = {
            "model": entry["name"], "messages": messages, "stream": True, "max_tokens": MAX_TOKENS,
            "temperature": s.get("temperature", 0.7), "top_p": s.get("top_p", 1.0),
            "top_k": s.get("top_k", -1), "min_p": s.get("min_p", 0.0),
            "presence_penalty": s.get("presence_penalty", 0.0),
        }
        req = urllib.request.Request(
            f"http://{entry['host']}:{entry['port']}/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {entry['api_key']}"},
        )
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                for raw in r:
                    line = raw.decode("utf-8").strip()
                    if not line.startswith("data:") or line == "data: [DONE]":
                        continue
                    chunk = json.loads(line[5:])
                    if "error" in chunk or not chunk.get("choices"):
                        self.wfile.write(f"[server error: {chunk.get('error', chunk)}]".encode())
                        break
                    delta = chunk["choices"][0].get("delta", {}).get("content") or ""
                    finish = chunk["choices"][0].get("finish_reason")
                    if finish == "length":
                        delta += "\n\n[stopped: max tokens reached]"
                    if delta:
                        self.wfile.write(delta.encode("utf-8"))
                        self.wfile.flush()
        except urllib.error.HTTPError as e:
            self.wfile.write(f"[server error {e.code}: {e.read().decode('utf-8', 'replace')[:500]}]".encode())
        except (OSError, urllib.error.URLError) as e:
            try:
                self.wfile.write(f"[connection error: {e}]".encode())
            except OSError:
                pass  # browser went away (e.g. Stop button)


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Chat with edited models</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  * { box-sizing: border-box; }
  body { margin: 0; font: 15px/1.5 system-ui, sans-serif; background: #f6f6f4; color: #1d1d1b;
         display: flex; flex-direction: column; height: 100vh; }
  header { display: flex; gap: 8px; align-items: center; padding: 10px 16px; background: #fff;
           border-bottom: 1px solid #ddd; flex-wrap: wrap; }
  header select { font: inherit; padding: 4px 6px; min-width: 260px; }
  header button, footer button { font: inherit; padding: 5px 12px; cursor: pointer; border: 1px solid #bbb;
           background: #fff; border-radius: 6px; }
  #status { color: #777; font-size: 13px; }
  details { padding: 0 16px; background: #fff; border-bottom: 1px solid #ddd; }
  details summary { cursor: pointer; padding: 6px 0; color: #555; font-size: 13px; }
  details textarea { width: 100%; height: 70px; font: inherit; margin-bottom: 8px; }
  #log { flex: 1; overflow-y: auto; padding: 16px; }
  .msg { max-width: 820px; margin: 0 auto 12px; padding: 10px 14px; border-radius: 10px; white-space: pre-wrap;
         word-wrap: break-word; }
  .user { background: #dce8f5; }
  .assistant { background: #fff; border: 1px solid #e2e2e2; }
  .who { font-size: 12px; color: #777; margin-bottom: 2px; }
  footer { display: flex; gap: 8px; padding: 10px 16px; background: #fff; border-top: 1px solid #ddd; }
  footer textarea { flex: 1; height: 60px; font: inherit; padding: 6px 8px; resize: vertical; }
  #send { background: #1d1d1b; color: #fff; border-color: #1d1d1b; }
</style></head><body>
<header>
  <label>Model <select id="model"></select></label>
  <button id="refresh" title="Reload the list of running servers">Refresh</button>
  <button id="clear">New chat</button>
  <span id="status"></span>
</header>
<details><summary>System prompt (optional, empty = none)</summary>
  <textarea id="system" placeholder="Leave empty for no system message"></textarea></details>
<div id="log"></div>
<footer>
  <textarea id="input" placeholder="Type a message. Enter = send, Shift+Enter = new line"></textarea>
  <button id="send">Send</button>
</footer>
<script>
const $ = id => document.getElementById(id);
let chat = [], busy = false, ctrl = null;

async function loadServers() {
  const keep = $("model").value;
  const list = await (await fetch("/api/servers")).json();
  $("model").innerHTML = "";
  for (const s of list) {
    const o = document.createElement("option");
    o.value = s.job; o.textContent = s.name + (s.ready ? "" : "  (loading...)"); o.disabled = !s.ready;
    $("model").appendChild(o);
  }
  if (list.some(s => s.job === keep && s.ready)) $("model").value = keep;
  $("status").textContent = list.length ? "" : "No server running. Start one: sbatch slurm/chat_server.sbatch <family> <arm>";
  if (list.some(s => !s.ready)) setTimeout(loadServers, 15000);
}

function add(role, text, name) {
  const d = document.createElement("div"); d.className = "msg " + role;
  const w = document.createElement("div"); w.className = "who"; w.textContent = role === "user" ? "You" : name;
  const t = document.createElement("div"); t.textContent = text;
  d.append(w, t); $("log").appendChild(d); $("log").scrollTop = $("log").scrollHeight;
  return t;
}

async function send() {
  if (busy) { ctrl && ctrl.abort(); return; }
  const text = $("input").value.trim(), sel = $("model").selectedOptions[0];
  if (!text || !sel || sel.disabled) return;
  $("input").value = "";
  chat.push({role: "user", content: text}); add("user", text);
  const out = add("assistant", "", sel.textContent);
  busy = true; $("send").textContent = "Stop"; ctrl = new AbortController();
  let reply = "";
  try {
    const r = await fetch("/api/chat", {method: "POST", signal: ctrl.signal, headers: {"Content-Type": "application/json"},
      body: JSON.stringify({job: sel.value, messages: chat, system: $("system").value})});
    const rd = r.body.getReader(), dec = new TextDecoder();
    for (;;) {
      const {done, value} = await rd.read(); if (done) break;
      reply += dec.decode(value, {stream: true}); out.textContent = reply;
      $("log").scrollTop = $("log").scrollHeight;
    }
  } catch (e) { if (e.name !== "AbortError") reply += "\n[" + e + "]"; else reply += " [stopped]"; out.textContent = reply; }
  chat.push({role: "assistant", content: reply});
  busy = false; $("send").textContent = "Send"; ctrl = null;
}

$("send").onclick = send;
$("input").addEventListener("keydown", e => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); } });
$("clear").onclick = () => { if (!busy) { chat = []; $("log").innerHTML = ""; } };
$("refresh").onclick = loadServers;
$("model").onchange = () => { if (chat.length) $("status").textContent = "Model switched: the next reply continues this chat. Use New chat to start fresh."; };
loadServers();
</script></body></html>
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    httpd = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Chat UI: http://127.0.0.1:{args.port}/?token={TOKEN}", flush=True)
    print(f"(servers registered in {REG_DIR}; Ctrl+C to stop)", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
