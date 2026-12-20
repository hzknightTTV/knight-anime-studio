// Clean transparent-background k2d renders for visual comparison.
// Usage: node scripts/qa_render.mjs knight_operator_v4 [--out-dir dir] [--size 1024]
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { launchChromium, startStaticServer } from "./chromium.mjs";

const args = process.argv.slice(2);
const chars = [];
let outDir = "qa_render";
let size = 1024;
for (let i = 0; i < args.length; i++) {
  const a = args[i];
  if (a === "--out-dir") outDir = args[++i];
  else if (a === "--size") size = Number(args[++i]);
  else chars.push(a);
}

const siteDir = fileURLToPath(new URL("../pages_dist", import.meta.url));
const server = await startStaticServer(siteDir);
const base = `http://127.0.0.1:${server.address().port}/_qa/render.html`;
const browser = await launchChromium(size, size);
const ws = browser.ws;

class Cdp {
  constructor(ws) {
    this.ws = ws; this.id = 0; this.pending = new Map(); this.errors = [];
    ws.addEventListener("message", (ev) => {
      const msg = JSON.parse(String(ev.data));
      if (msg.id && this.pending.has(msg.id)) {
        const { resolve, reject } = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        msg.error ? reject(new Error(msg.error.message)) : resolve(msg.result);
      } else if (msg.method === "Runtime.exceptionThrown") {
        this.errors.push(msg.params.exceptionDetails.exception?.description || msg.params.exceptionDetails.text);
      }
    });
  }
  send(method, params = {}) {
    const id = ++this.id;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }
  async evalJs(expression) {
    const res = await this.send("Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true });
    if (res.exceptionDetails) throw new Error(res.exceptionDetails.text || JSON.stringify(res.exceptionDetails));
    return res.result?.value;
  }
  async waitFor(expr, ms = 30000) {
    const t0 = Date.now();
    while (Date.now() - t0 < ms) {
      if (await this.evalJs(expr)) return;
      await new Promise((r) => setTimeout(r, 120));
    }
    throw new Error("timeout: " + expr);
  }
}

const cdp = new Cdp(ws);
await cdp.send("Page.enable");
await cdp.send("Runtime.enable");
await cdp.send("Emulation.setDeviceMetricsOverride", { width: size, height: size, deviceScaleFactor: 1, mobile: false });
await cdp.send("Emulation.setDefaultBackgroundColorOverride", { color: { r: 0, g: 0, b: 0, a: 0 } });
fs.mkdirSync(outDir, { recursive: true });
let rc = 0;
try {
  for (const cid of chars) {
    await cdp.send("Page.navigate", { url: `${base}?char=${encodeURIComponent(cid)}&size=${size}` });
    await cdp.waitFor(`Boolean(window.__ready || window.__error)`, 40000);
    const err = await cdp.evalJs(`window.__error || ""`);
    if (err) { console.error(`[qa-render] ${cid}: ERROR ${err}`); rc = 1; continue; }
    const tel = await cdp.evalJs(`(() => { const t = window.__telemetry(); return { glue: t.featureGlue, clamp: t.clamp, env: t.safeEnv?.cardinalDeg }; })()`);
    const shot = await cdp.send("Page.captureScreenshot", { format: "png" });
    const out = path.join(outDir, `${cid}_qa.png`);
    fs.writeFileSync(out, Buffer.from(shot.data, "base64"));
    console.log(`[qa-render] ${cid} -> ${out} glue=${JSON.stringify(tel.glue)} env=${JSON.stringify(tel.env)}`);
    if (cdp.errors.length) { console.error(`[qa-render] ${cid} runtime errors:`, cdp.errors.slice(-3)); rc = 1; }
  }
} finally {
  await browser.close();
  server.close();
}
process.exitCode = rc;
