// Debug probe: dump head-pose invariant terms for a character in the real stage.
// Usage: node scripts/qa_debug.mjs knight_operator_v3
import { fileURLToPath } from "node:url";
import { launchChromium, startStaticServer } from "./chromium.mjs";

const cid = process.argv[2] || "knight_operator_v3";
const siteDir = fileURLToPath(new URL("../pages_dist", import.meta.url));
const server = await startStaticServer(siteDir);
const url = `http://127.0.0.1:${server.address().port}/stage`;
const browser = await launchChromium(1440, 900);
const ws = browser.ws;
let id = 0;
const pending = new Map();
ws.addEventListener("message", (ev) => {
  const msg = JSON.parse(String(ev.data));
  if (msg.id && pending.has(msg.id)) {
    const { resolve, reject } = pending.get(msg.id);
    pending.delete(msg.id);
    msg.error ? reject(new Error(msg.error.message)) : resolve(msg.result);
  }
});
const send = (method, params = {}) => new Promise((resolve, reject) => {
  const mid = ++id;
  pending.set(mid, { resolve, reject });
  ws.send(JSON.stringify({ id: mid, method, params }));
});
const evalJs = async (expression) => {
  const res = await send("Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true });
  if (res.exceptionDetails) throw new Error(res.exceptionDetails.text || JSON.stringify(res.exceptionDetails));
  return res.result?.value;
};
await send("Page.enable");
await send("Runtime.enable");
await send("Page.navigate", { url: `${url}/?char=${cid}&mood=moon` });
const deadline = Date.now() + 30000;
while (Date.now() < deadline) {
  if (await evalJs(`window.__loadedCharId === ${JSON.stringify(cid)} && Boolean(window.__k2d)`)) break;
  await new Promise((r) => setTimeout(r, 150));
}
await new Promise((r) => setTimeout(r, 600));
// Drag sweep: a real user rotates the head by dragging, not hovering.
const sweep = [];
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const feat = () => evalJs(`window.__k2d.debugFeatures()`);
await sleep(500);
sweep.push({ label: "rest", ...(await feat()) });
await send("Input.dispatchMouseEvent", { type: "mousePressed", x: 720, y: 450, button: "left", buttons: 1, clickCount: 1 });
for (const [dx, dy] of [[-300, 0], [-600, 0], [-900, 0], [-600, -250], [-600, 250], [0, 0]]) {
  await send("Input.dispatchMouseEvent", { type: "mouseMoved", x: 720 + dx, y: 450 + dy, button: "left", buttons: 1 });
  await sleep(350);
  sweep.push({ label: `drag ${dx},${dy}`, ...(await feat()) });
}
await send("Input.dispatchMouseEvent", { type: "mouseReleased", x: 720, y: 450, button: "left", buttons: 0, clickCount: 1 });
const report = await evalJs(`(() => {
  const k = window.__k2d;
  const { head, model, tune } = k;
  const rest = head.evaluatePoseInvariants(0, 0);
  const env = head.getSafeEnvelope();
  const curves = model.curves;
  const f = curves.face;
  const c = curves.mouth, o = curves.mouthOpen;
  const span = (x) => x ? x.xb - x.xa : null;
  const cy = (x, line) => x && x[line] ? x[line][Math.floor(x[line].length / 2)] : null;
  const width = 2 * Math.max(...(f?.R ?? [0]));
  return {
    isTrue3D: env?.mode || null,
    yawMax: tune.yawMax,
    rest,
    env: env?.cardinalDeg,
    detectedBaseYawDeg: env?.detectedBaseYawDeg,
    faceWidth: width,
    mouthSpan: span(c), openSpan: span(o),
    mouthY: c?.Y, mouthXa: c?.xa, mouthXb: c?.xb,
    openC0: o?.C0, openC: o?.C,
    openXa: o?.xa, openXb: o?.xb,
    eyeR: curves.eyeR, eyeL: curves.eyeL,
    CHIN_Y: head.CHIN_Y, HX: head.HX, FACE_TOP: head.FACE_TOP, FACE_H: head.FACE_H, R0: head.R0,
    chin: head.debugChin ? head.debugChin() : null,
  };
})()`);
console.log(JSON.stringify(report, null, 2));
console.log("FEATURE SWEEP");
for (const r of sweep) {
  console.log(String(r.label).padEnd(12), "mouth=" + JSON.stringify(r.mouth), "nose=" + JSON.stringify(r.nose),
    "browR=" + JSON.stringify(r.browR), "yaw=" + r.yawDeg, "pitch=" + r.pitchDeg);
  if (r.skinMouth) console.log("".padEnd(12), "skinMouth=" + JSON.stringify(r.skinMouth), "skinNose=" + JSON.stringify(r.skinNose),
    "dMouth=" + (r.mouth[1] - r.skinMouth[1]).toFixed(2), "dNose=" + (r.nose[1] - r.skinNose[1]).toFixed(2));
}
await browser.close();
server.close();
