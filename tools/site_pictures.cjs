// Draws everyone's pictures with the same code that animates them, so the live character lands
// exactly on top of its picture. Run it after changing a look, or adding one:
//   node tools/site_pictures.cjs [name ...]
// Needs Playwright. Set PLAYWRIGHT to its folder if it isn't installed here.
const { chromium } = require(process.env.PLAYWRIGHT || "playwright");
const fs = require("node:fs");
const path = require("node:path");
const http = require("node:http");
const root = path.resolve(__dirname, "..", "speech-demo");
const out = path.join(root, "people");
const page = `<!doctype html><script type=module>
import { LOOKS } from "/looks.js";
import { LiveAvatar } from "/avatars/turntable/live-avatar.js";
import { createAnimState, stepAvatarPhysics } from "/avatars/avatar-renderer.js";
const draw = (who, w, h, framing) => {
  const back = document.createElement("canvas"), front = document.createElement("canvas");
  for (const c of [back, front]) { c.width = w; c.height = h; }
  const live = new LiveAvatar(front, back), anim = createAnimState();
  anim.idleLife = false; anim.nextBlinkMs = 1e12;
  stepAvatarPhysics(anim, 16, null, null, 150);
  live.render(LOOKS[who], anim, 1000, { transparent: true, framing, force: true, reducedMotion: true });
  const flat = document.createElement("canvas"); flat.width = w; flat.height = h;
  flat.getContext("2d").drawImage(front, 0, 0);
  const lose = live.turntable.gl.getExtension("WEBGL_lose_context"); live.dispose(); lose?.loseContext();
  return flat;
};
const sized = (from, w, h) => { const c = document.createElement("canvas"); c.width = w; c.height = h; const x = c.getContext("2d"); x.imageSmoothingQuality = "high"; x.drawImage(from, 0, 0, w, h); return c; };
const webp = (c, q) => c.toDataURL("image/webp", q).split(",")[1];
window.make = (who) => {
  // The live character has room either side to wave, so take the middle of the same wide view.
  const wide = draw(who, 1664, 1210, "half"), big = document.createElement("canvas");
  big.width = 1040; big.height = 1210; big.getContext("2d").drawImage(wide, -312, 0);
  const face = draw(who, 576, 576, "bust");
  return { "": webp(sized(big, 520, 605), 0.86), "-s": webp(sized(big, 260, 303), 0.86), "-face": webp(sized(face, 192, 192), 0.86) };
};
window.everyone = Object.keys(LOOKS);
</script>`;
const server = http.createServer((q, r) => {
  if (q.url === "/") return r.writeHead(200, { "content-type": "text/html" }).end(page);
  const file = path.join(root, decodeURIComponent(q.url));
  if (!file.startsWith(root) || !fs.existsSync(file)) return r.writeHead(404).end();
  r.writeHead(200, { "content-type": "text/javascript" }).end(fs.readFileSync(file));
}).listen(0, async () => {
  const browser = await chromium.launch({ args: ["--use-angle=d3d11", "--enable-gpu", "--ignore-gpu-blocklist"] });
  const p = await browser.newPage();
  p.on("pageerror", (e) => { console.error(e.message); process.exitCode = 1; });
  await p.goto(`http://localhost:${server.address().port}/`);
  await p.waitForFunction(() => window.everyone);
  fs.mkdirSync(out, { recursive: true });
  const names = process.argv.slice(2).length ? process.argv.slice(2) : await p.evaluate(() => window.everyone);
  for (const who of names) {
    const made = await p.evaluate((w) => window.make(w), who);
    for (const [k, data] of Object.entries(made)) fs.writeFileSync(path.join(out, `${who}${k}.webp`), Buffer.from(data, "base64"));
  }
  console.log(`Drew ${names.join(", ")}`);
  await browser.close();
  server.close();
});
