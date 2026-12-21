// Assembles a self-contained static site bundle in `dist/` ready to upload directly to any
// static host (Cloudflare Pages, Netlify, Vercel, S3, Nginx/Apache root, GitHub Pages, etc.).
//
//   npm run build
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { buildStudio, readEngine } from "./build_studio.mjs";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const pkgDir = path.join(root, "pkg");
const demoDir = path.join(root, "demo");
const profilesDir = path.join(root, "profiles");
const overlaysDir = path.join(root, "overlays");
const distDir = path.join(root, "dist");

if (!fs.existsSync(path.join(pkgDir, "tts.wasm"))) {
  execFileSync(process.execPath, [path.join(root, "tools", "build_wasm.mjs")], {
    cwd: root,
    stdio: "inherit",
  });
}

const engine = readEngine();
buildStudio(engine);
buildStudio(engine, { neural: true });
fs.rmSync(distDir, { recursive: true, force: true });
fs.mkdirSync(path.join(distDir, "profiles"), { recursive: true });
fs.mkdirSync(path.join(distDir, "overlays"), { recursive: true });

// 1. Copy WebAssembly engine + ES module loader + TypeScript types to root of dist/
for (const file of ["tts.wasm", "tts.js", "tts.d.ts", "webgpu.mjs", "webgpu.d.mts", "studio.js"]) {
  fs.copyFileSync(path.join(pkgDir, file), path.join(distDir, file));
}

// 2. Copy speaker profiles and optional .ttso / .ttsn overlays.
for (const entry of fs.readdirSync(profilesDir)) {
  if (entry.endsWith(".json")) {
    fs.copyFileSync(path.join(profilesDir, entry), path.join(distDir, "profiles", entry));
  }
}
if (fs.existsSync(overlaysDir)) {
  for (const entry of fs.readdirSync(overlaysDir)) {
    if (entry.endsWith(".ttso") || entry.endsWith(".ttsn")) {
      fs.copyFileSync(path.join(overlaysDir, entry), path.join(distDir, "overlays", entry));
    }
  }
}

// 3. Version the browser's full dependency chain, including the engine that
// embeds the neural character tables. Keep the standalone SDK URLs unchanged.
function revision(files) {
  const hash = createHash("sha256");
  for (const file of files) hash.update(fs.readFileSync(path.join(distDir, file)));
  return hash.digest("hex").slice(0, 16);
}
const asset = file => `./${file}?v=${revision([file])}`;
const profiles = fs.readdirSync(path.join(distDir, "profiles")).sort().map(f => `profiles/${f}`);
fs.copyFileSync(path.join(demoDir, "styles.css"), path.join(distDir, "styles.css"));

const appSrc = fs.readFileSync(path.join(demoDir, "app.js"), "utf8");
const distApp = appSrc
  .replace('from "../pkg/tts.js"', `from "${asset("tts.js")}"`)
  .replace('"../pkg/webgpu.mjs"', `"${asset("webgpu.mjs")}"`)
  .replace(/^  await init\(\);/m, `  await init(new URL("${asset("tts.wasm")}", import.meta.url));`)
  .replace("../profiles/${id}.json", "./profiles/${id}.json?v=" + revision(profiles))
  .replace("`../overlays/${gender}.ttso`", "`./overlays/${gender}.ttso`")
  .replace(/\.\.\/overlays\/([\w-]+\.tts[no])/g, (_, file) => asset(`overlays/${file}`));

if (distApp.includes("../pkg/") || distApp.includes("../profiles/") || distApp.includes("../overlays/")) {
  throw new Error("Unrewritten parent-relative path remained in dist/app.js");
}
fs.writeFileSync(path.join(distDir, "app.js"), distApp);
const index = fs.readFileSync(path.join(demoDir, "index.html"), "utf8")
  .replace("../pkg/studio.js", "./studio.js")
  .replace("./styles.css", asset("styles.css"))
  .replace("./app.js", asset("app.js"));
fs.writeFileSync(path.join(distDir, "index.html"), index);

// Syntax-check generated dist/app.js
execFileSync(process.execPath, ["--check", path.join(distDir, "app.js")], { stdio: "inherit" });

// 4. Write `_headers` for Cloudflare Pages / Netlify (proper WASM/overlay MIME + CORS for embedding)
fs.writeFileSync(
  path.join(distDir, "_headers"),
  `/tts.wasm
  Content-Type: application/wasm
  Access-Control-Allow-Origin: *
  Cache-Control: public, max-age=3600

/tts.js
  Content-Type: text/javascript; charset=utf-8
  Access-Control-Allow-Origin: *

/webgpu.mjs
  Content-Type: text/javascript; charset=utf-8
  Access-Control-Allow-Origin: *

/overlays/*
  Content-Type: application/octet-stream
  Access-Control-Allow-Origin: *
  Cache-Control: public, max-age=86400
`
);

const totalBytes = fs
  .readdirSync(distDir, { recursive: true, withFileTypes: true })
  .filter((d) => d.isFile())
  .reduce((sum, d) => sum + fs.statSync(path.join(d.parentPath || d.path, d.name)).size, 0);

console.log(
  `[tts] Built upload-ready static site in dist/ (${(totalBytes / (1024 * 1024)).toFixed(2)} MB total across index.html, app.js, styles.css, tts.wasm, tts.js, tts.d.ts, profiles/*.json, overlays/*)`
);
