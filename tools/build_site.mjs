// Assembles a self-contained static site bundle in `dist/` ready to upload directly to any
// static host (Cloudflare Pages, Netlify, Vercel, S3, Nginx/Apache root, GitHub Pages, etc.).
//
//   npm run build
//
// The page comes from site/, its studio from demo/, and the speech-to-speech demo from
// speech-demo/. The demo also needs STT, which is downloaded from its release and checked
// against tools/stt.lock.json. To test with a local checkout of f2i-com/stt instead:
//
//   npm run build:site -- --stt ../stt
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { buildStudio, readEngine } from "./build_studio.mjs";
import { buildVoices } from "./build_voices.mjs";
import { checkEngine, getCompanion } from "../speech-demo/build/companion.mjs";
import { brotli, copyCompanion, copyDemo, imports, writeAssets } from "../speech-demo/build/assemble.mjs";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const pkgDir = path.join(root, "pkg");
const demoDir = path.join(root, "demo");
const profilesDir = path.join(root, "profiles");
const overlaysDir = path.join(root, "overlays");
const siteDir = path.join(root, "site");
const distDir = path.join(root, "dist");
const localStt = process.argv.includes("--stt") ? process.argv[process.argv.indexOf("--stt") + 1] : "";
if (process.argv.includes("--stt") && !localStt) throw new Error("--stt needs the path of an STT checkout");

if (!fs.existsSync(path.join(pkgDir, "tts.wasm"))) {
  execFileSync(process.execPath, [path.join(root, "tools", "build_wasm.mjs")], {
    cwd: root,
    stdio: "inherit",
  });
}

buildVoices();
const stt = await getCompanion({ lockFile: path.join(root, "tools", "stt.lock.json"), cache: path.join(root, "target", "companion"), from: localStt });
await Promise.all([
  checkEngine("stt", stt.files),
  checkEngine("tts", [["sdk", "pkg/tts.js"], ["wasm", "pkg/tts.wasm"], ["model", "overlays/neural.ttsn"], ["gpu", "pkg/webgpu.mjs"]]
    .map(([role, file]) => ({ role, path: path.join(root, file) }))),
]);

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

// 3. The page's pictures and fonts, the shared demo, and the STT release it listens with.
fs.cpSync(path.join(siteDir, "public"), distDir, { recursive: true });
const shared = copyDemo(distDir);
const companion = await copyCompanion(distDir, stt);
fs.writeFileSync(path.join(distDir, "tts.wasm.br"), await brotli(fs.readFileSync(path.join(distDir, "tts.wasm"))));

// 4. Version the browser's full dependency chain, including the engine that
// embeds the neural character tables. Keep the standalone SDK URLs unchanged.
function revision(files) {
  const hash = createHash("sha256");
  for (const file of files) hash.update(fs.readFileSync(path.join(distDir, file)));
  return hash.digest("hex").slice(0, 16);
}
const stamp = file => `${file}?v=${revision([file])}`;
const asset = file => `./${stamp(file)}`;
const write = (file, text) => fs.writeFileSync(path.join(distDir, file), text);
const source = (...file) => fs.readFileSync(path.join(root, ...file), "utf8");
const profiles = fs.readdirSync(path.join(distDir, "profiles")).sort().map(f => `profiles/${f}`);
write("styles.css", `${source("demo", "styles.css")}\n${source("speech-demo", "demo.css")}\n${source("site", "site.css")}`);

const distApp = source("demo", "app.js")
  .replace('from "../pkg/tts.js"', `from "${asset("tts.js")}"`)
  .replace('"../pkg/webgpu.mjs"', `"${asset("webgpu.mjs")}"`)
  .replace(/^  engine = await init\(\);/m, `  const wasm = new URL("${asset("tts.wasm")}", import.meta.url);
  engine = await init(await site?.engine?.(wasm) ?? wasm);`)
  .replace("../profiles/${id}.json", "./profiles/${id}.json?v=" + revision(profiles))
  .replace("`../overlays/${gender}.ttso`", "`./overlays/${gender}.ttso`")
  .replace(/\.\.\/overlays\/([\w-]+\.tts[no])/g, (_, file) => asset(`overlays/${file}`));

if (/\.\.\/(pkg|profiles|overlays)\//.test(distApp) || !distApp.includes("site?.engine?.(wasm)")) {
  throw new Error("Unrewritten parent-relative path remained in dist/app.js");
}
write("app.js", distApp);

fs.copyFileSync(path.join(siteDir, "people.mjs"), path.join(distDir, "people.mjs"));
for (const file of ["cast.js", "speech.js"]) {
  write(file, source("site", file).replaceAll("../speech-demo/", `./${shared}`).replace('"./people.mjs"', `"${asset("people.mjs")}"`));
}
fs.copyFileSync(path.join(siteDir, "offline.js"), path.join(distDir, "offline.js"));

// What the first use downloads, measured from the files in this build.
const trained = profiles.filter(f => f.includes("/qwen_"));
const { files } = await writeAssets(distDir, {
  companion: stt,
  models: [
    { name: "STT, inside stt.wasm", bytes: stt.modelBytes, uses: ["demo"] },
    { name: "TTS, neural.ttsn with its tables in tts.wasm", bytes: fs.statSync(path.join(overlaysDir, "neural.ttsn")).size + engine.neural, uses: ["demo", "studio"] },
  ],
  files: [
    { name: "stt.wasm, the STT engine and its model", url: `${companion}stt.wasm`, engine: "stt", role: "wasm", uses: ["demo"] },
    { name: "stt.js", url: `${companion}stt.js`, engine: "stt", role: "sdk", uses: ["demo"] },
    { name: "tts.wasm, the TTS engine", url: stamp("tts.wasm"), engine: "tts", role: "wasm", uses: ["demo", "studio"] },
    { name: "neural.ttsn, the voices", url: stamp("overlays/neural.ttsn"), engine: "tts", role: "model", uses: ["demo", "studio"], asIs: true },
    { name: "tts.js", url: stamp("tts.js"), engine: "tts", role: "sdk", uses: ["demo", "studio"] },
    { name: "webgpu.mjs, for graphics cards", url: stamp("webgpu.mjs"), engine: "tts", role: "gpu", uses: ["demo", "studio"] },
    { name: "Settings for the eight trained voices", url: trained, uses: ["studio"] },
    { name: "Settings for all thirteen voices", url: `${shared}voices.js`, uses: ["demo"] },
    { name: "Sample recording", url: `${shared}sample.wav`, uses: ["demo"], asIs: true },
  ],
});
const sizes = new Map(files.filter(f => f.url).map(f => [f.url.split("?")[0], f]));

const { page, notFound } = await import("../site/page.mjs");
write("index.html", page({
  stamp, size: file => sizes.get(file), controls: source("demo", "index.html"), shared,
  // Without these, the browser finds the character's code one file at a time.
  modules: [...imports(distDir, "cast.js")].filter(f => f.startsWith(shared)),
}));
write("404.html", notFound({ stamp, shared }));

// Browsers block modules in a page opened from a folder, so that page hands over to this one.
// It is the studio alone, with everything in one classic script.
fs.copyFileSync(path.join(demoDir, "styles.css"), path.join(distDir, "offline.css"));
write("offline.html", source("demo", "index.html").replace("../pkg/studio.js", "./studio.js").replace("./styles.css", "./offline.css")
  .replace("<head>", '<head>\n<meta name="robots" content="noindex">'));

fs.copyFileSync(path.join(root, "LICENSE"), path.join(distDir, "LICENSE.txt"));

// Syntax-check generated dist/app.js
for (const file of ["app.js", "cast.js", "speech.js"]) execFileSync(process.execPath, ["--check", path.join(distDir, file)], { stdio: "inherit" });

// 5. Write `_headers` for Cloudflare Pages / Netlify (proper WASM/overlay MIME + CORS for embedding)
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

/speech-demo/*
  Cache-Control: public, max-age=31536000, immutable

/companion/*.wasm
  Content-Type: application/wasm

/companion/*
  Cache-Control: public, max-age=31536000, immutable

/speech-assets.json
  Cache-Control: no-cache
`
);

const totalBytes = fs
  .readdirSync(distDir, { recursive: true, withFileTypes: true })
  .filter((d) => d.isFile())
  .reduce((sum, d) => sum + fs.statSync(path.join(d.parentPath || d.path, d.name)).size, 0);

console.log(
  `[tts] Built upload-ready static site in dist/ (${(totalBytes / (1024 * 1024)).toFixed(2)} MB total with ${stt.name} ${stt.version}). Preview it with npm run demo, then open /dist/`
);
