// node tools/build_compact.mjs
// The compact ABI gets its own target directory so the SDK build stays intact.
import { execFileSync } from "node:child_process";
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { gzipSync, gunzipSync } from "node:zlib";
import { deepStrictEqual, ok } from "node:assert";
import { packPronunciation, restore } from "./pack_pronunciation.mjs";
import { renderCompact } from "./compact.mjs";

const root = fileURLToPath(new URL("../", import.meta.url));
process.chdir(root);
mkdirSync("pkg", {recursive: true});
execFileSync("cargo", ["build", "--lib", "--release", "--target", "wasm32-unknown-unknown",
  "--features", "compact-player", "--target-dir", "target/compact"], {
  stdio: "inherit",
  env: {...process.env, CARGO_PROFILE_RELEASE_OPT_LEVEL: "z",
    RUSTFLAGS: (process.env.RUSTFLAGS || "") + " -C target-feature=+simd128"},
});
const raw = "target/compact/wasm32-unknown-unknown/release/tts.wasm";
const target = "pkg/tract-compact.wasm";
const flags = ["-Oz", "--enable-simd", "--enable-bulk-memory", "--enable-nontrapping-float-to-int",
  "--enable-sign-ext", "--enable-mutable-globals", raw, "-o", target];
if (process.platform === "win32") {
  execFileSync("cmd.exe", ["/d", "/s", "/c", "wasm-opt", ...flags], {stdio: "inherit"});
} else {
  execFileSync("wasm-opt", flags, {stdio: "inherit"});
}
const wasm = readFileSync(target);
deepStrictEqual(WebAssembly.Module.imports(new WebAssembly.Module(wasm)), []);

const { packed, tables } = packPronunciation(wasm);
const profiles = Object.entries({
  Serena: "female", Ryan: "male", Cedar: "cedar", Ivy: "ivy", Kit: "kit", Pippa: "pippa", Basil: "basil", Mara: "mara",
}).map(([name, id]) => [name, JSON.parse(readFileSync("profiles/qwen_" + id + ".json"))]);
const header = Buffer.from(JSON.stringify({tables, profiles}) + "\n");
const archive = gzipSync(Buffer.concat([header, packed]), {level: 9, memLevel: 7});
deepStrictEqual(restore(gunzipSync(archive).subarray(header.length), tables), wasm);

// A local HTML file can carry binary data at nearly one byte per byte using
// the browser's windows-1252 decoder. Escape NUL, CR, '<' and the escape byte
// itself so the HTML parser cannot alter the data or encounter an end tag.
const data = [];
for (const b of archive) {
  if ([0, 13, 60, 255].includes(b)) data.push(255, b ^ 1);
  else data.push(b);
}
const shell = readFileSync("tools/compact_player.html", "utf8")
  .replace("{{render}}", () => renderCompact.toString())
  .replace("{{restore}}", () => restore.toString()).replace(/^ +/gm, "").replace(/\r/g, "");
ok(/^[\x00-\x7f]+$/.test(shell), "Use entities for non-ASCII text in this player.");
const [before, after] = shell.split("{{data}}");
const html = Buffer.concat([Buffer.from(before), Buffer.from(data), Buffer.from(after)]);
console.log(`Speech WASM ${wasm.length} bytes, packed engine + profiles ${archive.length}, HTML ${html.length}`);
ok(html.length < 600_000, "Compact player exceeds 600,000 bytes");
writeFileSync("pkg/tract-compact.html", html);
