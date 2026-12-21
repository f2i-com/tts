// Lossless compression shared by the compact and full-API offline players.
import { readFileSync } from "node:fs";
import { deepStrictEqual, ok } from "node:assert";

// The two text tables account for over 1 MB of the raw engine. Front-code
// their keys and intern their pronunciations, then group each column to give
// gzip more repeated sequences. This is a transport transform only. Restore
// every byte, including comments and line endings, before instantiating WASM.
function packTable(bytes, name, tokenize) {
  const source = readFileSync(new URL("../src/" + name, import.meta.url));
  const start = bytes.indexOf(source);
  ok(start >= 0, "Missing " + name);
  const copy = [], added = [], chars = [], counts = [], codes = [];
  const dict = new Map();
  let last = "";
  for (const line of source.toString("ascii").split("\n")) {
    const sep = line.indexOf(" ");
    const key = sep < 0 ? line : line.slice(0, sep);
    let n = 0;
    while (n < key.length && last[n] === key[n]) n++;
    copy.push(n);
    added.push(key.length - n);
    chars.push(...Buffer.from(key.slice(n)));
    last = key;
    const tail = line.slice(sep + 1);
    const values = sep < 0 ? [] : tokenize ? tail.split(" ") : [tail];
    counts.push(values.length);
    for (const value of values) {
      if (!dict.has(value)) dict.set(value, dict.size);
      codes.push(dict.get(value));
    }
  }
  const columns = [copy, added, chars, counts, codes];
  ok(columns.every(col => col.every(v => v >= 0 && v <= 255)));
  const packed = Buffer.concat(columns.map(col => Buffer.from(col)));
  ok(packed.length < source.length);
  bytes.fill(0, start, start + source.length);
  packed.copy(bytes, start);
  return [start, copy.length, chars.length, [...dict.keys()]];
}

// This function also runs in the offline HTML.
export function restore(bytes, tables) {
  for (const [offset, rows, chars, dict] of tables) {
    const counts = offset + 2 * rows + chars;
    let p = offset + 2 * rows, q = counts + rows;
    const lines = [];
    let key = "";
    for (let i = 0; i < rows; i++) {
      key = key.slice(0, bytes[offset+i]);
      for (let n = bytes[offset+rows+i]; n; n--) key += String.fromCharCode(bytes[p++]);
      let line = key;
      for (let n = bytes[counts+i]; n; n--) line += " " + dict[bytes[q++]];
      lines.push(line);
    }
    bytes.set(new TextEncoder().encode(lines.join("\n")), offset);
  }
  return bytes;
}

export function packPronunciation(wasm) {
  const packed = Buffer.from(wasm);
  const tables = [packTable(packed, "g2p_rules.txt", false), packTable(packed, "lexicon_common.txt", true)];
  deepStrictEqual(restore(Buffer.from(packed), tables), wasm);
  return { packed, tables };
}
