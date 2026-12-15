// Pack seven bits per UTF-8 byte in a double-quoted inline script.
// A forbidden character and the following group fit in a two-byte
// code point. Tag 7 escapes a final lone group. Padding is < 8 bits.
export function encodePayload(bytes) {
  const excluded = [0, 10, 13, 34, 60, 92];
  const groups = Math.ceil(bytes.length * 8 / 7);
  const chars = Buffer.alloc(2 * groups);
  const read = bit => {
    const i = bit >>> 3;
    const pair = (bytes[i] << 8) | (bytes[i + 1] ?? 0);
    return (pair >>> (9 - bit % 8)) & 127;
  };
  let pos = 0;
  for (let i = 0; i < groups; i++) {
    let code = read(7 * i);
    const tag = excluded.indexOf(code) + 1;
    if (tag && i + 1 < groups) {
      i++;
      code = (tag << 7) | read(7 * i);
    } else if (tag) {
      code = (7 << 7) | code;
    }
    chars.writeUInt16LE(code, pos);
    pos += 2;
  }
  return chars.toString("utf16le", 0, pos);
}

// Embedded verbatim in the offline player. No build-time dependencies.
export function decodePayload(data) {
  const excluded = [0, 10, 13, 34, 60, 92];
  const bytes = new Uint8Array(Math.floor(data.length * 14 / 8));
  let accumulator = 0, bits = 0, count = 0;
  function push(group) {
    accumulator = (accumulator << 7) | group;
    bits += 7;
    if (bits >= 8) {
      bits -= 8;
      bytes[count++] = accumulator >>> bits;
    }
  }
  for (let i = 0; i < data.length; i++) {
    const code = data.charCodeAt(i), tag = code >>> 7;
    if (tag && tag !== 7) push(excluded[tag - 1]);
    push(code & 127);
  }
  return bytes.subarray(0, count);
}
