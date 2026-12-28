// Run on the same Wasm module shipped to the offline lab. No browser needed.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import createCodec from "../web/codec.cjs";

const root = fileURLToPath(new URL("../", import.meta.url));
const read = (file) => fs.readFileSync(path.join(root, file));
const digest = (v) => createHash("sha256").update(v).digest("hex");
const binary = fs.readFileSync(process.argv[2]);
const codec = await createCodec(binary);
const manifest = JSON.parse(read("web/samples/manifest.json"));
const checkCode = (f, expected) => assert.throws(f, (e) => e.code === expected);
const equal = (a, b) => assert.ok(Buffer.from(a).equals(b));
const traces = new Map(
  Object.entries(JSON.parse(read("tests/vectors/trace.json"))),
);
let total = 0;

function inspect(id, w, h, col, row, payload) {
  const bytes = codec.trace(col, row);
  const n = Math.min(w - 64 * col, 64) * Math.min(h - 64 * row, 64) * 13;
  assert.equal(bytes.length, n * 12);
  const d = new DataView(bytes.buffer);
  const seen = new Set();
  let info = 0;
  for (let i = 0; i < n; i++) {
    const off = 12 * i,
      mass = d.getUint16(off + 6, true);
    if (!mass) continue;
    assert.ok(mass < 32768);
    assert.ok(d.getUint32(off, true) <= 65535 * 8);
    assert.ok(d.getInt8(off + 4) >= -16 && d.getInt8(off + 4) <= 63);
    assert.ok(d.getUint8(off + 5) < 4 && d.getUint8(off + 8) <= 16);
    const rank = d.getUint16(off + 10, true);
    assert.ok(!seen.has(rank));
    seen.add(rank);
    info += 15 - Math.log2(mass) + d.getUint8(off + 8);
  }
  assert.ok(seen.size >= 13 && seen.size <= n);
  for (let i = 0; i < seen.size; i++) assert.ok(seen.has(i));
  if (payload[0]) {
    const overhead = 5 + (payload[0] & 4 ? 8 : 0) + (payload[0] & 8 ? 8 : 0);
    assert.ok(
      Math.abs(8 * (payload.length - overhead) - info) < 11,
      "payload vs model information",
    );
  }
  const key = [id, col, row].join("/");
  assert.deepEqual(
    { events: seen.size, sha256: digest(bytes) },
    traces.get(key),
    "NumPy trace mismatch for " + key,
  );
  assert.ok(traces.delete(key));
  total += seen.size;
}

for (const [id, s] of Object.entries(manifest)) {
  const data = read("web/samples/" + id + ".swp");
  const run = codec.load(new Uint8Array(data), { sample: true });
  assert.equal(run.crc >>> 0, run.crc);
  assert.equal(run.model, 0x78770928);
  assert.deepEqual(
    [run.kind, run.width, run.height, run.prefix, run.suffix, run.compared],
    [1, 64, 64, 748, 0, true],
  );
  equal(run.packed, data);
  assert.equal(digest(run.packed), s.packed_sha256);
  assert.equal(digest(run.plain), s.original_sha256);
  assert.equal(run.packed.length, s.bytes);
  inspect(id, 64, 64, 0, 0, data.subarray(792));
  console.log(s.name, s.bytes);
  const damaged = new Uint8Array(data);
  damaged[damaged.length - 1] ^= 1;
  checkCode(() => codec.load(damaged), 4);
  checkCode(() => codec.trace(0, 0), 6);
  equal(codec.load(run.plain).packed, data);
  checkCode(() => codec.trace(1, 0), 6);
}

const fixtures = fs
  .readdirSync(path.join(root, "tests/vectors"))
  .filter((k) => k.endsWith(".swp"));
assert.equal(fixtures.length, 8);
for (const filename of fixtures) {
  const expected = read("tests/vectors/" + filename);
  const run = codec.load(expected);
  assert.equal(run.kind, 2);
  assert.equal(run.compared, false);
  const { width: w, height: h } = run;
  const count = Math.ceil(w / 64) * Math.ceil(h / 64);
  const base = 32 + 12 * count;
  let start = 0;
  for (let i = 0; i < count; i++) {
    const end = expected.readUInt32LE(28 + 12 * i);
    inspect(
      path.basename(filename, ".swp"),
      w,
      h,
      i % Math.ceil(w / 64),
      Math.floor(i / Math.ceil(w / 64)),
      expected.subarray(base + start, base + end),
    );
    start = end;
  }
  const again = codec.load(run.plain, { w, h });
  equal(again.packed, expected);
  assert.equal(again.compared, true);
}
assert.equal(traces.size, 0);
checkCode(() => codec.load(new Uint8Array(0)), 1);
checkCode(() => codec.load(new Uint8Array(9 << 20)), 1);
checkCode(() => codec.load(new Uint8Array(4)), 2);
checkCode(() => codec.load(new Uint8Array(8), { w: 2, h: 1 }), 8);
checkCode(() => codec.load(new Uint8Array(4), { w: 4294967297, h: 1 }), 7);
checkCode(() => codec.load(new Uint8Array(4), { w: 4096, h: 4096 }), 1);
checkCode(() => codec.trace(-1, 0), 6);
console.log(
  "Verified",
  fixtures.length,
  "synthetic files and",
  total,
  "individual model events.",
);
