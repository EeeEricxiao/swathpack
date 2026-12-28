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
  Object.entries({
    ...JSON.parse(read("tests/vectors/trace.json")),
    ...JSON.parse(read("grid/tests/web-trace.json")),
  }),
);
let total = 0;

function inspect(id, w, h, col, row, payload, isGrid = false) {
  const stride = isGrid ? 18 : 12;
  const bytes = codec.trace(col, row);
  const n = Math.min(w - 64 * col, 64) * Math.min(h - 64 * row, 64) * 13;
  assert.equal(bytes.length, n * stride);
  const d = new DataView(bytes.buffer);
  const seen = new Set();
  let info = 0;
  for (let i = 0; i < n; i++) {
    const off = stride * i,
      mass = d.getUint16(off + 6, true);
    if (!mass) {
      assert.ok(bytes.subarray(off, off + stride).every((b) => b === 0));
      continue;
    }
    const shift = d.getUint8(off + 9);
    assert.equal(shift, isGrid ? payload[0] & 15 : 0);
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
    const overhead = isGrid
      ? 39 + 8 * payload[1].toString(2).replaceAll("0", "").length
      : 5 + (payload[0] & 4 ? 8 : 0) + (payload[0] & 8 ? 8 : 0);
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

function crop(run, x, y, w, h) {
  const part = codec.crop(x, y, w, h);
  assert.equal(part.length, w * h * 26);
  for (let i = 0; i < h; i++) {
    const start = run.prefix + ((i + y) * run.width + x) * 26;
    equal(
      part.subarray(i * w * 26, (i + 1) * w * 26),
      run.plain.subarray(start, start + w * 26),
    );
  }
}

function compareProfiles(run) {
  const force = run.profile;
  const lengths = [0, run.eurosatBytes, run.gridBytes];
  assert.equal(run.packed.length, lengths[force]);
  assert.equal(force, run.gridBytes < run.eurosatBytes ? 2 : 1);
  const other = codec.load(run.plain, { profile: 3 - force });
  assert.equal(other.profile, 3 - force);
  assert.equal(other.packed.length, lengths[3 - force]);
  assert.equal(other[other.profile === 2 ? "eurosatBytes" : "gridBytes"], 0);
  equal(other.plain, run.plain);
  crop(other, 3, 2, 60, 54);
  const restored = codec.load(other.packed);
  assert.equal(restored.compared, false);
  assert.equal(restored.gridBytes + restored.eurosatBytes, 0);
  assert.equal(restored.profile, other.profile);
  equal(restored.plain, run.plain);
}

for (const [id, s] of Object.entries(
  JSON.parse(read("web/samples/grid.json")),
)) {
  const data = read("web/samples/" + id + ".swp");
  const run = codec.load(data, { sample: true });
  assert.deepEqual(
    [
      run.kind,
      run.width,
      run.height,
      run.prefix,
      run.suffix,
      run.model,
      run.profile,
    ],
    [1, 256, 256, 196, 0, 0x6d063305, 2],
  );
  equal(run.packed, data);
  assert.equal(digest(data), s.packed_sha256);
  assert.equal(digest(run.plain), s.original_sha256);
  assert.equal(run.packed.length, s.bytes);
  const base = 32 + 12 * 16 + 196;
  let start = base;
  for (let i = 0; i < 16; i++) {
    const end = base + data.readUInt32LE(28 + i * 12);
    inspect(
      id,
      256,
      256,
      i % 4,
      Math.floor(i / 4),
      data.subarray(start, end),
      true,
    );
    start = end;
  }
  assert.equal(start, data.length);
  for (const v of [
    [0, 0, 1, 1],
    [255, 255, 1, 1],
    [36, 33, 32, 32],
    [48, 48, 160, 134],
    [0, 0, 256, 256],
  ])
    crop(run, ...v);
  for (const v of [
    [-1, 0, 1, 1],
    [0, 256, 1, 1],
    [0, 0, 0, 1],
    [10, 0, 247, 1],
    [0, 9, 1, 248],
    [0, 0, 0.5, 1],
    [2 ** 32, 0, 3, 3],
  ])
    checkCode(() => codec.crop(...v), 11);
  compareProfiles(run);
  console.log(id, s.bytes);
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
  crop(run, 0, 0, 64, 64);
  compareProfiles(run);
  console.log(s.name, s.bytes);
  const damaged = new Uint8Array(data);
  damaged[damaged.length - 1] ^= 1;
  checkCode(() => codec.load(damaged), 4);
  checkCode(() => codec.trace(0, 0), 6);
  checkCode(() => codec.crop(0, 0, 1, 1), 11);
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
  const again = codec.load(run.plain, { w, h, profile: 1 });
  equal(again.packed, expected);
  assert.equal(again.compared, true);
  crop(again, 0, 0, w, h);
  const grid = codec.load(run.plain, { w, h, profile: 2 });
  assert.equal(grid.profile, 2);
  equal(grid.plain, run.plain);
  crop(grid, w - 1, h - 1, 1, 1);
  equal(codec.load(grid.packed).plain, run.plain);
  const auto = codec.load(run.plain, { w, h });
  equal(
    auto.packed,
    grid.packed.length < expected.length ? grid.packed : expected,
  );
  assert.equal(auto.profile, grid.packed.length < expected.length ? 2 : 1);
}
assert.equal(traces.size, 0);
checkCode(() => codec.load(new Uint8Array(0)), 1);
checkCode(() => codec.load(new Uint8Array(9 << 20)), 1);
checkCode(() => codec.load(new Uint8Array(4)), 2);
checkCode(() => codec.load(new Uint8Array(8), { w: 2, h: 1 }), 8);
checkCode(() => codec.load(new Uint8Array(4), { w: 4294967297, h: 1 }), 7);
checkCode(() => codec.load(new Uint8Array(4), { w: 4096, h: 4096 }), 1);
checkCode(() => codec.trace(-1, 0), 6);
checkCode(() => codec.load(new Uint8Array(26), { w: 1, h: 1, profile: 3 }), 9);
for (const literal of [0, 255]) {
  const tiny = new Uint8Array(26).fill(literal);
  const run = codec.load(tiny, { w: 1, h: 1, profile: 2 });
  assert.equal(run.packed[44], 0);
  equal(run.plain, tiny);
  crop(run, 0, 0, 1, 1);
}
console.log(
  "Verified",
  fixtures.length,
  "synthetic files and",
  total,
  "individual model events.",
);
