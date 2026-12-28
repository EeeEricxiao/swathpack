// Shared by the browser worker and the cross-runtime conformance test.
// All pointers are offsets into this module's own linear memory. Every
// output is copied before any subsequent call can change its lifetime.
"use strict";
async function createCodec(bytes) {
  const { instance } = await WebAssembly.instantiate(bytes, {});
  const api = instance.exports;
  function guard(code) {
    if (code) throw Object.assign(new Error("SwathPack " + code), { code });
  }
  const get = (slot) => api.sw_meta(slot) >>> 0;
  function copy(slot, size = slot) {
    const length = get(size),
      pos = api.sw_data(slot) >>> 0;
    guard(!pos || !length ? 4 : 0);
    return new Uint8Array(api.memory.buffer, pos, length).slice();
  }
  function run(src, width, height, profile) {
    const ptr = api.sw_input(src.byteLength) >>> 0;
    if (!ptr) guard(1);
    new Uint8Array(api.memory.buffer, ptr, src.byteLength).set(src);
    guard(api.sw_process_profile(width, height, profile));
    const [w, h, prefix, suffix, kind, compared, crc, model] = [
      3, 4, 5, 6, 7, 8, 9, 10,
    ].map(get);
    return {
      width: w,
      height: h,
      prefix,
      suffix,
      kind,
      compared: Boolean(compared),
      crc,
      model,
      profile: get(11),
      eurosatBytes: get(12),
      gridBytes: get(13),
      packed: copy(0),
      plain: copy(1),
    };
  }
  function equal(a, b) {
    if (a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
    return true;
  }
  return {
    load(input, { w = 0, h = 0, sample = false, profile = 0 } = {}) {
      if (![0, 1, 2].includes(profile)) guard(9);
      if (![w, h].every((v) => Number.isInteger(v) && v >= 0 && v <= 4096))
        guard(7);
      const bytes = input instanceof Uint8Array ? input : new Uint8Array(input);
      const first = run(bytes, w, h, profile);
      if (!sample) return first;
      // A built-in example has its original compressed bytes available.
      // Re-encode the recovered TIFF and compare in both directions.
      const second = run(first.plain, 0, 0, 0);
      if (!equal(second.packed, bytes) || !equal(second.plain, first.plain))
        guard(5);
      return second;
    },
    crop(x, y, w, h) {
      if (
        ![x, y, w, h].every((v) => Number.isInteger(v) && v >= 0 && v <= 4096)
      )
        guard(11);
      guard(api.sw_window(x, y, w, h));
      return copy(3, 14);
    },
    trace(col, row) {
      if (![col, row].every((v) => Number.isInteger(v) && v >= 0 && v < 64))
        guard(6);
      guard(api.sw_trace(col, row));
      return copy(2);
    },
  };
}

if (typeof module !== "undefined") module.exports = createCodec;
