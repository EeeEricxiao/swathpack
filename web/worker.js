"use strict";

let codec;
self.onmessage = async ({ data }) => {
  const { id, op } = data;
  try {
    if (op === "init") {
      codec = await createCodec(data.module);
      self.postMessage({ id, op });
    } else if (op === "load") {
      const run = codec.load(data.bytes, data.options);
      self.postMessage({ id, op, run }, [run.plain.buffer, run.packed.buffer]);
    } else if (op === "crop") {
      const { x, y, w, h } = data;
      const bytes = codec.crop(x, y, w, h);
      self.postMessage({ id, op, bytes }, [bytes.buffer]);
    } else if (op === "trace") {
      const codes = codec.trace(data.col, data.row);
      self.postMessage({ id, op, codes }, [codes.buffer]);
    } else {
      throw new Error("unknown worker action");
    }
  } catch (error) {
    self.postMessage({
      id,
      op,
      error: Number.isInteger(error.code) ? error.code : 10,
    });
  }
};
