// The real loader process (src/main/loader/process.ts) that also holds one read handle open on
// `--hold=<path>`, as a loader would whose reader kept the file open
// (test/main/userLoader.test.ts). It opens the handle through reader/h5open.ts, the same module
// instance the loader's readers and its `release` op use, before it serves any request: the
// loader's listener is registered first, but each request waits for h5wasm, which this awaited first.
//
//   fork("test/main/holdingLoader.ts", ["--hold=<path>"], { serialization: "advanced" })

import * as h5wasm from "h5wasm/node";
import "../../src/main/loader/process.ts";
import { openH5, type H5Openable } from "../../src/reader/h5open.ts";

const hold = process.argv.find((a) => a.startsWith("--hold="))?.slice("--hold=".length);
if (!hold) throw new Error("holdingLoader needs --hold=<path>");
await h5wasm.ready;
const f = openH5(h5wasm as unknown as H5Openable<{ file_id: bigint | number }>, hold);
if (Number(f.file_id) < 0) throw new Error(`holdingLoader could not open ${hold}`);
