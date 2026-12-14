// Loads main.ts in plain Node, with `electron` resolved to ./electronStub.ts, opens
// `--file=<dir>/plate.h5` as a double-click does, and drives a combination save
// through `combinations:save` with `.user.h5` reads posted inside the save window
// (test/main/userLoader.test.ts, VR3-c #3188, review finding 2).
// It runs in a child process, because main.ts watches the set it opens and keeps
// the process alive; it prints one JSON line and exits.
//
//   node test/main/saveReadDriver.ts --file=<dir>/plate.h5 [--rounds=<n>]

import { registerHooks } from "node:module";
import { dirname, join } from "node:path";
import { pathToFileURL } from "node:url";

const STUB = new URL("./electronStub.ts", import.meta.url).href;
registerHooks({
  resolve: (specifier, context, next) => (specifier === "electron" ? { url: STUB, shortCircuit: true } : next(specifier, context)),
});

const model = process.argv.find((a) => a.startsWith("--file="))?.slice("--file=".length);
if (!model) throw new Error("saveReadDriver needs --file=<dir>/plate.h5");
const rounds = Number(process.argv.find((a) => a.startsWith("--rounds="))?.slice("--rounds=".length) ?? "3");

const { handlers } = (await import(STUB)) as typeof import("./electronStub.ts");
await import(pathToFileURL(join(import.meta.dirname, "..", "..", "src", "main", "main.ts")).href);

const user = join(dirname(model), "plate.user.h5");
const door = (channel: string) => {
  const h = handlers.get(channel);
  if (!h) throw new Error(`main.ts registered no ${channel}`);
  return h;
};
type Read = { ok: boolean; error?: string; token?: string; user?: { revision: number; combinations: { ok: boolean; value?: { rows: { name: string }[] } } } };
const read = async () => {
  const r = (await door("user:read")({}, { path: user, model, results: null })) as Read;
  return { ok: r.ok, error: r.error, token: r.token, revision: r.user?.revision ?? null, names: r.user?.combinations.ok ? r.user.combinations.value!.rows.map((x) => x.name) : null };
};
const ROW = { rule: "srss", envelope: "", fraction: null, damping: null, terms: [1, 2].map((k) => ({ kind: "spectrum", source: "Ex (synthetic)", step: -1, mode: k, factor: 1 })) };

const out: { before: Awaited<ReturnType<typeof read>>; rounds: unknown[] } = { before: await read(), rounds: [] };
let token = out.before.token;
for (let i = 0; i < rounds; i++) {
  const name = `saved in round ${i}`;
  let saving = true;
  const save = (door("combinations:save")({}, { op: "add", row: { ...ROW, name }, expect: token }) as Promise<{ ok: boolean; reason?: string; detail?: string; revision?: number }>)
    .then((s) => ({ ok: s.ok, reason: s.reason, detail: s.detail, revision: s.revision }))
    .finally(() => {
      saving = false;
    });
  // Reads the renderer could post while the save is in flight: at once, and on the next turn of the loop.
  const during: { posted: boolean; read: ReturnType<typeof read> }[] = [{ posted: saving, read: read() }];
  await new Promise<void>((res) =>
    setTimeout(() => {
      during.push({ posted: saving, read: read() });
      res();
    }, 0),
  );
  const saved = await save;
  const reads = [];
  for (const d of during) reads.push({ postedWhileSaving: d.posted, ...(await d.read) });
  const after = await read();
  token = after.token;
  out.rounds.push({ name, saved, reads, after });
}
process.stdout.write(`SAVE_READ ${JSON.stringify(out)}\n`);
process.exit(0);
