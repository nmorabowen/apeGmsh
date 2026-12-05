// The /provenance zone as read (architecture/h5-schema.md, "/provenance") and
// the go-to-source lookup over it: pure, no HDF5. reader/provenance.ts reads the
// zone into a `ProvenanceZone` and re-exports every name here; the state looks a
// declaration's source up (VR3-e, #3190) and names the origin column's first
// version (VR3-f, #3191) through this file, so it imports no value from the
// reader.
//
// Browser-safe: no Node import.

/** The first version whose `records` carry `origin` (= Python's `PROVENANCE_ORIGIN_FROM`, 1.1.0). */
export const PROVENANCE_ORIGIN_FROM = { major: 1, minor: 1, patch: 0 } as const;

/** `user`: a declaration the user made; `synthesised`: an object apeGmsh made inside a verb the user called. */
export type Origin = "user" | "synthesised";

export interface ProvenanceZone {
  version: string;
  /** `@base_dir`: the directory relative `files/path` entries are under. */
  baseDir: string;
  files: { path: string[]; sha256: string[]; kind: ("script" | "module")[] };
  sites: { file: Int32Array; line: Int32Array; function: string[] };
  records: { path: string[]; site: Int32Array; script: Int32Array; seq: Int32Array; origin: Origin[] };
  /** the file carries `records/origin`; false only below 1.1.0, where every origin reads as `user` */
  originColumn: boolean;
  /**
   * Per `files` row: whether its absolute path is a file on disk, which only
   * main can tell (`main/zones.ts` fills it); `null` here, where it is unknown.
   * It matters for a row with no digest: its source opens only when present.
   */
  present: (boolean | null)[];
  warnings: string[];
}

/**
 * A pseudo-file source, `<string>`, `<stdin>`, `<ipython-input-…>`: no file on
 * disk, so no digest and no `@base_dir` join. The leading `<` is the writer's
 * own test (`_file_row`, `_absolute`).
 */
export const isPseudoFile = (p: string): boolean => p.startsWith("<");

/** One source location, ready for `goToSource(file, line)`. */
export interface SourceSite {
  /** Absolute path (POSIX separators; Windows accepts them), or a pseudo-file's `<...>` name. */
  file: string;
  line: number;
  function: string;
  /** The file's sha256 when it was captured: compare to detect an edit; "" when the writer had none to take. */
  sha256: string;
  kind: "script" | "module";
  /**
   * The source can be opened: the file has a digest, or main found its path on
   * disk. False for a pseudo-file, and for a path with no digest that is
   * missing or not yet checked: its go-to-source says "source not recorded".
   */
  recorded: boolean;
}

export type SourceOf =
  | { ok: true; site: SourceSite | null; script: SourceSite | null; seq: number; origin: Origin }
  | { ok: false; reason: string };

const isAbsolutePosix = (p: string) => p.startsWith("/") || /^[A-Za-z]:\//.test(p);

/** The path of `files` row `fi` as go-to-source opens it: absolute, or a pseudo-file's `<...>` name. */
export function filePath(zone: Pick<ProvenanceZone, "baseDir" | "files">, fi: number): string {
  const rel = zone.files.path[fi]!;
  return isAbsolutePosix(rel) || isPseudoFile(rel) ? rel : `${zone.baseDir.replace(/\/+$/, "")}/${rel}`;
}

/** Whether `files` row `fi` can be opened (see SourceSite.recorded). */
export function isRecorded(zone: Pick<ProvenanceZone, "files" | "present">, fi: number): boolean {
  if (isPseudoFile(zone.files.path[fi]!)) return false;
  return zone.files.sha256[fi] !== "" || zone.present[fi] === true;
}

/**
 * Where the declaration at `declPath` (`<zone>/<family>/<name|#k>`) was
 * made: its `site` (the first frame outside apeGmsh) and its `script` line
 * (the outermost `__main__` frame); either is null when the record has -1.
 * A synthesised object's site is the user's call of the verb that made it.
 */
export function sourceOf(zone: ProvenanceZone, declPath: string): SourceOf {
  const i = zone.records.path.indexOf(declPath);
  if (i < 0) return { ok: false, reason: `no provenance record for ${declPath}` };
  return sourceOfRow(zone, i);
}

/** `sourceOf` for `records` row `i`: a loop over the records has the row, and a search per record is quadratic (#2837). */
export function sourceOfRow(zone: ProvenanceZone, i: number): SourceOf {
  const at = (row: number): SourceSite | null => {
    if (row === -1) return null;
    const fi = zone.sites.file[row]!;
    return {
      file: filePath(zone, fi),
      line: zone.sites.line[row]!,
      function: zone.sites.function[row]!,
      sha256: zone.files.sha256[fi]!,
      kind: zone.files.kind[fi]!,
      recorded: isRecorded(zone, fi),
    };
  };
  const site = at(zone.records.site[i]!);
  const script = at(zone.records.script[i]!);
  if (site === null && script === null) return { ok: false, reason: `${zone.records.path[i]!} has no source frame` };
  return { ok: true, site, script, seq: zone.records.seq[i]!, origin: zone.records.origin[i]! };
}
