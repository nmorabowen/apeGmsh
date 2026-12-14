// Synthetic Contract 2 minor-3 `.ladruno` AEM files for the MEASUREMENTS rows of
// ADR 0142 D5 / Slice 3 (mirrors scripts/mpmScale.ts): 1k and 10k rigid blocks in
// 2D (extruded quads) and 3D (hex polyhedra) with adjacent interfaces.
//
//   node scripts/aemScale.ts <2d|3d> <blocks> <outputs> <out.ladruno>
//
// The generated file is read back through reader/ladruno.ts before exiting; any
// file the reader refuses is removed and causes a non-zero exit.

import { rmSync } from "node:fs";
import * as h5wasm from "h5wasm/node";
import { createH5, type H5Creatable } from "../src/reader/h5open.ts";
import { openLadruno } from "../src/reader/ladruno.ts";
import type { ResultsH5 } from "../src/reader/results.ts";

const [dimArg, nArg, tArg, outArg] = process.argv.slice(2);
const ndm = dimArg === "3d" ? 3 : dimArg === "2d" ? 2 : 0;
const want = Number(nArg);
const T = Number(tArg);
if ((ndm !== 2 && ndm !== 3) || !Number.isInteger(want) || want < 4 || !Number.isInteger(T) || T < 1 || !outArg) {
  console.error("node scripts/aemScale.ts <2d|3d> <blocks >= 4> <outputs >= 1> <out.ladruno>");
  process.exit(2);
}

await h5wasm.ready;

function gridDims2D(n: number): [number, number] {
  const nx = Math.ceil(Math.sqrt(n));
  const ny = Math.ceil(n / nx);
  return [nx, ny];
}

function gridDims3D(n: number): [number, number, number] {
  const nz = Math.max(1, Math.round(Math.cbrt(n)));
  const rem = Math.ceil(n / nz);
  const ny = Math.max(1, Math.round(Math.sqrt(rem)));
  const nx = Math.ceil(n / (ny * nz));
  return [nx, ny, nz];
}

const t0 = performance.now();
const f = createH5(h5wasm as unknown as H5Creatable<h5wasm.File>, outArg);
try {
  const info = f.create_group("INFO");
  info.create_attribute("GENERATOR", "Ladruno");
  info.create_attribute("FORMAT_VERSION", 1, [], "<i");
  info.create_attribute("FORMAT_MINOR_VERSION", 3, [], "<i");
  info.create_attribute("SPATIAL_DIM", ndm, [], "<i");

  const st = f.create_group("MODEL_STAGE[0]");
  st.create_attribute("KIND", "transient");
  const model = st.create_group("MODEL");
  const mb = model.create_group("AEM_BLOCKS");
  const mi = model.create_group("AEM_INTERFACES");
  const res = st.create_group("RESULTS");
  const rb = res.create_group("ON_AEM_BLOCKS");
  const ri = res.create_group("ON_AEM_INTERFACES");

  const nb = want;
  const ids = new BigInt64Array(nb);
  const centroid0 = new Float64Array(nb * ndm);
  const mass = new Float64Array(nb);
  const inertia = new Float64Array(ndm === 2 ? nb : nb * 3);
  const vPerBlock = ndm === 2 ? 4 : 8;
  const vertexOffsets = new BigInt64Array(nb + 1);
  const localVertices = new Float64Array(nb * vPerBlock * ndm);

  const pairs: number[] = [];
  const geom: number[] = [];

  if (ndm === 2) {
    const [nx, ny] = gridDims2D(nb);
    const dx = 0.5, dy = 0.5, thk = 0.3;
    const thickness = new Float64Array(nb);
    const cellToBlock = new Int32Array(nx * ny).fill(-1);
    const sq = [-dx / 2, -dy / 2, dx / 2, -dy / 2, dx / 2, dy / 2, -dx / 2, dy / 2];
    for (let e = 0; e < nb; e++) {
      const ix = Math.floor(e / ny);
      const iy = e % ny;
      cellToBlock[ix * ny + iy] = e;
      ids[e] = BigInt(e + 1);
      centroid0[e * 2] = ix * dx;
      centroid0[e * 2 + 1] = iy * dy;
      const m = 2400 * dx * dy * thk;
      mass[e] = m;
      inertia[e] = (m * (dx * dx + dy * dy)) / 12;
      thickness[e] = thk;
      vertexOffsets[e] = BigInt(e * 4);
      localVertices.set(sq, e * 8);
    }
    vertexOffsets[nb] = BigInt(nb * 4);
    for (let ix = 0; ix < nx; ix++) {
      for (let iy = 0; iy < ny; iy++) {
        const bi = cellToBlock[ix * ny + iy]!;
        if (bi < 0) continue;
        if (ix + 1 < nx) {
          const bj = cellToBlock[(ix + 1) * ny + iy]!;
          if (bj >= 0) {
            pairs.push(bi, bj);
            const x = (ix + 0.5) * dx, y = iy * dy;
            geom.push(x, y - dy / 2, x, y + dy / 2);
          }
        }
        if (iy + 1 < ny) {
          const bj = cellToBlock[ix * ny + (iy + 1)]!;
          if (bj >= 0) {
            pairs.push(bi, bj);
            const x = ix * dx, y = (iy + 0.5) * dy;
            geom.push(x - dx / 2, y, x + dx / 2, y);
          }
        }
      }
    }
    mb.create_dataset({ name: "THICKNESS", data: thickness, shape: [nb], dtype: "<d" });
  } else {
    const [nx, ny, nz] = gridDims3D(nb);
    const dx = 0.5, dy = 0.5, dz = 0.5;
    const hx = dx / 2, hy = dy / 2, hz = dz / 2;
    const cellToBlock = new Int32Array(nx * ny * nz).fill(-1);
    const cell = (ix: number, iy: number, iz: number) => (ix * ny + iy) * nz + iz;
    const cube = [
      -hx, -hy, -hz, hx, -hy, -hz, hx, hy, -hz, -hx, hy, -hz,
      -hx, -hy, hz, hx, -hy, hz, hx, hy, hz, -hx, hy, hz,
    ];
    for (let e = 0; e < nb; e++) {
      const ix = Math.floor(e / (ny * nz));
      const rem = e - ix * ny * nz;
      const iy = Math.floor(rem / nz);
      const iz = rem % nz;
      cellToBlock[cell(ix, iy, iz)] = e;
      ids[e] = BigInt(e + 1);
      centroid0[e * 3] = ix * dx;
      centroid0[e * 3 + 1] = iy * dy;
      centroid0[e * 3 + 2] = iz * dz;
      const m = 2400 * dx * dy * dz;
      mass[e] = m;
      inertia[e * 3] = (m * (dy * dy + dz * dz)) / 12;
      inertia[e * 3 + 1] = (m * (dx * dx + dz * dz)) / 12;
      inertia[e * 3 + 2] = (m * (dx * dx + dy * dy)) / 12;
      vertexOffsets[e] = BigInt(e * 8);
      localVertices.set(cube, e * 24);
    }
    vertexOffsets[nb] = BigInt(nb * 8);
    for (let ix = 0; ix < nx; ix++) {
      for (let iy = 0; iy < ny; iy++) {
        for (let iz = 0; iz < nz; iz++) {
          const bi = cellToBlock[cell(ix, iy, iz)]!;
          if (bi < 0) continue;
          const x0 = ix * dx, y0 = iy * dy, z0 = iz * dz;
          if (ix + 1 < nx) {
            const bj = cellToBlock[cell(ix + 1, iy, iz)]!;
            if (bj >= 0) {
              pairs.push(bi, bj);
              const xf = x0 + hx;
              geom.push(xf, y0 - hy, z0 - hz, xf, y0 + hy, z0 - hz, xf, y0 + hy, z0 + hz, xf, y0 - hy, z0 + hz);
            }
          }
          if (iy + 1 < ny) {
            const bj = cellToBlock[cell(ix, iy + 1, iz)]!;
            if (bj >= 0) {
              pairs.push(bi, bj);
              const yf = y0 + hy;
              geom.push(x0 - hx, yf, z0 - hz, x0 + hx, yf, z0 - hz, x0 + hx, yf, z0 + hz, x0 - hx, yf, z0 + hz);
            }
          }
          if (iz + 1 < nz) {
            const bj = cellToBlock[cell(ix, iy, iz + 1)]!;
            if (bj >= 0) {
              pairs.push(bi, bj);
              const zf = z0 + hz;
              geom.push(x0 - hx, y0 - hy, zf, x0 + hx, y0 - hy, zf, x0 + hx, y0 + hy, zf, x0 - hx, y0 + hy, zf);
            }
          }
        }
      }
    }
  }

  mb.create_dataset({ name: "ID", data: ids, shape: [nb], dtype: "<q" });
  mb.create_dataset({ name: "CENTROID0", data: centroid0, shape: [nb, ndm], dtype: "<d" });
  mb.create_dataset({ name: "MASS", data: mass, shape: [nb], dtype: "<d" });
  mb.create_dataset({ name: "INERTIA", data: inertia, shape: ndm === 2 ? [nb] : [nb, 3], dtype: "<d" });
  mb.create_dataset({ name: "VERTEX_OFFSETS", data: vertexOffsets, shape: [nb + 1], dtype: "<q" });
  mb.create_dataset({ name: "LOCAL_VERTICES", data: localVertices, shape: [nb * vPerBlock, ndm], dtype: "<d" });

  const ni = pairs.length / 2;
  const ifcIds = BigInt64Array.from({ length: ni }, (_, i) => BigInt(i + 1));
  const blockPairs = BigInt64Array.from(pairs, (x) => BigInt(x));
  const numSprings = new Int32Array(ni).fill(ndm === 2 ? 5 : 9);
  mi.create_dataset({ name: "ID", data: ifcIds, shape: [ni], dtype: "<q" });
  mi.create_dataset({ name: "BLOCK_PAIRS", data: blockPairs, shape: [ni, 2], dtype: "<q" });
  mi.create_dataset({ name: "NUM_SPRINGS", data: numSprings, shape: [ni], dtype: "<i" });
  if (ndm === 2) {
    mi.create_dataset({ name: "FACE_SEGMENTS", data: Float64Array.from(geom), shape: [ni, 4], dtype: "<d" });
  } else {
    mi.create_dataset({ name: "FACE_QUADS", data: Float64Array.from(geom), shape: [ni, 12], dtype: "<d" });
  }

  const ndof = ndm === 2 ? 3 : 6;
  const steps = Int32Array.from({ length: T }, (_, k) => k);
  const times = Float64Array.from({ length: T }, (_, k) => (T > 1 ? (1.5 * k) / (T - 1) : 0));
  const disp = new Float64Array(T * nb * ndof);
  const vel = new Float64Array(T * nb * ndof);
  const energy = new Float64Array(T * 4);
  const activeContacts = new Int32Array(T);
  const damage = new Float64Array(T * ni);
  const separated = new Uint8Array(T * ni);

  let maxH = 1e-9;
  for (let e = 0; e < nb; e++) maxH = Math.max(maxH, centroid0[e * ndm + (ndm - 1)]!);

  for (let k = 0; k < T; k++) {
    const tf = T > 1 ? k / (T - 1) : 1;
    energy[k * 4] = tf * 100;
    energy[k * 4 + 1] = tf * 40;
    energy[k * 4 + 2] = -tf * 140;
    for (let e = 0; e < nb; e++) {
      const hf = centroid0[e * ndm + (ndm - 1)]! / maxH;
      const off = (k * nb + e) * ndof;
      if (ndm === 2) {
        disp[off] = 0.25 * tf * hf;
        disp[off + 1] = -0.35 * tf * tf * hf;
        disp[off + 2] = 0.3 * tf * (hf - 0.5);
        vel[off] = 0.16 * hf;
        vel[off + 1] = -0.45 * tf * hf;
        vel[off + 2] = 0.2 * (hf - 0.5);
      } else {
        disp[off] = 0.2 * tf * hf;
        disp[off + 1] = 0.1 * tf * (hf - 0.5);
        disp[off + 2] = -0.3 * tf * tf * hf;
        disp[off + 3] = 0.25 * tf * hf;
        disp[off + 4] = -0.18 * tf * hf;
        disp[off + 5] = 0.12 * tf * (hf - 0.5);
        vel[off] = 0.13 * hf;
        vel[off + 2] = -0.4 * tf * hf;
        vel[off + 3] = 0.16 * hf;
      }
    }
    for (let m = 0; m < ni; m++) {
      const bi = pairs[m * 2]!;
      const hf = centroid0[bi * ndm + (ndm - 1)]! / maxH;
      const d = Math.max(0, Math.min(1, 1.3 * tf * hf));
      damage[k * ni + m] = d;
      separated[k * ni + m] = d >= 0.999 ? 1 : 0;
    }
  }

  rb.create_dataset({ name: "STEP", data: steps, shape: [T], dtype: "<i" });
  rb.create_dataset({ name: "TIME", data: times, shape: [T], dtype: "<d" });
  rb.create_dataset({ name: "DISPLACEMENT", data: disp, shape: [T, nb, ndof], chunks: [1, nb, ndof], dtype: "<d" });
  rb.create_dataset({ name: "VELOCITY", data: vel, shape: [T, nb, ndof], chunks: [1, nb, ndof], dtype: "<d" });
  rb.create_dataset({ name: "ENERGY", data: energy, shape: [T, 4], dtype: "<d" });
  rb.create_dataset({ name: "ACTIVE_CONTACTS", data: activeContacts, shape: [T], dtype: "<i" });

  ri.create_dataset({ name: "STEP", data: steps, shape: [T], dtype: "<i" });
  ri.create_dataset({ name: "TIME", data: times, shape: [T], dtype: "<d" });
  ri.create_dataset({ name: "DAMAGE", data: damage, shape: [T, ni], chunks: [1, ni], dtype: "<d" });
  ri.create_dataset({ name: "SEPARATED", data: separated, shape: [T, ni], chunks: [1, ni], dtype: "<B" });
} catch (err) {
  f.close();
  rmSync(outArg, { force: true });
  throw err;
}
f.close();

// Verify read-back through reader/ladruno.ts before exiting.
const check = openLadruno(h5wasm as unknown as ResultsH5, outArg);
try {
  if (!check.aem || check.aem.stages.length !== 1 || check.aem.refused.length !== 0) {
    throw new Error(`aemScale: reader refused generated file (${JSON.stringify(check.aem?.refused)})`);
  }
  const st = check.aem.stages[0]!;
  check.aem.readModel(st.stageId);
  check.aem.readOutput(st.stageId, st.nOutputs - 1);
  console.log(`wrote ${outArg}: ${st.ndm}D, ${st.numBlocks} blocks, ${st.numInterfaces} interfaces, ${st.nOutputs} outputs in ${(performance.now() - t0).toFixed(0)} ms`);
} finally {
  check.close();
}
