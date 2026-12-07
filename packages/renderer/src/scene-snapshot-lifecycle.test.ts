/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

/**
 * A finished scene out of one Scene and into another: driven through the real
 * queue, finalize, adoption and hydration, on a stub device that records what
 * reaches the GPU.
 */

import { beforeEach, describe, it } from 'node:test';
import assert from 'node:assert';
import type { MeshData } from '@ifc-lite/geometry';
import { Scene } from './scene.js';
import type { RenderPipeline } from './pipeline.js';
import { decodeSceneSnapshot, encodeSceneSnapshot, type SceneSnapshot } from './scene-snapshot.js';
import { reorderSnapshotPieces } from './scene-snapshot-batches.js';
import { PartialBatchRequests } from './partial-batch-requests.js';
import { XRayAlpha } from './xray-alpha.js';
import { classifyBatch } from './batch-visibility.js';
import { batchEntityIdAnchor, resolveLaneEntityId } from './entity-color-table.js';
import { POOL_STATE_USER_HIDDEN } from './gpu-instance-cull.js';

const hostGlobals = globalThis as Record<string, unknown>;
hostGlobals.GPUBufferUsage = { MAP_READ: 1, VERTEX: 32, INDEX: 16, UNIFORM: 64, COPY_DST: 8, COPY_SRC: 4, STORAGE: 128, INDIRECT: 256 };
hostGlobals.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };

const RED: [number, number, number, number] = [1, 0, 0, 1];
const BLUE: [number, number, number, number] = [0, 0, 1, 1];

function triangle(expressId: number, x: number, color = RED): MeshData {
  return {
    expressId, modelIndex: 0, color,
    positions: new Float32Array([x, 0, 0, x + 1, 0, 0, x, 1, 0]),
    normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]),
    indices: new Uint32Array([0, 1, 2]),
  } as MeshData;
}

const model = () => [triangle(1, 0), triangle(2, 2, BLUE), triangle(3, 4)];

let written: { bytes: number[]; usage: number; buffer: object }[];
/** What each buffer holds, whether written or copied into (the fragments' writes predate `written`'s reset). */
const contents = new WeakMap<object, number[]>();
function store(buffer: object, offset: number, bytes: ArrayLike<number>): void {
  const held = contents.get(buffer) ?? [];
  for (let i = 0; i < bytes.length; i++) held[offset + i] = bytes[i];
  contents.set(buffer, held);
}
let destroyed: number;
let failCreateAfter: number;

function stubDevice(): GPUDevice {
  return {
    limits: { maxBufferSize: 1 << 28 },
    createBuffer: ({ size, usage }: { size: number; usage: number }) => {
      if (failCreateAfter-- === 0) throw new Error('out of memory');
      return { size, usage, destroyed: false, destroy() { destroyed++; this.destroyed = true; } };
    },
    createBindGroupLayout: () => ({}),
    createPipelineLayout: () => ({}),
    createShaderModule: () => ({}),
    createComputePipeline: () => ({}),
    pushErrorScope() {},
    popErrorScope: async () => null,
    createBindGroup: () => ({}),
    // Finalize assembles a streamed bucket's batch from its fragments on the GPU.
    createCommandEncoder: () => ({
      copyBufferToBuffer: (from: object, fromOffset: number, to: object, toOffset: number, size: number) => {
        store(to, toOffset, (contents.get(from) ?? []).slice(fromOffset, fromOffset + size));
      },
      finish: () => ({}),
    }),
    queue: {
      submit() {},
      writeBuffer: (buffer: { usage: number }, offset: number, data: ArrayBuffer | ArrayBufferView, dataOffset = 0, size?: number) => {
        const view = data instanceof ArrayBuffer ? new Uint8Array(data) : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
        const bytes = [...view.subarray(dataOffset, size === undefined ? undefined : dataOffset + size)];
        written.push({ bytes, usage: buffer.usage, buffer });
        store(buffer, offset, bytes);
      },
    },
  } as unknown as GPUDevice;
}

const pipeline = { getUniformBufferSize: () => 256, getBindGroupLayout: () => ({}) } as unknown as RenderPipeline;

let lastFinalized: Scene;

/** What each batch's vertex and index buffers hold, by bucket key: written, or assembled by GPU copies. */
function uploadedByBatch(scene: Scene): Record<string, string[]> {
  const bytes = (buffer: GPUBuffer) => contents.get(buffer)?.join();
  return Object.fromEntries(scene.getBatchedMeshes().map((b) => [b.colorKey, [bytes(b.vertexBuffer)!, bytes(b.indexBuffer)!]]));
}

let lastSources: readonly MeshData[] = [];

async function captureScene(meshes: MeshData[], device: GPUDevice): Promise<SceneSnapshot | null> {
  const scene = lastFinalized = new Scene();
  scene.setQuantizedBatches(true);
  let captured: SceneSnapshot | null = null;
  scene.captureNextFinalize((snapshot, sources) => { captured = snapshot; lastSources = sources; });
  scene.clearFlatGeometry(); // the load's own reshape, before its first piece
  scene.queueMeshes(meshes);
  scene.flushPending(device, pipeline, 1000);
  written = []; // from here on, only what finalize itself uploads
  await scene.finalizeStreamingAsync(device, pipeline);
  return captured;
}

function freshScene(): Scene {
  const scene = new Scene();
  scene.setQuantizedBatches(true);
  return scene;
}

const roundTrip = async (snapshot: SceneSnapshot) => decodeSceneSnapshot(await encodeSceneSnapshot(snapshot).arrayBuffer())!;

describe('finished-scene snapshot', () => {
  beforeEach(() => { written = []; destroyed = 0; failCreateAfter = -1; });

  it('uploads exactly the bytes finalize uploaded, once, with no merge', async () => {
    const device = stubDevice();
    const snapshot = await captureScene(model(), device);
    assert.ok(snapshot);
    assert.strictEqual(snapshot.pieceCount, 3);
    const finalized = uploadedByBatch(lastFinalized);
    assert.deepStrictEqual(Object.keys(finalized).length, snapshot.batches.length);

    written = [];
    const scene = freshScene();
    assert.ok(scene.adoptSceneSnapshot(await roundTrip(snapshot), device, pipeline));
    assert.strictEqual(written.filter((w) => w.usage & (32 | 16)).length, snapshot.batches.length * 2, 'each buffer once');
    assert.deepStrictEqual(uploadedByBatch(scene), finalized, 'each batch draws the bytes finalize gave it');
    assert.deepStrictEqual(scene.getBatchedMeshes().map((b) => b.colorKey).sort(), snapshot.batches.map((b) => b.key).sort());
  });

  // W2: a cold load queues meshes in arrival order; its cache entry stores them in
  // spatial chunks, and a reopen hydrates in that order.
  it('hydrates a reopen that decodes the meshes in another order once the ordinals are moved to it', async () => {
    const device = stubDevice();
    const queued = model();
    const snapshot = (await captureScene(queued, device))!;
    assert.deepStrictEqual(lastSources, queued, 'one source per piece, in queue order');
    const decodedOrder = [2, 0, 1];
    const reopen = () => decodedOrder.map((i) => ({ ...model()[i] }));

    const stale = freshScene();
    assert.strictEqual(stale.hydrateSceneSnapshot(stale.adoptSceneSnapshot(await roundTrip(snapshot), device, pipeline)!, reopen()), false,
      'queue-order ordinals are refused for another decode order');

    const moved = reorderSnapshotPieces(snapshot, lastSources, decodedOrder.map((i) => queued[i]))!;
    assert.ok(moved);
    const scene = freshScene();
    written = [];
    assert.strictEqual(scene.hydrateSceneSnapshot(scene.adoptSceneSnapshot(await roundTrip(moved), device, pipeline)!, reopen()), true);
    assert.strictEqual(scene.getMeshDataPieces(2)?.length, 1);
    assert.strictEqual(reorderSnapshotPieces(snapshot, lastSources, [queued[0], queued[2]]), null, 'a queued mesh the entry lacks');
    assert.ok(reorderSnapshotPieces(snapshot, lastSources, [triangle(9, 9), ...queued]), 'a mesh that was never queued is skipped');
  });

  // W2 follow-up: an armed capture that ends without a snapshot names why.
  it('tells the capture owner why it ended without a snapshot', async () => {
    const device = stubDevice();
    const drops: string[] = [];
    const scene = freshScene();
    const fail = () => assert.fail('no snapshot expected');
    scene.captureNextFinalize(fail, (reason) => drops.push(reason));
    scene.captureNextFinalize(fail, (reason) => drops.push(reason));
    assert.deepStrictEqual(drops, ['replaced'], 'arming again ends the earlier capture');
    scene.clearFlatGeometry();
    assert.deepStrictEqual(drops, ['replaced'], 'the load\'s own clear before its first piece keeps the capture');
    scene.queueMeshes(model());
    scene.clearFlatGeometry();
    assert.deepStrictEqual(drops, ['replaced', 'cleared']);
    scene.captureNextFinalize(fail, (reason) => drops.push(reason));
    scene.finishEphemeralStreaming();
    assert.deepStrictEqual(drops, ['replaced', 'cleared', 'ephemeral']);
    scene.flushPending(device, pipeline, 1000);
  });

  // #9728 review: an optional capture must never fail the finalize whose swap already happened.
  it('finalizes normally when the capture throws, and reports the capture as failed', async () => {
    const device = stubDevice();
    const scene = freshScene();
    const drops: string[] = [];
    scene.captureNextFinalize(() => { throw new RangeError('Array buffer allocation failed'); }, (reason) => drops.push(reason));
    scene.clearFlatGeometry();
    scene.queueMeshes(model());
    scene.flushPending(device, pipeline, 1000);
    await scene.finalizeStreamingAsync(device, pipeline);
    assert.deepStrictEqual(drops, ['failed']);
    const live = scene.getBatchedMeshes();
    assert.ok(live.length > 0, 'the finalized batches are published');
    assert.ok(live.every((b) => !(b.vertexBuffer as unknown as { destroyed: boolean }).destroyed), 'none of them is a destroyed buffer');
    assert.strictEqual(scene.getMeshDataPieces(2)?.length, 1);
  });

  // #9728 review: a capture is frozen at the swap; a later edit must be detectable before it is stored.
  it('tells the capture owner when the flat scene changes after the swap', async () => {
    const device = stubDevice();
    const scene = freshScene();
    let unchanged: (() => boolean) | null = null;
    scene.captureNextFinalize((_snapshot, _sources, sceneUnchanged) => { unchanged = sceneUnchanged; });
    scene.clearFlatGeometry();
    scene.queueMeshes(model());
    scene.flushPending(device, pipeline, 1000);
    await scene.finalizeStreamingAsync(device, pipeline);
    assert.strictEqual(unchanged!(), true, 'nothing changed yet');
    scene.translateMeshesForEntity(2, [1, 0, 0]);
    assert.strictEqual(unchanged!(), false, 'a moved piece leaves its bucket dirty');
    scene.rebuildPendingBatches(device, pipeline);
    assert.strictEqual(unchanged!(), false, 'and its rebuilt batch is not the captured one');
  });

  // #9728 review: a resource retry finalizes the failed attempt's partial geometry while the
  // replacement load arms its capture; that older finalize must not consume (and lose) it.
  it('leaves a capture armed during an older in-flight finalize to the finalize after it', async () => {
    const device = stubDevice();
    const scene = freshScene();
    scene.clearFlatGeometry();
    scene.queueMeshes(model());
    scene.flushPending(device, pipeline, 1000);
    const failedAttempt = scene.finalizeStreamingAsync(device, pipeline, 0); // yields between buckets
    const drops: string[] = [];
    let captured: SceneSnapshot | null = null;
    scene.captureNextFinalize((snapshot) => { captured = snapshot; }, (reason) => drops.push(reason));
    await failedAttempt;
    assert.deepStrictEqual(drops, [], 'the older finalize did not take the new capture');
    assert.strictEqual(captured, null);
    scene.clearFlatGeometry(); // the replacement load's reshape, before its first piece
    scene.queueMeshes(model());
    scene.flushPending(device, pipeline, 1000);
    await scene.finalizeStreamingAsync(device, pipeline);
    assert.ok(captured, 'the replacement load captured its own scene');
    assert.strictEqual((captured as SceneSnapshot).pieceCount, 3);
  });

  it('hydrates pieces into the batches they were merged into, without uploading', async () => {
    const device = stubDevice();
    const snapshot = await captureScene(model(), device);
    const scene = freshScene();
    const adoption = scene.adoptSceneSnapshot(await roundTrip(snapshot!), device, pipeline)!;
    assert.strictEqual(scene.isSceneSnapshotHydrating(), true);
    assert.strictEqual(scene.getMeshDataPieces(1), undefined, 'no pieces before hydration');

    written = [];
    assert.strictEqual(scene.hydrateSceneSnapshot(adoption, model()), true);
    assert.deepStrictEqual(written, []);
    assert.strictEqual(scene.isSceneSnapshotHydrating(), false);
    assert.strictEqual(scene.getMeshDataPieces(2)?.length, 1);
    for (const batch of scene.getBatchedMeshes()) {
      for (const id of batch.expressIds) assert.strictEqual(scene['meshDataBucket'].get(scene.getMeshDataPieces(id)![0])?.batchedMesh, batch);
    }
  });

  it('draws a partly hidden batch whole while hydrating instead of dropping it', async () => {
    const device = stubDevice();
    const snapshot = await captureScene(model(), device);
    const scene = freshScene();
    scene.adoptSceneSnapshot(await roundTrip(snapshot!), device, pipeline);
    const batch = scene.getBatchedMeshes().find((b) => b.expressIds.length === 2)!;
    assert.strictEqual(scene.getOrCreatePartialBatch(batch.colorKey, batch.colorKey, new Set([1]), device, pipeline), batch);
  });

  it('while hydrating, a transparent batch with mixed promotion draws whole, once (#9254)', async () => {
    const GLASS: [number, number, number, number] = [0.6, 0.8, 0.9, 0.4];
    const glassModel = () => [triangle(4, 0, GLASS), triangle(5, 2, GLASS), triangle(6, 4, GLASS)];
    const device = stubDevice();
    const snapshot = await captureScene(glassModel(), device);
    const scene = freshScene();
    scene.adoptSceneSnapshot(await roundTrip(snapshot!), device, pipeline);
    const glass = scene.getBatchedMeshes().find((b) => b.expressIds.includes(4))!;
    const lens = new Map([[4, [1, 0, 0, 1] as [number, number, number, number]], [7, [1, 0, 0, 1] as [number, number, number, number]]]);
    // Each slot the frame requests comes back as the whole batch while there are no pieces,
    // so a promotion split here would draw it through both :promoted and :remaining.
    const drawnIndices = (visible: Set<number> | null, batch = glass): number => {
      const requests = new PartialBatchRequests(lens, new XRayAlpha({}, new Set()), (b) => scene.canPartitionBatch(b));
      let drawn = 0;
      // Not split: drawn whole, a partly hidden batch under the GPU visibility test (#10264 S2).
      if (!requests.pushSplit(batch, true, visible)) drawn += batch.indexCount;
      for (const r of requests.items) drawn += scene.getOrCreatePartialBatch(r.sourceBatchKey, r.colorKey, r.visibleIds, device, pipeline)?.indexCount ?? 0;
      return drawn;
    };
    assert.strictEqual(scene.isSceneSnapshotHydrating(), true);
    assert.strictEqual(drawnIndices(null), 9, 'fully visible: the whole batch, once');
    assert.strictEqual(drawnIndices(new Set([4, 5])), 9, 'under hide: the whole batch, once, its hidden entity discarded on the GPU');

    // A fragment streamed in meanwhile has its own pieces, but every slot is still served
    // the bucket's whole batch: splitting it would draw that batch once per subset.
    scene.appendToBatches([triangle(7, 6, GLASS), triangle(8, 8, GLASS)], device, pipeline, true);
    const fragment = scene.getBatchedMeshes().find((b) => b.expressIds.includes(7))!;
    assert.notStrictEqual(fragment, glass, 'a separate streaming fragment');
    assert.strictEqual(scene.canPartitionBatch(fragment), false);
    assert.strictEqual(drawnIndices(null, fragment), 6, 'the fragment, fully visible: drawn whole, once');
  });

  it('a later append joins the adopted buckets', async () => {
    const device = stubDevice();
    const snapshot = await captureScene(model(), device);
    const scene = freshScene();
    const adoption = scene.adoptSceneSnapshot(await roundTrip(snapshot!), device, pipeline)!;
    scene.hydrateSceneSnapshot(adoption, model());
    scene.appendToBatches([triangle(4, 6)], device, pipeline, false);
    const reds = scene.getBatchedMeshes().find((b) => b.expressIds.includes(4))!;
    assert.deepStrictEqual([...reds.expressIds].sort(), [1, 3, 4]);
    assert.strictEqual(scene.getMeshDataPieces(1)?.length, 1);
  });

  it('refuses meshes that are not the snapshot\'s, and clears what it adopted', async () => {
    const device = stubDevice();
    const snapshot = await captureScene(model(), device);
    for (const wrong of [[triangle(1, 0)], [triangle(9, 0), triangle(2, 2, BLUE), triangle(3, 4)]]) {
      const scene = freshScene();
      const adoption = scene.adoptSceneSnapshot(await roundTrip(snapshot!), device, pipeline)!;
      assert.strictEqual(scene.hydrateSceneSnapshot(adoption, wrong), false);
      assert.deepStrictEqual(scene.getBatchedMeshes(), []);
    }
  });

  it('a clear or a device loss ends the adoption; a newer adoption is not the old load\'s to abandon', async () => {
    const device = stubDevice();
    const snapshot = await captureScene(model(), device);
    const cleared = freshScene();
    const stale = cleared.adoptSceneSnapshot(await roundTrip(snapshot!), device, pipeline)!;
    cleared.clear();
    assert.strictEqual(cleared.hydrateSceneSnapshot(stale, model()), false);

    const newer = cleared.adoptSceneSnapshot(await roundTrip(snapshot!), device, pipeline)!;
    cleared.abandonSceneSnapshot(stale);
    assert.strictEqual(cleared.isSceneSnapshotHydrating(), true);
    assert.ok(cleared.getBatchedMeshes().length > 0);
    cleared.abandonSceneSnapshot(newer);
    assert.deepStrictEqual(cleared.getBatchedMeshes(), []);

    const lost = freshScene();
    const adoption = lost.adoptSceneSnapshot(await roundTrip(snapshot!), device, pipeline)!;
    lost.prepareDeviceRecovery();
    assert.strictEqual(lost.hydrateSceneSnapshot(adoption, model()), false);
  });

  it('a lost or abandoned adoption takes its shards with it; a mismatch keeps them', async () => {
    const device = stubDevice();
    const snapshot = await captureScene(model(), device);
    const removals = (scene: Scene) => {
      const removed: number[] = [];
      scene.removeInstancedTemplatesForModel = (index: number) => { removed.push(index); return 0; };
      return removed;
    };

    const abandoned = freshScene();
    const abandonedShards = removals(abandoned);
    abandoned.abandonSceneSnapshot(abandoned.adoptSceneSnapshot(await roundTrip(snapshot!), device, pipeline)!);
    assert.deepStrictEqual(abandonedShards, [0]);

    const takenOver = freshScene();
    const takenOverShards = removals(takenOver);
    takenOver.adoptSceneSnapshot(await roundTrip(snapshot!), device, pipeline);
    takenOver.clearFlatGeometry(); // a newer load's reshape
    assert.deepStrictEqual(takenOverShards, [0]);

    const mismatched = freshScene();
    const mismatchedShards = removals(mismatched);
    const adoption = mismatched.adoptSceneSnapshot(await roundTrip(snapshot!), device, pipeline)!;
    assert.strictEqual(mismatched.hydrateSceneSnapshot(adoption, [triangle(9, 0)]), false);
    assert.deepStrictEqual(mismatchedShards, []);
  });

  it('leaves the scene untouched when the policy differs or a buffer cannot be created', async () => {
    const device = stubDevice();
    const snapshot = await captureScene(model(), device);
    const offPolicy = new Scene();
    assert.strictEqual(offPolicy.adoptSceneSnapshot(await roundTrip(snapshot!), device, pipeline), null);

    const scene = freshScene();
    failCreateAfter = 3;
    assert.strictEqual(scene.adoptSceneSnapshot(await roundTrip(snapshot!), device, pipeline), null);
    assert.ok(destroyed > 0, 'staged buffers are freed');
    assert.deepStrictEqual(scene.getBatchedMeshes(), []);
    assert.strictEqual(scene.isSceneSnapshotHydrating(), false);
  });

  it('captures nothing from a scene that changed under it', async () => {
    const device = stubDevice();
    const scene = freshScene();
    let captured = false;
    scene.captureNextFinalize(() => { captured = true; });
    scene.queueMeshes(model());
    scene.clearFlatGeometry(); // past the first piece: another load's scene from here on
    scene.queueMeshes([triangle(9, 0)]);
    scene.flushPending(device, pipeline, 1000);
    await scene.finalizeStreamingAsync(device, pipeline);
    assert.strictEqual(captured, false);
  });
});

// #10653: the secondary vertex-lane ids of a colour-merged piece are batch metadata, so a scene
// restored from a snapshot, or one that released its CPU pieces, still classifies by them.
describe('colour-merged lane ids survive finalize, rebuild, snapshot and release (#10653)', () => {
  beforeEach(() => { written = []; destroyed = 0; failCreateAfter = -1; });
  const merged = () => ({ ...triangle(1, 0), entityIds: new Uint32Array([1, 2, 2]) }) as MeshData;
  const holding = (scene: Scene) => scene.getBatchedMeshes().find((b) => b.expressIds.includes(1))!;

  it('keeps laneIds through the real finalize and a snapshot round trip, and classifies by them after release', async () => {
    const device = stubDevice();
    const snapshot = (await captureScene([merged(), triangle(3, 4)], device))!;
    assert.ok(snapshot, 'the merged scene is captured');
    assert.deepStrictEqual(holding(lastFinalized).laneIds, [2], 'finalize records the secondary');
    assert.strictEqual(lastFinalized.canPartitionBatch(holding(lastFinalized)), false);

    const restored = freshScene();
    assert.ok(restored.adoptSceneSnapshot(await roundTrip(snapshot), device, pipeline));
    const batch = holding(restored);
    assert.deepStrictEqual(batch.laneIds, [2], 'the snapshot carries it');
    restored.releaseGeometryData();
    assert.strictEqual(restored.getMeshDataPieces(2), undefined, 'no CPU pieces left to consult');
    assert.notStrictEqual(classifyBatch(batch, new Set([2]), null), 'all');
    assert.notStrictEqual(classifyBatch(batch, new Set([1]), null), 'none');
  });

  it('marks a batch colour-merged when a piece hosts another piece\'s entity (review on #10785)', async () => {
    const device = stubDevice();
    await captureScene([merged(), triangle(2, 2)], device);
    assert.deepStrictEqual(holding(lastFinalized).laneIds, [2], 'entity 2 also lives in piece 1');
  });

  it('keeps laneIds when an edit rebuilds the batch through createSceneBatch', async () => {
    const device = stubDevice();
    await captureScene([merged(), triangle(3, 1)], device);
    const scene = lastFinalized;
    const before = holding(scene);
    assert.ok(scene.removeMeshesForEntity(3), 'the edit dirties the shared bucket');
    scene.rebuildPendingBatches(device, pipeline);
    const after = holding(scene);
    assert.notStrictEqual(after, before, 'rebuilt');
    assert.deepStrictEqual(after.laneIds, [2]);
  });

  it('adopts an f32 snapshot onto a quantized scene while rejecting a quantized snapshot on an f32 scene', async () => {
    const device = stubDevice();
    const f32Scene = new Scene();
    f32Scene.setQuantizedBatches(false);
    let f32Snap: SceneSnapshot | null = null;
    f32Scene.captureNextFinalize((s) => { f32Snap = s; });
    f32Scene.clearFlatGeometry();
    f32Scene.queueMeshes(model());
    f32Scene.flushPending(device, pipeline, 1000);
    await f32Scene.finalizeStreamingAsync(device, pipeline);
    assert.ok(f32Snap);

    const qTarget = freshScene();
    assert.ok(qTarget.adoptSceneSnapshot(await roundTrip(f32Snap), device, pipeline), 'f32 snapshot adopts on quantized scene');

    const qSnap = (await captureScene(model(), device))!;
    const fTarget = new Scene();
    fTarget.setQuantizedBatches(false);
    assert.strictEqual(fTarget.adoptSceneSnapshot(await roundTrip(qSnap), device, pipeline), null, 'quantized snapshot refused on f32 scene');
  });

  it('commits a direct GPU snapshot that survives federated rebuilds, toggles visibility, and clears cleanly', async () => {
    const device = stubDevice();
    const snap = (await captureScene(model(), device))!;
    const target = freshScene();
    const adoption = target.adoptSceneSnapshot(await roundTrip(snap), device, pipeline);
    assert.ok(adoption);
    assert.strictEqual(target.isSceneSnapshotHydrating(), true);
    assert.strictEqual(target.commitDirectSnapshot(adoption, 0), true);
    assert.strictEqual(target.isSceneSnapshotHydrating(), false);
    assert.strictEqual(target.hasDirectSnapshot(), true);
    const initialCount = target.getBatchedMeshes().length;
    assert.ok(initialCount > 0);

    // Hide & unhide without destroying GPU batches
    assert.strictEqual(target.setDirectSnapshotHidden(true), true);
    assert.strictEqual(target.getBatchedMeshes().length, 0);
    assert.strictEqual(target.setDirectSnapshotHidden(false), true);
    assert.strictEqual(target.getBatchedMeshes().length, initialCount);

    // Federated rebuild keeps model 0 direct snapshot when model 0 stays present,
    // and subsequent in-place batchedMeshes pushes remain visible through getBatchedMeshes().
    target.clearFlatGeometryForRebuild([], new Set([0, 1]));
    assert.strictEqual(target.hasDirectSnapshot(), true);
    assert.strictEqual(target.getBatchedMeshes().length, initialCount);
    target.queueMeshes([{ ...model()[0], expressId: 901, modelIndex: 1 }]);
    target.flushPending(device, pipeline, 1000);
    assert.ok(target.getBatchedMeshes().length > initialCount, 'in-place streaming push invalidates combinedCache');

    // Removing model 0 destroys direct snapshot and frees buffers
    target.clearFlatGeometryForRebuild([], new Set([1]));
    assert.strictEqual(target.hasDirectSnapshot(), false);
    assert.strictEqual(target.getBatchedMeshes().length, 0);
  });

  it('tracks explicit modelIndex ownership without recording 0 and hides owned instanced templates', async () => {
    const device = stubDevice(), snap = (await captureScene(model(), device))!, target = freshScene();
    const adoption = target.adoptSceneSnapshot(await roundTrip(snap), device, pipeline);
    assert.ok(adoption);
    // Commit a model-0 snapshot explicitly as model 1; unrelated later batches must stay untouched
    assert.strictEqual(target.commitDirectSnapshot(adoption, 1), true);
    const shard = {
      templates: [{ positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]), normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]), indices: new Uint32Array([0, 1, 2]), origin: [0, 0, 0] as [number, number, number] }],
      instances: [{ templateIndex: 0, entityId: 500, transform: new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]), color: [0.5, 0.5, 0.5, 1] as [number, number, number, number] }],
      carriesItemIds: false,
    };
    target.addInstancedShard(device, shard, 1);
    assert.strictEqual(target.getInstancedTemplates().length, 1);
    target.clearFlatGeometryForRebuild([], new Set([1]));
    assert.strictEqual(target.hasDirectSnapshot(), true);
    const originBefore = [...(target.getBatchedMeshes()[0].origin ?? [0, 0, 0])];
    assert.strictEqual(target.setModelTranslation(1, [5, 0, 0]), true);
    assert.strictEqual((target.getBatchedMeshes()[0].origin?.[0] ?? 0) - originBefore[0], 5);
    assert.strictEqual(target.setDirectSnapshotHidden(true), true);
    assert.deepStrictEqual([target.getBatchedMeshes().length, target.getInstancedTemplates().length, target.getInstancedTemplatesOf(500).length], [0, 0, 0]);
    assert.strictEqual(target.setDirectSnapshotHidden(false), true);
    assert.ok(target.getBatchedMeshes().length > 0 && target.getInstancedTemplates().length === 1 && target.getInstancedTemplatesOf(500).length === 1);
  });

  it('preserves direct snapshot compact pages across setQuantizedBatches(false -> true) without destroying them', async () => {
    const device = stubDevice(), base = (await captureScene(model(), device))!;
    const page = {
      key: 'cp0', colorKey: 'cp0#0', color: [0.4, 0.5, 0.6, 1] as [number, number, number, number], origin: [0, 0, 0] as [number, number, number],
      bounds: { min: [0, 0, 0] as [number, number, number], max: [1, 1, 1] as [number, number, number] },
      quantized: { min: [0, 0, 0] as [number, number, number], step: 2 ** -10 },
      expressIds: new Uint32Array([77]), vertexData: new Uint8Array(36).fill(7), indices: new Uint16Array([0, 1, 2, 0]),
      lodParts: [{ bounds: { min: [0, 0, 0] as [number, number, number], max: [1, 1, 1] as [number, number, number] }, lod0Start: 0, lod0Count: 3, lod1: false, lod1Start: 0, lod1Count: 0 }],
    };
    const target = freshScene(), adoption = target.adoptSceneSnapshot(await roundTrip({ ...base, compactPages: [page] }), device, pipeline);
    assert.ok(adoption && target.commitDirectSnapshot(adoption, 0));
    const fullBatchCount = target.getBatchedMeshes().length;
    assert.strictEqual(target.getCompactStats()?.paged, 1);
    target.setQuantizedBatches(false);
    assert.deepStrictEqual([target.getBatchedMeshes().length, target.getCompactStats()], [fullBatchCount - 1, null]);
    target.setQuantizedBatches(true);
    assert.deepStrictEqual([target.getBatchedMeshes().length, target.getCompactStats()?.paged], [fullBatchCount, 1]);

    // High-ID compact page (>= 2^24) retains high bits in its entity-ID anchor and resolves uploaded vertex lane
    const highId = 16_777_217, highVerts = new Uint8Array(36), highDv = new DataView(highVerts.buffer);
    for (let v = 0; v < 3; v++) highDv.setUint32(v * 12 + 8, highId & 0x00FFFFFF, true);
    const highTarget = freshScene();
    assert.ok(highTarget.adoptSceneSnapshot(await roundTrip({ ...base, compactPages: [{ ...page, expressIds: new Uint32Array([highId]), vertexData: highVerts }] }), device, pipeline));
    const compactBatch = highTarget.getBatchedMeshes().find((b) => b.expressIds.includes(highId))!;
    const uploadedLane = new DataView(Uint8Array.from(contents.get(compactBatch.vertexBuffer)!).buffer).getUint32(8, true);
    const anchor = batchEntityIdAnchor(compactBatch);
    assert.strictEqual(anchor, highId);
    assert.strictEqual(resolveLaneEntityId(anchor!, uploadedLane), highId);
  });

  it('hides only the direct-snapshot model occurrence in GpuInstancePool and CPU selection when two models share an expressId', async () => {
    const device = stubDevice(), snap = (await captureScene(model(), device))!, target = freshScene();
    assert.strictEqual(target.setGpuInstancing(true), true);
    const adoption = target.adoptSceneSnapshot(await roundTrip(snap), device, pipeline);
    assert.ok(adoption && target.commitDirectSnapshot(adoption, 0));
    const shardAt = (tx: number) => ({
      templates: [{ positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]), normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]), indices: new Uint32Array([0, 1, 2]), origin: [tx, 0, 0] as [number, number, number] }],
      instances: [{ templateIndex: 0, entityId: 500, transform: new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]), color: [0.5, 0.5, 0.5, 1] as [number, number, number, number] }],
      carriesItemIds: false,
    });
    target.addInstancedShard(device, shardAt(10), 0);
    target.addInstancedShard(device, shardAt(100), 1);
    const pool = target.getGpuInstancePool()!, bitCalls: Array<[number, number, boolean]> = [], origSetBit = pool.setVisibilityBit.bind(pool);
    pool.setVisibilityBit = (idx: number, bit: number, on: boolean) => { bitCalls.push([idx, bit, on]); origSetBit(idx, bit, on); };
    const residentBefore = target.getResidentGpuBytes().total;
    assert.strictEqual(target.setDirectSnapshotHidden(true), true);
    assert.strictEqual(target.getResidentGpuBytes().total, residentBefore);
    target.setInstancedVisibility(null, null);
    assert.deepStrictEqual(bitCalls, [[0, POOL_STATE_USER_HIDDEN, true]]);
    // Separated nonzero origins (Z-up -> Y-up lies on y=0, z in [-1, 0]): hidden model 0 (x=10) misses, visible model 1 (x=100) hits before and after release
    assert.strictEqual(target.raycast({ x: 10.2, y: 5, z: -0.2 }, { x: 0, y: -1, z: 0 }), null);
    assert.strictEqual(target.raycast({ x: 100.2, y: 5, z: -0.2 }, { x: 0, y: -1, z: 0 })?.expressId, 500);
    target.releaseGeometryData();
    assert.strictEqual(target.raycast({ x: 10.2, y: 5, z: -0.2 }, { x: 0, y: -1, z: 0 }), null);
    assert.strictEqual(target.raycast({ x: 100.2, y: 5, z: -0.2 }, { x: 0, y: -1, z: 0 })?.expressId, 500);
    bitCalls.length = 0;
    assert.strictEqual(target.setDirectSnapshotHidden(false), true);
    target.setInstancedVisibility(null, null);
    assert.deepStrictEqual(bitCalls, [[0, POOL_STATE_USER_HIDDEN, false]]);
    const revBeforeClear = target.getPickGeometryRevision();
    target.clearDirectSnapshot();
    assert.ok(target.getPickGeometryRevision() > revBeforeClear);
  });
});

