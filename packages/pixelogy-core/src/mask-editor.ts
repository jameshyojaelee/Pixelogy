/**
 * Fast, pure-TypeScript interactive instance segmentation mask editor with
 * delta bounding-box patch Undo/Redo ring buffer and human-proofreading provenance.
 *
 * Designed for `< 2 ms` interactive brush paint/erase, merge, delete, and
 * Bresenham knife-split + BFS connected-component relabeling directly on `Uint32Array`
 * instance label buffers.
 */

export interface MaskBoundingBox {
  readonly x0: number;
  readonly y0: number;
  readonly x1: number;
  readonly y1: number;
}

export type MaskEditOperationKind = 'merge' | 'split' | 'paint' | 'erase' | 'delete';

export interface MaskEditDelta {
  readonly operation: MaskEditOperationKind;
  readonly bbox: MaskBoundingBox;
  readonly changedPixels: number;
  readonly affectedIds: readonly number[];
  readonly createdIds: readonly number[];
  readonly removedIds: readonly number[];
}

export interface MaskEditorProvenance {
  readonly humanEdited: boolean;
  readonly editCount: number;
  readonly humanEditedInstances: number;
  readonly operations: readonly string[];
}

interface PatchUndoEntry {
  readonly operation: MaskEditOperationKind;
  readonly bbox: MaskBoundingBox;
  readonly beforePatch: Uint32Array;
  readonly afterPatch: Uint32Array;
  readonly touchedIds: readonly number[];
}

const EMPTY_BBOX: MaskBoundingBox = { x0: 0, y0: 0, x1: 0, y1: 0 };

function makeNoOpDelta(operation: MaskEditOperationKind): MaskEditDelta {
  return {
    operation,
    bbox: EMPTY_BBOX,
    changedPixels: 0,
    affectedIds: [],
    createdIds: [],
    removedIds: [],
  };
}

function extractPatch(
  buffer: Uint32Array,
  width: number,
  bbox: MaskBoundingBox,
): Uint32Array {
  const bw = bbox.x1 - bbox.x0;
  const bh = bbox.y1 - bbox.y0;
  const patch = new Uint32Array(bw * bh);
  for (let row = 0; row < bh; row += 1) {
    const srcStart = (bbox.y0 + row) * width + bbox.x0;
    patch.set(buffer.subarray(srcStart, srcStart + bw), row * bw);
  }
  return patch;
}

function applyPatch(
  buffer: Uint32Array,
  width: number,
  bbox: MaskBoundingBox,
  patch: Uint32Array,
): void {
  const bw = bbox.x1 - bbox.x0;
  const bh = bbox.y1 - bbox.y0;
  for (let row = 0; row < bh; row += 1) {
    const dstStart = (bbox.y0 + row) * width + bbox.x0;
    buffer.set(patch.subarray(row * bw, (row + 1) * bw), dstStart);
  }
}

/**
 * Interactive `Uint32Array` instance mask editor with tight delta-patch Undo/Redo
 * ring buffer and human-proofreading provenance tracking.
 */
export class InstanceMaskEditor {
  readonly width: number;
  readonly height: number;
  readonly maxUndoSteps: number;

  private readonly labels: Uint32Array;
  private highWaterId: number;

  private readonly undoStack: PatchUndoEntry[] = [];
  private readonly redoStack: PatchUndoEntry[] = [];

  // Provenance retained for edits evicted from the bottom of the ring buffer
  private evictedEditCount = 0;
  private readonly evictedOperations: string[] = [];
  private readonly evictedTouchedInstances = new Set<number>();

  constructor(
    initialLabels: Uint32Array,
    width: number,
    height: number,
    maxUndoSteps = 50,
  ) {
    if (!Number.isInteger(width) || width <= 0 || !Number.isInteger(height) || height <= 0) {
      throw new RangeError(`Invalid mask dimensions (${width}x${height})`);
    }
    if (initialLabels.length !== width * height) {
      throw new RangeError(
        `initialLabels length (${initialLabels.length}) does not match ${width}x${height}`,
      );
    }
    if (!Number.isInteger(maxUndoSteps) || maxUndoSteps < 1) {
      throw new RangeError(`maxUndoSteps must be a positive integer (got ${maxUndoSteps})`);
    }

    this.width = width;
    this.height = height;
    this.maxUndoSteps = maxUndoSteps;
    this.labels = new Uint32Array(initialLabels);

    let maxId = 0;
    for (let i = 0; i < this.labels.length; i += 1) {
      const v = this.labels[i]!;
      if (v > maxId) maxId = v;
    }
    this.highWaterId = maxId;
  }

  /** Return the active mutable `Uint32Array` label buffer (`height * width`). */
  getLabels(): Uint32Array {
    return this.labels;
  }

  /** Return the next unused positive instance ID without advancing the allocator. */
  nextAvailableId(): number {
    return this.highWaterId + 1;
  }

  private allocateNextId(): number {
    this.highWaterId += 1;
    return this.highWaterId;
  }

  private pushUndoEntry(entry: PatchUndoEntry): void {
    this.redoStack.length = 0;
    this.undoStack.push(entry);
    while (this.undoStack.length > this.maxUndoSteps) {
      const evicted = this.undoStack.shift()!;
      this.evictedEditCount += 1;
      this.evictedOperations.push(evicted.operation);
      for (const id of evicted.touchedIds) {
        if (id > 0) this.evictedTouchedInstances.add(id);
      }
    }
  }

  /**
   * Merge all supplied non-zero instance IDs into the lowest positive ID in the set.
   */
  mergeLabels(ids: readonly number[]): MaskEditDelta {
    const uniquePositive = new Set<number>();
    for (const raw of ids) {
      if (Number.isInteger(raw) && raw > 0) {
        uniquePositive.add(raw);
      }
    }
    if (uniquePositive.size < 2) {
      return makeNoOpDelta('merge');
    }

    let targetId = Number.MAX_SAFE_INTEGER;
    for (const id of uniquePositive) {
      if (id < targetId) targetId = id;
    }
    uniquePositive.delete(targetId);

    const w = this.width;
    const h = this.height;
    const labels = this.labels;

    let minX = w;
    let minY = h;
    let maxX = -1;
    let maxY = -1;
    const removedSet = new Set<number>();

    for (let y = 0; y < h; y += 1) {
      const rowOff = y * w;
      for (let x = 0; x < w; x += 1) {
        const val = labels[rowOff + x]!;
        if (val !== 0 && uniquePositive.has(val)) {
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
          removedSet.add(val);
        }
      }
    }

    if (maxX < minX) {
      return makeNoOpDelta('merge');
    }

    const bbox: MaskBoundingBox = { x0: minX, y0: minY, x1: maxX + 1, y1: maxY + 1 };
    const beforePatch = extractPatch(labels, w, bbox);
    let changedPixels = 0;

    for (let y = bbox.y0; y < bbox.y1; y += 1) {
      const rowOff = y * w;
      for (let x = bbox.x0; x < bbox.x1; x += 1) {
        const idx = rowOff + x;
        const val = labels[idx]!;
        if (val !== 0 && uniquePositive.has(val)) {
          labels[idx] = targetId;
          changedPixels += 1;
        }
      }
    }

    const afterPatch = extractPatch(labels, w, bbox);
    const removedIds = Array.from(removedSet).sort((a, b) => a - b);
    const affectedIds = [targetId, ...removedIds];

    this.pushUndoEntry({
      operation: 'merge',
      bbox,
      beforePatch,
      afterPatch,
      touchedIds: affectedIds,
    });

    return {
      operation: 'merge',
      bbox,
      changedPixels,
      affectedIds,
      createdIds: [],
      removedIds,
    };
  }

  /**
   * Cut `targetId` along the Bresenham line from `(x0, y0)` to `(x1, y1)` and
   * relabel disconnected 4-connected components into distinct instance IDs via BFS.
   * The largest surviving component retains `targetId`; additional components receive
   * fresh sequential instance IDs.
   */
  splitLabelByLine(
    targetId: number,
    x0: number,
    y0: number,
    x1: number,
    y1: number,
    cutWidthPx = 1,
  ): MaskEditDelta {
    if (!Number.isInteger(targetId) || targetId <= 0) {
      return makeNoOpDelta('split');
    }
    if (!Number.isFinite(x0) || !Number.isFinite(y0) || !Number.isFinite(x1) || !Number.isFinite(y1)) {
      throw new RangeError('splitLabelByLine coordinates must be finite numbers');
    }

    const w = this.width;
    const h = this.height;
    const labels = this.labels;

    // 1. Find bounding box of targetId
    let minX = w;
    let minY = h;
    let maxX = -1;
    let maxY = -1;
    for (let y = 0; y < h; y += 1) {
      const rowOff = y * w;
      for (let x = 0; x < w; x += 1) {
        if (labels[rowOff + x] === targetId) {
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
        }
      }
    }

    if (maxX < minX) {
      return makeNoOpDelta('split');
    }

    const bbox: MaskBoundingBox = { x0: minX, y0: minY, x1: maxX + 1, y1: maxY + 1 };
    const bw = bbox.x1 - bbox.x0;
    const bh = bbox.y1 - bbox.y0;
    const beforePatch = extractPatch(labels, w, bbox);

    // 2. Rasterize Bresenham line cut into local target mask
    const cutMask = new Uint8Array(bw * bh);
    const radius = Math.max(0, Math.floor((Math.max(1, cutWidthPx) - 1) / 2));
    const r2 = radius * radius;

    const stampCut = (px: number, py: number) => {
      if (radius === 0) {
        if (px >= bbox.x0 && px < bbox.x1 && py >= bbox.y0 && py < bbox.y1) {
          cutMask[(py - bbox.y0) * bw + (px - bbox.x0)] = 1;
        }
        return;
      }
      const cy0 = Math.max(bbox.y0, py - radius);
      const cy1 = Math.min(bbox.y1 - 1, py + radius);
      const cx0 = Math.max(bbox.x0, px - radius);
      const cx1 = Math.min(bbox.x1 - 1, px + radius);
      for (let yy = cy0; yy <= cy1; yy += 1) {
        const dy = yy - py;
        for (let xx = cx0; xx <= cx1; xx += 1) {
          const dx = xx - px;
          if (dx * dx + dy * dy <= r2) {
            cutMask[(yy - bbox.y0) * bw + (xx - bbox.x0)] = 1;
          }
        }
      }
    };

    let ix = Math.round(x0);
    let iy = Math.round(y0);
    const ex = Math.round(x1);
    const ey = Math.round(y1);
    const dx = Math.abs(ex - ix);
    const dy = -Math.abs(ey - iy);
    const sx = ix < ex ? 1 : -1;
    const sy = iy < ey ? 1 : -1;
    let err = dx + dy;

    for (;;) {
      stampCut(ix, iy);
      if (ix === ex && iy === ey) break;
      const e2 = 2 * err;
      if (e2 >= dy) {
        err += dy;
        ix += sx;
      }
      if (e2 <= dx) {
        err += dx;
        iy += sy;
      }
    }

    // Check if the cut intersects any pixel of targetId
    let cutHitCount = 0;
    for (let i = 0; i < beforePatch.length; i += 1) {
      if (beforePatch[i] === targetId && cutMask[i] === 1) {
        cutHitCount += 1;
      }
    }
    if (cutHitCount === 0) {
      return makeNoOpDelta('split');
    }

    // 3. Erase cut pixels inside targetId and run 4-connected BFS within bbox
    const afterPatch = new Uint32Array(beforePatch);
    for (let i = 0; i < afterPatch.length; i += 1) {
      if (afterPatch[i] === targetId && cutMask[i] === 1) {
        afterPatch[i] = 0;
      }
    }

    const visited = new Uint8Array(bw * bh);
    const queue = new Int32Array(bw * bh);
    const components: Array<{ pixels: number[]; minIdx: number }> = [];

    for (let i = 0; i < afterPatch.length; i += 1) {
      if (afterPatch[i] !== targetId || visited[i] === 1) continue;
      let head = 0;
      let tail = 0;
      queue[tail++] = i;
      visited[i] = 1;
      const pixels: number[] = [];
      let minIdx = i;

      while (head < tail) {
        const cur = queue[head++]!;
        pixels.push(cur);
        if (cur < minIdx) minIdx = cur;
        const lx = cur % bw;
        const ly = (cur - lx) / bw;

        if (lx > 0) {
          const n = cur - 1;
          if (visited[n] === 0 && afterPatch[n] === targetId) {
            visited[n] = 1;
            queue[tail++] = n;
          }
        }
        if (lx + 1 < bw) {
          const n = cur + 1;
          if (visited[n] === 0 && afterPatch[n] === targetId) {
            visited[n] = 1;
            queue[tail++] = n;
          }
        }
        if (ly > 0) {
          const n = cur - bw;
          if (visited[n] === 0 && afterPatch[n] === targetId) {
            visited[n] = 1;
            queue[tail++] = n;
          }
        }
        if (ly + 1 < bh) {
          const n = cur + bw;
          if (visited[n] === 0 && afterPatch[n] === targetId) {
            visited[n] = 1;
            queue[tail++] = n;
          }
        }
      }
      components.push({ pixels, minIdx });
    }

    // Deterministic ordering: largest component retains targetId; ties broken by minIdx
    components.sort((a, b) => b.pixels.length - a.pixels.length || a.minIdx - b.minIdx);

    const createdIds: number[] = [];
    for (let c = 1; c < components.length; c += 1) {
      const newId = this.allocateNextId();
      createdIds.push(newId);
      const comp = components[c]!;
      for (let k = 0; k < comp.pixels.length; k += 1) {
        afterPatch[comp.pixels[k]!] = newId;
      }
    }

    let changedPixels = 0;
    for (let i = 0; i < afterPatch.length; i += 1) {
      if (afterPatch[i] !== beforePatch[i]) changedPixels += 1;
    }

    applyPatch(labels, w, bbox, afterPatch);

    const removedIds = components.length === 0 ? [targetId] : [];
    const affectedIds = [targetId, ...createdIds];
    this.pushUndoEntry({
      operation: 'split',
      bbox,
      beforePatch,
      afterPatch,
      touchedIds: affectedIds,
    });

    return {
      operation: 'split',
      bbox,
      changedPixels,
      affectedIds,
      createdIds,
      removedIds,
    };
  }

  /**
   * Paint a filled circular brush at `(cx, cy)` with radius `radiusPx`:
   * - `labelId === 0` erases pixels to background
   * - `labelId === -1` allocates the next fresh positive instance ID
   * - `labelId > 0` paints that specific instance ID
   */
  paintCircle(cx: number, cy: number, radiusPx: number, labelId: number): MaskEditDelta {
    if (!Number.isFinite(cx) || !Number.isFinite(cy) || !Number.isFinite(radiusPx) || radiusPx < 0) {
      throw new RangeError(`Invalid paintCircle geometry (${cx}, ${cy}, r=${radiusPx})`);
    }
    if (!Number.isInteger(labelId) || labelId < -1) {
      throw new RangeError(`Invalid labelId ${labelId} (expected 0, -1, or positive integer)`);
    }

    const op: MaskEditOperationKind = labelId === 0 ? 'erase' : 'paint';
    const x0 = Math.max(0, Math.floor(cx - radiusPx));
    const y0 = Math.max(0, Math.floor(cy - radiusPx));
    const x1 = Math.min(this.width, Math.ceil(cx + radiusPx) + 1);
    const y1 = Math.min(this.height, Math.ceil(cy + radiusPx) + 1);
    if (x0 >= x1 || y0 >= y1) {
      return makeNoOpDelta(op);
    }

    const effectiveId = labelId === -1 ? this.allocateNextId() : labelId;
    if (effectiveId > this.highWaterId) {
      this.highWaterId = effectiveId;
    }

    const r2 = radiusPx * radiusPx;
    const w = this.width;
    const labels = this.labels;

    let minX = this.width;
    let minY = this.height;
    let maxX = -1;
    let maxY = -1;
    const overwrittenSet = new Set<number>();

    for (let y = y0; y < y1; y += 1) {
      const dy = y - cy;
      const dy2 = dy * dy;
      const rowOff = y * w;
      for (let x = x0; x < x1; x += 1) {
        const dx = x - cx;
        if (dx * dx + dy2 <= r2) {
          const cur = labels[rowOff + x]!;
          if (cur !== effectiveId) {
            if (x < minX) minX = x;
            if (x > maxX) maxX = x;
            if (y < minY) minY = y;
            if (y > maxY) maxY = y;
            if (cur > 0) overwrittenSet.add(cur);
          }
        }
      }
    }

    if (maxX < minX) {
      // Revert unused fresh allocation if nothing was painted inside canvas bounds
      if (labelId === -1 && this.highWaterId === effectiveId) {
        this.highWaterId -= 1;
      }
      return makeNoOpDelta(op);
    }

    const bbox: MaskBoundingBox = { x0: minX, y0: minY, x1: maxX + 1, y1: maxY + 1 };
    const beforePatch = extractPatch(labels, w, bbox);
    let changedPixels = 0;

    for (let y = bbox.y0; y < bbox.y1; y += 1) {
      const dy = y - cy;
      const dy2 = dy * dy;
      const rowOff = y * w;
      for (let x = bbox.x0; x < bbox.x1; x += 1) {
        const dx = x - cx;
        if (dx * dx + dy2 <= r2) {
          const idx = rowOff + x;
          if (labels[idx] !== effectiveId) {
            labels[idx] = effectiveId;
            changedPixels += 1;
          }
        }
      }
    }

    const afterPatch = extractPatch(labels, w, bbox);
    const affectedSet = new Set<number>(overwrittenSet);
    if (effectiveId > 0) affectedSet.add(effectiveId);
    const affectedIds = Array.from(affectedSet).sort((a, b) => a - b);
    const createdIds = labelId === -1 ? [effectiveId] : [];

    this.pushUndoEntry({
      operation: op,
      bbox,
      beforePatch,
      afterPatch,
      touchedIds: affectedIds,
    });

    return {
      operation: op,
      bbox,
      changedPixels,
      affectedIds,
      createdIds,
      removedIds: [],
    };
  }

  /** Delete an entire instance label ID (setting all its pixels to `0`). */
  deleteLabel(id: number): MaskEditDelta {
    if (!Number.isInteger(id) || id <= 0) {
      return makeNoOpDelta('delete');
    }

    const w = this.width;
    const h = this.height;
    const labels = this.labels;

    let minX = w;
    let minY = h;
    let maxX = -1;
    let maxY = -1;

    for (let y = 0; y < h; y += 1) {
      const rowOff = y * w;
      for (let x = 0; x < w; x += 1) {
        if (labels[rowOff + x] === id) {
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
        }
      }
    }

    if (maxX < minX) {
      return makeNoOpDelta('delete');
    }

    const bbox: MaskBoundingBox = { x0: minX, y0: minY, x1: maxX + 1, y1: maxY + 1 };
    const beforePatch = extractPatch(labels, w, bbox);
    let changedPixels = 0;

    for (let y = bbox.y0; y < bbox.y1; y += 1) {
      const rowOff = y * w;
      for (let x = bbox.x0; x < bbox.x1; x += 1) {
        const idx = rowOff + x;
        if (labels[idx] === id) {
          labels[idx] = 0;
          changedPixels += 1;
        }
      }
    }

    const afterPatch = extractPatch(labels, w, bbox);
    this.pushUndoEntry({
      operation: 'delete',
      bbox,
      beforePatch,
      afterPatch,
      touchedIds: [id],
    });

    return {
      operation: 'delete',
      bbox,
      changedPixels,
      affectedIds: [id],
      createdIds: [],
      removedIds: [id],
    };
  }

  canUndo(): boolean {
    return this.undoStack.length > 0;
  }

  canRedo(): boolean {
    return this.redoStack.length > 0;
  }

  /** Revert the most recent delta bounding-box patch. Returns `true` if applied. */
  undo(): boolean {
    const entry = this.undoStack.pop();
    if (!entry) return false;
    applyPatch(this.labels, this.width, entry.bbox, entry.beforePatch);
    this.redoStack.push(entry);
    return true;
  }

  /** Re-apply the most recently undone delta bounding-box patch. Returns `true` if applied. */
  redo(): boolean {
    const entry = this.redoStack.pop();
    if (!entry) return false;
    applyPatch(this.labels, this.width, entry.bbox, entry.afterPatch);
    this.undoStack.push(entry);
    return true;
  }

  /** Return human-proofreading provenance summary across all active applied edits. */
  getProvenance(): MaskEditorProvenance {
    const editCount = this.evictedEditCount + this.undoStack.length;
    const touched = new Set<number>(this.evictedTouchedInstances);
    const operations: string[] = [...this.evictedOperations];

    for (const entry of this.undoStack) {
      operations.push(entry.operation);
      for (const id of entry.touchedIds) {
        if (id > 0) touched.add(id);
      }
    }

    return {
      humanEdited: editCount > 0,
      editCount,
      humanEditedInstances: touched.size,
      operations,
    };
  }
}
