import { describe, expect, it } from 'vitest';
import { InstanceMaskEditor } from '../src/index.js';

function makeRectMask(width: number, height: number, rects: Array<{ id: number; x0: number; y0: number; x1: number; y1: number }>): Uint32Array {
  const buf = new Uint32Array(width * height);
  for (const r of rects) {
    for (let y = r.y0; y < r.y1; y += 1) {
      for (let x = r.x0; x < r.x1; x += 1) {
        buf[y * width + x] = r.id;
      }
    }
  }
  return buf;
}

describe('InstanceMaskEditor (Delta Patch Undo/Redo, Merge, Split-by-Line, Paint/Erase & Provenance)', () => {
  it('merges multiple labels into the lowest positive ID and supports undo/redo', () => {
    const initial = makeRectMask(16, 16, [
      { id: 2, x0: 1, y0: 1, x1: 5, y1: 5 },
      { id: 5, x0: 6, y0: 1, x1: 10, y1: 5 },
      { id: 9, x0: 11, y0: 1, x1: 14, y1: 5 },
    ]);
    const editor = new InstanceMaskEditor(initial, 16, 16);
    expect(editor.nextAvailableId()).toBe(10);
    expect(editor.getProvenance()).toEqual({
      humanEdited: false,
      editCount: 0,
      humanEditedInstances: 0,
      operations: [],
    });

    const delta = editor.mergeLabels([9, 5, 2, 0]);
    expect(delta.operation).toBe('merge');
    expect(delta.changedPixels).toBe(16 + 12);
    expect(delta.removedIds).toEqual([5, 9]);
    expect(delta.affectedIds).toEqual([2, 5, 9]);
    expect(delta.bbox).toEqual({ x0: 6, y0: 1, x1: 14, y1: 5 });

    const labels = editor.getLabels();
    expect(labels[2 * 16 + 2]).toBe(2);
    expect(labels[2 * 16 + 7]).toBe(2);
    expect(labels[2 * 16 + 12]).toBe(2);

    const prov = editor.getProvenance();
    expect(prov.humanEdited).toBe(true);
    expect(prov.editCount).toBe(1);
    expect(prov.humanEditedInstances).toBe(3);
    expect(prov.operations).toEqual(['merge']);

    // Undo restores exact original pixels and resets provenance
    expect(editor.undo()).toBe(true);
    expect(Array.from(editor.getLabels())).toEqual(Array.from(initial));
    expect(editor.getProvenance().humanEdited).toBe(false);
    expect(editor.getProvenance().editCount).toBe(0);

    // Redo re-applies merge
    expect(editor.redo()).toBe(true);
    expect(editor.getLabels()[2 * 16 + 12]).toBe(2);
  });

  it('splits a connected instance along a Bresenham line into 2 distinct instance IDs via BFS', () => {
    // 20x10 horizontal bar with ID=3 at x=[2..18), y=[3..7)
    const initial = makeRectMask(20, 10, [{ id: 3, x0: 2, y0: 3, x1: 18, y1: 7 }]);
    const editor = new InstanceMaskEditor(initial, 20, 10);

    // Vertical knife cut at x=10 across the bar
    const delta = editor.splitLabelByLine(3, 10, 1, 10, 9, 1);
    expect(delta.operation).toBe('split');
    expect(delta.createdIds).toEqual([4]);
    expect(delta.changedPixels).toBeGreaterThan(0);

    const labels = editor.getLabels();
    const leftId = labels[5 * 20 + 5]!;
    const cutPixel = labels[5 * 20 + 10]!;
    const rightId = labels[5 * 20 + 14]!;

    expect(cutPixel).toBe(0);
    expect(leftId).toBeGreaterThan(0);
    expect(rightId).toBeGreaterThan(0);
    expect(leftId).not.toBe(rightId);
    expect(new Set([leftId, rightId])).toEqual(new Set([3, 4]));

    // Undo restores the unsplit bar identically
    expect(editor.undo()).toBe(true);
    expect(Array.from(editor.getLabels())).toEqual(Array.from(initial));

    // Diagonal knife split also cleanly disconnects components
    const diagDelta = editor.splitLabelByLine(3, 6, 2, 12, 8, 1);
    expect(diagDelta.createdIds).toHaveLength(1);
    expect(editor.getLabels()[5 * 20 + 3]).not.toBe(editor.getLabels()[5 * 20 + 16]);
  });

  it('supports paintCircle (specific ID, fresh ID -1, erase 0) and deleteLabel', () => {
    const initial = new Uint32Array(32 * 32);
    const editor = new InstanceMaskEditor(initial, 32, 32);

    // Paint fresh instance via labelId = -1
    const p1 = editor.paintCircle(10, 10, 3, -1);
    expect(p1.operation).toBe('paint');
    expect(p1.createdIds).toEqual([1]);
    expect(p1.changedPixels).toBeGreaterThan(20);
    expect(editor.getLabels()[10 * 32 + 10]).toBe(1);
    expect(editor.nextAvailableId()).toBe(2);

    // Paint explicit label ID = 5
    const p2 = editor.paintCircle(22, 22, 2, 5);
    expect(p2.affectedIds).toContain(5);
    expect(editor.getLabels()[22 * 32 + 22]).toBe(5);
    expect(editor.nextAvailableId()).toBe(6);

    // Erase center of instance 1
    const er = editor.paintCircle(10, 10, 1, 0);
    expect(er.operation).toBe('erase');
    expect(editor.getLabels()[10 * 32 + 10]).toBe(0);
    expect(editor.getLabels()[10 * 32 + 13]).toBe(1);

    // Delete instance 5 entirely
    const del = editor.deleteLabel(5);
    expect(del.operation).toBe('delete');
    expect(del.removedIds).toEqual([5]);
    expect(editor.getLabels()[22 * 32 + 22]).toBe(0);
    expect(editor.getLabels().includes(5)).toBe(false);

    const prov = editor.getProvenance();
    expect(prov.humanEdited).toBe(true);
    expect(prov.editCount).toBe(4);
    expect(prov.operations).toEqual(['paint', 'paint', 'erase', 'delete']);
  });

  it('enforces the 50-step Undo/Redo ring buffer cap while preserving provenance across evictions', () => {
    const initial = new Uint32Array(64 * 64);
    const editor = new InstanceMaskEditor(initial, 64, 64, 50);

    for (let i = 0; i < 55; i += 1) {
      const cx = (i % 8) * 7 + 4;
      const cy = Math.floor(i / 8) * 7 + 4;
      const d = editor.paintCircle(cx, cy, 1, -1);
      expect(d.changedPixels).toBeGreaterThan(0);
    }

    const after55 = new Uint32Array(editor.getLabels());
    expect(editor.getProvenance().editCount).toBe(55);

    let undoSteps = 0;
    while (editor.canUndo()) {
      expect(editor.undo()).toBe(true);
      undoSteps += 1;
    }
    expect(undoSteps).toBe(50);
    expect(editor.undo()).toBe(false);
    // 5 evicted edits remain recorded in provenance even after full undo window
    expect(editor.getProvenance().editCount).toBe(5);
    expect(editor.getProvenance().humanEdited).toBe(true);

    let redoSteps = 0;
    while (editor.canRedo()) {
      expect(editor.redo()).toBe(true);
      redoSteps += 1;
    }
    expect(redoSteps).toBe(50);
    expect(Array.from(editor.getLabels())).toEqual(Array.from(after55));
    expect(editor.getProvenance().editCount).toBe(55);

    // Making a new edit clears the redo stack
    expect(editor.undo()).toBe(true);
    expect(editor.canRedo()).toBe(true);
    editor.paintCircle(32, 32, 2, -1);
    expect(editor.canRedo()).toBe(false);
  });
});
