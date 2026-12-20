import type { ViewportCamera } from './types.js';

type Point = { x: number; y: number };
type Rect = Point & { width: number; height: number };

export function validateCamera(c: ViewportCamera) {
  if (![c.zoom, c.panX, c.panY].every(Number.isFinite) || c.zoom <= 0)
    throw new RangeError('Invalid camera transform');
}
function positive(...sizes: number[]) {
  if (sizes.some((n) => !Number.isFinite(n) || n <= 0)) throw new RangeError('Expected positive dimensions');
}

/** All input coordinates are backing pixels. Drive step(dtSeconds) from requestAnimationFrame.
 * Use critical damping (2*sqrt(k)) on the image, independent of the chrome spring. */
export class SpringCameraController {
  private current: ViewportCamera;
  private goal: ViewportCamera;
  private velocity = { panX: 0, panY: 0, zoom: 0 };

  constructor(
    initial: ViewportCamera = { panX: 0, panY: 0, zoom: 1 },
    public reducedMotion = false,
  ) {
    validateCamera(initial);
    this.current = { ...initial };
    this.goal = this.current;
  }
  get camera(): ViewportCamera {
    return { ...this.current };
  }
  get target(): ViewportCamera {
    return { ...this.goal };
  }
  get moving(): boolean {
    return this.current !== this.goal;
  }

  private move(goal: ViewportCamera, animated: boolean) {
    validateCamera(goal);
    this.goal = goal;
    this.velocity = { panX: 0, panY: 0, zoom: 0 };
    if (!animated || this.reducedMotion) this.current = goal;
    return this.camera;
  }
  screenToImage(x: number, y: number): Point {
    const c = this.current;
    return { x: (x - c.panX) / c.zoom, y: (y - c.panY) / c.zoom };
  }
  panBy(dx: number, dy: number, animated = true) {
    const c = animated ? this.goal : this.current;
    return this.move({ ...c, panX: c.panX + dx, panY: c.panY + dy }, animated);
  }
  rescale(factor: number) {
    positive(factor);
    this.current = {
      panX: this.current.panX * factor,
      panY: this.current.panY * factor,
      zoom: this.current.zoom * factor,
    };
    this.goal = {
      panX: this.goal.panX * factor,
      panY: this.goal.panY * factor,
      zoom: this.goal.zoom * factor,
    };
    this.velocity = {
      panX: this.velocity.panX * factor,
      panY: this.velocity.panY * factor,
      zoom: this.velocity.zoom * factor,
    };
    return this.camera;
  }
  zoomAt(x: number, y: number, zoom: number, animated = true) {
    // The same scalar spring drives all axes. This affine constraint therefore
    // holds throughout the trajectory, including re-anchoring mid-wheel.
    const p = this.screenToImage(x, y);
    return this.move({ panX: x - p.x * zoom, panY: y - p.y * zoom, zoom }, animated);
  }
  wheelZoom(x: number, y: number, deltaPixels: number) {
    return this.zoomAt(x, y, Math.min(4096, Math.max(1e-6, this.goal.zoom * Math.exp(-deltaPixels * 0.002))));
  }
  nativeZoom(viewWidth: number, viewHeight: number, animated = true) {
    positive(viewWidth, viewHeight);
    const p = this.screenToImage(viewWidth / 2, viewHeight / 2);
    return this.move(
      { panX: Math.round(viewWidth / 2 - p.x), panY: Math.round(viewHeight / 2 - p.y), zoom: 1 },
      animated,
    );
  }
  fitToCanvas(width: number, height: number, viewWidth: number, viewHeight: number, animated = false) {
    return this.focusOnROI({ x: 0, y: 0, width, height }, viewWidth, viewHeight, 0, animated);
  }
  focusOnROI(roi: Rect, viewWidth: number, viewHeight: number, padding = 0, animated = true) {
    if (!Number.isFinite(padding) || padding < 0) throw new RangeError('Expected non-negative padding');
    positive(roi.width, roi.height, viewWidth, viewHeight, viewWidth - 2 * padding, viewHeight - 2 * padding);
    const zoom = Math.min((viewWidth - 2 * padding) / roi.width, (viewHeight - 2 * padding) / roi.height);
    return this.move(
      {
        zoom,
        panX: viewWidth / 2 - (roi.x + roi.width / 2) * zoom,
        panY: viewHeight / 2 - (roi.y + roi.height / 2) * zoom,
      },
      animated,
    );
  }
  step(dtSeconds: number): ViewportCamera {
    if (!Number.isFinite(dtSeconds) || dtSeconds < 0) throw new RangeError('Expected elapsed seconds');
    if (this.reducedMotion || dtSeconds > 2) this.current = this.goal;
    if (!this.moving) return this.camera;
    const omega = Math.sqrt(380),
      decay = Math.exp(-omega * dtSeconds);
    let settled = true;
    for (const key of ['panX', 'panY', 'zoom'] as const) {
      const x = this.current[key] - this.goal[key];
      const m = this.velocity[key] + omega * x;
      this.current[key] = this.goal[key] + (x + m * dtSeconds) * decay;
      this.velocity[key] = (this.velocity[key] - omega * m * dtSeconds) * decay;
      if (
        Math.abs(this.current[key] - this.goal[key]) >
        (key === 'zoom' ? this.goal.zoom * 1e-7 : Math.max(1e-4, Math.abs(this.goal[key]) * 1e-12))
      )
        settled = false;
    }
    if (settled) this.current = this.goal;
    return this.camera;
  }
}
