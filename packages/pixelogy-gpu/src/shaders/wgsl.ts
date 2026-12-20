import { BATCH_SIZE } from '../scene.js';
import { cvdShader, hardwareFilter, type ShaderOptions } from './shared.js';

export const vertexWgsl = `
@vertex fn vertex(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let xy = array<vec2f,3>(vec2f(-1,-1),vec2f(3,-1),vec2f(-1,3));
  return vec4f(xy[i],0,1);
}`;

const common = `
struct Channel { window: vec4f, detector: vec4f }
struct Params { camera: vec4f, info: vec4f, mask: vec4f, channels: array<Channel,${BATCH_SIZE}> }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var hdr: texture_2d<f32>;
fn inside(xy: vec2f) -> bool {
  return all(xy >= vec2f(0)) && all(xy < p.mask.zw);
}`;

export function compositeWgsl(o: ShaderOptions): string {
  const normalized = o.format === 'r16unorm';
  const linear = hardwareFilter(o);
  return (
    common +
    `
@group(0) @binding(2) var planes: texture_2d_array<${o.format === 'r16uint' ? 'u32' : 'f32'}>;
@group(0) @binding(3) var palettes: texture_2d<f32>;
${linear ? '@group(0) @binding(4) var filtering: sampler;' : ''}

fn validRaw(v: f32) -> bool { return (bitcast<u32>(v) & 0x7f800000u) != 0x7f800000u; }
fn rawAt(q: vec2i, layer: i32) -> f32 {
  let raw = f32(textureLoad(planes,q,layer,0).r);
  return ${normalized ? 'round(raw*65535.0)' : 'raw'};
}
fn bilinear(xy: vec2f, layer: i32) -> f32 {
  ${
    linear
      ? `return textureSampleLevel(planes,filtering,xy/p.mask.zw,layer,0.0).r;`
      : `
  let st = clamp(xy-vec2f(0.5),vec2f(0),p.mask.zw-vec2f(1));
  let a = vec2i(st);
  let b = min(a+vec2i(1),vec2i(p.mask.zw)-vec2i(1));
  let f = fract(st);
  let bx = select(a.x,b.x,f.x > 0.0);
  let by = select(a.y,b.y,f.y > 0.0);
  return mix(mix(rawAt(a,layer),rawAt(vec2i(bx,a.y),layer),f.x),
             mix(rawAt(vec2i(a.x,by),layer),rawAt(vec2i(bx,by),layer),f.x),f.y);`
  }
}

@fragment fn fragment(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let xy = (pos.xy-p.camera.xy)/p.camera.z;
  if (!inside(xy)) { return vec4f(0); }
  var acc = vec4f(0);
  if (p.info.y == 0.0) { acc = textureLoad(hdr,vec2i(pos.xy),0); }
  var rgb = acc.rgb;
  var flag = acc.a;
  for (var i = 0; i < i32(p.info.x); i++) {
    let w = p.channels[i].window;
    let d = p.channels[i].detector;
    if (w.w == 0.0) { continue; }
    let raw = rawAt(vec2i(xy),i);
    if (!validRaw(raw)) { continue; }
    if (d.w >= 2.0) {
      if (raw >= d.y) { flag = 2.0; }
      else if (raw <= d.x) { flag = max(flag,1.0); }
    }
    let filtered = bilinear(xy,i);
    let v = select(raw,filtered,validRaw(filtered));
    let sc = select(1.0,1.52587890625e-5,w.y > 1e30);
    var t = clamp(0.5+((v*0.5)*sc-w.x*sc)/(w.y*sc),0.0,1.0);
    if ((i32(d.w) & 1) != 0) { t = 1.0-t; }
    let idx = i32(floor(255.0*pow(t,w.z)+0.5));
    let c = textureLoad(palettes,vec2i(idx,i32(d.z)),0).rgb*w.w;
    if (p.info.z == 1.0) { rgb = vec3f(1)-(vec3f(1)-rgb)*(vec3f(1)-c); }
    else if (p.info.z == 2.0) { rgb = max(rgb,c); }
    else { rgb += c; }
  }
  return vec4f(rgb,flag);
}`
  );
}

export const displayWgsl =
  common +
  `
@group(0) @binding(2) var labels: texture_2d<u32>;
@group(0) @binding(3) var gates: texture_2d<u32>;
@group(0) @binding(4) var colors: texture_2d<f32>;

fn member(q: vec2i, id: u32) -> i32 {
  let st = clamp(q,vec2i(0),vec2i(p.mask.zw)-vec2i(1));
  return select(0,1,textureLoad(labels,st,0).r == id);
}
fn sobel(q: vec2i, id: u32) -> bool {
  let a = member(q+vec2i(-1,-1),id);
  let b = member(q+vec2i(0,-1),id);
  let c = member(q+vec2i(1,-1),id);
  let d = member(q+vec2i(-1,0),id);
  let e = member(q+vec2i(1,0),id);
  let f = member(q+vec2i(-1,1),id);
  let g = member(q+vec2i(0,1),id);
  let h = member(q+vec2i(1,1),id);
  return c+2*e+h != a+2*d+f || f+2*g+h != a+2*b+c || b+d+e+g < 4;
}
${cvdShader(true)}
fn encode(v: vec3f) -> vec3f {
  let c = clamp(v,vec3f(0),vec3f(1));
  return select(1.055*pow(c,vec3f(1.0/2.4))-vec3f(0.055),12.92*c,c<=vec3f(0.0031308));
}
@fragment fn fragment(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let acc = textureLoad(hdr,vec2i(pos.xy),0);
  var rgb = clamp(acc.rgb,vec3f(0),vec3f(1));
  let xy = (pos.xy-p.camera.xy)/p.camera.z;
  if (p.mask.x != 0.0 && inside(xy)) {
    let q = vec2i(xy);
    let id = textureLoad(labels,q,0).r;
    if (id != 0u) {
      let size = textureDimensions(gates);
      if (id/size.x < size.y) {
        let gate = textureLoad(gates,vec2i(vec2u(id%size.x,id/size.x)),0).r;
        if (gate != 0u) {
          let c = textureLoad(colors,vec2i(i32(gate),0),0);
          rgb = mix(rgb,c.rgb,c.a);
        }
      }
      if (p.mask.y != 0.0 && sobel(q,id)) { rgb = vec3f(0,1,1); }
    }
  }
  if (acc.a >= 1.0) { rgb = vec3f(acc.a-1.0,0,1); }
  return vec4f(encode(simulate(rgb,p.info.w)),1);
}`;
