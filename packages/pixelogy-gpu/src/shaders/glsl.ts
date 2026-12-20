import { BATCH_SIZE } from '../scene.js';
import { cvdShader, hardwareFilter, type ShaderOptions } from './shared.js';

export const vertexGlsl = `#version 300 es
void main() {
  vec2 p = gl_VertexID == 0 ? vec2(-1,-1) : (gl_VertexID == 1 ? vec2(3,-1) : vec2(-1,3));
  gl_Position = vec4(p,0,1);
}`;

const common = `#version 300 es
precision highp float;
precision highp int;
struct Channel { vec4 window; vec4 detector; };
layout(std140) uniform Params {
  vec4 camera;
  vec4 info;
  vec4 mask;
  Channel channels[${BATCH_SIZE}];
};
uniform highp sampler2D hdr;
out vec4 result;
vec2 imagePos() {
  return (vec2(gl_FragCoord.x,camera.w-gl_FragCoord.y)-camera.xy)/camera.z;
}
bool inside(vec2 xy) {
  return all(greaterThanEqual(xy,vec2(0))) && all(lessThan(xy,mask.zw));
}`;

export function compositeGlsl(o: ShaderOptions): string {
  const normalized = o.format === 'r16unorm';
  return (
    common +
    `
uniform highp ${o.format === 'r16uint' ? 'usampler2DArray' : 'sampler2DArray'} planes;
uniform highp sampler2D palettes;

bool validRaw(float v) { return !(isnan(v) || isinf(v)); }
float rawAt(ivec2 q, int layer) {
  float raw = float(texelFetch(planes,ivec3(q,layer),0).r);
  return ${normalized ? 'round(raw*65535.0)' : 'raw'};
}
float bilinear(vec2 xy, int layer) {
  ${
    hardwareFilter(o)
      ? `return textureLod(planes,vec3(xy/mask.zw,float(layer)),0.0).r;`
      : `
  vec2 st = clamp(xy-vec2(0.5),vec2(0),mask.zw-vec2(1));
  ivec2 a = ivec2(st), b = min(a+ivec2(1),ivec2(mask.zw)-ivec2(1));
  vec2 f = fract(st);
  int bx = f.x > 0.0 ? b.x : a.x;
  int by = f.y > 0.0 ? b.y : a.y;
  return mix(mix(rawAt(a,layer),rawAt(ivec2(bx,a.y),layer),f.x),
             mix(rawAt(ivec2(a.x,by),layer),rawAt(ivec2(bx,by),layer),f.x),f.y);`
  }
}
void main() {
  vec2 xy = imagePos();
  if (!inside(xy)) { result = vec4(0); return; }
  vec4 acc = info.y == 0.0 ? texelFetch(hdr,ivec2(gl_FragCoord.xy),0) : vec4(0);
  for (int i=0; i<int(info.x); ++i) {
    vec4 w = channels[i].window, d = channels[i].detector;
    if (w.w == 0.0) continue;
    float raw = rawAt(ivec2(xy),i);
    if (!validRaw(raw)) continue;
    if (d.w >= 2.0) {
      if (raw >= d.y) acc.a = 2.0;
      else if (raw <= d.x) acc.a = max(acc.a,1.0);
    }
    float v = bilinear(xy,i);
    if (!validRaw(v)) v = raw;
    float sc = w.y > 1e30 ? 1.52587890625e-5 : 1.0;
    float t = clamp(0.5+((v*0.5)*sc-w.x*sc)/(w.y*sc),0.0,1.0);
    if ((int(d.w) & 1) != 0) t = 1.0-t;
    int idx = int(floor(255.0*pow(t,w.z)+0.5));
    vec3 c = texelFetch(palettes,ivec2(idx,int(d.z)),0).rgb*w.w;
    if (info.z == 1.0) acc.rgb = 1.0-(1.0-acc.rgb)*(1.0-c);
    else if (info.z == 2.0) acc.rgb = max(acc.rgb,c);
    else acc.rgb += c;
  }
  result = acc;
}`
  );
}

export const displayGlsl =
  common +
  `
uniform highp usampler2D labels;
uniform highp usampler2D gates;
uniform highp sampler2D colors;

int member(ivec2 q, uint id) {
  ivec2 st = clamp(q,ivec2(0),ivec2(mask.zw)-ivec2(1));
  return int(texelFetch(labels,st,0).r == id);
}
bool sobel(ivec2 q, uint id) {
  int a=member(q+ivec2(-1,-1),id), b=member(q+ivec2(0,-1),id), c=member(q+ivec2(1,-1),id);
  int d=member(q+ivec2(-1,0),id), e=member(q+ivec2(1,0),id);
  int f=member(q+ivec2(-1,1),id), g=member(q+ivec2(0,1),id), h=member(q+ivec2(1,1),id);
  return c+2*e+h != a+2*d+f || f+2*g+h != a+2*b+c || b+d+e+g < 4;
}
${cvdShader(false)}
vec3 encode(vec3 v) {
  vec3 c = clamp(v,0.0,1.0);
  return mix(1.055*pow(c,vec3(1.0/2.4))-0.055,12.92*c,lessThanEqual(c,vec3(0.0031308)));
}
void main() {
  vec4 acc = texelFetch(hdr,ivec2(gl_FragCoord.xy),0);
  vec3 rgb = clamp(acc.rgb,0.0,1.0);
  vec2 xy = imagePos();
  if (mask.x != 0.0 && inside(xy)) {
    ivec2 q = ivec2(xy);
    uint id = texelFetch(labels,q,0).r;
    if (id != 0u) {
      uvec2 size = uvec2(textureSize(gates,0));
      if (id/size.x < size.y) {
        uint gate = texelFetch(gates,ivec2(id%size.x,id/size.x),0).r;
        if (gate != 0u) {
          vec4 c = texelFetch(colors,ivec2(int(gate),0),0);
          rgb = mix(rgb,c.rgb,c.a);
        }
      }
      if (mask.y != 0.0 && sobel(q,id)) rgb = vec3(0,1,1);
    }
  }
  if (acc.a >= 1.0) rgb = vec3(acc.a-1.0,0,1);
  result = vec4(encode(simulate(rgb,info.w)),1);
}`;
