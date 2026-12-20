import { PARAM_FLOATS, parameters, type Frame } from './scene.js';
import { TexturePool, type Backend } from './textures.js';
import type { Surface } from './types.js';
import { compositeGlsl, displayGlsl, vertexGlsl } from './shaders/glsl.js';
import { hardwareFilter, type Format } from './shaders/shared.js';

function link(gl: WebGL2RenderingContext, fragment: string, names: string[]) {
  const program = gl.createProgram();
  if (!program) throw new Error('WebGL2 program allocation failed');
  try {
    for (const [kind, source] of [
      [gl.VERTEX_SHADER, vertexGlsl],
      [gl.FRAGMENT_SHADER, fragment],
    ] as const) {
      const shader = gl.createShader(kind);
      if (!shader) throw new Error('WebGL2 shader allocation failed');
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      gl.attachShader(program, shader);
      gl.deleteShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS))
        throw new Error(gl.getShaderInfoLog(shader) ?? 'GLSL compilation failed');
    }
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS))
      throw new Error(gl.getProgramInfoLog(program) ?? 'GLSL link failed');
    gl.useProgram(program);
    gl.uniformBlockBinding(program, gl.getUniformBlockIndex(program, 'Params'), 0);
    names.forEach((name, i) => gl.uniform1i(gl.getUniformLocation(program, name), i));
    return program;
  } catch (error) {
    gl.deleteProgram(program);
    throw error;
  }
}

export function webgl2Renderer(canvas: Surface): Backend {
  const gl = canvas.getContext('webgl2', {
    alpha: false,
    antialias: false,
    depth: false,
    stencil: false,
  }) as WebGL2RenderingContext | null;
  if (!gl || !(gl.getExtension('EXT_color_buffer_float') || gl.getExtension('EXT_color_buffer_half_float'))) {
    gl?.getExtension('WEBGL_lose_context')?.loseContext();
    throw new Error('WebGL2 HDR render targets unavailable');
  }
  const loseCtx = gl.getExtension('WEBGL_lose_context');
  const norm = gl.getExtension('EXT_texture_norm16');
  const u16: Format = norm ? 'r16unorm' : 'r16uint';
  const filterFloat = !!gl.getExtension('OES_texture_float_linear');
  const limits = gl.getParameter(gl.MAX_TEXTURE_SIZE) as number;
  const formats = {
    r16unorm: [norm?.R16_EXT ?? 0, gl.RED, gl.UNSIGNED_SHORT],
    r16uint: [gl.R16UI, gl.RED_INTEGER, gl.UNSIGNED_SHORT],
    r32float: [gl.R32F, gl.RED, gl.FLOAT],
    r32uint: [gl.R32UI, gl.RED_INTEGER, gl.UNSIGNED_INT],
    r8uint: [gl.R8UI, gl.RED_INTEGER, gl.UNSIGNED_BYTE],
    rgba16float: [gl.RGBA16F, gl.RGBA, gl.HALF_FLOAT],
    rgba32float: [gl.RGBA32F, gl.RGBA, gl.FLOAT],
  } as const;
  const composite = (format: Format) =>
    link(gl, compositeGlsl({ format, filterFloat }), ['hdr', 'planes', 'palettes']);
  const createdPrograms: WebGLProgram[] = [];
  let programs: { u16: WebGLProgram; f32: WebGLProgram; display: WebGLProgram };
  let buffer: WebGLBuffer | null = null;
  try {
    const u16Prog = composite(u16);
    createdPrograms.push(u16Prog);
    const f32Prog = composite('r32float');
    createdPrograms.push(f32Prog);
    const displayProg = link(gl, displayGlsl, ['hdr', 'labels', 'gates', 'colors']);
    createdPrograms.push(displayProg);
    programs = { u16: u16Prog, f32: f32Prog, display: displayProg };
    gl.disable(gl.DITHER);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    buffer = gl.createBuffer();
    if (!buffer) throw new Error('WebGL2 uniform buffer unavailable');
    gl.bindBufferBase(gl.UNIFORM_BUFFER, 0, buffer);
    gl.bufferData(gl.UNIFORM_BUFFER, PARAM_FLOATS * 4, gl.DYNAMIC_DRAW);
  } catch (error) {
    if (buffer) gl.deleteBuffer(buffer);
    createdPrograms.forEach((p) => gl.deleteProgram(p));
    loseCtx?.loseContext();
    throw error;
  }
  const pool = new TexturePool(
    {
      create({ width, height, layers, format }) {
        if (Math.max(width, height) > limits) throw new Error('Tile exceeds WebGL2 limits');
        const texture = gl.createTexture();
        if (!texture) throw new Error('WebGL2 texture allocation failed');
        let fb: WebGLFramebuffer | null = null;
        try {
          const target = layers ? gl.TEXTURE_2D_ARRAY : gl.TEXTURE_2D;
          const filter =
            layers && hardwareFilter({ format: format as Format, filterFloat }) ? gl.LINEAR : gl.NEAREST;
          gl.bindTexture(target, texture);
          gl.texParameteri(target, gl.TEXTURE_MIN_FILTER, filter);
          gl.texParameteri(target, gl.TEXTURE_MAG_FILTER, filter);
          gl.texParameteri(target, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
          gl.texParameteri(target, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
          const internal = formats[format][0];
          if (layers) gl.texStorage3D(target, 1, internal, width, height, layers);
          else gl.texStorage2D(target, 1, internal, width, height);
          if (gl.getError() !== gl.NO_ERROR) throw new Error('WebGL2 texture allocation failed');
          if (format === 'rgba16float') {
            fb = gl.createFramebuffer();
            if (!fb) throw new Error('WebGL2 HDR framebuffer allocation failed');
            gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
            gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, target, texture, 0);
            if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE)
              throw new Error('WebGL2 HDR framebuffer incomplete');
          }
          return { target, texture, fb };
        } catch (error) {
          if (fb) gl.deleteFramebuffer(fb);
          gl.deleteTexture(texture);
          throw error;
        }
      },
      write({ target, texture }, { width, height, format, layers }, data, layer) {
        const [, base, type] = formats[format];
        gl.bindTexture(target, texture);
        if (layers) gl.texSubImage3D(target, 0, 0, 0, layer, width, height, 1, base, type, data);
        else gl.texSubImage2D(target, 0, 0, 0, width, height, base, type, data);
      },
      destroy({ texture, fb }) {
        gl.deleteFramebuffer(fb);
        gl.deleteTexture(texture);
      },
    },
    { u16, f32: 'r32float' },
  );

  return {
    draw(f: Frame) {
      if (gl.isContextLost()) throw new Error('WebGL2 context lost');
      const { hdr, atlases, palettes, labels, gates, colors } = pool.sync(f);
      gl.viewport(0, 0, f.width, f.height);
      const pass = (
        i: number,
        program: WebGLProgram,
        output: WebGLFramebuffer | null,
        inputs: typeof hdr,
      ) => {
        gl.bindFramebuffer(gl.FRAMEBUFFER, output);
        gl.useProgram(program);
        gl.bufferSubData(gl.UNIFORM_BUFFER, 0, parameters(f, i));
        inputs.forEach(({ target, texture }, j) => {
          gl.activeTexture(gl.TEXTURE0 + j);
          gl.bindTexture(target, texture);
        });
        gl.drawArrays(gl.TRIANGLES, 0, 3);
      };
      if (!f.batches.length) {
        gl.bindFramebuffer(gl.FRAMEBUFFER, hdr[1]!.fb);
        gl.clearColor(0, 0, 0, 0);
        gl.clear(gl.COLOR_BUFFER_BIT);
      }
      f.batches.forEach(({ kind }, i) =>
        pass(i, programs[kind], hdr[i % 2]!.fb, [hdr[1 - (i % 2)]!, atlases[i]!, palettes]),
      );
      const n = f.batches.length;
      pass(n, programs.display, null, [hdr[1 - (n % 2)]!, labels, gates, colors]);
    },
    clear() {
      pool.clear();
    },
    dispose() {
      pool.clear();
      gl.deleteBuffer(buffer);
      Object.values(programs).forEach((program) => gl.deleteProgram(program));
      loseCtx?.loseContext();
    },
  };
}
