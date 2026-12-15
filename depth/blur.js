// Finds the person in each camera frame and blurs everything else.
// Runs on the phone: no picture is sent anywhere.
import { ImageSegmenter, FilesetResolver } from './vision_bundle.mjs';

const N = 256;
const VERT = `#version 300 es
in vec2 p; out vec2 uv;
void main(){ uv = p * .5 + .5; gl_Position = vec4(p, 0., 1.); }`;
const head = `#version 300 es
precision highp float; in vec2 uv; out vec4 o;
uniform sampler2D img, mask, back; uniform vec2 dir;
`;
// Keep only background colour, weighted, so the person does not smear into the blur.
const CUT = head + `void main(){
  float w = 1. - smoothstep(.05, .5, texture(mask, uv).r);
  o = vec4(texture(img, uv).rgb * w, w); }`;
const BLUR = head + `void main(){
  vec4 s = vec4(0.); float t = 0.;
  for (int i = -12; i <= 12; i++) { float x = float(i) / 12.; float g = exp(-3. * x * x); s += texture(img, uv + dir * x) * g; t += g; }
  o = s / t; }`;
const MIX = head + `void main(){
  vec3 c = texture(img, uv).rgb; vec4 b = texture(back, uv);
  vec3 bg = mix(c, b.rgb / max(b.a, .004), smoothstep(.0, .03, b.a));
  o = vec4(mix(bg, c, smoothstep(.3, .75, texture(mask, uv).r)), 1.); }`;

export async function createBlur(canvas) {
  const gl = canvas.getContext('webgl2', { alpha: false, antialias: false, preserveDrawingBuffer: true });
  if (!gl) throw new Error('WebGL 2 is not available');
  const base = new URL('.', import.meta.url).href;
  const files = await FilesetResolver.forVisionTasks(base.replace(/\/$/, ''));
  const segmenter = await ImageSegmenter.createFromOptions(files, {
    baseOptions: { modelAssetPath: base + 'selfie_segmentation.tflite', delegate: 'CPU' },
    runningMode: 'VIDEO', outputConfidenceMasks: true, outputCategoryMask: false
  });

  const shader = (type, src) => {
    const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  };
  const program = frag => {
    const p = gl.createProgram();
    gl.attachShader(p, shader(gl.VERTEX_SHADER, VERT)); gl.attachShader(p, shader(gl.FRAGMENT_SHADER, frag));
    gl.bindAttribLocation(p, 0, 'p'); gl.linkProgram(p); gl.useProgram(p);
    ['img', 'mask', 'back'].forEach((n, i) => gl.uniform1i(gl.getUniformLocation(p, n), i));
    return { p, dir: gl.getUniformLocation(p, 'dir') };
  };
  const texture = () => {
    const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t);
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
    return t;
  };
  const cut = program(CUT), blur = program(BLUR), mix = program(MIX);
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

  const frameTex = texture(), maskTex = texture();
  const small = [0, 1].map(() => ({ tex: texture(), fb: gl.createFramebuffer() }));
  const bytes = new Uint8Array(N * N);
  let sw = 0, sh = 0, cost = 0, count = 0, stamp = 0, fresh = true;

  const input = document.createElement('canvas'); input.width = input.height = N;
  const ctx = input.getContext('2d', { willReadFrequently: true });

  function resize(w, h) {
    canvas.width = w; canvas.height = h; sw = Math.round(w / 4); sh = Math.round(h / 4); fresh = true;
    for (const s of small) {
      gl.bindTexture(gl.TEXTURE_2D, s.tex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, sw, sh, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      gl.bindFramebuffer(gl.FRAMEBUFFER, s.fb);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, s.tex, 0);
    }
  }
  function findPerson(video) {
    const t0 = performance.now();
    ctx.drawImage(video, 0, 0, N, N);
    stamp = Math.max(stamp + 1, Math.round(t0));
    segmenter.segmentForVideo(input, stamp, r => {
      const m = r.confidenceMasks[0].getAsFloat32Array(), keep = fresh ? 0 : 0.35;   // steady the edge between frames
      for (let i = 0; i < m.length; i++) bytes[i] = m[i] * 255 * (1 - keep) + bytes[i] * keep + .5;
    });
    fresh = false;
    cost = cost * .9 + (performance.now() - t0) * .1;
  }
  const bind = (unit, t) => { gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, t); };
  const draw = (fb, w, h) => { gl.bindFramebuffer(gl.FRAMEBUFFER, fb); gl.viewport(0, 0, w, h); gl.drawArrays(gl.TRIANGLES, 0, 3); };

  return {
    reset() { fresh = true; },
    // strength is 1 to 100
    render(video, strength) {
      const w = video.videoWidth, h = video.videoHeight;
      if (!w) return;
      if (canvas.width !== w || canvas.height !== h || !sw) resize(w, h);
      if (fresh || cost < 20 || count++ % 2 === 0) findPerson(video);   // slower phones: look every second frame
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
      bind(0, frameTex); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, video);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      bind(1, maskTex); gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, N, N, 0, gl.RED, gl.UNSIGNED_BYTE, bytes);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
      gl.useProgram(cut.p); draw(small[0].fb, sw, sh);
      gl.useProgram(blur.p);
      const reach = strength / 100 * Math.min(w, h) * .05;
      for (const k of [1, .6]) {
        gl.uniform2f(blur.dir, reach * k / w, 0); bind(0, small[0].tex); draw(small[1].fb, sw, sh);
        gl.uniform2f(blur.dir, 0, reach * k / h); bind(0, small[1].tex); draw(small[0].fb, sw, sh);
      }
      gl.useProgram(mix.p); bind(0, frameTex); bind(2, small[0].tex); draw(null, w, h);
    }
  };
}
