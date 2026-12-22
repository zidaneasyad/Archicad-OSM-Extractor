(() => {
/* ======================================================================
   Dereal land: one long landscape seen from the air (WebGL2, no libraries)

   One rule runs everything: in sunlight a thing is built, in shade it turns
   back into its drawing. Two baked pictures of the same ground are kept, the
   built one and the drawn one, and a live shade mask decides which you see.

   Shade comes from: the buildings (traced through a height map, so it turns
   and stretches with the sun as you scroll), drifting clouds, the bird that
   is the cursor, a parked cloud behind every piece of text, and nightfall.

   Usage: DerealLand.mount(section, { data, floor: '#rrggbb', still })
   ====================================================================== */
const VS = `#version 300 es
layout(location=0) in vec2 a; void main(){ gl_Position = vec4(a,0.,1.); }`;
const FS = `#version 300 es
precision highp float;
uniform sampler2D uCol0,uCol1,uCol2, uGeo0,uGeo1,uGeo2, uInk0,uInk1,uInk2, uTopo;
uniform vec3 uReady;                 // which of the three strips have arrived
uniform vec2 uRes; uniform float uPx, uV0, uW, uV, uStrip, uFirst, uTime;
uniform vec3 uSun; uniform vec3 uFloor; uniform float uDusk;
uniform vec4 uText[24]; uniform int uTexts;
uniform vec3 uTrail[26]; uniform int uTrails; uniform vec4 uBird;    // bird: x, v, heading, spread
uniform vec4 uOpen;                  // x, v, radius, strength
out vec4 o;
const float SP=.7660, CP=.6428;
float h1(vec2 p){ vec3 q=fract(vec3(p.xyx)*.1031); q+=dot(q,q.yzx+33.33); return fract((q.x+q.y)*q.z); }
float vn(vec2 p){ vec2 i=floor(p),f=fract(p),u=f*f*(3.-2.*f); return mix(mix(h1(i),h1(i+vec2(1,0)),u.x),mix(h1(i+vec2(0,1)),h1(i+vec2(1,1)),u.x),u.y); }
float fb(vec2 p){ float s=0.,a=.5; for(int i=0;i<4;i++){ s+=a*vn(p); p=mat2(1.6,1.2,-1.2,1.6)*p; a*=.5; } return s/.94; }
vec4 pick(int k, int n, vec2 uv, vec2 gx, vec2 gy){
  if(n==0) return k==0?textureGrad(uCol0,uv,gx,gy):k==1?textureGrad(uGeo0,uv,gx,gy):textureGrad(uInk0,uv,gx,gy);
  if(n==1) return k==0?textureGrad(uCol1,uv,gx,gy):k==1?textureGrad(uGeo1,uv,gx,gy):textureGrad(uInk1,uv,gx,gy);
  return k==0?textureGrad(uCol2,uv,gx,gy):k==1?textureGrad(uGeo2,uv,gx,gy):textureGrad(uInk2,uv,gx,gy);
}
/* walk toward the sun through a two-sided height map, so light passes under slabs and through arches */
float shadowAt(vec3 p){
  vec2 dir = -normalize(uSun.xz); float climb = uSun.y/length(uSun.xz), hit = 0.;
  float jit = fract(52.9829189*fract(dot(gl_FragCoord.xy, vec2(.06711056,.00583715)))), t = .03 + .035*jit;   // broken evenly, so no steps show
  for(int i=0;i<84;i++){
    vec3 q = p + vec3(-dir.x, climb, -dir.y)*t; if(q.y > 3.7) break;
    vec4 m = texture(uTopo, vec2(q.x/uW, q.z*SP/uV))*4.4 - .6;
    float in_ = min(m.r - q.y, q.y - m.g);
    hit = max(hit, smoothstep(-.040, .034 + t*.014, in_));
    if(hit > .98) break;
    t += (.030 + t*.0165)*(.82 + .36*jit);
  }
  return hit;
}
void main(){
  vec2 pg = vec2(gl_FragCoord.x, uRes.y - gl_FragCoord.y)/uPx; pg.y += uV0;
  float sv = pg.y/uStrip - uFirst; int n = int(clamp(floor(sv),0.,2.));
  vec2 uv = vec2(pg.x/uW, fract(sv)), gx = vec2(1./(uPx*uW),0.), gy = vec2(0.,1./(uPx*uStrip));
  uv.y = clamp(uv.y, .0006, .9994);
  bool inside = pg.y >= 0. && pg.y < uV; float ready = inside ? uReady[n] : 0.;
  vec3 col = pick(0,n,uv,gx,gy).rgb; vec4 geo = pick(1,n,uv,gx,gy); float ink = pick(2,n,uv,gx,gy).r * step(pg.y, uV - .04);
  float hgt = geo.b*6. - 2.;
  vec3 N; N.xz = geo.rg*2. - 1.; N.y = sqrt(max(0., 1. - dot(N.xz,N.xz)));
  vec3 P = vec3(pg.x, hgt, (pg.y + hgt*CP)/SP);
  float grain = fb(pg*3.1), wob = fb(pg*.9 + 4.), lobe = fb(pg*.46 + 11.);

  float nd = dot(N, uSun);
  float shade = 1. - smoothstep(.02, .16, nd);
  // clouds passing between the sun and the ground
  float cl = fb(pg*vec2(.115,.15) + vec2(uTime*.012, -uTime*.004)); shade = max(shade, smoothstep(.640, .668, cl + (grain - .5)*.030));
  // a cloud parked over every piece of text, so it is always read in shade
  float parked = 0., quiet = 0.;
  for(int i=0;i<uTexts;i++){ vec4 r = uText[i]; vec2 d = abs(pg - r.xy) - r.zw; float e = length(max(d,0.)) + min(max(d.x,d.y),0.); float k = e + (lobe - .5)*1.7 + (wob - .5)*.55; parked = max(parked, smoothstep(.98, .56, k + (grain - .5)*.16)); quiet = max(quiet, smoothstep(.16, -.04, e)); }
  shade = max(shade, parked);
  // the bird: ragged trail that closes up behind it, and its own shadow in front
  float tr = 0.;
  for(int i=0;i<uTrails-1;i++){ vec3 a = uTrail[i], b = uTrail[i+1]; vec2 ab = b.xy - a.xy, ap = pg - a.xy; float h = clamp(dot(ap,ab)/max(dot(ab,ab),1e-6),0.,1.); float r = mix(a.z,b.z,h); if(r > .01) tr = max(tr, smoothstep(.05, -.05, length(ap - ab*h) - r + (grain - .5)*.55*r)); }
  shade = max(shade, tr);
  if(uBird.w > 0.){ vec2 q = pg - uBird.xy; float c = cos(uBird.z), s = sin(uBird.z); q = mat2(c,-s,s,c)*q; q /= .62; float ax = abs(q.y);
    float wing = abs(q.x + ax*ax*.42 - ax*.10) - (.20 - .15*ax/uBird.w)*step(ax, uBird.w); wing = max(wing, ax - uBird.w); float body = length(q*vec2(.42,1.)) - .13; shade = max(shade, smoothstep(.02,-.02, min(wing, body))); }
  // night comes up from the end of the page
  float dusk = smoothstep(-.6, .6, (pg.y - uDusk)*.55 + (wob - .5)*2.4 + (grain - .5)*.5); shade = max(shade, dusk);
  // an opened project: its shade spreads until it holds the whole screen
  if(uOpen.w > 0.){ float d = length(pg - uOpen.xy) + (wob - .5)*1.8; shade = max(shade, smoothstep(.25, -.25, d - uOpen.z)); }

  if(shade < .985 && pg.y > 5.) shade = max(shade, shadowAt(P + N*.05));   // the costly part, only where it is still light

  // built
  vec3 lit = pow(col, vec3(.80)) * (vec3(.68,.655,.63) + vec3(.60,.545,.42)*clamp(nd*1.30, 0., 1.));
  // drawn
  vec3 paper = vec3(.047,.172,.183)*(.90 + .22*N.y) + vec3(.012,.020,.018)*(grain - .5)*2.;
  float hush = 1. - .86*quiet;                                         // the drawing steps back behind words
  vec3 drawn = mix(paper, vec3(1.,.945,.84), clamp(ink*(.92 - .28*dusk),0.,1.)*hush);
  if(uOpen.w > 0.) drawn = mix(drawn, vec3(.047,.160,.172), uOpen.w*.93);
  vec3 c = mix(lit, drawn, shade);
  c = mix(pg.y >= uV ? paper : uFloor, c, ready);
  // you arrive through the last of the cloud
  float m = smoothstep(11.2, 7.6, pg.y + (fb(pg*vec2(.42,.55) + vec2(uTime*.02,0.)) - .5)*6.);
  c = mix(c, uFloor, max(m, smoothstep(2.,.5,pg.y)));
  c += (h1(gl_FragCoord.xy) - .5)*.014*smoothstep(1.,8.,pg.y);
  o = vec4(c,1.);
}`;

window.DerealLand = {
  mount(host, { data, floor = '#b8471a', still = false }) {
    const canvas = host.querySelector('canvas'), gl = canvas.getContext('webgl2', { antialias: false, alpha: false, powerPreference: 'high-performance' });
    if (!gl) return null;
    const mk = (t, s) => { const x = gl.createShader(t); gl.shaderSource(x, s); gl.compileShader(x); if (!gl.getShaderParameter(x, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(x)); return x; };
    const P = gl.createProgram(); gl.attachShader(P, mk(gl.VERTEX_SHADER, VS)); gl.attachShader(P, mk(gl.FRAGMENT_SHADER, FS)); gl.linkProgram(P);
    if (!gl.getProgramParameter(P, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(P)); gl.useProgram(P);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1,-1, 3,-1, -1,3]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    const U = {}, u = n => U[n] ?? (U[n] = gl.getUniformLocation(P, n));
    const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches; still = still || reduced;
    const aniso = gl.getExtension('EXT_texture_filter_anisotropic');
    const blank = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, blank); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([128,128,85,255]));

    let L, set = '', strips = {}, topo = blank, dirty = true, pxu = 90, w = 0, h = 0, scale = 1;
    const load = (src, mip, done) => { const im = new Image(); im.decoding = 'async'; im.onload = () => {
        const t = gl.createTexture(); gl.activeTexture(gl.TEXTURE15); gl.bindTexture(gl.TEXTURE_2D, t);
        gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, im);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        if (mip) { gl.generateMipmap(gl.TEXTURE_2D); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR); } else gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        done(t); dirty = true; if (still) request(); }; im.src = src; };
    const strip = i => { if (i < 0 || i >= L.n || strips[i]) return; const s = strips[i] = { at: 0, got: 0 };
      ['c','g','i'].forEach(k => load(`${L.dir}/${k}${i}.webp`, true, t => { s[k] = t; if (++s.got === 3) s.at = performance.now(); })); };
    const choose = () => { const k = host.clientWidth < 820 ? 'mobile' : 'desktop'; if (k === set) return; set = k; L = data[k]; strips = {}; topo = blank; load(`${L.dir}/top.webp`, false, t => topo = t);
      host.dataset.layout = k; host.style.setProperty('--V', L.V); host.dispatchEvent(new CustomEvent('layout', { detail: L })); };

    /* text blocks, measured in page units */
    let texts = [];
    const measure = () => { const b = host.getBoundingClientRect(); texts = [...host.querySelectorAll('[data-shade]')].filter(e => e.offsetWidth).map(e => { const r = e.getBoundingClientRect(); return [(r.left + r.width/2 - b.left)/pxu, (r.top + r.height/2 - b.top)/pxu, r.width/2/pxu, r.height/2/pxu]; }); dirty = true; };
    const size = () => { choose(); pxu = host.clientWidth / L.W; host.style.setProperty('--u', pxu + 'px'); const d = Math.min(devicePixelRatio || 1, 1.6) * scale; w = Math.round(canvas.clientWidth*d); h = Math.round(canvas.clientHeight*d); if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; } measure(); };

    /* the bird */
    const bird = { on: false, x: 0, v: 0, tx: 0, ty: 0, a: 0, trail: [], flap: 0 };
    const point = e => { if (e.pointerType === 'touch') return; bird.cx = e.clientX; bird.cy = e.clientY; if (!bird.on) { bird.on = true; bird.fresh = true; } };
    const open = { x: 0, v: 0, r: 0, to: 0, s: 0 };
    const hex = [1,3,5].map(i => parseInt(floor.slice(i, i+2), 16)/255);

    const sunAt = v => { // a whole afternoon passes on the way down
      const k = Math.min(1, Math.max(0, v / L.V)), a = (18 + 148*(k*k*(3 - 2*k)*.55 + k*.45)) * Math.PI/180, e = (27 - 9*k) * Math.PI/180;
      return [-Math.cos(a)*Math.cos(e), Math.sin(e), -Math.sin(a)*Math.cos(e)]; };

    function draw(t, dt) {
      const top = -host.getBoundingClientRect().top / pxu, view = canvas.clientHeight / pxu, first = Math.max(0, Math.min(L.n - 1, Math.floor(Math.max(0, top)/L.strip)));
      for (let i = first - 1; i <= first + 3; i++) strip(i);
      gl.useProgram(P); gl.viewport(0, 0, w, h);
      const ready = [0,1,2].map(k => { const s = strips[first + k], ok = s && s.got === 3; ['c','g','i'].forEach((m, j) => { const n = j*3 + k; gl.activeTexture(gl.TEXTURE0 + n); gl.bindTexture(gl.TEXTURE_2D, ok ? s[m] : blank); gl.uniform1i(u(['uCol','uGeo','uInk'][j] + k), n); }); return ok ? (still ? 1 : Math.min(1, (performance.now() - s.at)/500)) : 0; });
      gl.activeTexture(gl.TEXTURE9); gl.bindTexture(gl.TEXTURE_2D, topo); gl.uniform1i(u('uTopo'), 9);
      gl.uniform3fv(u('uReady'), topo === blank ? [0,0,0] : ready); gl.uniform2f(u('uRes'), w, h); gl.uniform1f(u('uPx'), pxu * w/canvas.clientWidth); gl.uniform1f(u('uV0'), top);
      gl.uniform1f(u('uW'), L.W); gl.uniform1f(u('uV'), L.V); gl.uniform1f(u('uStrip'), L.strip); gl.uniform1f(u('uFirst'), first); gl.uniform1f(u('uTime'), t);
      gl.uniform3fv(u('uSun'), sunAt(top + view*.5)); gl.uniform3fv(u('uFloor'), hex); gl.uniform1f(u('uDusk'), L.dusk);
      const near = texts.filter(r => r[1] + r[3] > top - 2 && r[1] - r[3] < top + view + 2).slice(0, 24); gl.uniform1i(u('uTexts'), near.length); if (near.length) gl.uniform4fv(u('uText[0]'), near.flat());
      // bird
      let spread = 0;
      if (bird.on) { const b = host.getBoundingClientRect(); bird.tx = (bird.cx - b.left)/pxu; bird.ty = (bird.cy - b.top)/pxu; if (bird.fresh) { bird.x = bird.tx; bird.v = bird.ty; bird.fresh = false; }
        const f = 1 - Math.exp(-dt*9), dx = (bird.tx - bird.x)*f, dy = (bird.ty - bird.v)*f; bird.x += dx; bird.v += dy; const sp = Math.hypot(dx, dy)/Math.max(dt, .001);
        if (sp > .5) { let d = Math.atan2(dy, dx) - bird.a; d = Math.atan2(Math.sin(d), Math.cos(d)); bird.a += d*(1 - Math.exp(-dt*8)); }
        bird.flap += dt*(3 + Math.min(9, sp*1.1)); spread = 1 + .22*Math.sin(bird.flap);
        const l = bird.trail[0]; if (!l || Math.hypot(bird.x - l.x, bird.v - l.v) > .22) bird.trail.unshift({ x: bird.x, v: bird.v, age: 0, r: Math.min(1, sp/5) }); }
      bird.trail.forEach(p => p.age += dt); bird.trail = bird.trail.filter(p => p.age < 2.6).slice(0, 25);
      const tr = bird.on ? [{ x: bird.x, v: bird.v, age: 0, r: bird.trail[0]?.r ?? 0 }, ...bird.trail] : bird.trail;
      gl.uniform1i(u('uTrails'), tr.length); if (tr.length) gl.uniform3fv(u('uTrail[0]'), tr.flatMap(p => [p.x, p.v, .62*p.r*Math.min(1, .35 + p.age*4)*Math.pow(Math.max(0, 1 - p.age/2.6), .7)]));
      gl.uniform4f(u('uBird'), bird.x, bird.v, -bird.a, spread);
      if (open.to || open.r > .02) { const goal = open.to ? Math.hypot(L.W, view)*1.15 : 0; open.r = still ? goal : open.r + (goal - open.r)*(1 - Math.exp(-dt*(open.to ? 3.4 : 5))); open.s += ((open.to ? 1 : 0) - open.s)*(still ? 1 : 1 - Math.exp(-dt*4)); }
      gl.uniform4f(u('uOpen'), open.x, open.v, open.r, open.r > .02 ? Math.max(.001, open.s) : 0);
      gl.drawArrays(gl.TRIANGLES, 0, 3); dirty = false;
    }
    let seen = false, last = 0, raf = 0, slow = 0, count = 0;
    const loop = now => { raf = requestAnimationFrame(loop); if (!seen || document.hidden) { last = now; return; } if (now - last < 24) return; const dt = Math.min(.1, (now - last)/1000);
      if (++count > 40 && now - last < 300) { slow = slow*.94 + (now - last)*.06; if (slow > 46 && scale > .5) { scale = Math.max(.5, scale*.8); slow = 30; count = 0; size(); } } last = now; draw(now/1000, dt); };
    const request = () => { cancelAnimationFrame(raf); raf = requestAnimationFrame(() => draw(30, .033)); };
    const ro = new ResizeObserver(() => { size(); if (still) request(); }); ro.observe(host);
    new IntersectionObserver(e => { seen = e[0].isIntersecting; }, { rootMargin: '20% 0px' }).observe(host);
    size(); document.fonts?.ready.then(() => { measure(); if (still) request(); });
    if (still) { addEventListener('scroll', request, { passive: true }); request(); } else { addEventListener('pointermove', point, { passive: true }); document.documentElement.addEventListener('pointerleave', () => bird.on = false); loop(0); }
    return { measure, open(x, v) { Object.assign(open, { x, v, to: 1 }); if (open.r < .05) open.r = .3; if (still) request(); }, close() { open.to = 0; if (still) { open.r = 0; request(); } }, bird, get layout() { return L; }, get unit() { return pxu; }, request };
  }
};
})();
