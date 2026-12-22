(() => {
/* ======================================================================
   Golden Ember Sky: painterly cumulonimbus (WebGL2, no dependencies)

   How it works
   1. compose() grows a cloud from a seed: big heads, each carrying smaller
      lobes. BAKE writes that envelope once into a 3D distance texture.
   2. NOISE writes one tileable 3D texture: R = rounded Worley domes,
      GBA = smooth noise for warping.
   3. CLOUD sphere-traces the envelope, displaced by five nested sizes of
      dome. That gives crisp, scalloped billows that overlap cleanly. Light
      is still volumetric: optical depth toward the sun with a multiple
      scattering approximation. Deep gaps fill with glowing haze, never black.
   4. RESOLVE is temporal anti-aliasing, PRESENT adds brushwork and grain.
   5. WAKE: the cursor is a small bird flying through the cloud. It cuts a
      channel in the actual surface, tears off soft shreds of vapour along its path, and the gap closes.

   6. DESCENT: call sky.descend(0..1) as the page scrolls. The camera sinks and
      cloud-shaped mist rises until the canvas is exactly the `floor` colour, so
      a page section in that colour can follow with no visible seam.
   7. BACKDROP: an optional drawing (such as a wordmark) placed in the sky,
      behind the cloud and in front of nothing.

   Usage: EmberSky.mount(containerEl, { seed, speed, quality, fps, paint, detail,
            wake, floor: '#rrggbb', backdrop: (ctx, width, height) => {} })
   ====================================================================== */

const BOX_MIN = [-1.75, -.72, -.5], BOX_MAX = [1.75, .62, .5];
const SDF_DIM = [320, 128, 96];
const NOISE_N = 128, CELLS = 8;
const RANGE = .2;

const VS = `#version 300 es
layout(location=0) in vec2 a; void main(){ gl_Position = vec4(a,0.,1.); }`;

const COMMON = `
vec3 hash33(vec3 p){
  p = fract(p * vec3(.1031,.1030,.0973));
  p += dot(p, p.yxz + 33.33);
  return fract((p.xxy + p.yxx) * p.zyx);
}
float hash12(vec2 p){
  vec3 p3 = fract(vec3(p.xyx) * .1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}
`;

/* ---------- tileable noise volume, one slice per draw ---------- */
const NOISE_FS = `#version 300 es
precision highp float;
uniform float uLayer;
out vec4 o;
${COMMON}
float dome(vec3 uv, float n){
  vec3 q = uv*n, id = floor(q), f = q - id;
  float md = 4.;
  for(int z=-1;z<=1;z++) for(int y=-1;y<=1;y++) for(int x=-1;x<=1;x++){
    vec3 c = vec3(x,y,z);
    vec3 d = c + .1 + .8*hash33(mod(id + c, n) + 7.13) - f;
    md = min(md, dot(d,d));
  }
  return clamp(1. - md, 0., 1.);       // round on top, sharp crease between cells
}
vec3 smoothN(vec3 uv, float n){
  vec3 q = uv*n, i = floor(q), f = q - i, u = f*f*f*(f*(f*6.-15.)+10.);
  vec3 r = vec3(0.);
  for(int k=0;k<8;k++){
    vec3 c = vec3(k&1, (k>>1)&1, (k>>2)&1);
    vec3 w = mix(1.-u, u, c);
    r += hash33(mod(i + c, n) + 41.7) * w.x*w.y*w.z;
  }
  return r;
}
void main(){
  vec3 uv = vec3(gl_FragCoord.xy, uLayer + .5) / ${NOISE_N}.;
  o = vec4(dome(uv, ${CELLS}.), smoothN(uv,4.)*.65 + smoothN(uv,8.)*.35);
}`;

/* ---------- bake the composition into a distance texture ---------- */
const BAKE_FS = `#version 300 es
precision highp float;
uniform highp sampler2D uBlobs; uniform int uCount;
uniform float uLayer; uniform vec3 uDim, uMin, uMax;
out vec4 o;
void main(){
  vec3 p = mix(uMin, uMax, vec3(gl_FragCoord.xy, uLayer + .5) / uDim);
  float d = 1e3;
  for(int i=0;i<uCount;i++){
    vec4 b = texelFetch(uBlobs, ivec2(i,0), 0);
    float s = length(p - b.xyz) - b.w, k = b.w * (b.w > .125 ? .38 : .20);   // big heads melt together, small lobes stay creased
    float h = max(k - abs(d-s), 0.)/k;
    d = min(d,s) - h*h*k*.25;
  }
  o = vec4(clamp(.5 + d / ${(2*RANGE).toFixed(3)}, 0., 1.));
}`;

/* ---------- the clouds ---------- */
const CLOUD_FS = `#version 300 es
precision highp float;
precision highp sampler3D;
uniform sampler3D uEnv, uNoise;
uniform vec2 uRes, uJit;
uniform float uTime, uZoom, uDetail;
uniform float uCam, uMist; uniform vec3 uFloor;       // descent: camera drop, mist level, page colour
uniform vec3 uSun, uMin, uMax;
uniform sampler2D uWake; uniform float uWakeAmt;
uniform sampler2D uVapor; uniform float uVaporAmt;     // soft shreds torn off by the cursor

out vec4 o;
${COMMON}
const mat3 R1 = mat3(.80,.36,-.48, -.60,.48,-.64, 0.,.80,.60);

float env(vec3 p){
  vec3 u = (p - uMin) / (uMax - uMin);
  return (texture(uEnv, u).r - .5) * ${(2*RANGE).toFixed(3)};
}

/* smoother lookup for shading: hides the voxel grid */
float envSoft(vec3 p){
  vec2 k = vec2(1.,-1.) * .0062;
  return .25*(env(p + k.xyy) + env(p + k.yyx) + env(p + k.yxy) + env(p + k.xxx));
}

vec4 gDome;      // dome heights of the last map() call, large to small
float gBusy;     // how worked-up the surface is here
vec2  gWake;     // cut and torn rim left by the cursor
bool  gTouched = false;   // did the bird pass near this pixel? Everywhere else is left exactly alone

/* envelope pushed out by nested domes: lobes on lobes on lobes */
float map(vec3 p, int oct){
  float e = env(p);
  float reach = gTouched ? .012 : 0.;
  if(e > .090 + reach) return e - .072 - reach;                            // farther out than any billow can reach
  vec3 w = p - vec3(.0007, .0028, -.0015) * uTime;          // rising, and swelling toward us
  vec4 n = texture(uNoise, w*.42);
  w += (n.gba - .5) * .10;
  w += .010*sin(w.yzx*vec3(31.,37.,29.)) + .004*sin(w.zxy*vec3(83.,71.,77.));   // no crease runs straight
  w.y *= 1.18;                                             // shells a little wider than tall
  gBusy = smoothstep(.36, .60, n.b);
  float amp = uDetail * mix(.45, 1.15, gBusy);
  float torn = 0.; gWake = vec2(0.);
  if(gTouched){
    // ragged, not a clean tube: the cut follows the grain of the cloud
    vec3 rag = texture(uNoise, w*2.1 + .2).gba - .5;
    vec2 wk = texture(uWake, (p.xy + rag.xy*.066 - uMin.xy) / (uMax.xy - uMin.xy)).ga * uWakeAmt;
    torn = max(wk.y - wk.x, 0.); gWake = vec2(wk.x, torn);
    e += .016*torn;                                                // shave thin leftovers instead of leaving strips
    amp = mix(amp, 1.7*uDetail, max(wk.x, wk.y)*.9);              // freshly torn cloud is busier
  }
  const float K = 1. / ${CELLS}.;
  gDome = vec4(.5);
  gDome.x = texture(uNoise, w * (K/.150)).r;
  float d = e - .064 * (gDome.x - .45);
  if(gTouched && gWake.x + torn > .004){
    // whole billows get knocked out, their neighbours mostly stay: patchy, never a clean tube
    float grain = smoothstep(.34, .60, texture(uNoise, w*1.9 + .4).g);
    d += gWake.x * (.012 + .040*grain);
  }
  if(oct < 2) return d;
  if(d > (gTouched ? .062 : .052)) return d - (gTouched ? .020 : .014);                            // nothing finer grows this far out
  amp *= 1. - smoothstep(.020, .046, d);                   // small lobes only grow on big ones: no loose specks
  w = R1*w;
  gDome.y = texture(uNoise, w * (K/.066) + .31).r;
  d -= (.036 * amp + .012*torn) * (gDome.y - .45);
  if(oct < 3) return d;
  if(d > (gTouched ? .030 : .024)) return d - (gTouched ? .017 : .013);
  w = R1*w;
  gDome.z = texture(uNoise, w * (K/.030) + .67).r;
  d -= .0150 * amp * (gDome.z - .45);
  if(oct < 4) return d;
  if(d > .008) return d - .0036;
  w = R1*w;
  gDome.w = texture(uNoise, w * (K/.0135) + .13).r;
  d -= .0054 * amp * (gDome.w - .45);
  return d;
}

vec3 normalAt(vec3 p, float h, int oct){
  vec2 k = vec2(1.,-1.);
  return normalize(k.xyy*map(p + k.xyy*h, oct) + k.yyx*map(p + k.yyx*h, oct)
                 + k.yxy*map(p + k.yxy*h, oct) + k.xxx*map(p + k.xxx*h, oct));
}

vec3 ramp(float x){
  const vec3 C[9] = vec3[9](
    vec3(.290,.090,.078), vec3(.490,.157,.102), vec3(.690,.255,.114),
    vec3(.835,.396,.145), vec3(.925,.545,.208), vec3(.965,.686,.314),
    vec3(.988,.808,.490), vec3(.996,.906,.700), vec3(1.0,.976,.918));
  x = clamp(x,0.,1.)*8.;
  int i = int(min(floor(x),7.));
  return mix(C[i], C[i+1], x-float(i));
}

float vnoise(vec2 p){
  vec2 i = floor(p), f = fract(p); vec2 u = f*f*(3.-2.*f);
  return mix(mix(hash12(i), hash12(i+vec2(1,0)), u.x), mix(hash12(i+vec2(0,1)), hash12(i+vec2(1,1)), u.x), u.y);
}
float fbm2(vec2 p){ float s=0., a=.5; for(int i=0;i<4;i++){ s += a*vnoise(p); p = mat2(1.6,1.2,-1.2,1.6)*p; a*=.5; } return s; }

vec3 skyCol(vec2 p){
  float y = p.y;
  vec3 top  = vec3(.039,.149,.157), hi = vec3(.060,.225,.232), mid = vec3(.112,.318,.312);
  vec3 dust = vec3(.553,.338,.224), low = vec3(.800,.410,.190);
  vec3 c = mix(low, dust, smoothstep(-.42,-.27,y));
  c = mix(c, mid,  smoothstep(-.29,-.06,y));
  c = mix(c, hi,   smoothstep(-.04, .22,y));
  c = mix(c, top,  smoothstep( .20, .56,y));
  c *= .93 + .14*fbm2(p*vec2(1.1,1.7) + vec2(uTime*.004, 0.));
  return c;
}

/* light left after passing through cloud toward the sun: soft, never black */
float sunlight(vec3 p, vec3 L){
  float od = 0., s = .012, ds = .020;
  for(int j=0;j<6;j++){
    float d = map(p + L*(s + ds*.5), 2);
    od += smoothstep(.012, -.030, d) * ds;
    s += ds; ds *= 1.55;
  }
  return .50*exp(-od*34.) + .30*exp(-od*9.) + .20*exp(-od*2.4);
}

void paintCloud(){
  vec2 p = (gl_FragCoord.xy + uJit - .5*uRes) / uRes.y;
  vec2 q = p / uZoom + vec2(0., (1. - uZoom) * .42 - uCam);
  float px = 1. / (uRes.y * uZoom);
  vec3 sky = skyCol(p - vec2(0., uCam*.35));

  vec3 L = normalize(uSun), rd = vec3(0.,0.,1.);
  float t = 0., tMax = uMax.z - uMin.z, near = 1e3, tNear = 0.;
  bool hit = false;
  if(uWakeAmt > 0.){
    vec2 wuv = (q - uMin.xy)/(uMax.xy - uMin.xy), r = .045/(uMax.xy - uMin.xy); float m = 0.;
    for(int j=-1;j<=1;j++) for(int i=-1;i<=1;i++){ vec4 w = texture(uWake, wuv + r*vec2(i,j)); m = max(m, max(w.g, w.a)); }
    gTouched = m > .004;
  }
  float slope = gTouched ? .40 : .72;   // walls of the cut are steep

  for(int i=0;i<(gTouched ? 130 : 110);i++){
    float d = map(vec3(q, uMin.z + t), 4);
    if(d < near){ near = d; tNear = t; }
    if(d < px*.6){ hit = true; break; }
    t += max(d * slope, px*.7);
    if(t > tMax) break;
  }
  // soft skin: rays that just graze the cloud pick up a thin translucent edge
  float skin = px*1.4 + .0016 + .006*clamp(gWake.x + gWake.y, 0., 1.);   // torn edges are wispy
  float A = hit ? 1. : 1. - smoothstep(0., skin, near);
  if(A <= 0.){ o = vec4(sky, 0.); return; }

  vec3 P = vec3(q, uMin.z + (hit ? t : tNear));
  vec3 n  = normalAt(P, max(px*.9, .0011), 4);
  vec3 nb = normalAt(P, .016, 2);
  map(P, 4);
  vec4 dm = gDome; float busy = gBusy; vec2 wake = gWake;

  float sun = sunlight(P + nb*.006, L);
  float wrapB = clamp(dot(nb, L)*.55 + .45, 0., 1.);
  float wrapF = clamp(dot(n,  L)*.60 + .40, 0., 1.);

  // openness: how much sky this point sees, at two sizes
  float o1 = smoothstep(-.15, 1.1, envSoft(P + nb*.05) / .05);
  float o2 = smoothstep(-.15, 1.1, envSoft(P + normalize(nb + vec3(0.,.5,-.6))*.16) / .16);
  float open = .45*o1 + .55*o2;
  // light bounces around inside a gap, so it glows instead of going dark
  float gap = smoothstep(.75, .10, open);
  sun = mix(sun, max(sun, .52), max(gap, wake.x));

  // creases between billows, drawn as thin warm lines
  vec3 cr = 1. - smoothstep(vec3(.10,.12,.12), vec3(.50,.52,.55), dm.yzw);
  float crease = (cr.x*.45 + cr.y*.35 + cr.z*.20) * mix(.5, 1., busy);

  float hgt = smoothstep(-.52, .40, q.y);
  // tops are crisp and scalloped, undersides and gaps dissolve into smooth mist
  float patchy = fbm2(q*3.1 + vec2(uTime*.004, 3.));
  float mist = clamp(smoothstep(.22, -.42, nb.y + (patchy - .47)*.9)*.85 + gap*.6 + smoothstep(-.05,.30,P.z)*.3 + wake.x*.22, 0., .92);
  crease *= 1. - mist;
  float v = .14 + .16*hgt
          + sun * (.20*wrapB + .34*mix(wrapF, wrapB*.92, mist)) * mix(.60, 1.08, hgt)
          + .07*max(o1, gap*.6) + .07*max(o2, gap*.6)
          - .10*crease;
  // thin sunlit rims glow
  float rim = pow(1. - clamp(-n.z, 0., 1.), 2.5) * clamp(dot(n.xy, normalize(L.xy))*.7 + .4, 0., 1.);
  v += rim * .12 * sun;

  vec3 cc = ramp(v);
  cc *= mix(vec3(1.), vec3(.95,.80,.62), crease*.55);      // creases stay warm, not grey
  // haze gathers in the deep gaps and low down, lit from within
  vec3 glow = ramp(.42 + .32*hgt);
  float far = smoothstep(-.02, .34, P.z) * .38;
  // long veils of dust drifting across the lower half
  float veil = smoothstep(.40, .72, fbm2(vec2(q.x*1.5 + q.y*.8, q.y*5.2 - q.x*.7) + vec2(uTime*.008, 0.)));
  float lowH = smoothstep(-.02, -.50, q.y) * (.22 + .62*veil);
  cc = mix(cc, glow, clamp(gap*.35 + far + mist*.46, 0., .74));
  cc = mix(cc, vec3(.84,.37,.14), clamp(lowH, 0., .7));
  cc *= mix(vec3(1.), vec3(.86,.66,.58), smoothstep(-.30, -.58, q.y));   // ember settles at the bottom

  o = vec4(mix(sky, cc, A), A);
}

/* thickness of the torn vapour: soft where thin, lumpy like cloud where thick */
float shred(vec2 q){
  float a = texture(uVapor, (q - uMin.xy)/(uMax.xy - uMin.xy)).r * uVaporAmt;
  if(a < .004) return 0.;
  vec3 w = R1*vec3(q, .21 + uTime*.004);
  float soft = dot(texture(uNoise, w*5.3).gba, vec3(.40,.35,.25));
  float lump = texture(uNoise, R1*w*(.125/.019) + .3).r;
  // thin vapour comes apart first, the thick middle holds together longest
  return max(a*(.55 + .95*soft + .45*lump) - .16*(1. - lump) - .02, 0.);
}
/* mist welling up from below, with a billowing front edge */
float gFold = 0.;      // light and dark folds inside the mist
float mistAt(vec2 p){
  if(uMist <= 0.) return 0.;
  if(uMist >= 1.) return 1.;
  vec3 w = vec3(p.x, p.y - uMist*.55, .3 + uTime*.006);
  vec3 n = texture(uNoise, w*.55).gba - .5;
  w.xy += n.xy*.16;
  float b = texture(uNoise, w*(.125/.24)).r*.55 + texture(uNoise, R1*w*(.125/.10)).r*.30 + texture(uNoise, R1*R1*w*(.125/.045)).r*.15;
  float front = mix(-.98, 1.05, pow(uMist, 1.2));                    // where the mist has reached
  float edge = p.y - front - (b - .5)*.62;
  float m = smoothstep(.34, -.30, edge);
  vec3 f1 = texture(uNoise, vec3(p.x*.55, p.y*1.0 - uMist*.6, .6 + uTime*.004)).gba, f2 = texture(uNoise, vec3(p.x*1.5, p.y*2.7 - uMist*1.7, .1 + uTime*.008)).gba;
  gFold = (f1.x*.62 + f2.y*.38 - .5) * (1. - smoothstep(.72, .98, uMist));      // calm and flat by the time the page takes over
  return max(m, smoothstep(.90, 1., uMist));
}
void addVapor(){
  if(uVaporAmt <= 0.) return;
  vec2 q = (gl_FragCoord.xy + uJit - .5*uRes) / uRes.y / uZoom + vec2(0., (1. - uZoom) * .42 - uCam);
  vec3 L = normalize(uSun);
  float under = shred(q - vec2(.0055, -.0065));               // a breath of shade on the cloud behind
  o.rgb *= 1. - vec3(.03,.10,.17)*smoothstep(0., .8, under)*smoothstep(.28, .34, dot(o.rgb, vec3(.4,.4,.2)));
  float h = shred(q);
  if(h <= 0.) return;
  float e = .0030;
  vec3 n = normalize(vec3(h - shred(q + vec2(e,0.)), h - shred(q + vec2(0.,e)), -.34));
  float lit = clamp(dot(n, L)*.6 + .42, 0., 1.), hgt = smoothstep(-.52, .40, q.y);
  vec3 cc = ramp(.38 + .22*hgt + .44*lit*mix(.80, 1.05, hgt));
  float va = smoothstep(0., .85, h)*.88;
  o = vec4(mix(o.rgb, cc, va), max(o.a, va));
}
void main(){
  vec2 p = (gl_FragCoord.xy + uJit - .5*uRes) / uRes.y;
  float m = mistAt(p);
  vec3 fold = gFold * vec3(.46, .34, .20);
  if(m > .997){ o = vec4(uFloor + fold, 1.); return; }              // fully inside: nothing left to trace
  paintCloud();
  addVapor();
  if(m > 0.){
    // the mist is still lit where it is thin, and settles to the page colour
    vec3 lit = mix(vec3(.93,.50,.20), uFloor, smoothstep(.15, .95, m)) + fold;
    o = vec4(mix(o.rgb, lit, m), max(o.a, m));
  }
}`;

/* ---------- the wake left by the cursor, a small 2D field in cloud space ----------
   R cut (target)  G cut (shown)  B rim (target)  A rim (shown) */
const WAKE_FS = `#version 300 es
precision highp float;
uniform sampler2D uPrev; uniform vec2 uDim; uniform vec4 uSeg[4]; uniform float uHit, uDt;
out vec4 o;
void main(){
  vec2 uv = gl_FragCoord.xy / uDim, ts = 1. / uDim;
  vec4 c = texture(uPrev, uv);
  vec4 b = .25*(texture(uPrev, uv + ts*vec2(1,0)) + texture(uPrev, uv - ts*vec2(1,0))
              + texture(uPrev, uv + ts*vec2(0,1)) + texture(uPrev, uv - ts*vec2(0,1)));
  c = mix(c, b, min(.9, uDt*2.2));                                  // edges soften as it heals
  c.rb = max(c.rb * exp(-uDt*vec2(.55,.75)) - uDt*.03, 0.);         // and the gap slowly closes
  vec2 p = mix(vec2(${BOX_MIN[0].toFixed(2)}, ${BOX_MIN[1].toFixed(2)}), vec2(${BOX_MAX[0].toFixed(2)}, ${BOX_MAX[1].toFixed(2)}), uv);
  float d = 1e3;
  for(int i=0;i<4;i++){
    vec2 ab = uSeg[i].zw - uSeg[i].xy, ap = p - uSeg[i].xy;
    d = min(d, length(ap - ab*clamp(dot(ap,ab)/max(dot(ab,ab),1e-8), 0., 1.)));
  }
  c.r = max(c.r, uHit * smoothstep(.023, .005, d));
  c.b = max(c.b, uHit * smoothstep(.049, .019, d));
  c.g += (c.r - c.g) * (1. - exp(-uDt*(c.r > c.g ? 16. : 5.)));
  c.a += (c.b - c.a) * (1. - exp(-uDt*(c.b > c.a ? 7. : 4.)));      // the rim billows up a moment later
  o = c;
}`;

/* ---------- vapour torn off by the bird: a tiny smoke simulation ----------
   R how much  GB which way it is drifting. It is laid down along the real curved
   path, carried by the push it got, stirred by turbulence, and thins out. */
const VAPOR_FS = `#version 300 es
precision highp float;
precision highp sampler3D;
uniform sampler2D uPrev; uniform sampler3D uNoise;
uniform vec2 uDim; uniform vec4 uSeg[4]; uniform vec4 uLay[4];   // uLay: amount at start, at end, drift xy
uniform vec2 uFar[4];                                                // distance flown at start, at end
uniform float uDt, uClock;
out vec4 o;
void main(){
  vec2 uv = gl_FragCoord.xy / uDim;
  vec2 lo = vec2(${BOX_MIN[0].toFixed(2)}, ${BOX_MIN[1].toFixed(2)}), size = vec2(${(BOX_MAX[0]-BOX_MIN[0]).toFixed(2)}, ${(BOX_MAX[1]-BOX_MIN[1]).toFixed(2)});
  vec2 p = lo + size*uv;
  vec2 stir = (texture(uNoise, vec3(p*1.5, uClock*.05)).gb - .5)*.10 + (texture(uNoise, vec3(p*4.3, .4 + uClock*.08)).gb - .5)*.09;
  vec2 vel = texture(uPrev, uv).gb;
  vec4 c = texture(uPrev, uv - (vel + stir + vec2(0.,.006))*uDt/size);
  c.r = max(c.r*exp(-uDt*.30) - uDt*.085, 0.);
  c.gb *= exp(-uDt*2.4);
  for(int i=0;i<4;i++){
    vec2 ab = uSeg[i].zw - uSeg[i].xy, ap = p - uSeg[i].xy;
    float h = clamp(dot(ap,ab)/max(dot(ab,ab),1e-8), 0., 1.), d = length(ap - ab*h);
    float amt = mix(uLay[i].x, uLay[i].y, h), far = mix(uFar[i].x, uFar[i].y, h);
    if(amt > .003 && d < .034){
      // a bundle of fine strands running along the curve, each starting and ending in its own place
      float side = d * sign(ab.x*ap.y - ab.y*ap.x), a = 0.;
      for(int j=0;j<6;j++){
        float k = float(j);
        float off = (k - 2.5)*.0062 + .0050*sin(far*(19. + 4.*k) + k*2.1);
        float on = smoothstep(.02, .85, .62*sin(far*(14. + 3.1*k) + k*4.3) + .38*sin(far*(37. + 5.*k) + k));
        float wide = .0032 + .0034*on;
        a = max(a, on * exp(-(side-off)*(side-off)/(wide*wide)));
      }
      c.r = max(c.r, amt*a);
    }
    c.gb = mix(c.gb, uLay[i].zw, step(1e-5, dot(ab,ab)) * smoothstep(.060, .010, d) * .55);
  }
  o = c;
}`;

/* ---------- temporal anti-aliasing with neighbourhood clamp ---------- */
const RESOLVE_FS = `#version 300 es
precision highp float;
uniform sampler2D uCur, uHist; uniform float uBlend, uShift;   // uShift: how far the picture moved up, in pixels
out vec4 o;
void main(){
  ivec2 c = ivec2(gl_FragCoord.xy), m = textureSize(uCur,0) - 1;
  vec4 cur = texelFetch(uCur, c, 0), lo = cur, hi = cur;
  for(int y=-1;y<=1;y++) for(int x=-1;x<=1;x++){
    vec4 s = texelFetch(uCur, clamp(c + ivec2(x,y), ivec2(0), m), 0);
    lo = min(lo, s); hi = max(hi, s);
  }
  vec4 h = uShift == 0. ? texelFetch(uHist, c, 0) : texture(uHist, (gl_FragCoord.xy - vec2(0., uShift)) / vec2(m + 1));
  o = mix(clamp(h, lo, hi), cur, uBlend);
}`;

/* ---------- present: brushwork (Kuwahara), sharpen, grain ---------- */
const PRESENT_FS = `#version 300 es
precision highp float;
uniform sampler2D uImg, uBack; uniform vec2 uSrc, uDst; uniform float uPaint, uBackOn, uBackRise, uGrain;
out vec4 o;
${COMMON}
void main(){
  vec2 uv = gl_FragCoord.xy / uDst, ts = 1. / uSrc;
  vec3 base = texture(uImg, uv).rgb, best = base; float bestV = 1e9;
  for(int s=0;s<4;s++){
    vec2 dir = vec2(s&1, s>>1) * 2. - 1.;
    vec3 m = vec3(0), m2 = vec3(0);
    for(int j=0;j<3;j++) for(int i=0;i<3;i++){
      vec3 c = texture(uImg, uv + dir * vec2(i,j) * ts).rgb;
      m += c; m2 += c*c;
    }
    m /= 9.; m2 = m2/9. - m*m;
    float v = m2.r + m2.g + m2.b;
    if(v < bestV){ bestV = v; best = m; }
  }
  vec3 blur = .25*(texture(uImg, uv+ts*vec2(1,0)).rgb + texture(uImg, uv-ts*vec2(1,0)).rgb
                 + texture(uImg, uv+ts*vec2(0,1)).rgb + texture(uImg, uv-ts*vec2(0,1)).rgb);
  vec3 col = mix(base + (base - blur)*.45, best, uPaint);
  if(uBackOn > 0.){                                            // stands in the sky, behind the cloud
    vec2 bv = vec2(uv.x, 1. - uv.y + uBackRise);
    vec4 b = texture(uBack, bv) * step(bv.y, 1.) * step(0., bv.y);
    float open = 1. - texture(uImg, uv).a;
    // take the sky's share out of the soft cloud edge first, or it leaves a dark outline on the lettering
    vec3 only = clamp((base - vec3(.055,.205,.21)*open) / max(1. - open, .2), 0., 1.);
    vec3 behind = mix(b.rgb / max(b.a, .001), open > .002 && open < .998 ? only : col, 1. - open);
    col = mix(col, behind, b.a * uBackOn);
  }
  col *= 1. + (hash12(floor(gl_FragCoord.xy*.7)) - .5) * .025 * uGrain;
  col += (hash12(gl_FragCoord.xy + 1.7) - .5) / 255.;
  o = vec4(col, 1.);
}`;

/* ---------- seeded composition: [x, y, z (larger = farther), radius] ---------- */
function rng(seed){
  let a = seed >>> 0;
  return () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
}
function compose(seed){
  const R = rng(seed), J = s => (R() - .5) * s, B = [];
  // a head carries smaller lobes on the sides that can be seen
  const headAt = (x, y, z, r, kids = 9) => {
    B.push([x, y, z, r]);
    for (let i = 0; i < kids; i++) {
      const a = (i + R()*.8) / kids * Math.PI * 2, tilt = .15 + R()*.75;
      const dx = Math.cos(a)*tilt, dy = Math.sin(a)*tilt*.9 + .22, dz = -Math.sqrt(Math.max(.05, 1 - tilt*tilt));
      const l = Math.hypot(dx, dy, dz), cr = r*(.34 + R()*.26);
      B.push([x + dx/l*(r - cr*.35), y + dy/l*(r - cr*.35), z + dz/l*(r - cr*.35), cr]);
    }
  };
  const x0 = .10 + J(.10);
  // the tower: stacked thermals, each one narrower and leaning a little
  const lean = J(.12);
  for (const [x, y, z, r] of [[0,-.30,.12,.27],[-.15,-.12,.08,.20],[.16,-.10,.10,.20],[.01,.05,.06,.19],
                              [.15,.12,.12,.15],[-.12,.15,.12,.14],[.05,.24,.10,.13],[.13,.31,.13,.09],[-.03,.32,.14,.085]])
    headAt(x0 + x + lean*(y + .3) + J(.04), y + J(.03), z, r*(.94 + R()*.14));
  // a soft core behind everything, so no gap ever opens into darkness
  for (let i = 0; i < 11; i++) B.push([-1.6 + i*.32, -.42, .27, .36]);
  B.push([x0, -.12, .25, .28], [x0 + lean*.35, .08, .25, .20]);
  // shoulders either side
  for (const [x, y, z, r] of [[-.44,-.26,.06,.19],[-.40,-.08,.10,.13],[-.55,-.10,.14,.10],[.45,-.30,.08,.19],[.42,-.13,.14,.12]])
    headAt(x0 + x + J(.05), y + J(.04), z, r*(.92 + R()*.18));
  // the bank running off both sides of the frame
  for (const s of [-1, 1]) for (let i = 0; i < 4; i++) {
    const x = s*(.74 + i*.27) + J(.08), h = -.40 + R()*.12;
    headAt(x0*.4 + x, h, .14 + J(.08), .19 + R()*.04, 8);
    if (R() < .75) headAt(x0*.4 + x + J(.14), h + .15 + R()*.05, .2, .08 + R()*.05, 7);
  }
  // near heads along the bottom, in front of everything
  for (let i = 0; i < 9; i++) headAt(-1.5 + i*.375 + J(.12), -.56 + J(.07), -.12 + J(.10), .17 + R()*.07, 8);
  return B;
}

const EmberSky = {
  mount(host, opts = {}) {
    const o = Object.assign({ seed: 7, speed: 1, quality: 1, fps: 30, paint: .35, detail: 1, wake: 1, floor: '#b8471a', backdrop: null, still: false, startTime: 0 }, opts);
    const canvas = host.querySelector('canvas') || host.appendChild(document.createElement('canvas'));
    const gl = canvas.getContext('webgl2', { antialias: false, alpha: false, powerPreference: 'high-performance' });
    if (!gl) return null; // the CSS gradient on the host remains as the fallback
    const half = !!(gl.getExtension('EXT_color_buffer_float') || gl.getExtension('EXT_color_buffer_half_float'));

    const mk = (fs) => {
      const c = (t, s) => { const x = gl.createShader(t); gl.shaderSource(x, s); gl.compileShader(x);
        if (!gl.getShaderParameter(x, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(x)); return x; };
      const p = gl.createProgram();
      gl.attachShader(p, c(gl.VERTEX_SHADER, VS)); gl.attachShader(p, c(gl.FRAGMENT_SHADER, fs));
      gl.linkProgram(p);
      if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
      return { p, u: new Proxy({}, { get: (m, n) => m[n] ?? (m[n] = gl.getUniformLocation(p, n)) }) };
    };
    const P = { noise: mk(NOISE_FS), bake: mk(BAKE_FS), cloud: mk(CLOUD_FS), wake: mk(WAKE_FS), vapor: mk(VAPOR_FS), resolve: mk(RESOLVE_FS), present: mk(PRESENT_FS) };

    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1,-1, 3,-1, -1,3]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    const fb = gl.createFramebuffer();
    const draw = () => gl.drawArrays(gl.TRIANGLES, 0, 3);
    const bind = (unit, kind, tex, loc) => { gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(kind, tex); gl.uniform1i(loc, unit); };

    const tex3 = ([w, h, d], ifmt, fmt, type, wrap) => {
      const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_3D, t);
      gl.texImage3D(gl.TEXTURE_3D, 0, ifmt, w, h, d, 0, fmt, type, null);
      for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_3D, k, gl.LINEAR);
      for (const k of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R]) gl.texParameteri(gl.TEXTURE_3D, k, wrap);
      return t;
    };
    const slices = (tex, [w, h, d], prog) => {
      gl.bindFramebuffer(gl.FRAMEBUFFER, fb); gl.viewport(0, 0, w, h);
      for (let z = 0; z < d; z++) {
        gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, tex, 0, z);
        gl.uniform1f(prog.u.uLayer, z); draw();
      }
    };

    const noiseDim = [NOISE_N, NOISE_N, NOISE_N];
    const noiseTex = tex3(noiseDim, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, gl.REPEAT);
    gl.useProgram(P.noise.p); slices(noiseTex, noiseDim, P.noise);

    const envTex = half ? tex3(SDF_DIM, gl.R16F, gl.RED, gl.HALF_FLOAT, gl.CLAMP_TO_EDGE)
                        : tex3(SDF_DIM, gl.R8, gl.RED, gl.UNSIGNED_BYTE, gl.CLAMP_TO_EDGE);
    const blobTex = gl.createTexture();
    let blobs = [];
    const bake = (seed) => {
      const B = blobs = compose(seed);
      gl.useProgram(P.bake.p); const u = P.bake.u;
      bind(0, gl.TEXTURE_2D, blobTex, u.uBlobs);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, B.length, 1, 0, gl.RGBA, gl.FLOAT, new Float32Array(B.flat()));
      for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, gl.NEAREST);
      gl.uniform1i(u.uCount, B.length);
      gl.uniform3fv(u.uDim, SDF_DIM); gl.uniform3fv(u.uMin, BOX_MIN); gl.uniform3fv(u.uMax, BOX_MAX);
      slices(envTex, SDF_DIM, P.bake);
    };
    bake(o.seed);

    // targets: [current frame, resolved, history]
    let tgt = [], W = 0, H = 0, scale = o.quality, frameNo = 0;
    const target = (w = W, h = H) => {
      const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texImage2D(gl.TEXTURE_2D, 0, half ? gl.RGBA16F : gl.RGBA8, w, h, 0, gl.RGBA, half ? gl.HALF_FLOAT : gl.UNSIGNED_BYTE, null);
      for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, gl.LINEAR);
      for (const k of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, k, gl.CLAMP_TO_EDGE);
      return t;
    };
    const resize = () => {
      const dpr = Math.min(devicePixelRatio || 1, 2);
      const cw = Math.max(1, Math.round(host.clientWidth * dpr)), ch = Math.max(1, Math.round(host.clientHeight * dpr));
      if (canvas.width !== cw || canvas.height !== ch) { canvas.width = cw; canvas.height = ch; }
      const k = scale * Math.min(1, 1600 / Math.max(cw, ch));   // never trace more than 1600 px across
      const w = Math.max(1, Math.round(cw * k)), h = Math.max(1, Math.round(ch * k));
      if (w !== W || h !== H) { tgt.forEach(t => gl.deleteTexture(t)); W = w; H = h; tgt = [target(), target(), target()]; frameNo = 0; }
    };
    const into = (tex, w = W, h = H) => {
      gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
      gl.viewport(0, 0, w, h);
    };
    const halton = (i, b) => { let f = 1, r = 0; while (i > 0) { f /= b; r += f * (i % b); i = Math.floor(i / b); } return r; };

    const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
    let redraw = 0, running = true, onScreen = true, last = 0, seen = 0, times = [], wait = 5000, retry = 0;
    const t0 = performance.now();

    // descent state
    const CAM = .30, floorRGB = [1, 3, 5].map(i => parseInt(o.floor.slice(i, i + 2), 16) / 255);
    let down = 0, lastCam = 0;

    // backdrop drawing, kept at full screen resolution so lettering stays sharp
    const backTex = gl.createTexture(), backCv = document.createElement('canvas');
    let hasBack = false;
    const paintBackdrop = () => {
      if (!o.backdrop) return;
      const dpr = canvas.width / Math.max(1, host.clientWidth);
      backCv.width = canvas.width; backCv.height = canvas.height;
      const x = backCv.getContext('2d'); x.scale(dpr, dpr);
      o.backdrop(x, host.clientWidth, host.clientHeight);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, backTex);
      gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, backCv);
      gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
      for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, gl.LINEAR);
      for (const k of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, k, gl.CLAMP_TO_EDGE);
      hasBack = true;
    };

    const zoomFor = (aspect) => Math.min(1, Math.max(.68, aspect / 1.45));

    /* The cursor as a bird. It chases the pointer with a little inertia, so its
       path curves, and only cuts while it is actually flying. Mouse and pen only:
       touch scrolling never disturbs the sky. */
    const WK = [768, 300], VP = [1024, 392], WAKE_LIFE = 9, VAPOR_LIFE = 5;
    const wakeTex = [target(...WK), target(...WK)];
    const vapTex = [target(...VP), target(...VP)];
    gl.clearColor(0, 0, 0, 0);
    for (const t of wakeTex) { into(t, ...WK); gl.clear(gl.COLOR_BUFFER_BIT); }
    for (const t of vapTex) { into(t, ...VP); gl.clear(gl.COLOR_BUFFER_BIT); }
    const bird = { in: false, x: 0, y: 0, tx: 0, ty: 0, life: 0, vapor: 0, px: 0, py: 0, far: 0, lay: 0, clock: 0 };
    const onMove = (e) => {
      if (e.pointerType === 'touch') return;
      const b = host.getBoundingClientRect(), z = zoomFor(b.width / b.height);
      bird.tx = (e.clientX - b.left - b.width/2) / b.height / z;
      bird.ty = (b.height/2 - e.clientY + b.top) / b.height / z + (1 - z) * .42 - CAM * down;
      if (!bird.in) { bird.in = true; bird.x = bird.px = bird.tx; bird.y = bird.py = bird.ty; }
    };
    const onLeave = () => { bird.in = false; };
    const overCloud = (x, y) => blobs.some(([bx, by, , br]) => (x-bx)**2 + (y-by)**2 < (br*1.02)**2);
    const STEPS = 4, seg = new Float32Array(16), lay = new Float32Array(16), far = new Float32Array(8);
    const fly = (dt) => {
      dt = Math.min(dt, .1); bird.clock += dt;
      // chase the pointer in small steps, so a tight turn is a curve and not a corner
      const h = dt / STEPS, f = 1 - Math.exp(-h * 15);
      let moved = 0;
      for (let i = 0; i < STEPS; i++) {
        const x = bird.x, y = bird.y, u = (i + 1) / STEPS;
        if (bird.in) { bird.x += (bird.px + (bird.tx - bird.px)*u - x) * f; bird.y += (bird.py + (bird.ty - bird.py)*u - y) * f; }
        const dx = bird.x - x, dy = bird.y - y, len = Math.hypot(dx, dy), v = len / h;
        const was = bird.lay; moved += len; far.set([bird.far, bird.far += len], i*2);
        const want = v > .15 && overCloud(bird.x, bird.y) ? Math.min(1, v / .7) : 0;
        bird.lay += (want - bird.lay) * (1 - Math.exp(-h * 45));
        const push = v > 0 ? Math.min(v, 1.8) * .20 / v / h : 0;
        seg.set([x, y, bird.x, bird.y], i*4); lay.set([was, bird.lay, dx*push, dy*push], i*4);
      }
      bird.px = bird.tx; bird.py = bird.ty;
      const hit = Math.min(1, Math.max(0, (moved / dt - .04) / .35));    // drifting slowly barely marks it
      bird.life = hit > 0 ? WAKE_LIFE : Math.max(0, bird.life - dt);
      bird.vapor = bird.lay > .01 ? VAPOR_LIFE : Math.max(0, bird.vapor - dt);
      if (bird.life) {
        const u = P.wake.u;
        gl.useProgram(P.wake.p); into(wakeTex[1], ...WK);
        bind(0, gl.TEXTURE_2D, wakeTex[0], u.uPrev);
        gl.uniform2f(u.uDim, ...WK); gl.uniform4fv(u['uSeg[0]'], seg);
        gl.uniform1f(u.uHit, hit); gl.uniform1f(u.uDt, dt); draw();
        wakeTex.reverse();
      }
      if (bird.vapor) {
        const u = P.vapor.u;
        gl.useProgram(P.vapor.p); into(vapTex[1], ...VP);
        bind(0, gl.TEXTURE_2D, vapTex[0], u.uPrev); bind(1, gl.TEXTURE_3D, noiseTex, u.uNoise);
        gl.uniform2f(u.uDim, ...VP); gl.uniform4fv(u['uSeg[0]'], seg); gl.uniform4fv(u['uLay[0]'], lay); gl.uniform2fv(u['uFar[0]'], far);
        gl.uniform1f(u.uDt, dt); gl.uniform1f(u.uClock, bird.clock % 1000); draw();
        vapTex.reverse();
      }
    };

    function frame(ms) {
      const t = 40 + (reduced ? 0 : ms * .001 * o.speed);
      const aspect = canvas.width / canvas.height;
      let u = P.cloud.u;
      gl.useProgram(P.cloud.p); into(tgt[0]);
      bind(0, gl.TEXTURE_3D, envTex, u.uEnv); bind(1, gl.TEXTURE_3D, noiseTex, u.uNoise);
      gl.uniform2f(u.uRes, W, H);
      const j = frameNo % 8 + 1;
      gl.uniform2f(u.uJit, halton(j, 2) - .5, halton(j, 3) - .5);
      gl.uniform1f(u.uTime, t);
      gl.uniform1f(u.uZoom, zoomFor(aspect));
      const cam = -CAM * down;
      gl.uniform1f(u.uCam, -cam); gl.uniform1f(u.uMist, down <= .02 ? 0 : Math.min(1, (down - .02) / .96));
      gl.uniform3fv(u.uFloor, floorRGB);
      bind(2, gl.TEXTURE_2D, wakeTex[0], u.uWake);
      gl.uniform1f(u.uWakeAmt, bird.life > 0 ? o.wake : 0);
      bind(3, gl.TEXTURE_2D, vapTex[0], u.uVapor);
      gl.uniform1f(u.uVaporAmt, bird.vapor > 0 ? Math.min(1, o.wake) : 0);
      gl.uniform1f(u.uDetail, o.detail);
      gl.uniform3f(u.uSun, -.66 + .03*Math.sin(t*.03), .58, -.48);
      gl.uniform3fv(u.uMin, BOX_MIN); gl.uniform3fv(u.uMax, BOX_MAX);
      draw();
      u = P.resolve.u;
      gl.useProgram(P.resolve.p); into(tgt[1]);
      bind(0, gl.TEXTURE_2D, tgt[0], u.uCur); bind(1, gl.TEXTURE_2D, tgt[2], u.uHist);
      gl.uniform1f(u.uBlend, Math.max(1 / (frameNo + 1), .16)); gl.uniform1f(u.uShift, (lastCam - cam) * zoomFor(aspect) * H); lastCam = cam; draw();
      u = P.present.u;
      gl.useProgram(P.present.p); gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, canvas.width, canvas.height);
      bind(0, gl.TEXTURE_2D, tgt[1], u.uImg);
      gl.uniform2f(u.uSrc, W, H); gl.uniform2f(u.uDst, canvas.width, canvas.height);
      gl.uniform1f(u.uPaint, o.paint);
      bind(1, gl.TEXTURE_2D, backTex, u.uBack);
      gl.uniform1f(u.uBackOn, hasBack ? 1 : 0); gl.uniform1f(u.uBackRise, -cam * zoomFor(aspect) * .9);
      gl.uniform1f(u.uGrain, 1 - Math.min(1, down * 1.1)); draw();
      [tgt[1], tgt[2]] = [tgt[2], tgt[1]]; frameNo++;
    }

    function loop(now) {
      if (!running) return;
      requestAnimationFrame(loop);
      if (!tgt.length) return;                     // not sized yet
      if (!onScreen || document.hidden) { last = now; return; }
      if (now - last < 1000 / o.fps - 2) return;
      const dt = now - last; last = now;
      // Adaptive resolution. Loading hitches don't count: the first frames are
      // skipped and the median is used. If it had to drop, it tries again later.
      // A passing bird costs a little extra; that alone must not blur the sky,
      // so those frames only count when they are really struggling.
      if (++seen > 20 && dt < 400 && (!bird.vapor || dt > 2200 / o.fps)) times.push(dt);
      if (times.length === 24) {
        const mid = times.sort((a, b) => a - b)[12], goal = 1000 / o.fps; times = [];
        if (mid > goal * 1.3 && scale > .4) {
          scale = Math.max(.4, scale * Math.max(.7, Math.sqrt(goal / mid))); resize();
          wait = Math.min(wait * 2, 240000); retry = now + wait;
        } else if (scale < o.quality && now > retry) { scale = Math.min(o.quality, scale * 1.15); retry = now + 4000; resize(); }
      }
      fly(dt / 1000);
      frame(now - t0);
    }
    const settle = (ms) => { for (let i = 0; i < 8; i++) frame(ms); };

    const still = reduced || o.still;   // still: one converged frame, no animation loop
    const now = () => (o.still ? o.startTime * 1000 / o.speed : performance.now() - t0);
    const refresh = () => still ? settle(now()) : frame(now());
    const ro = new ResizeObserver(() => { resize(); paintBackdrop(); refresh(); }); ro.observe(host);
    const io = new IntersectionObserver(e => { onScreen = e[0].isIntersecting; }); io.observe(host);
    if (!still) {
      addEventListener('pointermove', onMove, { passive: true });
      document.documentElement.addEventListener('pointerleave', onLeave);
      requestAnimationFrame(loop);
    }

    return {
      set(k, val) { o[k] = val; if (k === 'seed') bake(val); if (k === 'quality') { scale = val; resize(); } frameNo = 0; refresh(); },
      get options() { return { ...o }; },
      get resolution() { return [W, H]; },
      /* 0 = above the clouds, 1 = the canvas is entirely the floor colour */
      descend(v) { v = Math.min(1, Math.max(0, v)); if (v === down) return; down = v; if (still) { cancelAnimationFrame(redraw); redraw = requestAnimationFrame(refresh); } },
      redrawBackdrop() { paintBackdrop(); if (still) refresh(); },
      renderAt(seconds) { frameNo = 0; settle(seconds * 1000 / o.speed); },
      destroy() { running = false; io.disconnect(); ro.disconnect();
        removeEventListener('pointermove', onMove); document.documentElement.removeEventListener('pointerleave', onLeave); }
    };
  }
};
/* Optional tuning panel, shown when the page address ends in #dev */
EmberSky.devPanel = (sky) => {
  let el;
  const show = () => {
    el?.remove(); el = null;
    if (location.hash !== '#dev' || !sky) return;
    el = document.createElement('div');
    el.style.cssText = 'position:fixed;right:16px;bottom:16px;z-index:99;font:13px/1.4 system-ui,sans-serif;color:#fbe7c0;background:rgba(10,30,32,.92);padding:12px 14px;border-radius:10px;display:grid;gap:6px;min-width:250px';
    const row = 'display:grid;grid-template-columns:70px 1fr 44px;gap:8px;align-items:center';
    const ctl = [['speed', 0, 6, .1], ['paint', 0, 1, .05], ['wake', 0, 1.5, .05], ['detail', 0, 1.6, .05], ['quality', .4, 1, .05]];
    el.innerHTML = ctl.map(([k, a, b, s]) => `<label style="${row}" for="d-${k}">${k}<input id="d-${k}" type="range" min="${a}" max="${b}" step="${s}" value="${sky.options[k]}"><span>${sky.options[k]}</span></label>`).join('')
      + `<button id="d-seed" type="button" style="font:inherit;color:inherit;background:#8a3a1c;border:0;border-radius:6px;padding:8px">New composition (seed ${sky.options.seed})</button>`;
    document.body.append(el);
    for (const [k] of ctl) el.querySelector('#d-' + k).oninput = e => { sky.set(k, +e.target.value); e.target.nextElementSibling.textContent = e.target.value; };
    el.querySelector('#d-seed').onclick = e => { const s = Math.floor(Math.random()*1e6); sky.set('seed', s); e.target.textContent = `New composition (seed ${s})`; };
  };
  addEventListener('hashchange', show); show();
};
window.EmberSky = EmberSky;
})();
