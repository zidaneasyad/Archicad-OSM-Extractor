const { chromium } = require('playwright'); const fs=require('fs');
// bake.js layout ss v0 v1 outprefix [scale]
const [,,LN,SS0,V0,V1,OUT,SC]=process.argv; const L=JSON.parse(fs.readFileSync('layout.json'))[LN], SS=+SS0, SP=.7660;
const SRC=fs.readFileSync('scene.glsl','utf8');
const FS=`#version 300 es
precision highp float; precision highp int;
layout(location=0) out vec4 o0; layout(location=1) out vec4 o1; layout(location=2) out vec4 o2;
${SRC}
uniform vec2 ORG, PX_; uniform float PX; uniform int TOP;
vec3 nor(vec3 p,float e){ vec2 k=vec2(1,-1)*e; return normalize(k.xyy*map(p+k.xyy).x+k.yyx*map(p+k.yyx).x+k.yxy*map(p+k.yxy).x+k.xxx*map(p+k.xxx).x); }
float ao(vec3 p,vec3 n){ float s=0.,w=1.; for(int i=1;i<=5;i++){ float h=.035*float(i*i); s+=w*(h-map(p+n*h).x)/h; w*=.7; } return clamp(1.-.38*s,0.,1.); }
vec2 enc(float h){ float x=clamp((h+2.)/6.,0.,1.)*65535.; return vec2(floor(x/256.),mod(x,256.))/255.; }
void main(){
  if(TOP==3){ vec2 q=GR.xy+gl_FragCoord.xy*GR.zw/PX_; o0=vec4(groundX(q),lakeX(q),0.,1.); o1=o2=o0; return; }
  if(TOP==1){ vec2 q=ORG+gl_FragCoord.xy/PX; vec3 ro=vec3(q.x,4.2,q.y); float t=0.; for(int i=0;i<120;i++){ float h=map(ro-vec3(0,t,0)).x; if(h<.002) break; t+=h; if(t>6.) break; } float top=4.2-t; float g=ground(q); float b=g+.03; float u=0.; bool in_=map(vec3(q.x,b,q.y)).x<.0; if(!in_){ for(int i=0;i<90;i++){ float h=map(vec3(q.x,b+u,q.y)).x; if(h<.003) break; u+=max(h,.004); if(b+u>top) break; } } float bot=in_?-2.:min(b+u,top); if(top<g+.05) bot=-2.; o0=vec4(clamp((top+.6)/4.4,0.,1.),clamp((bot+.6)/4.4,0.,1.),clamp((g+.6)/4.4,0.,1.),1.); o1=o2=o0; return; }
  vec2 pg=ORG+gl_FragCoord.xy/PX; float u=pg.x,v=pg.y;                     // gl y is flipped later
  float Y=4.2; vec3 ro=vec3(u,Y,(v+Y*CP)/SP), rd=vec3(0,-SP,-CP); float t=0.; vec2 h=vec2(1.,6.);
  for(int i=0;i<200;i++){ h=map(ro+rd*t); if(h.x<.0012) break; t+=h.x; if(t>9.) break; }
  vec3 p=ro+rd*t, n=nor(p,.0022); float a=ao(p,n), m=h.y, po=0.;
  if(CUT==1){ for(int n_=0;n_<NB;n_++){ int i=AB[n_]; float y0=BY[i]; vec3 q=loc(p-vec3(0,y0,0),B[i]); if(abs(q.y-cutY(i))<.012&&n.y>.93&&length(q.xz)<5.&&m!=6.) po=1.; } }
  vec3 c; vec2 q=p.xz;
  if(m<1.7) c=vec3(1.,.925,.80)*(.90+.14*fb(p.xz*3.+p.y*5.)); else if(m<3.5) c=mix(vec3(.10,.33,.34),vec3(.17,.44,.42),fb(q*vec2(1.4,5.)));
  else if(m<4.5) c=vec3(1.,.76,.36); else if(m<5.5) c=vec3(.10,.17,.18);
  else if(m<6.5){ vec2 f=q*.30+vec2(.8*fb(q*.2),.0); vec2 id=floor(f); vec2 g=fract(f); float hsh=h1(id+3.); float k=fb(q*.8); c=mix(vec3(.90,.545,.255),vec3(.98,.70,.375),smoothstep(.30,.70,k*.55+hsh*.45)); if(hsh>.60&&lake(q)>.5){ float an=hsh*9.; float st=dot(q,vec2(cos(an),sin(an)))*9.; c*=1.-.085*smoothstep(.1,.9,sin(st)*.5+.5); }
    c*=.93+.13*fb(q*9.); float rd_=road(q); c=mix(c,vec3(1.,.86,.62),smoothstep(.26,.20,rd_)*.85); c=mix(c,vec3(1.,.88,.66),smoothstep(.30,.02,abs(lake(q)))*.7);
    float rk=smoothstep(.93,.72,n.y)*smoothstep(2.6*B[0].w,1.4*B[0].w,length(q-B[0].xy)); c=mix(c,vec3(.62,.30,.17),rk*.8); if(n.y>.78) c=mix(c,vec3(1.,.95,.88),smoothstep(.52,.80,(p.y)/max(B[0].w,.1))*step(.01,B[0].w)*smoothstep(3.*B[0].w,1.2*B[0].w,length(q-B[0].xy))*.9); }
  else if(m<7.5) c=vec3(.80,.40,.20)*(.86+.24*vn(vec2(p.x*19.+p.z*7.,p.y*3.+p.z*19.))); else c=vec3(.13,.30,.26)*(.8+.5*vn(p.xz*16.));
  o0=vec4(n*.5+.5,m/16.); o1=vec4(enc(p.y),a,po); o2=vec4(c,1.);
}`;
(async()=>{ const b=await chromium.launch({args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--ignore-gpu-blocklist']}); const p=await b.newPage(); p.on('console',m=>/Driver/.test(m.text())||console.log(m.text().slice(0,900)));
 const sc=+(SC||1), px=L.px*SS*sc, Wp=Math.round(L.W*px), v0=+V0, v1=+V1, Hp=Math.round((v1-v0)*px);
 const act=B=>B.map(q=>(Math.abs(q[1]-(v0+v1)/2)<(v1-v0)/2+9)?[q[0],q[1]/SP,q[2],q[3]]:[0,-99,0,0]); const Bs=act(L.B); while(Bs.length<12) Bs.push([0,-99,0,0]);
 const st=[]; for(const [t,x,v,n,gap] of L.studies) for(let i=0;i<n;i++) if(v>v0-3&&v<v1+3) st.push([x+i*gap+.10*Math.sin(i*5.1+t),v/SP+.16*Math.sin(i*2.7+t*2),.5*Math.sin(i*3.3+t*1.7)-.25,t+(i+1)/100+.0005]);
 const fr=x=>x-Math.floor(x), h1=(x,y)=>{ let a=fr(x*.1031),b=fr(y*.1031),c=fr(x*.1031); const d=a*(b+33.33)+b*(c+33.33)+c*(a+33.33); a+=d;b+=d;c+=d; return fr((a+b)*c); };
 const vn=(x,y)=>{ const i=Math.floor(x),j=Math.floor(y),f=x-i,g=y-j,u=f*f*(3-2*f),w=g*g*(3-2*g),m=(a,b,t)=>a+(b-a)*t; return m(m(h1(i,j),h1(i+1,j),u),m(h1(i,j+1),h1(i+1,j+1),u),w); }, fb=(x,y)=>{let s=0,a=.5;for(let i=0;i<4;i++){s+=a*vn(x,y);[x,y]=[1.6*x-1.2*y,1.2*x+1.6*y];a*=.5}return s;};
 const rx=z=>L.W*.5+L.W*.30*Math.sin(z*.105+.6)+L.W*.10*Math.sin(z*.23+2), WZ=[L.water[0],L.water[1]/SP,L.water[2],L.water[3]/SP];
 const lk=(x,z)=>{const a=(x-WZ[0])/WZ[2],b=(z-WZ[1])/WZ[3],t=Math.atan2(b,a);return Math.hypot(a,b)-1-.10*Math.sin(t*3+.7)-.06*Math.sin(t*5+2);};
 const keep=[...L.text.map(q=>[q[0],q[1],q[0]+q[2],q[1]+q[3]]),...L.studies.map(([t,x,v,n,g])=>[x-.5,v-.6,x+(n-1)*g+.5,v+.5])];
 const TR=[]; for(let zi=Math.floor((v0/SP-4)/1.15);zi<(v1/SP+5)/1.15;zi++) for(let xi=-1;xi<L.W/1.15+1;xi++){ const a=h1(xi,zi+500),b=h1(xi+17,zi+517),c=h1(xi+41,zi+541),x=(xi+.22+.56*a)*1.15,z=(zi+.22+.56*b)*1.15; const den=fb(x*.16+9,z*.16+9); const e=Math.min(1,Math.max(0,(den-.44)/.2)); if(c>.14+.70*e*e*(3-2*e)) continue; const s=(rx(z+.1)-rx(z))/.1; if(Math.abs(x-rx(z))/Math.sqrt(1+s*s)<.62||lk(x,z)<.16) continue;
  if(L.B.some((q,k)=>Math.hypot((x-q[0])/(k==2?1.5:1),z-q[1]/SP)<(k==2?3.3:k>5?1.5:3.0)*q[3])) continue; const v=z*SP; if(keep.some(k=>x>k[0]-.3&&x<k[2]+.3&&v>k[1]-.25&&v<k[3]+.75)) continue; if(L.people.some(q=>Math.hypot(x-q[0],z-q[1]/SP)<1.1)) continue; TR.push([x,z,.42+.62*b,fr(c*37)<.55?0:1]); }
 const Pp=L.people.map((q,i)=>[q[0],q[1]/SP,.62+.05*(i%2),0]), RB=[2.2,4.1,5.2,4.1,3.6,3.2,1.9,1.6,1.8,1.9,2.2];
 const uni={B:Bs,WATER:[WZ],P:Pp}; const GR=[-2,-5,L.W+4,L.V/SP+12]; const data={ST:st,TR,Bs:L.B.map((q,i)=>[q[0],q[1]/SP,RB[i]*q[3],i]),GR,rock:L.B[0][3]};
 const pageFn=async([FS,uni,data,W,Wp,Hp,px,v0,mode,SP])=>{ const T=256,c=document.createElement('canvas'); c.width=c.height=T; const g=c.getContext('webgl2'); g.getExtension('EXT_color_buffer_float'); const mk=(t,s)=>{const x=g.createShader(t);g.shaderSource(x,s);g.compileShader(x);if(!g.getShaderParameter(x,g.COMPILE_STATUS))throw new Error(g.getShaderInfoLog(x));return x;}; const P=g.createProgram(); g.attachShader(P,mk(g.VERTEX_SHADER,'#version 300 es\nin vec2 a;void main(){gl_Position=vec4(a,0,1);}')); g.attachShader(P,mk(g.FRAGMENT_SHADER,FS)); g.linkProgram(P); if(!g.getProgramParameter(P,g.LINK_STATUS)) throw new Error(g.getProgramInfoLog(P)); g.useProgram(P); g.bindBuffer(g.ARRAY_BUFFER,g.createBuffer()); g.bufferData(g.ARRAY_BUFFER,new Float32Array([-1,-1,3,-1,-1,3]),g.STATIC_DRAW); g.enableVertexAttribArray(0); g.vertexAttribPointer(0,2,g.FLOAT,false,0,0);
  const U=n=>g.getUniformLocation(P,n); for(const k in uni) g.uniform4fv(U(k+'[0]')||U(k),new Float32Array(uni[k].flat())); g.uniform4fv(U('GR'),data.GR); const GW=Math.round(data.GR[2]*36),GH=Math.min(8192,Math.round(data.GR[3]*36)); g.uniform1f(U('W'),W); g.uniform1i(U('CUT'),mode==1?1:0); g.uniform1i(U('TOP'),mode==2?1:0); g.uniform1f(U('PX'),px); g.viewport(0,0,T,T);
  const gt=g.createTexture(); g.activeTexture(g.TEXTURE1); g.bindTexture(g.TEXTURE_2D,gt); g.texStorage2D(g.TEXTURE_2D,1,g.RGBA16F,GW,GH); for(const [k,v] of [[g.TEXTURE_MIN_FILTER,g.LINEAR],[g.TEXTURE_MAG_FILTER,g.LINEAR],[g.TEXTURE_WRAP_S,g.CLAMP_TO_EDGE],[g.TEXTURE_WRAP_T,g.CLAMP_TO_EDGE]]) g.texParameteri(g.TEXTURE_2D,k,v);
  const f0=g.createFramebuffer(); g.bindFramebuffer(g.FRAMEBUFFER,f0); g.activeTexture(g.TEXTURE0); const dummy=g.createTexture(); g.bindTexture(g.TEXTURE_2D,dummy); g.uniform1i(U('GT'),0); g.framebufferTexture2D(g.FRAMEBUFFER,g.COLOR_ATTACHMENT0,g.TEXTURE_2D,gt,0); g.viewport(0,0,GW,GH); g.uniform2f(U('PX_'),GW,GH); g.uniform1i(U('TOP'),3); g.drawArrays(g.TRIANGLES,0,3);
  const by=new Float32Array(12); const one=new Float32Array(4); uni.B.forEach((b,i)=>{ if(b[3]<=0) return; const X=Math.round((b[0]-data.GR[0])/data.GR[2]*GW),Y=Math.round((b[1]-data.GR[1])/data.GR[3]*GH); g.readPixels(X,Y,1,1,g.RGBA,g.FLOAT,one); by[i]=i==0?1.02*b[3]:i==3?0:one[0]; }); g.uniform1fv(U('BY[0]'),by);
  g.uniform1i(U('GT'),1); g.uniform1i(U('TOP'),mode==2?1:0); g.viewport(0,0,T,T);
  const fb=g.createFramebuffer(); g.bindFramebuffer(g.FRAMEBUFFER,fb); const A=[]; for(let i=0;i<3;i++){ const t=g.createTexture(); g.bindTexture(g.TEXTURE_2D,t); g.texStorage2D(g.TEXTURE_2D,1,g.RGBA8,T,T); g.framebufferTexture2D(g.FRAMEBUFFER,g.COLOR_ATTACHMENT0+i,g.TEXTURE_2D,t,0); A.push(g.COLOR_ATTACHMENT0+i); } g.drawBuffers(A);
  const nO=mode==2?1:mode==1?2:3, out=[...Array(nO)].map(()=>new Uint8Array(Wp*Hp*4)), buf=new Uint8Array(T*T*4);
  for(let j=0;j<Hp;j+=T) for(let i=0;i<Wp;i+=T){ const u0=i/px,u1=(i+T)/px,a0=v0+j/px,a1=v0+(j+T)/px,top=mode==2; const near=(x,z,R,h)=>{ const v=top?z:z*SP; return x+R>u0-.5&&x-R<u1+.5&&v+R*(top?1:SP)+.3>a0-.4&&v-R*(top?1:SP)-(top?0:h*.643)<a1+.4; };
   const ab=data.Bs.filter(q=>near(q[0],q[1],q[2],3.6)).map(q=>q[3]), tr=data.TR.filter(q=>near(q[0],q[1],.45,1.25)).slice(0,48), s4=data.ST.filter(q=>near(q[0],q[1],.65,1.1)).slice(0,40); g.uniform1i(U('NB'),ab.length); if(ab.length) g.uniform1iv(U('AB[0]'),new Int32Array(ab)); g.uniform1i(U('NT'),tr.length); if(tr.length) g.uniform4fv(U('TR[0]'),new Float32Array(tr.flat())); g.uniform1i(U('NS'),s4.length); if(s4.length) g.uniform4fv(U('ST[0]'),new Float32Array(s4.flat()));
   g.uniform2f(U('ORG'),u0,a0); g.drawArrays(g.TRIANGLES,0,3); const w=Math.min(T,Wp-i),h=Math.min(T,Hp-j); for(let k=0;k<nO;k++){ g.readBuffer(A[k]); g.readPixels(0,0,T,T,g.RGBA,g.UNSIGNED_BYTE,buf); for(let y=0;y<h;y++) out[k].set(buf.subarray(y*T*4,y*T*4+w*4),((j+y)*Wp+i)*4); } await new Promise(r=>setTimeout(r)); }
  const e=u=>{ let s=''; for(let i=0;i<u.length;i+=32768) s+=String.fromCharCode.apply(null,u.subarray(i,i+32768)); return btoa(s); }; return out.map(e); };
 const save=(n,w,h,d)=>{ d.forEach((x,i)=>fs.writeFileSync(`${OUT}_${n}${i}_${w}x${h}.raw`,Buffer.from(x,'base64'))); };
 save('real',Wp,Hp,await p.evaluate(pageFn,[FS,uni,data,L.W,Wp,Hp,px,v0,0,SP])); save('cut',Wp,Hp,await p.evaluate(pageFn,[FS,uni,data,L.W,Wp,Hp,px,v0,1,SP]));
 const tp=(LN=='mobile'?52:30), tw=Math.round(L.W*tp), z0=(v0)/SP, th=Math.round((v1-v0)/SP*tp); save('top',tw,th,await p.evaluate(pageFn,[FS,uni,data,L.W,tw,th,tp,z0,2,SP]));
 await b.close(); })();
