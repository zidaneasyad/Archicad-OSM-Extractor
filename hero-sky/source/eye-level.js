const { chromium } = require('playwright'); const fs=require('fs');
const FS=`#version 300 es
precision highp float; uniform vec2 R, O, FULL; uniform int S; out vec4 o;
float h1(vec2 p){ vec3 q=fract(vec3(p.xyx)*.1031); q+=dot(q,q.yzx+33.33); return fract((q.x+q.y)*q.z); }
float vn(vec2 p){ vec2 i=floor(p),f=fract(p),u=f*f*(3.-2.*f); return mix(mix(h1(i),h1(i+vec2(1,0)),u.x),mix(h1(i+vec2(0,1)),h1(i+vec2(1,1)),u.x),u.y); }
float fb(vec2 p){ float s=0.,a=.5; for(int i=0;i<6;i++){ s+=a*vn(p); p=mat2(1.6,1.2,-1.2,1.6)*p; a*=.5; } return s; }
float box(vec3 p, vec3 b){ vec3 d=abs(p)-b; return length(max(d,0.))+min(max(d.x,max(d.y,d.z)),0.); }
float cyl(vec3 p, float r, float h){ vec2 d=vec2(length(p.xz)-r,abs(p.y)-h); return length(max(d,0.))+min(max(d.x,d.y),0.); }
float man(vec3 p, float h){ vec3 q=p/h; float t=length(vec3(q.x*.80,q.y-clamp(q.y,.50,.76),q.z*1.25))-.072; float l=length(vec3(abs(q.x)-.034,q.y-clamp(q.y,.03,.48),q.z))-.036; return min(min(t,l),length(q-vec3(0,.925,0))-.058)*h*.8; }
float cyp(vec3 p, float h){ p.y-=h*.5; float r=length(p*vec3(1.,.21/(h*.21)*h*.5/(h*.5)*.42,1.))-h*.10; return r*.7; }
vec2 U(vec2 a, vec2 b){ return a.x<b.x?a:b; }
// material: 1 concrete 2 rock/snow 3 water 4 lit window 5 dark 6 earth 7 timber 8 cloud sea
float ridge(vec2 q){ float r=1.-abs(2.*fb(q*.33+3.)-1.); return -.32*abs(q.x-.4)-.10*max(-q.y,0.)-.55*max(q.y-1.5,0.)+r*1.5-1.25+.10*fb(q*3.); }
vec2 map(vec3 p){
  vec2 d=vec2(1e3,0.);
  if(S==0){
    float g=max(p.y-ridge(p.xz),0.)+min(p.y-ridge(p.xz),0.); d=vec2(g*.55,2.);
    vec3 q=p-vec3(.5,.80,.2); q.xz=mat2(.90,.44,-.44,.90)*q.xz;
    float body=max(box(q,vec3(.62,.74,1.55)), dot(vec2(abs(q.x),q.y-.72),normalize(vec2(1.,.62))));
    float cut=box(q-vec3(0,-.02,-1.5),vec3(.50,.52,.25)); cut=max(cut, dot(vec2(abs(q.x),q.y-.60),normalize(vec2(1.,.62))));
    d=U(d,vec2(max(body,-cut),7.)); d=U(d,vec2(max(box(q-vec3(0,-.02,-1.235),vec3(.52,.62,.03)),body),4.));
    d=U(d,vec2(box(q-vec3(0,.02,-1.27),vec3(.018,.6,.02)),7.)); d=U(d,vec2(box(q-vec3(0,-.10,-1.27),vec3(.5,.015,.02)),7.));
    vec3 k=q; k.x=abs(k.x)-.45; k.z=abs(k.z+.1)-1.05; d=U(d,vec2(box(k-vec3(0,-1.3,0),vec3(.045,.75,.045)),7.));
    float sea=p.y+3.2-1.5*fb(p.xz*.13)-.42*pow(vn(p.xz*.55),.6)-.14*vn(p.xz*1.7); d=U(d,vec2(sea*.6,8.));
  } else if(S==1){
    float g=p.y-(-.30*p.x-.2+.35*fb(p.xz*.5)+.08*p.z); d=vec2(g*.75,6.);
    vec3 q=p-vec3(.1,.9,.6);
    float sl=box(q-vec3(.35,.02,0),vec3(2.35,.09,1.25)); sl=min(sl,box(q-vec3(-.45,.92,.1),vec3(2.0,.08,1.15))); sl=min(sl,box(q-vec3(-1.15,1.72,.25),vec3(1.15,.07,.95)));
    sl=min(sl,box(q-vec3(-2.0,-.1,.1),vec3(.13,1.9,1.1))); sl=min(sl,box(q-vec3(.55,.47,.95),vec3(.10,.42,.5)));
    vec3 c=q-vec3(2.35,-1.3,0); c.z=abs(c.z)-.95; sl=min(sl,box(c,vec3(.06,1.3,.06)));
    d=U(d,vec2(sl,1.)); d=U(d,vec2(box(q-vec3(-.7,.47,.25),vec3(1.2,.38,.8)),4.)); d=U(d,vec2(box(q-vec3(-1.3,1.32,.35),vec3(.7,.35,.6)),4.));
    vec3 m=q-vec3(-.1,.47,-.55); m.x-=.6*clamp(round(m.x/.6),-3.,2.); d=U(d,vec2(box(m,vec3(.022,.38,.022)),5.));
    d=U(d,vec2(box(q-vec3(1.65,.10,-.35),vec3(.85,.022,.55)),3.));
    d=U(d,vec2(man(q-vec3(.75,.11,-.85),.50),5.));
    vec3 t=p-vec3(-3.3,.85,1.6); d=U(d,vec2(cyp(t,2.9),9.)); t=p-vec3(-4.1,1.1,2.6); d=U(d,vec2(cyp(t,3.6),9.)); t=p-vec3(4.0,-1.5,2.4); d=U(d,vec2(cyp(t,2.6),9.)); t=p-vec3(3.45,-1.3,3.4); d=U(d,vec2(cyp(t,3.2),9.));
  } else if(S==2){
    d=vec2(p.y,1.5);
    vec3 q=p-vec3(0,1.65,2.6); float w=box(q,vec3(7.5,1.65,1.1));
    vec3 a=q; a.x-=1.*clamp(round(a.x),-7.,7.);
    float lo=min(box(a-vec3(0,-1.05,-.7),vec3(.36,.62,.9)),max(length(a.xy-vec2(0,-.43))-.36,abs(a.z+.7)-.9));
    float hi=min(box(a-vec3(0,.42,-.8),vec3(.30,.42,.55)),max(length(a.xy-vec2(0,.84))-.30,abs(a.z+.8)-.55));
    w=max(w,-lo); w=max(w,-hi); d=U(d,vec2(w,1.));
    d=U(d,vec2(box(q-vec3(0,-.6,.33),vec3(7.4,.95,.06)),4.)); d=U(d,vec2(box(q-vec3(0,.7,-.1),vec3(7.4,.75,.06)),5.));
    for(int i=0;i<4;i++){ float f=float(i); d=U(d,vec2(box(p-vec3(0,.04+.08*f,1.36-.0+.16*f-.3),vec3(7.8,.04,.16)),1.)); }
    d=U(d,vec2(man(p-vec3(-1.6,0,-.7),.50),5.)); d=U(d,vec2(man(p-vec3(-1.32,0,-.62),.46),5.)); d=U(d,vec2(man(p-vec3(2.2,0,.2),.50),5.)); d=U(d,vec2(man(p-vec3(.55,.32,1.55),.48),5.));
  } else if(S==3){
    d=vec2(p.y,3.);
    vec3 q=p-vec3(.9,.9,2.6); float r=length(q.xz); float an=atan(q.z,q.x);
    float w=max(abs(r-2.3)-.16,abs(q.y)-1.15+.0*an); 
    vec3 k=q; float N=18., s=6.28318/N; float a=an-s*round(an/s); k.xz=r*vec2(cos(a),sin(a)); 
    w=max(w,-box(k-vec3(2.3,-.35,0),vec3(.6,.95,.26))); d=U(d,vec2(w,1.));
    d=U(d,vec2(max(abs(r-2.32)-.30,abs(q.y-1.2)-.07),1.));
    d=U(d,vec2(max(r-1.75,abs(q.y+.86)-.07),1.)); d=vec2(max(d.x,-(max(r-1.25,abs(q.y+.7)-.35))),d.y); d=U(d,vec2(p.y,3.));
    for(int i=0;i<7;i++){ float f=float(i); d=U(d,vec2(box(p-vec3(-2.75-.34*f*.0-.0,.62-.12*f,1.9-.36*f),vec3(.75,.07,.19)),1.)); }
    d=U(d,vec2(box(p-vec3(-2.75,.35,3.3),vec3(.75,.35,1.25)),1.)); d=U(d,vec2(box(p-vec3(-3.62,1.0,2.3),vec3(.10,1.0,2.2)),1.));
    d=U(d,vec2(man(p-vec3(-2.6,.70,2.9),.5),5.)); d=U(d,vec2(man(p-vec3(.55,.10,2.1),.5),5.));
  } else {
    vec3 q=p-vec3(0,2.2,4.); float room=-box(q,vec3(3.4,2.4,6.)); 
    room=max(room,box(q,vec3(3.75,2.75,6.35))); float hole=cyl(p-vec3(.0,4.9,4.6),1.15,1.2); room=max(room,-hole); d=vec2(room,1.);
    for(int i=0;i<6;i++){ float f=float(i); float x=abs(p.x); d=U(d,vec2(box(vec3(x,p.y,p.z)-vec3(3.4-.30*f*1.0+0.,-.2+.17*(5.-f)*1.0,4.),vec3(.30,.26,5.9)),1.)); }
    vec3 c=p-vec3(0,2.2,4.); c.x=abs(c.x)-2.75; c.z-=1.5*clamp(round(c.z/1.5),-3.,3.); d=U(d,vec2(box(c,vec3(.11,2.4,.20)),1.));
    vec3 l=p-vec3(0,2.6,4.); l.x=abs(l.x)-3.33; l.y-=.42*clamp(round(l.y/.42),-2.,4.); d=U(d,vec2(box(l,vec3(.18,.03,5.9)),7.));
    d=U(d,vec2(cyl(p-vec3(0,-.02,4.6),.95,.14),1.)); d=U(d,vec2(man(p-vec3(.28,.12,4.45),.52),5.)); d=U(d,vec2(man(p-vec3(-1.05,-.20,2.6),.55),5.));
  }
  return d;
}
vec3 nor(vec3 p,float e){ vec2 k=vec2(1,-1)*e; return normalize(k.xyy*map(p+k.xyy).x+k.yyx*map(p+k.yyx).x+k.yxy*map(p+k.yxy).x+k.xxx*map(p+k.xxx).x); }
float sha(vec3 p, vec3 l){ float r=1.,t=.02; for(int i=0;i<70;i++){ float h=map(p+l*t).x; r=min(r,18.*h/t); t+=clamp(h,.015,.4); if(r<.004||t>14.) break; } r=clamp(r,0.,1.); return r*r*(3.-2.*r); }
float ao(vec3 p, vec3 n){ float s=0.,w=1.; for(int i=1;i<=6;i++){ float h=.07*float(i)*float(i)*.6; s+=w*(h-map(p+n*h).x)/h; w*=.72; } return clamp(1.-.42*s,0.,1.); }
vec3 L;
vec3 sky(vec3 d){ float y=max(d.y,0.); vec3 c=mix(vec3(.98,.60,.27),vec3(.80,.46,.28),smoothstep(0.,.10,y)); c=mix(c,vec3(.16,.37,.36),smoothstep(.04,.27,y)); c=mix(c,vec3(.035,.16,.17),smoothstep(.22,.62,y));
  float cl=smoothstep(.50,.74,fb(vec2(d.x*2.2+4.,d.y*9.)/(.35+y)*.55+2.)); c=mix(c,vec3(1.,.74,.44),cl*.45*smoothstep(.0,.1,y)*smoothstep(.6,.15,y)); return c+vec3(.9,.45,.15)*pow(max(dot(d,L),0.),24.)*.5; }
vec3 shade(vec3 ro, vec3 rd, float t, float m, bool rf){
  if(m<0.) return sky(rd);
  vec3 p=ro+rd*t,n=nor(p,.0012+.0006*t),al=vec3(.70,.62,.55); float em=0.;
  if(m<1.7){ al=vec3(.74,.655,.575)*(.86+.20*fb(p.xy*vec2(1.3,9.)+p.z*3.)+.06*vn(p.xz*22.)); if(m>1.2) al=vec3(.60,.46,.38)*(.85+.25*fb(p.xz*2.)); }
  else if(m<2.5){ float sn=smoothstep(.55,.80,n.y+.35*(fb(p.xz*2.5)-.5)); al=mix(vec3(.30,.19,.17)*(.7+.6*fb(p.xy*4.)),vec3(.86,.84,.86),sn); }
  else if(m<3.5) al=vec3(.03,.07,.075); else if(m<4.5){ al=vec3(.10); em=1.; } else if(m<5.5) al=vec3(.055,.045,.05);
  else if(m<6.5) al=mix(vec3(.40,.25,.14),vec3(.34,.29,.13),fb(p.xz*3.))*(.7+.6*fb(p.xz*14.)); else if(m<7.5) al=vec3(.30,.17,.11)*(.75+.5*vn(vec2(p.x*26.+p.z*26.,p.y*2.)));
  else if(m<8.5) al=vec3(.95,.86,.80); else al=vec3(.10,.12,.075)*(.6+.8*vn(p.xy*18.));
  float s=sha(p+n*.004,L),a=ao(p,n); vec3 sun=vec3(3.3,1.95,.95), amb=mix(vec3(.42,.22,.17),vec3(.20,.29,.33),.5+.5*n.y);
  if(S==4){ sun=vec3(5.2,3.3,1.75); amb=vec3(.20,.115,.10); }
  vec3 c=al*(sun*s*max(dot(n,L),0.)+amb*a*1.25+vec3(.55,.25,.11)*max(-n.y*.5+.35,0.)*a*.6);
  if(S==4){ vec3 b=vec3(0,.2,4.6)-p; float q=dot(b,b); c+=al*vec3(1.6,.80,.36)*max(dot(n,b/sqrt(q)),0.)*a*2.2/(1.+q); }
  if(em>.5){ float g=.55+.45*vn(p.xy*3.+p.z); c=vec3(1.5,.80,.30)*g*(.75+.5*smoothstep(-.2,.6,fract(p.y)))+sky(reflect(rd,n))*.16; }
  float fog=S==4?0.:1.-exp(-pow(t*(S==0?.036:.030),1.6)); if(m>7.5&&m<8.5) fog=max(fog,.35); return mix(c,mix(vec3(.86,.48,.25),sky(normalize(vec3(rd.x,abs(rd.y)*.6,rd.z))),.45),fog);
}
vec2 trace(vec3 ro, vec3 rd){ float t=.02; for(int i=0;i<260;i++){ vec2 h=map(ro+rd*t); if(h.x<.0006*t+.0003) return vec2(t,h.y); t+=h.x*.92; if(t>60.) break; } return vec2(60.,-1.); }
void main(){
  vec2 p=((gl_FragCoord.xy+O)-.5*FULL)/FULL.y; vec3 ro,ta; float f=1.7;
  if(S==0){ ro=vec3(-3.1,.55,-5.6); ta=vec3(-.35,1.02,0.); L=normalize(vec3(-.95,.36,-.35)); }
  else if(S==1){ ro=vec3(2.6,.35,-7.6); ta=vec3(.15,1.25,.4); L=normalize(vec3(-.80,.42,-.62)); }
  else if(S==2){ ro=vec3(-5.4,.75,-3.7); ta=vec3(.3,1.45,2.2); f=1.35; L=normalize(vec3(-.72,.34,-.62)); }
  else if(S==3){ ro=vec3(-1.2,1.25,-6.4); ta=vec3(-.35,.75,2.); f=1.55; L=normalize(vec3(-.80,.30,-.22)); }
  else { ro=vec3(-.35,.95,-1.6); ta=vec3(0.,1.95,4.6); f=.92; L=normalize(vec3(-.16,1.,-.22)); }
  vec3 w=normalize(ta-ro),u=normalize(cross(vec3(0,1,0),w)),v=cross(w,u),rd=normalize(p.x*u+p.y*v+f*w);
  vec2 h=trace(ro,rd); vec3 c=shade(ro,rd,h.x,h.y,false);
  if(h.y>2.5&&h.y<3.5){ vec3 q=ro+rd*h.x; vec3 n=normalize(vec3((fb(q.xz*vec2(3.,9.))-.5)*.05*exp(-h.x*.05),1.,(fb(q.xz*vec2(3.,9.)+7.)-.5)*.09*exp(-h.x*.05))); vec3 r=reflect(rd,n); r.y=abs(r.y); vec2 k=trace(q+vec3(0,.004,0)+n*.004,r); if(k.y>2.5&&k.y<3.5) k.y=-1.; vec3 rc=shade(q,r,k.x,k.y,true); float fr=.10+.90*pow(1.-max(dot(-rd,n),0.),4.); c=mix(vec3(.025,.085,.09),rc,clamp(fr+.18,0.,1.)); c=mix(c,vec3(.80,.46,.26),(1.-exp(-pow(h.x*.030,1.6)))*.6); }
  if(S==4){ float b=0.; for(int i=0;i<40;i++){ float t=(float(i)+h1(gl_FragCoord.xy+O))/40.*min(h.x,11.); vec3 q=ro+rd*t; b+=sha(q,L)*exp(-.12*t); } c+=vec3(1.,.58,.27)*b/40.*.95; }
  c*=S==0?.92:1.; c=c/(1.+c*.36); c=pow(clamp(c*1.16,0.,1.),vec3(1./1.28)); c=mix(vec3(dot(c,vec3(.3,.55,.15))),c,1.10); o=vec4(c,1.);
}`;
(async()=>{ const ids=(process.argv[2]||'0,1,2,3,4').split(',').map(Number), W=+(process.argv[3]||480), AS=[.5,.6667,.5,.6667,1.2], hh=id=>Math.round(W*(id==4?.62:1)*AS[id]);
 const b=await chromium.launch({args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--ignore-gpu-blocklist']});
 await Promise.all(ids.map(async id=>{ const p=await b.newPage(); p.on('console',m=>console.log(m.text().slice(0,400)));
 const u=await p.evaluate(async([FS,S,W,H])=>{ const T=256,c=document.createElement('canvas'); c.width=c.height=T; const g=c.getContext('webgl2',{preserveDrawingBuffer:true}); const mk=(t,s)=>{const x=g.createShader(t);g.shaderSource(x,s);g.compileShader(x);if(!g.getShaderParameter(x,g.COMPILE_STATUS))throw new Error(g.getShaderInfoLog(x));return x;}; const P=g.createProgram(); g.attachShader(P,mk(g.VERTEX_SHADER,'#version 300 es\nin vec2 a;void main(){gl_Position=vec4(a,0,1);}')); g.attachShader(P,mk(g.FRAGMENT_SHADER,FS)); g.linkProgram(P); g.useProgram(P); g.bindBuffer(g.ARRAY_BUFFER,g.createBuffer()); g.bufferData(g.ARRAY_BUFFER,new Float32Array([-1,-1,3,-1,-1,3]),g.STATIC_DRAW); g.enableVertexAttribArray(0); g.vertexAttribPointer(0,2,g.FLOAT,false,0,0); const L=n=>g.getUniformLocation(P,n); g.viewport(0,0,T,T); g.uniform2f(L('R'),T,T); g.uniform2f(L('FULL'),W,H); g.uniform1i(L('S'),S); const out=document.createElement('canvas'); out.width=W; out.height=H; const x=out.getContext('2d'); for(let j=0;j<H;j+=T) for(let i=0;i<W;i+=T){ g.uniform2f(L('O'),i,j); g.drawArrays(g.TRIANGLES,0,3); x.drawImage(c,i,H-j-T); await new Promise(r=>setTimeout(r)); } return out.toDataURL('image/png'); },[FS,id,Math.round(W*(id==4?.62:1)),hh(id)]);
 fs.writeFileSync(`img/${process.argv[4]||'raw'}${id}.png`,Buffer.from(u.split(',')[1],'base64')); await p.close(); })); await b.close(); })();
