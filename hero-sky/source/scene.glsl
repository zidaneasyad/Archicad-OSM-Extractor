// world: X right, Y up, Z toward the viewer. Ortho view pitched 50 degrees: page v = Z*SP - Y*CP
const float SP=.7660, CP=.6428;
uniform vec4 B[12];      // x, z, yaw, scale  (scale 0 = absent)
uniform vec4 WATER;      // x, z, radius x, radius z
uniform float W;         // page width in units
uniform int CUT;         // 1 = roofs lifted off, for the drawing
uniform vec4 P[5];        // people in the yard x,z,height
#define NP 5
uniform vec4 ST[40]; uniform int NS;    // study models x,z,yaw,project+seed/100
float h1(vec2 p){ vec3 q=fract(vec3(p.xyx)*.1031); q+=dot(q,q.yzx+33.33); return fract((q.x+q.y)*q.z); }
float vn(vec2 p){ vec2 i=floor(p),f=fract(p),u=f*f*(3.-2.*f); return mix(mix(h1(i),h1(i+vec2(1,0)),u.x),mix(h1(i+vec2(0,1)),h1(i+vec2(1,1)),u.x),u.y); }
float fb(vec2 p){ float s=0.,a=.5; for(int i=0;i<5;i++){ s+=a*vn(p); p=mat2(1.6,1.2,-1.2,1.6)*p; a*=.5; } return s; }
float box(vec3 p, vec3 b){ vec3 d=abs(p)-b; return length(max(d,0.))+min(max(d.x,max(d.y,d.z)),0.); }
float box2(vec2 p, vec2 b){ vec2 d=abs(p)-b; return length(max(d,0.))+min(max(d.x,d.y),0.); }
float cyl(vec3 p, float r, float h){ vec2 d=vec2(length(p.xz)-r,abs(p.y)-h); return length(max(d,0.))+min(max(d.x,d.y),0.); }
float man(vec3 p, float h){ vec3 q=p/h; float t=length(vec3(q.x*.80,q.y-clamp(q.y,.50,.76),q.z*1.25))-.085; float l=length(vec3(abs(q.x)-.04,q.y-clamp(q.y,.0,.48),q.z))-.042; return min(min(t,l),length(q-vec3(0,.925,0))-.066)*h*.8; }
vec2 U(vec2 a, vec2 b){ return a.x<b.x?a:b; }
vec3 loc(vec3 p, vec4 b){ p.xz-=b.xy; float c=cos(b.z),s=sin(b.z); p.xz=mat2(c,s,-s,c)*p.xz; return p/b.w; }
float roadX(float z){ return W*.5+W*.30*sin(z*.105+.6)+W*.10*sin(z*.23+2.); }
float road(vec2 q){ float x=roadX(q.y), d=(roadX(q.y+.1)-x)/.1; return abs(q.x-x)/sqrt(1.+d*d); }
float lakeX(vec2 q){ vec2 e=(q-WATER.xy)/WATER.zw; float a=atan(e.y,e.x); return length(e)-1.-.10*sin(a*3.+.7)-.06*sin(a*5.+2.)-.10*(fb(q*.45)-.5); }
float groundX(vec2 q){
  float g=.34*(fb(q*.17)-.42)+.05*(fb(q*.9)-.5);
  float flat_=0.; for(int i=0;i<12;i++) if(B[i].w>0.) flat_=max(flat_,smoothstep(5.2*B[i].w,2.6*B[i].w,length(q-B[i].xy)));
  g*=1.-.92*flat_;
  float o=length((q-B[0].xy)/vec2(1.45,1.15)/B[0].w); float rk=1.-abs(2.*fb(q*1.1+3.)-1.);
  g+=smoothstep(1.9,.35,o+(rk-.6)*.9)*(.95+.25*rk)*B[0].w*.95;
  g=mix(-.30,g,smoothstep(-.03,.10,lakeX(q)));
  g-=.022*smoothstep(.27,.20,road(q))*smoothstep(.0,.2,lakeX(q)); return g; }
uniform highp sampler2D GT; uniform vec4 GR;      // baked terrain: height, lake distance; region x,z,w,h
float ground(vec2 q){ return texture(GT,(q-GR.xy)/GR.zw).r; }
float lake(vec2 q){ return texture(GT,(q-GR.xy)/GR.zw).g; }
uniform int AB[12]; uniform int NB; uniform vec4 TR[48]; uniform int NT; uniform float BY[12];
float cutY(int i){ return i==0?.62:i==1?.62:i==2?.70:i==3?.80:i==4?-.22:i==5?.55:i==6?.8:i==7?.55:i==8?.45:i==9?9.:.45; }

vec2 bld(int i, vec3 p){
  vec2 d=vec2(1e3,0.);
  if(i==0){ // ridge refuge: gabled timber tube on legs
    vec3 q=p-vec3(0,.78,0); float o=max(box(q,vec3(.60,.74,1.25)), dot(vec2(abs(q.x),q.y-.70),normalize(vec2(1.,.62))));
    float in_=max(box(q-vec3(0,-.02,0),vec3(.50,.62,1.35)), dot(vec2(abs(q.x),q.y-.56),normalize(vec2(1.,.62)))); d=vec2(max(o,-in_),7.);
    d=U(d,vec2(max(box(q-vec3(0,0,1.12),vec3(.52,.7,.02)),in_),4.)); d=U(d,vec2(max(box(q-vec3(0,0,-1.12),vec3(.52,.7,.02)),in_),7.));
    d=U(d,vec2(box(q-vec3(0,0,1.13),vec3(.02,.6,.03)),7.));
    for(int k=0;k<4;k++){ float z=-.85+.40*float(k); d=U(d,vec2(box(q-vec3(-.34,-.52,z),vec3(.15,.05,.16)),1.)); d=U(d,vec2(box(q-vec3(.34,-.52,z),vec3(.15,.05,.16)),1.)); }
    d=U(d,vec2(cyl(q-vec3(0,-.45,.72),.10,.17),5.));
    vec3 k=q; k.x=abs(k.x)-.45; k.z=abs(k.z)-.9; d=U(d,vec2(box(k-vec3(0,-.95,0),vec3(.04,.35,.04)),7.));
  } else if(i==1){ // slope house: three sliding slabs
    float s=box(p-vec3(.55,.30,.35),vec3(2.35,.06,1.05)); s=min(s,box(p-vec3(-.45,1.02,-.05),vec3(1.95,.06,1.10))); s=min(s,box(p-vec3(-1.05,1.72,-.30),vec3(1.10,.05,.85)));
    s=min(s,box(p-vec3(-2.28,.85,-.2),vec3(.08,.92,1.05))); s=min(s,box(p-vec3(-.45,.66,-1.05),vec3(1.9,.34,.06))); s=min(s,box(p-vec3(.35,.66,-.35),vec3(.06,.34,.75))); s=min(s,box(p-vec3(-1.0,.66,-.2),vec3(.05,.34,.45))); s=min(s,box(p-vec3(-.35,.66,.05),vec3(.7,.34,.05)));
    s=min(s,box(p-vec3(-1.05,1.36,-1.05),vec3(1.05,.32,.05))); vec3 c=p-vec3(2.6,.10,.35); c.z=abs(c.z)-.85; s=min(s,box(c,vec3(.05,.30,.05)));
    s=max(s,-box(p-vec3(1.75,.37,.55),vec3(.80,.05,.45))); d=vec2(s,1.); d=U(d,vec2(box(p-vec3(1.75,.29,.55),vec3(.80,.05,.45)),3.));
    d=U(d,vec2(max(box(p-vec3(-.75,.66,.72),vec3(1.45,.30,.015)),-1.),4.)); d=U(d,vec2(box(p-vec3(-1.05,1.36,.38),vec3(1.0,.30,.015)),4.));
    d=U(d,vec2(box(p-vec3(-1.6,.44,.25),vec3(.30,.09,.22)),5.)); d=U(d,vec2(box(p-vec3(-.5,.44,-.6),vec3(.42,.06,.16)),7.)); d=U(d,vec2(man(p-vec3(1.0,.36,1.1),.46),5.));
  } else if(i==2){ // arcade library: court, arches, shelves
    float L=3.9; float o=box(p-vec3(0,.85,0),vec3(L,.85,1.55)); vec3 a=p; a.x-=.78*clamp(round(a.x/.78),-4.,4.);
    float ar=min(box(a-vec3(0,.38,1.4),vec3(.27,.42,.45)),max(length(a.xy-vec2(0,.80))-.27,abs(a.z-1.4)-.45)); float up=min(box(a-vec3(0,1.26,1.5),vec3(.20,.12,.25)),max(length(a.xy-vec2(0,1.38))-.20,abs(a.z-1.5)-.25));
    float s=max(o,-ar); s=max(s,-up); s=max(s,-box(p-vec3(0,.80,-.30),vec3(L-.12,.72,1.12))); s=max(s,-box(p-vec3(-1.55,1.2,-.35),vec3(1.0,1.2,.62)));
    s=min(s,max(abs(box2(p.xz-vec2(-1.55,-.35),vec2(1.05,.67)))-.045,abs(p.y-.85)-.84)); d=vec2(s,1.);
    vec3 k=p-vec3(1.75,.36,-.35); k.x-=.42*clamp(round(k.x/.42),-3.,4.); d=U(d,vec2(box(k,vec3(.07,.36,.72)),7.)); vec3 r=p-vec3(1.6,1.74,-.3); r.x-=.8*clamp(round(r.x/.8),-1.,2.); d=U(d,vec2(box(r,vec3(.22,.10,.62)),4.));
    d=U(d,vec2(box(p-vec3(0,.03,1.95),vec3(L+.2,.05,.40)),1.)); d=U(d,vec2(box(p-vec3(0,.0,2.25),vec3(L+.4,.05,.40)),1.));
    d=U(d,vec2(length((p-vec3(-1.55,.75,-.35))*vec3(1.,.8,1.))-.42,9.)); d=U(d,vec2(man(p-vec3(-2.2,.04,2.95),.46),5.)); d=U(d,vec2(man(p-vec3(-1.95,.04,3.05),.42),5.)); d=U(d,vec2(man(p-vec3(1.9,.04,3.2),.46),5.));
  } else if(i==3){ // ring baths
    float r=length(p.xz), an=atan(p.z,p.x), N=20., st=6.28318/N, a=an-st*round(an/st); vec2 k=r*vec2(cos(a),sin(a));
    float s=max(box2(k-vec2(1.95,0),vec2(.12,.12)),abs(p.y-.45)-.75); s=min(s,max(abs(r-1.95)-.26,abs(p.y-1.24)-.07)); s=min(s,max(abs(r-1.35)-.16,abs(p.y+.0)-.10)); s=min(s,max(max(abs(r-1.62)-.12,abs(p.y+.12)-.10),0.));
    s=min(s,box(p-vec3(-2.9,.04,0),vec3(.95,.06,.26))); for(int j=0;j<4;j++) s=min(s,box(p-vec3(-.95+.18*float(j),-.02-.07*float(j),0),vec3(.10,.05,.34)));
    d=vec2(s,1.); d=U(d,vec2(man(p-vec3(-2.6,.10,.0),.44),5.)); d=U(d,vec2(man(p-vec3(.95,.10,.95),.42),5.)); d=U(d,vec2(length((p-vec3(.2,-.12,-.4))*vec3(1.,1.,1.))-.07,5.));
  } else if(i==4){ // light archive: a square, one round hole, the hall below
    float pl=box(p-vec3(0,-.03,0),vec3(2.6,.07,2.0)); pl=max(pl,-cyl(p-vec3(.35,0,-.1),.80,2.)); float s=pl; s=min(s,max(abs(length(p.xz-vec2(.35,-.1))-.86)-.06,abs(p.y-.10)-.10));
    float hall=max(box(p-vec3(0,-.85,0),vec3(2.5,.80,1.9)),-box(p-vec3(0,-.70,0),vec3(2.36,.86,1.76))); s=min(s,hall);
    vec3 k=p-vec3(0,-.75,0); k.z=abs(k.z)-1.55; k.x-=.42*clamp(round(k.x/.42),-5.,5.); s=min(s,box(k,vec3(.05,.62,.20))); vec3 c=p-vec3(0,-.75,0); c.z=abs(c.z)-1.05; c.x-=.84*clamp(round(c.x/.84),-2.,2.); s=min(s,box(c,vec3(.07,.72,.07)));
    s=min(s,cyl(p-vec3(.35,-1.35,-.1),.55,.10)); for(int j=0;j<6;j++) s=min(s,box(p-vec3(-1.95+.13*float(j),-.18-.16*float(j),1.2),vec3(.07,.08,.28))); d=vec2(s,1.);
    d=U(d,vec2(man(p-vec3(.55,-1.25,-.1),.46),5.)); d=U(d,vec2(man(p-vec3(-1.3,.05,1.2),.46),5.)); vec3 b=p-vec3(1.9,.14,1.1); d=U(d,vec2(box(b,vec3(.36,.10,.12)),7.));
  } else if(i==5){ // our own shed: sawtooth roof, one table
    float s=box(p-vec3(0,.5,0),vec3(2.2,.5,1.0)); float x=p.x+2.2; float t=mod(x,.88)/.88; float roof=(p.y-1.0-.42*(1.-t))*.8; roof=max(roof,box2(p.xz,vec2(2.2,1.0))); roof=max(roof,.9-p.y); s=min(s,roof);
    s=max(s,-box(p-vec3(0,.46,0),vec3(2.10,.46,.90))); s=max(s,-box(p-vec3(1.2,.36,1.),vec3(.55,.36,.3))); d=vec2(s,1.); d=U(d,vec2(box(p-vec3(-.45,.30,.05),vec3(1.15,.03,.30)),7.)); vec3 k=p-vec3(-.45,.14,.05); k.z=abs(k.z)-.46; k.x-=.38*clamp(round(k.x/.38),-3.,3.); d=U(d,vec2(box(k,vec3(.08,.14,.08)),5.));
  } else if(i==6){ // weather station: a leaning mast on a drum
    float s=max(abs(length(p.xz)-.62)-.06,abs(p.y-.45)-.45); vec3 q=p-vec3(0,1.5,0); q.x-=.16*q.y; s=min(s,max(length(q.xz)-.07-.05*(1.-q.y),abs(q.y)-1.35)); s=min(s,box(p-vec3(0,.92,0),vec3(.8,.04,.8))); d=vec2(s,1.); d=U(d,vec2(box(p-vec3(.0,.2,.1),vec3(.22,.2,.12)),7.)); 
  } else if(i==7){ // snowline chapel: a cone cut by a slot
    float r=length(p.xz); float o=max((r-.95+.62*p.y)*.85,-p.y); o=max(o,p.y-1.42); float in_=(r-.83+.62*p.y)*.85; float s=max(o,-max(in_,-p.y+.03)); s=max(s,-box(p-vec3(0,.6,.8),vec3(.06,.9,.8))); d=vec2(s,1.); vec3 k=p-vec3(0,.10,.1); k.z-=.24*clamp(round(k.z/.24),-1.,1.); d=U(d,vec2(box(k,vec3(.34,.09,.05)),7.));
  } else if(i==8){ // orchard school: three pitched bars
    vec3 q=p; q.x-=.95*clamp(round(q.x/.95),-1.,1.); float o=max(box(q-vec3(0,.42,0),vec3(.33,.42,1.05)),dot(vec2(abs(q.x),q.y-.86),normalize(vec2(1.,1.1)))); float s=max(o,-max(box(q-vec3(0,.36,0),vec3(.27,.40,.98)),dot(vec2(abs(q.x),q.y-.78),normalize(vec2(1.,1.1))))); s=min(s,box(p-vec3(0,.18,-.75),vec3(1.2,.18,.12))); d=vec2(s,7.); vec3 k=q-vec3(0,.09,0); k.z-=.32*clamp(round(k.z/.32),-2.,2.); d=U(d,vec2(box(k,vec3(.13,.09,.06)),1.));
  } else if(i==9){ // quarry theatre: half rings stepping down
    float r=length(p.xz); float s=1e3; for(int j=0;j<5;j++){ float f=float(j); s=min(s,max(max(abs(r-.52-.2*f)-.10,-p.z-.05),abs(p.y-.06*f-.02)-.05-.03*f)); } s=min(s,cyl(p-vec3(0,.0,-.1),.40,.05)); d=vec2(s,1.); d=U(d,vec2(box(p-vec3(0,.42,-.50),vec3(.75,.42,.05)),1.)); d=U(d,vec2(man(p-vec3(.05,.05,-.05),.36),5.));
  } else { // ferry hall: a run of vaults
    vec3 q=p; q.x-=.66*clamp(round(q.x/.66),-1.,1.); float o=min(box(q-vec3(0,.22,0),vec3(.31,.24,.95)),max(length(q.xy-vec2(0,.46))-.31,abs(q.z)-.95)); float n=min(box(q-vec3(0,.20,0),vec3(.25,.26,1.1)),max(length(q.xy-vec2(0,.46))-.25,abs(q.z)-1.1)); d=vec2(max(o,-n),1.); d=U(d,vec2(box(p-vec3(0,.02,1.5),vec3(.18,.04,.7)),7.));
  }
  return d;
}
vec2 study(int t, float n, vec3 p){ // small massing attempts, each a different wrong answer on the way to the building
  float a=h1(vec2(n,1.7)),b=h1(vec2(n,5.3)),c=h1(vec2(n,9.1)); float s;
  if(t==0){ float w=.16+.10*a,h=.22+.26*b,sl=.55+.9*c; s=max(box(p-vec3(0,h,0),vec3(w,h,.26+.12*b)),dot(vec2(abs(p.x+.06*(a-.5)),p.y-h*2.),normalize(vec2(1.,sl)))); s=max(s,-max(box(p-vec3(0,h*.9,.2),vec3(w*.72,h*.8,.30)),dot(vec2(abs(p.x),p.y-h*1.8),normalize(vec2(1.,sl))))); if(n>3.) s=min(s,box(p-vec3(.0,.04,0),vec3(.30,.03,.38))); return vec2(s,7.); }
  if(t==1){ s=box(p-vec3(.10*(a-.3),.05,0),vec3(.42,.035,.24)); s=min(s,box(p-vec3(-.12+.3*b,.20+.05*c,.02),vec3(.34-.1*a,.03,.22))); s=min(s,box(p-vec3(-.2+.35*c,.37,-.05),vec3(.20+.08*b,.028,.18))); s=min(s,box(p-vec3(-.30+.25*b,.19,-.1),vec3(.035,.19,.16))); s=min(s,box(p-vec3(.18-.2*c,.12,-.12),vec3(.16,.10,.03))); return vec2(s,1.); }
  if(t==2){ float N=3.+floor(a*3.),L=.50; s=box(p-vec3(0,.17+.06*b,0),vec3(L,.17+.06*b,.20)); vec3 q=p; float st=2.*L/N; q.x=mod(q.x+L,st)-st*.5; float w=st*(.26+.10*c); s=max(s,-min(box(q-vec3(0,.08,.12),vec3(w,.14,.3)),max(length(q.xy-vec2(0,.22))-w,abs(q.z-.12)-.3))); if(b>.5) s=max(s,-box(p-vec3(.1*a,.3,-.03),vec3(.22,.3,.09))); return vec2(s,1.); }
  if(t==3){ float r=length(p.xz),N=5.+floor(a*9.),an=atan(p.z,p.x),ss=6.28318/N; an-=ss*round(an/ss); vec2 k=r*vec2(cos(an),sin(an)); s=max(box2(k-vec2(.36,0),vec2(.035+.04*b,.05+.05*c)),abs(p.y-.16)-.17); s=min(s,max(abs(r-.36)-.07,abs(p.y-.36)-.03)); if(c>.5) s=min(s,max(r-.16,abs(p.y-.03)-.05)); s=min(s,max(abs(r-.44)-.05,abs(p.y)-.04)); return vec2(s,1.); }
  s=box(p-vec3(0,.10,0),vec3(.44,.10,.34)); vec2 o=vec2(.16*(a-.5),.12*(b-.5)); s=max(s,-(c<.5?cyl(p-vec3(o.x,.2,o.y),.13+.12*a,.17):box(p-vec3(o.x,.2,o.y),vec3(.10+.14*b,.17,.10+.10*a)))); if(a>.5) s=min(s,box(p-vec3(-.3,.24,.2),vec3(.08,.10,.08))); return vec2(s,1.); }
float trees(vec3 p){ // cypresses and round crowns
  float best=1e3; for(int i=0;i<NT;i++){ vec4 m=TR[i]; float dd=length(p.xz-m.xy); if(dd>.72){ best=min(best,dd-.5); continue; }
    float h=m.z; vec3 t=p-vec3(m.x,ground(m.xy),m.y); best=min(best, m.w<.5 ? (length(vec3(t.x,(t.y-h*.62)*.30,t.z))-h*.17)*.75 : length(t-vec3(0,h*.36,0))-h*.33-.02*sin(t.x*40.)*sin(t.z*40.)); }
  return best; }
int gCutB=-1; float gCutD=1e3;
vec2 map(vec3 p){
  float hole=1e3; vec3 a=loc(p,B[4]); if(B[4].w>0.) hole=max(box(a-vec3(0,-.85,0),vec3(2.45,.95,1.85)),-1.)*B[4].w;
  float g=(p.y-ground(p.xz))*.72; g=max(g,-hole); vec2 d=vec2(g,6.); float wl=lake(p.xz); if(wl<.3) d=U(d,vec2(max(p.y+.06,wl*2.-.1),3.));
  d=U(d,vec2(trees(p),9.));
  for(int n=0;n<NB;n++){ int i=AB[n]; vec4 b=B[i]; float R=(i==2?4.9:i==1||i==3?4.1:i==4||i==5?3.4:1.7)*b.w; float far=length(p.xz-b.xy)-R; if(far>.4){ d=U(d,vec2(far,1.)); continue; }
    float y0=BY[i]; vec3 q=loc(p-vec3(0,y0,0),b); vec2 k=bld(i,q); if(CUT==1){ float c=q.y-cutY(i); if(c>k.x) k.x=c; if(c>-.004&&c<.02) { } } k.x*=b.w*.9; d=U(d,k); }
  for(int i=0;i<NS;i++){ vec4 m=ST[i]; float far=length(p.xz-m.xy)-.62; if(far>.25){ d=U(d,vec2(far,1.)); continue; } vec3 q=p-vec3(m.x,ground(m.xy),m.y); float c=cos(m.z),s=sin(m.z); q.xz=mat2(c,s,-s,c)*q.xz; vec2 k=study(int(floor(m.w)),fract(m.w)*100.,q/.92); k.x*=.80; if(CUT==1&&q.y-.16>k.x) k.x=q.y-.16; d=U(d,k); }
  // people waiting in the yard: PEOPLE
  for(int i=0;i<NP;i++){ vec4 m=P[i]; if(length(p.xz-m.xy)<1.) d=U(d,vec2(man(p-vec3(m.x,ground(m.xy)-.02,m.y),m.z),5.)); }
  return d; }
