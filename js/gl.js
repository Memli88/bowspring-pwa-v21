// Tiny WebGL renderer + procedural geometry (no dependencies)
import { M, V } from './math.js';

// ------------------------------ geometry ------------------------------
function gridNormals(pos, rings, seg, flip) {
  const nor = new Float32Array(pos.length), P = (i, j) => { const k = (i * seg + ((j % seg) + seg) % seg) * 3; return [pos[k], pos[k + 1], pos[k + 2]]; };
  for (let i = 0; i < rings; i++) for (let j = 0; j < seg; j++) {
    const a = P(i, j + 1), b = P(i, j - 1), c = P(Math.min(i + 1, rings - 1), j), d = P(Math.max(i - 1, 0), j);
    let n = V.cross(V.sub(a, b), V.sub(c, d)); n = V.norm(n); if (flip) n = V.scale(n, -1);
    const k = (i * seg + j) * 3; nor[k] = n[0]; nor[k + 1] = n[1]; nor[k + 2] = n[2];
  }
  return nor;
}
// stations: {y, rx, rz, zc, c:[r,g,b]} along +Y. Returns indexed mesh, open ends capped by fans.
export function loft(stations, seg = 18, capEnds = true) {
  const R = stations.length, pos = new Float32Array((R * seg + 2) * 3), col = new Float32Array((R * seg + 2) * 3);
  stations.forEach((s, i) => {
    for (let j = 0; j < seg; j++) {
      const a = (j / seg) * Math.PI * 2, k = (i * seg + j) * 3;
      pos[k] = s.rx * Math.cos(a); pos[k + 1] = s.y; pos[k + 2] = (s.zc || 0) + s.rz * Math.sin(a);
      const c = s.c || [.8, .8, .8]; col[k] = c[0]; col[k + 1] = c[1]; col[k + 2] = c[2];
    }
  });
  const nor0 = gridNormals(pos.subarray(0, R * seg * 3), R, seg, false);
  const nor = new Float32Array(pos.length); nor.set(nor0);
  const idx = [];
  for (let i = 0; i < R - 1; i++) for (let j = 0; j < seg; j++) {
    const a = i * seg + j, b = i * seg + (j + 1) % seg, c = (i + 1) * seg + j, d = (i + 1) * seg + (j + 1) % seg;
    idx.push(a, c, b, b, c, d);
  }
  const c0 = R * seg, c1 = R * seg + 1;
  const s0 = stations[0], s1 = stations[R - 1];
  pos.set([0, s0.y, s0.zc || 0], c0 * 3); nor.set([0, -1, 0], c0 * 3); col.set(s0.c || [.8, .8, .8], c0 * 3);
  pos.set([0, s1.y, s1.zc || 0], c1 * 3); nor.set([0, 1, 0], c1 * 3); col.set(s1.c || [.8, .8, .8], c1 * 3);
  if (capEnds) for (let j = 0; j < seg; j++) {
    const n = (j + 1) % seg;
    idx.push(c0, j, n); idx.push(c1, (R - 1) * seg + n, (R - 1) * seg + j);
  }
  return { pos, nor, col, idx: new Uint16Array(idx), rings: R, seg };
}
export function sphere(lat = 14, lon = 22, color = [1, 1, 1]) {
  const pos = [], nor = [], col = [], idx = [];
  for (let i = 0; i <= lat; i++) {
    const th = (i / lat) * Math.PI, y = Math.cos(th), r = Math.sin(th);
    for (let j = 0; j <= lon; j++) {
      const ph = (j / lon) * Math.PI * 2, x = r * Math.cos(ph), z = r * Math.sin(ph);
      pos.push(x, y, z); nor.push(x, y, z); col.push(...color);
    }
  }
  for (let i = 0; i < lat; i++) for (let j = 0; j < lon; j++) {
    const a = i * (lon + 1) + j, b = a + lon + 1;
    idx.push(a, b, a + 1, a + 1, b, b + 1);
  }
  return { pos: new Float32Array(pos), nor: new Float32Array(nor), col: new Float32Array(col), idx: new Uint16Array(idx) };
}
export function torus(R = 1, r = .1, seg = 40, tseg = 12) {
  const pos = [], nor = [], col = [], idx = [];
  for (let i = 0; i <= seg; i++) {
    const a = (i / seg) * Math.PI * 2, ca = Math.cos(a), sa = Math.sin(a);
    for (let j = 0; j <= tseg; j++) {
      const b = (j / tseg) * Math.PI * 2, cb = Math.cos(b), sb = Math.sin(b);
      pos.push((R + r * cb) * ca, r * sb, (R + r * cb) * sa); nor.push(cb * ca, sb, cb * sa); col.push(1, 1, 1);
    }
  }
  for (let i = 0; i < seg; i++) for (let j = 0; j < tseg; j++) {
    const a = i * (tseg + 1) + j, b = a + tseg + 1;
    idx.push(a, a + 1, b, a + 1, b + 1, b);
  }
  return { pos: new Float32Array(pos), nor: new Float32Array(nor), col: new Float32Array(col), idx: new Uint16Array(idx) };
}
export function disc(radius = 1, seg = 48, y = 0) {
  const pos = [0, y, 0], nor = [0, 1, 0], col = [1, 1, 1], idx = [];
  for (let i = 0; i < seg; i++) { const a = (i / seg) * Math.PI * 2; pos.push(Math.cos(a) * radius, y, Math.sin(a) * radius); nor.push(0, 1, 0); col.push(1, 1, 1); }
  for (let i = 0; i < seg; i++) idx.push(0, 1 + (i + 1) % seg, 1 + i);
  return { pos: new Float32Array(pos), nor: new Float32Array(nor), col: new Float32Array(col), idx: new Uint16Array(idx) };
}
export function roundedSlab(w, d, h, r, seg = 8) {   // yoga mat / bolster: rounded-rect prism centred on origin, top at +h/2
  const pts = [];
  const cs = [[w / 2 - r, d / 2 - r, 0], [-w / 2 + r, d / 2 - r, 90], [-w / 2 + r, -d / 2 + r, 180], [w / 2 - r, -d / 2 + r, 270]];
  for (const [cx, cz, a0] of cs) for (let i = 0; i <= seg; i++) { const a = (a0 + (i / seg) * 90) * Math.PI / 180; pts.push([cx + Math.cos(a) * r, cz + Math.sin(a) * r]); }
  const n = pts.length, pos = [], nor = [], col = [], idx = [];
  // top
  pos.push(0, h / 2, 0); nor.push(0, 1, 0); col.push(1, 1, 1);
  for (const p of pts) { pos.push(p[0], h / 2, p[1]); nor.push(0, 1, 0); col.push(1, 1, 1); }
  for (let i = 0; i < n; i++) idx.push(0, 1 + (i + 1) % n, 1 + i);
  // side
  const b = pos.length / 3;
  for (let i = 0; i < n; i++) {
    const p = pts[i], q = pts[(i + 1) % n], nx = p[0] - (cs[Math.floor(i / (seg + 1))][0]), nz = p[1] - cs[Math.floor(i / (seg + 1))][1], l = Math.hypot(nx, nz) || 1;
    pos.push(p[0], h / 2, p[1], p[0], -h / 2, p[1]); nor.push(nx / l, 0, nz / l, nx / l, 0, nz / l); col.push(1, 1, 1, 1, 1, 1);
  }
  for (let i = 0; i < n; i++) { const a = b + i * 2, c = b + ((i + 1) % n) * 2; idx.push(a, a + 1, c, c, a + 1, c + 1); }
  return { pos: new Float32Array(pos), nor: new Float32Array(nor), col: new Float32Array(col), idx: new Uint16Array(idx) };
}
export { gridNormals };

// ------------------------------ shaders ------------------------------
const LIT_VS = `attribute vec3 aPos,aNor,aCol;uniform mat4 uVP,uModel;uniform mat3 uNM;varying vec3 vN,vW,vC;
void main(){vec4 w=uModel*vec4(aPos,1.);vW=w.xyz;vN=normalize(uNM*aNor);vC=aCol;gl_Position=uVP*w;}`;
const LIT_FS = `precision mediump float;varying vec3 vN,vW,vC;uniform vec3 uCam,uColor,uEmis,uRimCol;
uniform float uAlpha,uSpec,uShin,uRim,uWrap,uFres,uVcol,uUnlit,uSSS;
void main(){
 vec3 N=normalize(vN);if(!gl_FrontFacing)N=-N;
 vec3 V=normalize(uCam-vW);
 vec3 base=uColor*mix(vec3(1.),vC,uVcol);
 float nv=clamp(dot(N,V),0.,1.);
 vec3 col;
 if(uUnlit>.5){col=base+uEmis;}
 else{
  vec3 L1=normalize(vec3(.45,.85,.55)),L2=normalize(vec3(-.75,.35,-.45)),L3=normalize(vec3(.1,.4,-.9));
  float hemi=.5+.5*N.y;vec3 amb=mix(vec3(.30,.27,.29),vec3(.66,.69,.76),hemi);
  float ndl=dot(N,L1);float w=clamp((ndl+uWrap)/(1.+uWrap),0.,1.);
  vec3 diff=base*(amb*.62+vec3(1.,.96,.9)*w*.88+vec3(.55,.62,.8)*clamp(dot(N,L2)*.5+.5,0.,1.)*.22);
  diff+=base*vec3(1.,.38,.28)*pow(clamp(1.-abs(ndl),0.,1.),2.)*uSSS*.35;
  vec3 H=normalize(L1+V);float sp=pow(max(dot(N,H),0.),uShin)*uSpec;
  float rim=pow(1.-nv,3.)*uRim+pow(clamp(dot(N,L3),0.,1.),2.)*uRim*.5*(1.-nv);
  col=diff+vec3(sp)+uRimCol*rim+uEmis;
  if(uVcol>.5&&vC.r>.6&&vC.b<.45){vec3 R=reflect(-V,N);float band=smoothstep(.1,.7,R.y)+.5*pow(max(dot(R,L2),0.),6.);
   col=vC*(.42+.5*w+.55*band)+vec3(1.,.93,.75)*pow(max(dot(N,H),0.),70.)*1.1;}
 }
 float a=uAlpha*mix(1.,.45+.55*pow(1.-nv,1.4),uFres);
 gl_FragColor=vec4(col,a);}`;
const BG_VS = `attribute vec2 aP;varying vec2 vP;void main(){vP=aP;gl_Position=vec4(aP,.9999,1.);}`;
const BG_FS = `precision mediump float;varying vec2 vP;uniform vec3 uTop,uBot,uGlow;uniform float uAsp;
void main(){float t=clamp(vP.y*.5+.5,0.,1.);vec3 c=mix(uBot,uTop,smoothstep(0.,1.,t));
 vec2 q=vec2(vP.x*uAsp,vP.y+.15);float g=exp(-dot(q,q)*1.4);c+=uGlow*g*.55;
 float v=smoothstep(1.7,.35,length(vP*vec2(uAsp*.7,1.)));c*=.72+.28*v;gl_FragColor=vec4(c,1.);}`;
const SH_VS = `attribute vec3 aPos;uniform mat4 uVP,uModel,uSh;void main(){gl_Position=uVP*uSh*uModel*vec4(aPos,1.);}`;
const SH_FS = `precision mediump float;uniform float uA;void main(){gl_FragColor=vec4(0.,0.,0.,uA);}`;
const SP_VS = `attribute vec2 aC;attribute vec3 aCen;attribute vec4 aCol;attribute vec2 aS;uniform mat4 uVP;uniform vec3 uR,uU;varying vec2 vC;varying vec4 vCol;varying float vT;
void main(){vC=aC;vCol=aCol;vT=aS.y;vec3 w=aCen+(uR*aC.x+uU*aC.y)*aS.x;gl_Position=uVP*vec4(w,1.);}`;
const SP_FS = `precision mediump float;varying vec2 vC;varying vec4 vCol;varying float vT;
void main(){float r=length(vC);if(r>1.)discard;float a;
 if(vT<.5){a=pow(1.-r,2.2);}else if(vT<1.5){a=smoothstep(.55,.75,r)*smoothstep(1.,.85,r);}else{a=pow(1.-r,3.5);}
 gl_FragColor=vec4(vCol.rgb*a*vCol.a,a*vCol.a);}`;

// ---------------- skinned figure ----------------
// dual-quaternion skinning in the vertex shader (body bones, finger bones and toes)
export const NB = 71;
const SKIN_FN = `attribute vec4 aBi,aBw;uniform vec4 uDQ[${NB * 2}];
void dqBlend(out vec4 r,out vec4 d){
 int i0=int(aBi.x+.5)*2,i1=int(aBi.y+.5)*2,i2=int(aBi.z+.5)*2,i3=int(aBi.w+.5)*2;
 vec4 r0=uDQ[i0],r1=uDQ[i1],r2=uDQ[i2],r3=uDQ[i3];
 float w1=dot(r0,r1)<0.?-aBw.y:aBw.y,w2=dot(r0,r2)<0.?-aBw.z:aBw.z,w3=dot(r0,r3)<0.?-aBw.w:aBw.w;
 r=r0*aBw.x+r1*w1+r2*w2+r3*w3;d=uDQ[i0+1]*aBw.x+uDQ[i1+1]*w1+uDQ[i2+1]*w2+uDQ[i3+1]*w3;
 float il=1./length(r);r*=il;d*=il;}
vec3 dqRot(vec4 r,vec3 v){return v+2.*cross(r.xyz,cross(r.xyz,v)+r.w*v);}
vec3 dqPoint(vec4 r,vec4 d,vec3 p){return dqRot(r,p)+2.*(r.w*d.xyz-d.w*r.xyz+cross(r.xyz,d.xyz));}`;
// skin, clothing and eyes, with the muscle map painted on the same surface
const FG_VS = `attribute vec3 aPos;attribute vec4 aNor,aCol,aUV,aMus,aExt;uniform mat4 uVP;uniform vec4 uMus[48];uniform float uBreath,uOff;
varying vec3 vN,vW,vB,vM,vK;varying vec4 vC,vUV,vE;
${SKIN_FN}
void main(){vec4 r,d;dqBlend(r,d);vec3 p=aPos+aNor.xyz*(aNor.w*uBreath+uOff);vec3 w=dqPoint(r,d,p);
 vW=w;vB=aPos;vN=dqRot(r,aNor.xyz);vC=aCol;vUV=aUV;vE=aExt;
 vec4 a=uMus[int(aMus.x+.5)],b=uMus[int(aMus.z+.5)];float s=aMus.y+aMus.w;
 vM=s>.001?(a.rgb*aMus.y+b.rgb*aMus.w)/s:a.rgb;
 vK=vec3(max(aMus.y,aMus.w),s>.001?(a.a*aMus.y+b.a*aMus.w)/s:0.,aMus.y);
 gl_Position=uVP*vec4(w,1.);}`;
const HIGHP = `#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif
`;
const LIGHTS = `const vec3 L1=vec3(.3836,.7245,.4688);const vec3 L2=vec3(-.8188,.3821,-.4913);const vec3 L3=vec3(.1010,.4041,-.9091);
vec3 lin(vec3 c){return pow(c,vec3(2.2));}
vec3 out8(vec3 c){c=c*(1.+c*.12)/(1.+c*.30);return pow(max(c,0.),vec3(.4545));}`;
const FG_FS = HIGHP + `varying vec3 vN,vW,vB,vM,vK;varying vec4 vC,vUV,vE;uniform vec3 uCam;uniform float uSkin,uMusOn,uMode,uOff;uniform sampler2D uTex;
${LIGHTS}
float hash(vec3 p){p=fract(p*.3183099+vec3(.11,.17,.23));p*=17.;return fract(p.x*p.y*p.z*(p.x+p.y+p.z));}
float noise(vec3 x){vec3 i=floor(x),f=fract(x);f=f*f*(3.-2.*f);
 return mix(mix(mix(hash(i),hash(i+vec3(1,0,0)),f.x),mix(hash(i+vec3(0,1,0)),hash(i+vec3(1,1,0)),f.x),f.y),
            mix(mix(hash(i+vec3(0,0,1)),hash(i+vec3(1,0,1)),f.x),mix(hash(i+vec3(0,1,1)),hash(i+vec3(1,1,1)),f.x),f.y),f.z);}
void main(){
 vec3 N=normalize(vN);if(!gl_FrontFacing)N=-N;vec3 Vd=uCam-vW;float dist=length(Vd);vec3 V=Vd/dist;
 float ao=vUV.z,gloss=vUV.w;vec4 tx=texture2D(uTex,vUV.xy);
 float hemi=.5+.5*N.y;vec3 amb=mix(vec3(.30,.235,.215),vec3(.56,.62,.74),hemi);
 if(uMode>.5){   // eyes: wet, sharp highlights, shaded by the lids
  vec3 alb=lin(tx.rgb);float d1=clamp((dot(N,L1)+.5)/1.5,0.,1.);
  vec3 col=alb*(amb*.80+vec3(1.,.95,.9)*d1*.75)*(.25+.75*ao);
  vec3 H=normalize(L1+V),H2=normalize(normalize(V+vec3(-.25,.42,0.))+V);
  col+=vec3(pow(max(dot(N,H),0.),260.)*1.6+pow(max(dot(N,H2),0.),420.)*.9)*(.45+.55*ao);
  float al=uSkin<.01?.92:uSkin;gl_FragColor=vec4(out8(col),al);return;}
 if(uOff>0.&&vE.y<0.)discard;
 float cloth=smoothstep(-.0011,.0011,vE.y);float bra=step(.5,vE.z);
 float near=1.-smoothstep(.8,2.2,dist);
 // fine grain of skin or fabric
 vec3 g=vB*mix(760.,620.,cloth);
 vec3 jit=vec3(noise(g),noise(g+vec3(31.7,0,0)),noise(g+vec3(0,57.3,0)))-.5;
 N=normalize(N+jit*mix(.16,.22,cloth)*near);
 float open=1.-step(.01,uSkin);
 vec3 flesh=tx.rgb;flesh=mix(flesh,vec3(.74,.56,.52),open*uMusOn);flesh=mix(flesh,vC.rgb,vC.a*uMusOn);
 flesh=mix(flesh,vec3(.96,.94,.92),clamp(-vC.a,0.,1.));
 vec3 wear=vec3(.055,.052,.058);
 float seam=(1.-smoothstep(.0004,.0016,abs(vE.w)))+(1.-smoothstep(.0006,.0030,vE.y));
 wear*=1.-.22*clamp(seam,0.,1.);
 float stitch=(1.-smoothstep(.0003,.0008,abs(vE.y-.0042)))*step(.45,fract((vB.x+vB.y*.8+vB.z)*260.))*near;
 wear+=vec3(.11)*stitch;
 wear+=vec3(.035)*(1.-smoothstep(.0004,.0012,abs(vE.y-.0018)));
 wear*=1.+(noise(vB*410.)-.5)*.16*near+(noise(vB*55.)-.5)*.06;
 wear*=1.+.13*sin((vB.x+vB.z*.6)*2300.)*near;
 vec3 base=lin(mix(flesh,wear,cloth));
 float act=smoothstep(.1,.8,vK.y);
 float cov=uMusOn*smoothstep(.10,.72,vK.x);
 float fib=smoothstep(-.8,.95,sin(vE.x*760.));
 vec3 mc=lin(vM*mix(1.,.76+.30*fib,smoothstep(.45,.9,vK.z)));
 float k=cov*mix(mix(.12,.78,act),.96,open)*(1.-cloth*mix(.34,.45,open));
 base=mix(base,mc,k);
 float aSkin=mix(uSkin,min(1.,uSkin*1.3+.08),cloth);
 float alpha=max(aSkin,k*(.55+.45*act));
 if(open>.5)alpha=mix(mix(.93,1.,cov),.9,cloth);
 float skinF=1.-cloth;
 // diffuse: light bleeds further into skin in red than in green and blue
 float ndl=dot(N,L1);vec3 wr=mix(vec3(.25),vec3(.52,.28,.18),skinF);vec3 d=clamp((ndl+wr)/(1.+wr),0.,1.);d*=d*(1.-.35*skinF)+.35*skinF+.0;
 vec3 aoc=mix(vec3(ao),pow(vec3(ao),vec3(.62,.96,1.12)),skinF);
 vec3 col=base*(amb*aoc*.92+vec3(1.,.92,.84)*vec3(1.10,.97,.84)*d*1.10*(.62+.38*aoc)+vec3(.45,.55,.80)*clamp(dot(N,L2)*.6+.4,0.,1.)*.28*aoc);
 // highlights
 vec3 H=normalize(L1+V);float nh=max(dot(N,H),0.);float fres=.03+.97*pow(1.-max(dot(V,H),0.),5.);
 float sp=mix(pow(nh,13.)*.085+pow(nh,70.)*gloss*.55,pow(nh,18.)*.085,cloth)*clamp(ndl*3.,0.,1.);
 col+=vec3(1.,.95,.90)*sp*(.55+fres*3.)*(.4+.6*ao);
 vec3 H2=normalize(L2+V);col+=vec3(.55,.66,.9)*pow(max(dot(N,H2),0.),22.)*mix(.06+.10*gloss,.05,cloth)*ao;
 float wetS=skinF*(1.-open)*ao;
 col+=vec3(1.,.92,.78)*wetS*(pow(nh,30.)*.20+pow(max(dot(N,H2),0.),36.)*.07)*clamp(ndl*2.+.5,0.,1.);
 vec3 q=vB*135.,ci=floor(q),dl=q-ci-.3-.4*vec3(hash(ci),hash(ci+17.),hash(ci+43.));
 dl.y*=.7;float rr=.15+.2*hash(ci+7.),dd=length(dl)/rr;
 float dm=(1.-smoothstep(.7,1.,dd))*wetS*(1.-smoothstep(4.,7.,dist))*step(.68,hash(ci+91.));
 vec3 dn=normalize(N+dl/rr*1.1);
 col*=1.-.26*dm*smoothstep(.45,1.,dd);
 col+=vec3(1.,.96,.9)*dm*(pow(max(dot(dn,H),0.),40.)*.8+pow(1.-max(dot(dn,V),0.),3.)*.07);
 float nv=clamp(dot(N,V),0.,1.);
 col+=mix(vec3(.62,.42,.36),vec3(.20,.36,.55),cloth)*(pow(1.-nv,4.)*.20+pow(clamp(dot(N,L3),0.,1.),2.)*.16*(1.-nv))*ao;
 col+=mc*k*act*act*.20;
 if(alpha<.999)alpha*=mix(1.,.5+.5*pow(1.-nv,1.3),.45);
 gl_FragColor=vec4(out8(col),alpha);}`;
const SKSH_VS = `attribute vec3 aPos;uniform mat4 uVP,uSh;
${SKIN_FN}
void main(){vec4 r,d;dqBlend(r,d);gl_Position=uVP*uSh*vec4(dqPoint(r,d,aPos),1.);}`;

// ---------------- hair, scalp and eyelashes ----------------
const HR_VS = `attribute vec3 aPos,aNor,aTan,aUV;uniform mat4 uVP,uModel;uniform mat3 uNM;varying vec3 vW,vN,vT,vUV;
void main(){vec4 w=uModel*vec4(aPos,1.);w.y=max(w.y,.0016);vW=w.xyz;vN=uNM*aNor;vT=uNM*aTan;vUV=aUV;gl_Position=uVP*w;}`;
const HR_FS = HIGHP + `varying vec3 vW,vN,vT,vUV;uniform vec3 uCam;uniform sampler2D uTex;uniform float uAlpha,uKind,uPass;
${LIGHTS}
void main(){
 vec4 tx=texture2D(uTex,vUV.xy);float cov;
 if(uKind<.5)cov=clamp(tx.a*1.25,0.,1.);
 else if(uKind<1.5)cov=smoothstep(-.0065,.0085,vUV.z+(tx.r-.66)*.030);
 else cov=clamp(tx.a*1.1,0.,1.);
 float cut=uKind<.5?.55:(uKind<1.5?.6:.62);
 if(uPass<.5){if(cov<cut)discard;}else{if(cov>=cut||cov<.025)discard;}
 float al=uPass<.5?uAlpha:cov*uAlpha;
 vec3 V=normalize(uCam-vW);vec3 N=normalize(vN);if(dot(N,V)<0.&&uKind<.5)N=-N;vec3 T=normalize(vT);
 vec3 alb=lin(tx.rgb);
 if(uKind>1.5){gl_FragColor=vec4(out8(alb*(.45+.5*clamp(dot(N,L1),0.,1.))),al);return;}
 float ndl=dot(N,L1);float diff=clamp((ndl+.6)/1.6,0.,1.);
 float tl=dot(T,L1);diff*=mix(1.,sqrt(max(0.,1.-tl*tl)),.45);
 float hemi=.5+.5*N.y;vec3 amb=mix(vec3(.36,.29,.24),vec3(.62,.66,.76),hemi);
 vec3 col=alb*(amb*.78+vec3(1.,.93,.82)*diff*1.02+vec3(.5,.6,.85)*clamp(dot(N,L2)*.5+.5,0.,1.)*.20);
 float shift=(tx.r-.7)*.9;
 vec3 H=normalize(L1+V);
 float h1=dot(normalize(T+N*(.10+shift*.35)),H),h2=dot(normalize(T+N*(-.14+shift*.3)),H);
 float s1=pow(max(0.,1.-h1*h1),48.),s2=pow(max(0.,1.-h2*h2),14.);
 col+=(vec3(1.,.93,.78)*s1*.20+alb*s2*.55)*clamp(ndl+.55,0.,1.);
 float nv=abs(dot(N,V));col+=alb*pow(1.-nv,3.)*.45*clamp(dot(N,L3)+.6,0.,1.);
 gl_FragColor=vec4(out8(col),al);}`;

const BEACH_FS = HIGHP + `varying vec2 vP;uniform vec3 uEye,uF,uR,uU;uniform float uT,uAsp,uTime;
float h(vec2 p){return fract(sin(dot(p,vec2(12.9898,78.233)))*43758.5453);}
float n(vec2 p){vec2 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);return mix(mix(h(i),h(i+vec2(1,0)),f.x),mix(h(i+vec2(0,1)),h(i+1.),f.x),f.y);}
float fbm(vec2 p){return .5*n(p)+.25*n(p*2.1)+.125*n(p*4.3)+.0625*n(p*8.7);}
void main(){
 vec3 d=normalize(uF+(uR*vP.x*uAsp+uU*vP.y)*uT);
 vec2 fw=normalize(uF.xz+uU.xz*.001),rt=vec2(-fw.y,fw.x);
 float az=atan(fw.x,fw.y)+atan(dot(d.xz,rt),dot(d.xz,fw));
 vec3 haze=vec3(.72,.87,.95),c;
 if(d.y>=0.){
  c=mix(haze,vec3(.10,.42,.80),pow(d.y,.5));
  float cl=smoothstep(.45,.72,fbm(vec2(az*3.+uTime*.004,d.y*12.)));c=mix(c,vec3(1.,.98,.95),cl*smoothstep(.01,.1,d.y)*.85);
  float a=atan(dot(d.xz,rt),dot(d.xz,fw))+.085+.03*sin(atan(fw.x,fw.y));
  float jag=fbm(vec2(a*90.,2.))-.47;
  float m=.022*exp(-abs(a)*22.)+.018*smoothstep(.034,.012,abs(a+jag*.012))+.005*exp(-a*a*40.)+jag*.008*exp(-a*a*30.);
  if(d.y<m){
   float rock=smoothstep(.016,.030,d.y+jag*.012);
   vec3 mc=mix(vec3(.09,.25,.17),vec3(.30,.31,.33),rock);
   mc*=.75+.5*fbm(vec2(a*220.,d.y*260.))+.35*smoothstep(-.03,.03,-a)*rock;
   c=mix(mc,haze,.14+.4*(1.-smoothstep(0.,.012,d.y)));}
  if(d.y<.006+.008*n(vec2(az*45.,3.)))c=vec3(.14,.30,.24);
 }else{
  float t=(-.015-uEye.y)/d.y;vec3 p=uEye+d*t;
  float near=1.-smoothstep(3.,9.,t),side=dot(p.xz,rt);
  float s=dot(p.xz,fw)-2.1-.3*sin(side*.9+.5)-.18*sin(uTime*.8+side*.5);
  vec3 sand=vec3(.90,.79,.62)*(.86+.26*fbm(p.xz*5.));
  sand+=(n(p.xz*130.)-.5)*.17*near+(n(p.xz*38.)-.5)*.09*near;
  sand*=1.+.045*sin(dot(p.xz,fw)*26.+fbm(p.xz*3.)*9.)*near;
  c=sand*mix(1.,.70,smoothstep(-.6,0.,s));
  if(s>0.){
   c=mix(sand*vec3(.62,.93,.88),vec3(.08,.76,.73),smoothstep(0.,1.8,s));
   c=mix(c,vec3(.02,.36,.62),smoothstep(5.,24.,s));
   float w=n(p.xz*vec2(4.,7.)+uTime*.7)*n(p.xz*9.-uTime*.5);
   c+=(w-.25)*.22+vec3(pow(w,5.))*1.4;
   c+=pow(1.-abs(n(p.xz*8.+uTime*.5)-n(p.xz*8.-uTime*.4+5.)),9.)*.15*(1.-smoothstep(.2,2.,s));
  }
  float foam=exp(-abs(s)*13.)+.7*exp(-abs(s-.85-.3*sin(uTime*.6+side))*15.);
  c=mix(c,vec3(.98),clamp(foam*(.35+1.3*fbm(p.xz*9.+uTime*.25)),0.,1.));
  c=mix(c,vec3(.40,.68,.83),smoothstep(12.,90.,t));
  c+=exp(-abs(dot(p.xz,fw)-17.)*1.3)*n(vec2(side*2.,uTime*.4))*.45;
 }
 c+=vec3(1.,.86,.55)*exp(-length(vP-vec2(-.95,.95))*2.)*.45;
 gl_FragColor=vec4(c*(.86+.14*smoothstep(1.8,.4,length(vP))),1.);}`;
function prog(gl, vs, fs) {
  const mk = (t, s) => { const o = gl.createShader(t); gl.shaderSource(o, s); gl.compileShader(o); if (!gl.getShaderParameter(o, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(o)); return o; };
  const p = gl.createProgram(); gl.attachShader(p, mk(gl.VERTEX_SHADER, vs)); gl.attachShader(p, mk(gl.FRAGMENT_SHADER, fs)); gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
  const u = {}, n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
  for (let i = 0; i < n; i++) { const a = gl.getActiveUniform(p, i); u[a.name] = gl.getUniformLocation(p, a.name); }
  return { p, u };
}

export class Renderer {
  constructor(canvas) {
    const gl = this.gl = canvas.getContext('webgl', { antialias: true, alpha: false, stencil: true, powerPreference: 'high-performance', preserveDrawingBuffer: true });
    if (!gl) throw new Error('WebGL unavailable');
    this.canvas = canvas;
    this.fg = prog(gl, FG_VS, FG_FS); this.sksh = prog(gl, SKSH_VS, SH_FS); this.hr = prog(gl, HR_VS, HR_FS);
    const locs = (P, names) => names.map((n) => gl.getAttribLocation(P.p, n));
    this.fgAttr = locs(this.fg, ['aPos', 'aNor', 'aCol', 'aUV', 'aMus', 'aExt', 'aBi', 'aBw']);
    this.shAttr = locs(this.sksh, ['aPos', 'aBi', 'aBw']);
    this.hrAttr = locs(this.hr, ['aPos', 'aNor', 'aTan', 'aUV']);
    this.fgMus = gl.getUniformLocation(this.fg.p, 'uMus[0]');
    this.fgDQ = gl.getUniformLocation(this.fg.p, 'uDQ[0]'); this.shDQ = gl.getUniformLocation(this.sksh.p, 'uDQ[0]');
    this.aniso = gl.getExtension('EXT_texture_filter_anisotropic') || gl.getExtension('WEBKIT_EXT_texture_filter_anisotropic');
    this.lit = prog(gl, LIT_VS, LIT_FS); try { this.bg = prog(gl, BG_VS, BEACH_FS); } catch (e) { console.warn(e); this.bg = prog(gl, BG_VS, BG_FS); } this.sh = prog(gl, SH_VS, SH_FS); this.sp = prog(gl, SP_VS, SP_FS);
    this.quad = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, this.quad); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    this.spBuf = gl.createBuffer();
    this.theme = { top: [.10, .115, .15], bot: [.045, .05, .07], glow: [.16, .20, .26] };
    this.dpr = Math.min(window.devicePixelRatio || 1, 3);
  }
  mesh(g, dynamic) {
    const gl = this.gl, mk = (arr, type) => { const b = gl.createBuffer(); gl.bindBuffer(type, b); gl.bufferData(type, arr, dynamic && type === gl.ARRAY_BUFFER ? gl.DYNAMIC_DRAW : gl.STATIC_DRAW); return b; };
    return { vp: mk(g.pos, gl.ARRAY_BUFFER), vn: mk(g.nor, gl.ARRAY_BUFFER), vc: mk(g.col, gl.ARRAY_BUFFER), ib: mk(g.idx, gl.ELEMENT_ARRAY_BUFFER), n: g.idx.length };
  }
  // buffers of a mesh given as named float arrays, plus 16-bit indices
  buffers(arrays, idx, dynamic = []) {
    const gl = this.gl, m = { b: {}, n: idx.length, ib: gl.createBuffer() };
    for (const k in arrays) { m.b[k] = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, m.b[k]); gl.bufferData(gl.ARRAY_BUFFER, arrays[k], dynamic.includes(k) ? gl.DYNAMIC_DRAW : gl.STATIC_DRAW); }
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, m.ib); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idx, gl.STATIC_DRAW);
    return m;
  }
  refill(m, key, data) { const gl = this.gl; gl.bindBuffer(gl.ARRAY_BUFFER, m.b[key]); gl.bufferSubData(gl.ARRAY_BUFFER, 0, data); }
  // power-of-two texture with mipmaps; v = 0 is the bottom of the picture
  texture(url, repeat) {
    return new Promise((done, fail) => {
      const img = new Image();
      img.onerror = () => fail(new Error('texture ' + url));
      img.onload = () => {
        const gl = this.gl, t = gl.createTexture(); gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, t);
        gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true); gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false); gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
        gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
        gl.generateMipmap(gl.TEXTURE_2D);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        const w = repeat ? gl.REPEAT : gl.CLAMP_TO_EDGE; gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, w); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, w);
        if (this.aniso) gl.texParameterf(gl.TEXTURE_2D, this.aniso.TEXTURE_MAX_ANISOTROPY_EXT, 4);
        done(t);
      };
      img.src = url;
    });
  }
  _attribs(locs, list) {
    const gl = this.gl;
    locs.forEach((loc, i) => { if (loc < 0) return; const [buf, size] = list[i]; gl.bindBuffer(gl.ARRAY_BUFFER, buf); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 0, 0); });
  }
  _noAttribs() { const gl = this.gl; for (let i = 0; i < 8; i++) gl.disableVertexAttribArray(i); }
  _drawFig(it, vp, cam) {
    const gl = this.gl, u = this.fg.u, b = it.mesh.b;
    this._attribs(this.fgAttr, [[b.pos, 3], [b.nor, 4], [b.col, 4], [b.uv, 4], [b.mus, 4], [b.ext, 4], [b.bi, 4], [b.bw, 4]]);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, it.mesh.ib);
    gl.uniformMatrix4fv(u.uVP, false, vp); gl.uniform3fv(u.uCam, cam); gl.uniform1f(u.uBreath, it.breath || 0);
    gl.uniform1f(u.uSkin, it.skin); gl.uniform1f(u.uOff, it.off || 0); gl.uniform1f(u.uMusOn, it.musOn ? 1 : 0); gl.uniform1f(u.uMode, it.mode || 0);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, it.tex); gl.uniform1i(u.uTex, 0);
    gl.drawElements(gl.TRIANGLES, it.mesh.n, gl.UNSIGNED_SHORT, 0);
  }
  // hair: solid strands first (writing depth), then their soft edges blended on top
  _drawHair(list, vp, cam) {
    const gl = this.gl, P = this.hr, u = P.u;
    gl.useProgram(P.p); this._noAttribs(); gl.disable(gl.CULL_FACE); gl.enable(gl.BLEND);
    gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ZERO, gl.ONE);
    gl.uniformMatrix4fv(u.uVP, false, vp); gl.uniform3fv(u.uCam, cam); gl.uniform1i(u.uTex, 0); gl.activeTexture(gl.TEXTURE0);
    for (let pass = 0; pass < 2; pass++) {
      gl.uniform1f(u.uPass, pass);
      for (const it of list) {
        const b = it.mesh.b;
        this._attribs(this.hrAttr, [[b.pos, 3], [b.nor, 3], [b.tan, 3], [b.uv, 3]]);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, it.mesh.ib);
        gl.depthMask(pass === 0 && it.alpha > .97);
        gl.uniformMatrix4fv(u.uModel, false, it.model); gl.uniformMatrix3fv(u.uNM, false, it.nm);
        gl.uniform1f(u.uAlpha, it.alpha); gl.uniform1f(u.uKind, it.kind); gl.bindTexture(gl.TEXTURE_2D, it.tex);
        gl.drawElements(gl.TRIANGLES, it.mesh.n, gl.UNSIGNED_SHORT, 0);
      }
    }
    gl.depthMask(true); gl.disable(gl.BLEND); gl.enable(gl.CULL_FACE); this._noAttribs();
  }
  update(m, pos, nor) {
    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, m.vp); gl.bufferSubData(gl.ARRAY_BUFFER, 0, pos);
    gl.bindBuffer(gl.ARRAY_BUFFER, m.vn); gl.bufferSubData(gl.ARRAY_BUFFER, 0, nor);
  }
  resize() {
    const c = this.canvas, w = Math.round(c.clientWidth * this.dpr), h = Math.round(c.clientHeight * this.dpr);
    if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
    this.gl.viewport(0, 0, c.width, c.height);
    return c.width / Math.max(1, c.height);
  }
  _bindMesh(P, m) {
    const gl = this.gl, a = (loc, buf, n) => { gl.bindBuffer(gl.ARRAY_BUFFER, buf); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, n, gl.FLOAT, false, 0, 0); };
    a(gl.getAttribLocation(P.p, 'aPos'), m.vp, 3);
    const ln = gl.getAttribLocation(P.p, 'aNor'); if (ln >= 0) a(ln, m.vn, 3);
    const lc = gl.getAttribLocation(P.p, 'aCol'); if (lc >= 0) a(lc, m.vc, 3);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, m.ib);
  }
  _drawItem(it, vp, cam, face) {
    const gl = this.gl, P = this.lit, u = P.u;
    this._bindMesh(P, it.mesh);
    gl.uniformMatrix4fv(u.uVP, false, vp); gl.uniformMatrix4fv(u.uModel, false, it.model); gl.uniformMatrix3fv(u.uNM, false, it.nm);
    gl.uniform3fv(u.uCam, cam); gl.uniform3fv(u.uColor, it.color || [1, 1, 1]); gl.uniform3fv(u.uEmis, it.emis || [0, 0, 0]);
    gl.uniform3fv(u.uRimCol, it.rimCol || [.7, .85, 1]);
    gl.uniform1f(u.uAlpha, it.alpha == null ? 1 : it.alpha); gl.uniform1f(u.uSpec, it.spec || 0); gl.uniform1f(u.uShin, it.shin || 24);
    gl.uniform1f(u.uRim, it.rim || 0); gl.uniform1f(u.uWrap, it.wrap == null ? .35 : it.wrap); gl.uniform1f(u.uFres, it.fres || 0);
    gl.uniform1f(u.uVcol, it.vcol ? 1 : 0); gl.uniform1f(u.uUnlit, it.unlit ? 1 : 0); gl.uniform1f(u.uSSS, it.sss || 0);
    gl.drawElements(gl.TRIANGLES, it.mesh.n, gl.UNSIGNED_SHORT, 0);
  }
  render(cam, items, sprites, opts) {
    const gl = this.gl, asp = this.resize();
    const proj = M.perspective(cam.fov, asp, .05, 30), view = M.lookAt(cam.eye, cam.target, [0, 1, 0]), vp = M.mul(proj, view);
    gl.clearColor(0, 0, 0, 1); gl.clearStencil(0); gl.depthMask(true); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT | gl.STENCIL_BUFFER_BIT);
    gl.disable(gl.DEPTH_TEST); gl.disable(gl.BLEND); gl.disable(gl.CULL_FACE); gl.disable(gl.STENCIL_TEST);
    // background
    { const B = this.bg; gl.useProgram(B.p); const l = gl.getAttribLocation(B.p, 'aP'); gl.bindBuffer(gl.ARRAY_BUFFER, this.quad); gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, 2, gl.FLOAT, false, 0, 0);
      gl.uniform3fv(B.u.uTop, this.theme.top); gl.uniform3fv(B.u.uBot, this.theme.bot); gl.uniform3fv(B.u.uGlow, this.theme.glow); gl.uniform1f(B.u.uAsp, asp);
      const f = V.norm(V.sub(cam.target, cam.eye)), r = V.norm(V.cross(f, [0, 1, 0])), U = B.u;
      gl.uniform3fv(U.uEye, cam.eye); gl.uniform3fv(U.uF, f); gl.uniform3fv(U.uR, r); gl.uniform3fv(U.uU, V.cross(r, f));
      gl.uniform1f(U.uT, Math.tan(cam.fov / 2)); gl.uniform1f(U.uTime, (performance.now() / 1000) % 600); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4); }
    gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL);
    gl.useProgram(this.lit.p);
    const eye = cam.eye;
    // ground (opaque + alpha blended floor)
    gl.enable(gl.BLEND); gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    for (const it of items) if (it.layer === 'ground') { gl.depthMask(it.zwrite !== false); this._drawItem(it, vp, eye); }
    // planar shadows with stencil (no double darkening)
    if (opts.shadows) {
      const L = V.norm(opts.lightDir), sh = new Float32Array(16);
      // project onto y=0.004 along light direction L (pointing from light to scene, L[1]<0): x' = x - y*Lx/Ly
      sh[0] = 1; sh[5] = 0; sh[10] = 1; sh[15] = 1; sh[4] = -L[0] / L[1]; sh[6] = -L[2] / L[1]; sh[13] = .0016;
      const S = this.sh; gl.useProgram(S.p); gl.enable(gl.STENCIL_TEST); gl.stencilFunc(gl.EQUAL, 0, 255); gl.stencilOp(gl.KEEP, gl.KEEP, gl.INCR); gl.depthMask(false);
      gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(-2, -2);
      gl.uniformMatrix4fv(S.u.uVP, false, vp); gl.uniformMatrix4fv(S.u.uSh, false, sh); gl.uniform1f(S.u.uA, opts.shadowAlpha || .3);
      for (const it of items) if (it.shadow && !it.skinned) {
        const l = gl.getAttribLocation(S.p, 'aPos'); gl.bindBuffer(gl.ARRAY_BUFFER, it.mesh.b ? it.mesh.b.pos : it.mesh.vp); gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, 3, gl.FLOAT, false, 0, 0);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, it.mesh.ib); gl.uniformMatrix4fv(S.u.uModel, false, it.model); gl.drawElements(gl.TRIANGLES, it.mesh.n, gl.UNSIGNED_SHORT, 0);
      }
      for (const it of items) if (it.shadow && it.skinned) {
        const K = this.sksh; gl.useProgram(K.p); this._noAttribs();
        this._attribs(this.shAttr, [[it.mesh.b.pos, 3], [it.mesh.b.bi, 4], [it.mesh.b.bw, 4]]);
        gl.uniform4fv(this.shDQ, this.dq); gl.uniformMatrix4fv(K.u.uVP, false, vp); gl.uniformMatrix4fv(K.u.uSh, false, sh); gl.uniform1f(K.u.uA, opts.shadowAlpha || .3);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, it.mesh.ib); gl.drawElements(gl.TRIANGLES, it.mesh.n, gl.UNSIGNED_SHORT, 0);
        this._noAttribs(); gl.useProgram(S.p);
      }
      gl.disable(gl.STENCIL_TEST); gl.disable(gl.POLYGON_OFFSET_FILL); gl.useProgram(this.lit.p);
    }
    // opaque
    gl.depthMask(true); gl.disable(gl.BLEND); gl.enable(gl.CULL_FACE); gl.cullFace(gl.BACK);
    for (const it of items) if (!it.fig && !it.hair && it.layer !== 'ground' && !it.additive && (it.alpha == null || it.alpha >= .999)) this._drawItem(it, vp, eye);
    // figure: depth first, then colour, so only the front-most surface is blended (no see-through overlaps)
    const figs = items.filter((it) => it.fig);
    if (figs.length) {
      gl.useProgram(this.fg.p); this._noAttribs();
      if (opts.mus) gl.uniform4fv(this.fgMus, opts.mus);
      gl.uniform4fv(this.fgDQ, this.dq);
      gl.disable(gl.CULL_FACE);
      gl.colorMask(false, false, false, false);
      for (const it of figs) this._drawFig(it, vp, eye);
      gl.colorMask(true, true, true, false);
      gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA); gl.depthMask(false);
      for (const it of figs) this._drawFig(it, vp, eye);
      gl.colorMask(true, true, true, true); gl.depthMask(true); gl.disable(gl.BLEND); gl.enable(gl.CULL_FACE);
      this._noAttribs();
    }
    const hair = items.filter((it) => it.hair);
    if (hair.length) this._drawHair(hair, vp, eye);
    gl.useProgram(this.lit.p);
    // transparent, far to near, back faces then front faces
    const tr = items.filter(it => !it.fig && !it.hair && it.layer !== 'ground' && !it.additive && it.alpha != null && it.alpha < .999 && it.alpha > .002);
    tr.forEach(it => { const c = it.center || [it.model[12], it.model[13], it.model[14]]; it._d = V.len(V.sub(c, eye)); });
    tr.sort((a, b) => b._d - a._d);
    gl.enable(gl.BLEND); gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA); gl.depthMask(false);
    for (const it of tr) { gl.cullFace(gl.FRONT); this._drawItem(it, vp, eye); gl.cullFace(gl.BACK); this._drawItem(it, vp, eye); }
    // additive meshes (bandha rings)
    gl.disable(gl.CULL_FACE); gl.disable(gl.DEPTH_TEST); gl.blendFunc(gl.SRC_ALPHA, gl.ONE);
    for (const it of items) if (it.additive) this._drawItem(it, vp, eye);
    // sprites
    if (sprites && sprites.n) {
      const S = this.sp; gl.useProgram(S.p); gl.blendFunc(gl.ONE, gl.ONE);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.spBuf); gl.bufferData(gl.ARRAY_BUFFER, sprites.data.subarray(0, sprites.n * 66), gl.DYNAMIC_DRAW);
      const st = 11 * 4, at = (n, sz, off) => { const l = gl.getAttribLocation(S.p, n); gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, sz, gl.FLOAT, false, st, off * 4); };
      at('aC', 2, 0); at('aCen', 3, 2); at('aCol', 4, 5); at('aS', 2, 9);
      gl.uniformMatrix4fv(S.u.uVP, false, vp);
      const f = V.norm(V.sub(cam.target, eye)), r = V.norm(V.cross(f, [0, 1, 0])), up = V.cross(r, f);
      gl.uniform3fv(S.u.uR, r); gl.uniform3fv(S.u.uU, up);
      gl.drawArrays(gl.TRIANGLES, 0, sprites.n * 6);
    }
    gl.depthMask(true); gl.disable(gl.BLEND); gl.enable(gl.DEPTH_TEST);
    return { vp, asp };
  }
}
// sprite batch helper: Float32Array stride 11 (corner2, centre3, rgba4, size, type)
export class SpriteBatch {
  constructor(max = 256) { this.data = new Float32Array(max * 6 * 11); this.n = 0; this.max = max; }
  clear() { this.n = 0; }
  add(c, size, rgba, type = 0) {
    if (this.n >= this.max) return;
    const C = [[-1, -1], [1, -1], [1, 1], [-1, -1], [1, 1], [-1, 1]]; let o = this.n * 66;
    for (const k of C) { this.data.set([k[0], k[1], c[0], c[1], c[2], rgba[0], rgba[1], rgba[2], rgba[3], size, type], o); o += 11; }
    this.n++;
  }
}
