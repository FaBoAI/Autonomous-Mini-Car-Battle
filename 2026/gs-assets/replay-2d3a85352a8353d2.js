(async()=>{

'use strict';
const $=id=>document.getElementById(id), canvas=$('stage'),gl=canvas.getContext('webgl2',{antialias:true,alpha:false});
function error(s){$('err').hidden=false;$('err').textContent=s}
window.onerror=(msg,_,line)=>error(msg+' ('+line+')');
if(!gl)throw Error('WebGL 2 を有効にしてブラウザで開いてください。');

const info=JSON.parse($('data').textContent);$('data').remove();
async function unpack(file,count){
 const response=await fetch(file);
 if(!response.ok)throw Error('3Dデータを読み込めませんでした。再読み込みしてください。');
 const buf=await response.arrayBuffer(), head=new DataView(buf);
 let pointer=4*count;
 const parts=Array.from({length:count},(_,i)=>{
  const begin=pointer;
  pointer+=head.getUint32(4*i,true);
  return new Uint8Array(buf.slice(begin,pointer));
 });
 if(pointer!==buf.byteLength)throw Error('3Dデータを確認できませんでした。');
 return parts;
}
const [world,high,tracks,...cars]=await Promise.all([unpack(info.world,4),unpack(info.overhead,2),unpack(info.path,2),...info.models.map(x=>unpack(x,5))]);
const [gsRaw,sh,joint,directional]=world,[positions,states]=tracks;
const data={...info,sh,joint,directional,cars};
const poses=new Float32Array(positions.buffer),low=new Float32Array(gsRaw.buffer),n=low.length/12;
// High views share a palette of floor and wall kernels. Expand once, then
// sort only the active scene. The high layer has no view-dependent colour.
const kernels=new Float32Array(high[0].buffer),points=high[1],countHigh=points.length/10;
if(kernels.length%8||!Number.isInteger(countHigh)||!countHigh)throw Error('俯瞰データの長さが一致しません');
const gs=new Float32Array(low.length+12*countHigh),xyz=new DataView(points.buffer);
gs.set(low);
for(let i=0,j=low.length;i<points.length;i+=10,j+=12){
 const k=points[i+9]*8;
 if(k>=kernels.length)throw Error('俯瞰データを確認できませんでした。');
 for(let a=0;a<3;a++)gs[j+a]=xyz.getInt16(i+2*a,true)/5000;
 for(let a=0;a<8;a++)gs[j+3+a]=kernels[k+a];
 // RGB24 is an exact integer in float32. The spare slot is unused for sizing.
 gs[j+11]=points[i+6]*65536+points[i+7]*256+points[i+8];
}
const rad=Math.PI/180,clamp=(x,a,b)=>Math.max(a,Math.min(b,x)),sin=Math.sin,cos=Math.cos;
const delta=(a,b)=>Math.atan2(sin(b-a),cos(b-a));
const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
const shared=`#version 300 es
precision highp float;
precision highp int;
uniform vec3 eye,R,U,F;
uniform vec2 wh;
uniform float f;
vec3 view(vec3 p){return vec3(dot(p,R),dot(p,U),dot(p,F));}
vec4 project(vec3 p){return vec4(2.*p.xy*f/wh,1.001*p.z-.06003,p.z);}
`;
function program(v,f){
  const p=gl.createProgram();
  for(const [type,text] of [[gl.VERTEX_SHADER,shared+v],[gl.FRAGMENT_SHADER,'#version 300 es\nprecision highp float;\nlayout(location=0) out vec4 outputColor;\n'+f]]){
    const s=gl.createShader(type);gl.shaderSource(s,text);gl.compileShader(s);
    if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(s));
    gl.attachShader(p,s);
  }
  gl.linkProgram(p);if(!gl.getProgramParameter(p,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(p));
  return p;
}
const splat=program(`
layout(location=0) in int id;
layout(location=1) in vec2 uv0;
uniform highp sampler2D atlas;
uniform highp sampler2D shTex;
uniform mat3 inverseG;
vec4 sh(int j){return texelFetch(shTex,ivec2(j%2048,j/2048),0)*255.;}
vec3 shade(vec3 direction){
 vec3 v=normalize(inverseG*direction);
 float x=v.x,y=v.y,z=v.z,k=.488602512,m=1.09254843;
 vec4 p=vec4(-k*y,k*z,-k*x,m*x*y);
 vec4 q=vec4(-m*y*z,.315391565*(2.*z*z-x*x-y*y),-m*x*z,.5*m*(x*x-y*y));
 int j=id*7;
 vec4 attr0=sh(j);
 float flags=round(attr0.a);
 float shScale=flags>=2.?200.:400.;
 vec3 color=attr0.rgb/128.-.125*(1.+mod(flags,2.));
 for(int i=0;i<3;i++)color[i]+=(dot(sh(j+1+i*2)-128.,p)+dot(sh(j+2+i*2)-128.,q))/shScale;
 return max(vec3(0.),color);
}
out vec2 uv;
out vec4 color;
flat out float level;
void main(){
 int i=id*3;
 vec4 a=texelFetch(atlas,ivec2(i%2048,i/2048),0);
 level=clamp(a.y/.125,0.,1.);
 vec3 p=view(a.xyz-eye);
 if(p.z<.045||(id>=${n}&&any(greaterThan(abs(p.xy),.5*wh*p.z/f+vec2(.2))))){gl_Position=vec4(2.,2.,2.,1.);return;}
 vec4 b=texelFetch(atlas,ivec2((i+1)%2048,(i+1)/2048),0);
 vec4 c=texelFetch(atlas,ivec2((i+2)%2048,(i+2)/2048),0);
 mat3 cov=mat3(b.xyz,vec3(b.y,b.w,c.x),vec3(b.z,c.xy));
 vec3 x=(R-F*p.x/p.z)*f/p.z,y=(U-F*p.y/p.z)*f/p.z;
 float aa=id>=${n}?.18:.32;
 float xx=dot(x,cov*x)+aa,yy=dot(y,cov*y)+aa,xy=dot(x,cov*y);
 float h=sqrt(xx),j=xy/h,k=sqrt(max(.01,yy-j*j));
 uv=uv0*c.z;
 vec2 shift=vec2(h*uv.x,j*uv.x+k*uv.y);
 gl_Position=project(p);
 gl_Position.xy+=2.*clamp(shift,vec2(-1200.),vec2(1200.))*p.z/wh;
 if(id>=${n}){
   uint rgb=uint(c.w);
   color=vec4(vec3(rgb>>16u,(rgb>>8u)&255u,rgb&255u)/255.,a.w);
 }else color=vec4(shade(a.xyz-eye),a.w);
}`,`
in vec4 color;
in vec2 uv;
flat in float level;
layout(location=1) out vec4 heightSample;
void main(){
 float alpha=color.a*exp(-.5*dot(uv,uv));
 if(alpha<.00392)discard;
 outputColor=vec4(color.rgb,min(.99,alpha));
 heightSample=vec4(level,0.,0.,min(.99,alpha));
}`);
const mesh=program(`
layout(location=0) in vec3 xyz;
layout(location=1) in vec4 paint;
uniform vec3 vehicle,pivot;
uniform vec2 wheel;
out vec3 world;
out vec4 color;
vec2 turn(vec2 x,float t){float c=cos(t),s=sin(t);return vec2(c*x.x-s*x.y,s*x.x+c*x.y);}
void main(){
 vec3 p=xyz-pivot;p.xy=turn(p.xy,wheel.x);p.xz=turn(p.xz,wheel.y);p+=pivot;
 p.xz=turn(p.xz,vehicle.z)+vehicle.xy;world=p;
 gl_Position=project(view(p-eye));color=paint;
}`,`
in vec3 world;
in vec4 color;
uniform vec3 eye;
void main(){
 vec3 N=normalize(cross(dFdx(world),dFdy(world))),V=normalize(eye-world);
 if(dot(V,N)<0.)N=-N;
 vec3 L=normalize(vec3(.38,1.,-.38)),B=normalize(vec3(-.6,.45,.75));
 float g=abs(color.w),lum=.56+.24*N.y+.31*max(0.,dot(N,L))+.19*max(0.,dot(N,B));
 float spec=.42*g*pow(max(0.,dot(N,normalize(L+V))),16.+34.*g)+(.045+.18*g)*pow(1.-max(0.,dot(V,N)),3.);
 spec+=.28*g*g*exp(-9.*abs(reflect(-V,N).y-.46));
 outputColor=vec4(g>1.?color.rgb:color.rgb*lum+spec+.015,color.w<0.?-color.w:1.);
}`);
const shadow=program(`
uniform vec3 vehicle;
out vec2 uv;
void main(){
 uv=vec2(float(gl_VertexID&1),float(gl_VertexID>>1))*2.-1.;
 vec2 p=uv*vec2(.31,.171);
 float t=vehicle.z;
 vec2 q=vehicle.xy+vec2(cos(t)*p.x-sin(t)*p.y,sin(t)*p.x+cos(t)*p.y);
 gl_Position=project(view(vec3(q.x,.003,q.y)-eye));
}`,`
in vec2 uv;
void main(){outputColor=vec4(.015,.02,.025,.66*exp(-6.*dot(uv,uv))+.22*(1.-smoothstep(.48,.83,length(uv))));}`);
const vao=()=>{const v=gl.createVertexArray();gl.bindVertexArray(v);return v};
const bind=()=>{const b=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,b);return b};
const splatVA=vao(),idx=bind();
gl.vertexAttribIPointer(0,1,gl.INT,0,0);gl.enableVertexAttribArray(0);gl.vertexAttribDivisor(0,1);
bind();gl.bufferData(gl.ARRAY_BUFFER,new Float32Array([-1,-1,1,-1,-1,1,1,1]),gl.STATIC_DRAW);
gl.vertexAttribPointer(1,2,gl.FLOAT,false,8,0);gl.enableVertexAttribArray(1);
const tex=gl.createTexture();gl.bindTexture(gl.TEXTURE_2D,tex);
const h=Math.ceil(gs.length/8192),padded=new Float32Array(h*8192);padded.set(gs);
gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA32F,2048,h,0,gl.RGBA,gl.FLOAT,padded);
for(const a of [gl.TEXTURE_MIN_FILTER,gl.TEXTURE_MAG_FILTER])gl.texParameteri(gl.TEXTURE_2D,a,gl.NEAREST);
const shRaw=data.sh,heightSH=Math.ceil(shRaw.length/8192),colors=new Uint8Array(heightSH*8192);colors.set(shRaw);
const paintTex=gl.createTexture(),dc=data.joint;
const tex18=data.directional,tex17=shRaw.slice();
if(tex18.length!==n*28||dc.length!==n*3)throw new Error('GSデータの長さが一致しません');
for(let j=0;j<n;j++)for(let k=0;k<3;k++)tex17[28*j+k]=dc[j*3+k];
const profiles=[{tex:tex18,id:18,name:'色 18 方向別'},{tex:tex17,id:17,name:'色 17 共通'},{tex:shRaw,id:0,name:'色 基準'}];
const allProfiles=[{id:20,name:'GS 20 俯瞰'},...profiles];
let onboard=false,driverActive=false,preset='wide';
const choices={wide:0,chase:1,onboard:0};
let wide=true,modeIndex=0,highView=true,loaded=null;
function paint(){
 const available=allProfiles;
 const p=available[modeIndex],next=available[(modeIndex+1)%available.length];
 highView=p.id===20;
 canvas.dataset.view=highView?'high':'low';
 $('col').setAttribute('data-mode',String(p.id));
 const caption=item=>item.id===20&&preset!=='wide'?'GS 20 床・壁':item.name;
 $('col').textContent=caption(p)+' ↻';
 $('col').title='現在は'+caption(p)+'。次は'+caption(next);
 $('col').setAttribute('aria-label',$('col').title);
 // Keep unit 1 complete even on the first high-angle draw.
 const source=p.tex||tex18;
 if(loaded===source)return;
 loaded=source;colors.set(source);
 gl.activeTexture(gl.TEXTURE1);gl.bindTexture(gl.TEXTURE_2D,paintTex);
 gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA8,2048,heightSH,0,gl.RGBA,gl.UNSIGNED_BYTE,colors);
}
function selectLayer(F){
 // Separated thresholds prevent flicker during a drag at the transition.
 const highAngle=-F[1]>=(wide?.78:.82);
 wide=highAngle;
 const target=driverActive?'onboard':wide?'wide':'chase';
 if(preset===target)return;
 preset=target;modeIndex=choices[preset];paint();
}
paint();
for(const a of [gl.TEXTURE_MIN_FILTER,gl.TEXTURE_MAG_FILTER])gl.texParameteri(gl.TEXTURE_2D,a,gl.NEAREST);
gl.useProgram(splat);gl.uniform1i(gl.getUniformLocation(splat,'shTex'),1);gl.uniformMatrix3fv(gl.getUniformLocation(splat,'inverseG'),false,data.inverse);
// In a low view the new layer covers the track but ends at the wall tops.
// Draw the published venue splats behind it to fill only the remaining pixels.
const order=new Int32Array(n+countHigh),bins=new Int32Array(16384),depth=new Uint16Array(Math.max(n,countHigh));
let lastF=null,lastLayer=null,lastBackground=false;
function sortSpan(F,base,len,offset){
 bins.fill(0);
 for(let i=0,j=12*base;i<len;i++,j+=12){
  const k=clamp(8192-((gs[j]*F[0]+gs[j+1]*F[1]+gs[j+2]*F[2])*900|0),0,bins.length-1);
  depth[i]=k;bins[k]++;
 }
 let s=offset;for(let i=0;i<bins.length;i++){const a=bins[i];bins[i]=s;s+=a}
 for(let i=0;i<len;i++)order[bins[depth[i]]++]=base+i;
}
function sort(F){
 const background=highView&&(driverActive||!wide);
 if(lastLayer===highView&&lastBackground===background&&lastF&&dot(F,lastF)>.999999)return;
 lastLayer=highView;lastF=F;lastBackground=background;
 const offset=background?n:0,len=highView?countHigh:n;
 if(background)sortSpan(F,0,n,0);
 sortSpan(F,highView?n:0,len,offset);
 gl.bindBuffer(gl.ARRAY_BUFFER,idx);gl.bufferData(gl.ARRAY_BUFFER,order.subarray(0,offset+len),gl.DYNAMIC_DRAW);
}
function movingCourse(){
 use(splat);gl.bindVertexArray(splatVA);
 if(lastBackground){
  gl.drawArraysInstanced(gl.TRIANGLE_STRIP,0,4,n);
  gl.bindBuffer(gl.ARRAY_BUFFER,idx);gl.vertexAttribIPointer(0,1,gl.INT,0,4*n);
 }
 gl.drawArraysInstanced(gl.TRIANGLE_STRIP,0,4,highView?countHigh:n);
 if(lastBackground)gl.vertexAttribIPointer(0,1,gl.INT,0,0);
}
function group(b){
 const a=b,s=new Int16Array(a.buffer),count=a.length/22,x=new Float32Array(count*21);
 let m=0;
 for(const glass of [false,true])for(let i=0;i<count;i++){
   let t=22*i;if((a[t+21]<64)!==glass)continue;
   for(let j=0;j<3;j++){
    for(let k=0;k<3;k++)x[m++]=s[11*i+3*j+k]/32000;
    for(let k=0;k<3;k++)x[m++]=a[t+18+k]/255;
    x[m++]=(a[t+21]-64)/96;
   }
 }
 const v=vao();bind();gl.bufferData(gl.ARRAY_BUFFER,x,gl.STATIC_DRAW);
 gl.vertexAttribPointer(0,3,gl.FLOAT,false,28,0);gl.vertexAttribPointer(1,4,gl.FLOAT,false,28,12);
 gl.enableVertexAttribArray(0);gl.enableVertexAttribArray(1);
 return {v,count:count*3};
}
const models=data.cars.map(car=>car.map(group));
for(const key of ['cars','poses','states','gs','sh'])delete data[key];
const tags=[...document.querySelectorAll('[data-id]')].slice(1).map(b=>{
 const tag=document.createElement('div');tag.className='tag';tag.style.cssText=b.style.cssText;tag.textContent=b.dataset.short||b.textContent;canvas.parentNode.append(tag);return tag;
});
const duration=poses.length/9-1,period=data.period;
const travels=new Float32Array(3*(duration+1));
const startAt=data.race.start;
const formatTime=x=>{
 const c=Math.round(100*x*period);
 return String(Math.floor(c/6000)).padStart(2,'0')+':'+String(Math.floor(c/100)%60).padStart(2,'0')+'.'+String(c%100).padStart(2,'0');
};
$('seek').max=duration;
$('total').textContent=formatTime(duration);
for(let i=1;i<=duration;i++)for(let j=0;j<3;j++){
 const a=i*9+j*3,ang=poses[a+2]*rad,dx=poses[a]-poses[a-9],dz=poses[a+1]-poses[a-8];
 const dd=dx*cos(ang)+dz*sin(ang);
 travels[i*3+j]=travels[i*3+j-3]+(Number.isFinite(dd)?dd:0);
}
function tracker(i,j){
 const k=3*i+j,v=states[k],o=3*k;
 if(v===1&&i>0&&i<duration&&states[k-3]===1&&states[k+3]===1
    &&Math.hypot(poses[o]-poses[o-9],poses[o+1]-poses[o-8],poses[o]-poses[o+9],poses[o+1]-poses[o+10])<.001)
   return '位置固定';
 return ['位置不明','基準点','位置推定','補間'][v];
}
function read(t,j){
 const l=Math.floor(t),r=Math.min(duration,l+1),s=t-l,i=l*9+3*j,k=r*9+3*j;
 if(!Number.isFinite(poses[i]))return null;
 if(!Number.isFinite(poses[k]))return s>0?null:[poses[i],poses[i+1],poses[i+2]*rad,travels[3*l+j],0];
 let a=poses[i+2]*rad,d=delta(a,poses[k+2]*rad),ds=travels[3*r+j]-travels[3*l+j];
 return [poses[i]*(1-s)+poses[k]*s,poses[i+1]*(1-s)+poses[k+1]*s,a+s*d,travels[3*l+j]+s*ds,Math.abs(ds)>.035?clamp(Math.atan(.26*d/ds),-.53,.53):0];
}
let w,hgt,focal,eye,R,U,F,cam=-1,focus=[.35,0,-2.52],yaw=0,elev=1.12,zoom=1,t=data.race.initial,playing=false,labels=true,trails=true,overhead=false,playingSince=0;
const cameras=[...document.querySelectorAll('[data-id]')];
// Estimated viewpoints in metres. Local X points forward from the axle midpoint.
// Use the model-specific mounts with clearance above the front deck.
const mounts=info.driverMounts;
let driverHeading=0;
function stabilizedHeading(a){
 // Symmetric in replay time, including after a seek or a frame step. Do not
 // smooth through gaps, repositions or sudden reversals of the tracked car.
 let dx=0,weight=1;
 for(const dir of [-1,1]){
  for(const [step,c] of [[.5,.83],[1,.53],[1.5,.29],[2,.13]]){
   const k=t+dir*step;
   if(k<0||k>duration)break;
   const v=read(k,cam);
   if(!v||Math.abs(delta(a[2],v[2]))>1.07||Math.hypot(a[0]-v[0],a[1]-v[1])>.94)break;
   dx+=delta(a[2],v[2])*c;weight+=c;
  }
 }
 return a[2]+dx/weight;
}
function mountCamera(p){
 const [offset,height,tilt]=mounts[cam];
 driverHeading=stabilizedHeading(p);
 const a=driverHeading+yaw,pitch=tilt*rad+elev;
 eye=[p[0]+offset*cos(driverHeading),height,p[1]+offset*sin(driverHeading)];
 F=[cos(a)*cos(pitch),-sin(pitch),sin(a)*cos(pitch)];
 R=[-sin(a),0,cos(a)];
 U=[cos(a)*sin(pitch),cos(pitch),sin(a)*sin(pitch)];
 focal=clamp(.582*w,.72*hgt,1.02*hgt)/zoom;
}
// This compact locator is rasterised once from the very same GS centres.
// Coordinates are shared by every car and both replay variants.
const locator=$('locator'),map=locator.querySelector('canvas'),ctx=map.getContext('2d');
const mapX=x=>268+x*48,mapZ=z=>291+z*48;
let mat;
function surface(){
 const img=document.createElement('canvas');img.width=map.width;img.height=map.height;
 const g=img.getContext('2d');
 const pixels=g.createImageData(img.width,img.height),d=pixels.data;
 for(let i=low.length;i<gs.length;i+=12){
  const x=Math.round(mapX(gs[i])),z=Math.round(mapZ(gs[i+2]));
  const rgb=gs[i+11],wall=gs[i+1]>.002;
  const k=4*(x+img.width*z),br=wall?1.12:.64;
  for(const p of [k,k+4,k+img.width*4,k+img.width*4+4]){
   d[p]=(rgb>>16)*br;d[p+1]=((rgb>>8)&255)*br;d[p+2]=(rgb&255)*br;d[p+3]=255;
  }
 }
 g.putImageData(pixels,0,0);
 return img;
}
function markCars(cars){
 locator.hidden=!driverActive;
 if(!driverActive||locator.dataset.small==='true'||!ctx)return;
 if(!mat)mat=surface();
 ctx.clearRect(0,0,map.width,map.height);ctx.drawImage(mat,0,0);
 // A screen-space line across the roadway would draw over the bonnet.
 // Show the same 1.5 seconds of travel on the locator instead.
 if(trails)cars.forEach((v,j)=>{
  if(!v)return;
  ctx.lineWidth=j===cam?6:4;ctx.lineCap='round';ctx.lineJoin='round';
  ctx.strokeStyle=cameras[j+1].style.getPropertyValue('--c');
  ctx.beginPath();ctx.moveTo(mapX(v[0]),mapZ(v[1]));
  for(let i=1;i<=15&&t>=i;i++){
   const p=read(t-i,j);
   if(!p)break;
   ctx.lineTo(mapX(p[0]),mapZ(p[1]));
  }
  ctx.stroke();
 });
 for(const j of [(cam+1)%3,(cam+2)%3,cam]){
  const p=cars[j];if(!p)continue;
  const active=j===cam;
  ctx.save();ctx.translate(mapX(p[0]),mapZ(p[1]));
  ctx.rotate(active?driverHeading:p[2]);
  ctx.fillStyle=cameras[j+1].style.getPropertyValue('--c');ctx.strokeStyle='#06111f';ctx.lineWidth=4;
  ctx.beginPath();
  if(active){
   ctx.moveTo(22,0);ctx.lineTo(-14,-15);ctx.lineTo(-8,0);ctx.lineTo(-14,15);ctx.closePath();
  }else ctx.arc(0,0,8,0,Math.PI*2);
  ctx.fill();ctx.stroke();
  if(active){ctx.lineWidth=2;ctx.strokeStyle='white';ctx.stroke()}
  ctx.restore();
 }
}
locator.onclick=()=>{
 const small=locator.dataset.small!=='true';
 locator.dataset.small=String(small);locator.setAttribute('aria-expanded',String(!small));
 locator.setAttribute('aria-label',small?'ミニマップを表示':'ミニマップをたたむ');
 draw();
};
$('onboard').onclick=()=>{
 const first=[0,1,2].find(i=>read(t,i));
 choose(cam>=0?cam:(first??0),false,!onboard);
};

function choose(i,top=false,ride=onboard&&i>=0){
 onboard=ride&&i>=0;
 $('onboard').setAttribute('aria-pressed',String(onboard));
 cam=i;overhead=top;zoom=1;focus=[.35,0,-2.52];yaw=0;elev=onboard?0:i<0?top?Math.PI/2:1.12:.48;
 for(const b of cameras)b.setAttribute('aria-pressed',!top&&+b.dataset.id===i);
 $('above').setAttribute('aria-pressed',top);
 draw();
}
function camera(cars){
 const ratio=Math.min(window.devicePixelRatio||1,1.65,2048/Math.max(1,canvas.clientWidth),1440/Math.max(1,canvas.clientHeight));
 w=Math.max(2,Math.round(canvas.clientWidth*ratio));hgt=Math.max(2,Math.round(canvas.clientHeight*ratio));
 if(w!==canvas.width||hgt!==canvas.height){canvas.width=w;canvas.height=hgt;gl.viewport(0,0,w,hgt)}
 const next=cam<0?null:cars[cam];
 const missing=cam>=0&&!next, pitch=missing?1.12:elev;
 driverActive=onboard&&!!next;
 canvas.dataset.camera=driverActive?'onboard':next?'chase':overhead?'top':'wide';
 if(driverActive){
  mountCamera(next);
  $('status').style.setProperty('--car',cameras[cam+1].style.getPropertyValue('--c'));
 }else{
 let look=focus,b=missing?0:yaw;
 focal=Math.min(w*.92,hgt*1.22);
 let distance=(Math.max(focal*12.45/w,focal*7.65/hgt)+2.9*cos(pitch))*(missing?1:zoom);
 if(next){
    let [x,z,a]=next;
    let dx=0,dz=0;
    for(let j=-3;j<=3;j++){
     const r=read(clamp(t+j,0,duration),cam);
     if(!r)continue;
     dx+=cos(r[2])*(4-Math.abs(j));dz+=sin(r[2])*(4-Math.abs(j));
    }
    if(dx*dx+dz*dz>1e-8)a=Math.atan2(dz,dx);
    b=a+Math.PI/2+yaw;look=[x+.18*cos(a)*zoom,.075,z+.18*sin(a)*zoom];distance=1.38*zoom;
 }
 F=[sin(b)*cos(pitch),-sin(pitch),-cos(b)*cos(pitch)];
 R=[cos(b),0,sin(b)];U=[sin(b)*sin(pitch),cos(pitch),-cos(b)*sin(pitch)];
 eye=look.map((p,i)=>p-F[i]*distance);
 }
 const label=cam<0?(overhead?'真上':'全景')+'　/　'+cars.filter(Boolean).length+' 台を表示':
    (cameras[cam+1].title||tags[cam].textContent)+'　/　'+(missing?'追跡区間外・全景を表示':tracker(Math.round(t),cam));
 $('status').textContent=(driverActive?'車載　':'')+label+'　·　F '+String(Math.round(t*data.race.stride)).padStart(4,'0');
}
// Project the recent path, stopping at every visibility gap. Do not
// connect distinct passages across an interruption or the camera plane.
function drawTrail(j,a){
 const line=$('trail'+j);
 if(!trails||!a||driverActive){line.setAttribute('d','');return}
 let points='',pen=false,originX,originY;
 const width=canvas.clientWidth,height=canvas.clientHeight;
 for(let i=0;i<=15&&i<=t;i++){
   const pos=i===0?a:read(t-i,j);
   if(!pos)break;
   const p=[pos[0]-eye[0],.012-eye[1],pos[1]-eye[2]],z=dot(p,F);
   if(z<.13)break;
   const x=(.5+dot(p,R)*focal/w/z)*width,y=(.5-dot(p,U)*focal/hgt/z)*height;
   if(i===0){originX=x;originY=y;continue}
   if(!pen&&(Math.hypot(x-originX,y-originY)<11||Math.hypot(pos[0]-a[0],pos[1]-a[1])<.20))continue;
   points+=(pen?'L':'M')+x.toFixed(1)+' '+y.toFixed(1);pen=true;
 }
 line.setAttribute('d',points);
}
function annotate(cars){
 const seen=[];
 for(let j=0;j<3;j++){
  const a=cars[j],tag=tags[j];tag.hidden=true;drawTrail(j,a);
  if(!labels||!a||cam===j)continue;
  const p=[a[0]-eye[0],data.race.models[j].tag_height-eye[1],a[1]-eye[2]],z=dot(p,F);if(z<.13)continue;
  let x=(.5+dot(p,R)*focal/w/z)*canvas.clientWidth,y=(.5-dot(p,U)*focal/hgt/z)*canvas.clientHeight;
  if(x<0||y<32||x>canvas.clientWidth||y>canvas.clientHeight)continue;
  const anchor=x;
  x=clamp(x,Math.min(60,canvas.clientWidth/2),Math.max(canvas.clientWidth-60,canvas.clientWidth/2));
  let d=15;
  for(let k=0;k<3;k++)for(const v of seen)if(Math.abs(v[0]-x)<133&&Math.abs(v[1]-(y-d))<30)d+=29;
  if(y-d<28){d=y-28;if(seen.some(v=>Math.abs(v[0]-x)<132&&Math.abs(v[1]-28)<29))continue}
  seen.push([x,y-d]);tag.style.setProperty('--d',d+'px');
  tag.style.setProperty('--anchor',clamp(anchor-x,-35,35)+'px');
  tag.style.transform='translate('+x+'px,'+(y-d)+'px) translate(-50%,-100%)';tag.hidden=false;
 }
}
let selected;
const loc=k=>gl.getUniformLocation(selected,k);
function use(p){
 selected=p;gl.useProgram(p);for(const [k,v]of Object.entries({eye,R,U,F}))gl.uniform3fv(loc(k),v);
 gl.uniform2f(loc('wh'),w,hgt);gl.uniform1f(loc('f'),focal);
}
const emptyVA=vao();
// The wide camera is usually still throughout the race. Cache its projected
// RGB and opacity-weighted height together. A full-screen depth pass keeps
// vehicles behind the walls without sorting / blending the course every tick.
const backdrop=program(`
void main(){
 vec2 q=vec2(float((gl_VertexID<<1)&2),float(gl_VertexID&2));
 gl_Position=vec4(2.*q-1.,0.,1.);
}`,`
uniform highp sampler2D sceneColor,sceneHeight;
uniform vec3 eye,R,U,F;
uniform float f;
uniform vec2 wh;
void main(){
 ivec2 ix=ivec2(gl_FragCoord.xy);
 float y=texelFetch(sceneHeight,ix,0).r*.125;
 vec2 d=(gl_FragCoord.xy-.5*wh)/f;
 float rayY=F.y+R.y*d.x+U.y*d.y;
 float z=(y-eye.y)/min(-.0001,rayY);
 gl_FragDepth=z>0.?clamp(1.0005-.030015/z,0.,1.):1.;
 outputColor=vec4(texelFetch(sceneColor,ix,0).rgb,1.);
}`);
const sceneFBO=gl.createFramebuffer(),layers=[gl.createTexture(),gl.createTexture()];
let cachedView='',bufferW=0,bufferH=0;
const bg=new Float32Array([.105,.135,.165,1]),ground=new Float32Array([0,0,0,0]);
function paintCourse(){
 const signature=[w,hgt,focal,...eye,...F,...R].join(',');
 if(cachedView!==signature){
  gl.bindFramebuffer(gl.FRAMEBUFFER,sceneFBO);
  if(w!==bufferW||hgt!==bufferH){
   layers.forEach((texture,i)=>{
    gl.activeTexture(gl.TEXTURE2+i);gl.bindTexture(gl.TEXTURE_2D,texture);
    gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.NEAREST);
    gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA8,w,hgt,0,gl.RGBA,gl.UNSIGNED_BYTE,null);
    gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0+i,gl.TEXTURE_2D,texture,0);
   });
   gl.drawBuffers([gl.COLOR_ATTACHMENT0,gl.COLOR_ATTACHMENT1]);
   if(gl.checkFramebufferStatus(gl.FRAMEBUFFER)!==gl.FRAMEBUFFER_COMPLETE){
    gl.bindFramebuffer(gl.FRAMEBUFFER,null);return false;
   }
   bufferW=w;bufferH=hgt;
  }
  gl.clearBufferfv(gl.COLOR,0,bg);gl.clearBufferfv(gl.COLOR,1,ground);
  gl.disable(gl.DEPTH_TEST);use(splat);gl.bindVertexArray(splatVA);
  gl.drawArraysInstanced(gl.TRIANGLE_STRIP,0,4,countHigh);
  gl.bindFramebuffer(gl.FRAMEBUFFER,null);
  gl.enable(gl.DEPTH_TEST);cachedView=signature;
 }
 gl.disable(gl.BLEND);use(backdrop);gl.bindVertexArray(emptyVA);
 gl.uniform1i(loc('sceneColor'),2);gl.uniform1i(loc('sceneHeight'),3);
 gl.depthFunc(gl.ALWAYS);gl.drawArrays(gl.TRIANGLES,0,3);gl.depthFunc(gl.LESS);
 gl.enable(gl.BLEND);
 return true;
}

$('col').onclick=()=>{choices[preset]=modeIndex=(modeIndex+1)%allProfiles.length;paint();draw()};
const scenes=data.race.chapters.map(c=>c[0]);
let lastRef=-1;
function reference(){
 if($('ref').hidden)return;
 const i=Math.round(t);
 const visible=[0,1,2].map(j=>!!read(t,j)),sig=i+'-'+visible.join('');
 if(sig===lastRef)return;
 lastRef=sig;
 for(let j=0;j<3;j++){
  const v=visible[j]?states[3*i+j]:0;
  $('rs'+j).textContent=v?tracker(i,j):'位置不明';
 }
 for(let j=0;j<scenes.length;j++)$('ch'+j).className=Math.abs(i-scenes[j])<=8?'current':'';
}
for(let j=0;j<scenes.length;j++)$('ch'+j).onclick=()=>{toggle(false);t=scenes[j];moveClock();choose(-1)};
$('sync').onclick=()=>{$('ref').hidden=!$('ref').hidden;$('sync').setAttribute('aria-pressed',String(!$('ref').hidden));draw()};
function draw(){
 reference();
 const cars=[0,1,2].map(j=>read(t,j));
 camera(cars);selectLayer(F);sort(F);
 gl.clearColor(.105,.135,.165,1);gl.depthMask(true);
 gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
 gl.enable(gl.DEPTH_TEST);gl.enable(gl.BLEND);gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);
 if(!highView)cachedView='';
 // Render the moving camera directly with the vehicle depth buffer.
 const painted=highView&&wide&&!driverActive&&paintCourse();
 use(mesh);
 cars.forEach((a,j)=>{
  if(!a)return;
  gl.uniform3f(loc('vehicle'),a[0],a[1],driverActive&&j===cam?driverHeading:a[2]);
  models[j].forEach(({v,count},u)=>{
   const {wheel_radius:wr,half_track:track}=data.race.models[j];
   gl.uniform3f(loc('pivot'),u>2?.13:-.13,wr,u%2?-track:track);
   gl.uniform2f(loc('wheel'),u===0?0:-a[3]/wr,u>2?a[4]:0);
   gl.bindVertexArray(v);gl.drawArrays(gl.TRIANGLES,0,count);
  });
 });
 gl.depthMask(false);
 if(!painted)movingCourse();
 use(shadow);gl.bindVertexArray(emptyVA);
 for(const a of cars)if(a){gl.uniform3f(loc('vehicle'),a[0],a[1],a[2]);gl.drawArrays(gl.TRIANGLE_STRIP,0,4)}
 annotate(cars);markCars(cars);$('seek').value=t;
 $('clock').textContent=formatTime(t);
 $('seek').setAttribute('aria-valuetext',formatTime(t));
}
const motor=$('motor');
let sound=true,useClock=false,requestNo=0;
function setSound(on,failed=false){
 sound=on;
 motor.muted=!on;
 $('sound').setAttribute('aria-pressed',String(on));
 $('sound').title=failed?'走行音を再生できませんでした。押すと再試行します':'走行音を切り替え';
 $('soundlabel').textContent=on?'入':'切';
}
function stopAudio(){
 ++requestNo;
 useClock=false;
 motor.pause();
}
function failedAudio(){
 if(!useClock)return;
 stopAudio();
 setSound(false,true);
}
function moveClock(){
 try{motor.currentTime=t*period}catch{failedAudio()}
}
function startAudio(){
 const token=++requestNo;
 useClock=true;
 try{
  motor.playbackRate=Number($('speed').value);
  motor.currentTime=t*period;
  motor.play().catch(()=>{if(requestNo===token)failedAudio()});
 }catch{failedAudio()}
}
motor.addEventListener('error',failedAudio);
$('speed').onchange=()=>{
 if(useClock)try{motor.playbackRate=Number($('speed').value)}catch{failedAudio()}
};
$('sound').onclick=()=>{
 setSound(!sound);
 if(!sound)stopAudio();
 else if(playing)startAudio();
};
function toggle(play){
 if(play===playing)return;
 playing=play;
 $('play').textContent=playing?'Ⅱ 一時停止':'▶ 再生';
 if(!playing){cancelAnimationFrame(playingSince);stopAudio();return}
 if(t>=duration)t=0;
 if(sound)startAudio();
 let last=performance.now();
 function step(now){
   if(!playing)return;
   const elapsed=Math.max(0,now-last)*.001;
   last=Math.max(last,now);
   const wall=t+elapsed*Number($('speed').value)/period;
   const time=useClock?(motor.ended?duration:motor.currentTime/period):wall;
   t=clamp(time,0,duration);draw();
   if(t>=duration)toggle(false);else playingSince=requestAnimationFrame(step);
 }
 playingSince=requestAnimationFrame(step);
}
$('seek').oninput=e=>{t=Number(e.target.value);moveClock();draw()};
$('start').onclick=()=>{t=startAt;moveClock();draw()};
$('play').onclick=()=>toggle(!playing);
$('tags').onclick=()=>{$('tags').setAttribute('aria-pressed',labels=!labels);draw()};
$('trails').onclick=()=>{$('trails').setAttribute('aria-pressed',trails=!trails);draw()};
$('above').onclick=()=>choose(-1,true);
for(const b of cameras)b.onclick=()=>choose(Number(b.dataset.id));
window.addEventListener('keydown',e=>{
 if(e.target.tagName==='SELECT'||(e.key===' '&&['SUMMARY','BUTTON'].includes(e.target.tagName)))return;
 if(e.key==='Escape'){document.querySelector('details').open=false;return}
 if(e.key===' '){e.preventDefault();toggle(!playing)}
 if(e.key==='ArrowLeft'||e.key==='ArrowRight'){
  e.preventDefault();toggle(false);t=clamp(Math.round(t)+(e.key==='ArrowLeft'?-1:1),0,duration);moveClock();draw()
 }
});
function resize(q){zoom=onboard?clamp(zoom*q,.6,1.18):clamp(zoom*q,cam<0?.055:.41,cam<0?2.3:5.2);draw()}
canvas.onwheel=e=>{e.preventDefault();resize(Math.exp(Math.min(120,Math.max(-120,e.deltaY))*.002))};
const pointers=new Map;
const span=()=>{const [a,b]=pointers.values();return Math.hypot(a.x-b.x,a.y-b.y)};
canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);pointers.set(e.pointerId,e)};
canvas.onpointerup=canvas.onlostpointercapture=canvas.onpointercancel=e=>pointers.delete(e.pointerId);
canvas.onpointermove=e=>{
 const p=pointers.get(e.pointerId);
 if(!p)return;
 const last=pointers.size>1?span():0;pointers.set(e.pointerId,e);
 if(last>0){resize(last/Math.max(1,span()));return}
 const dx=e.x-p.x,dy=e.y-p.y;
 if(onboard){
  yaw=clamp(yaw+dx*.006,-1.30,1.30);
  elev=clamp(elev+dy*.005,-.215,.44);
 }else if(e.shiftKey&&cam<0){
  focus=focus.map((x,i)=>x+zoom*13/canvas.clientWidth*(-dx*R[i]+dy*U[i]));focus[1]=0;
 }else{
  yaw+=dx*.008;elev=clamp(elev+dy*.007,.08,Math.PI*.5);
  if(overhead&&elev<Math.PI*.5){
   overhead=false;$('above').setAttribute('aria-pressed',false);cameras[0].setAttribute('aria-pressed',true)
  }
 }
 draw();
};
window.addEventListener('resize',draw);
new ResizeObserver(draw).observe(canvas);
canvas.addEventListener('webglcontextlost',()=>error('WebGL を再開するにはページを再読み込みしてください。'));
$('err').hidden=true;
const options=new URLSearchParams(location.search);
if(options.get('view')==='onboard'){
 const number=Number(options.get('car'));
 const first=[0,1,2].find(i=>read(t,i));
 choose([1,2,3].includes(number)?number-1:(first??0),false,true);
}else choose(-1);
if(gl.getError()!==gl.NO_ERROR)error('WebGL の描画エラーが発生しました。');

})().catch(err=>{const box=document.getElementById("err");box.hidden=false;box.textContent=err.message||"読み込みに失敗しました。再読み込みしてください。"});
