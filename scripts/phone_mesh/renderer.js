function meshRenderer(gl){
const vs=`#version 300 es
layout(location=0) in vec3 pos;
layout(location=1) in vec3 normal;
layout(location=2) in vec2 uv;
uniform vec2 angle,scale;
uniform float radius;
out vec2 st;
out vec3 n,viewPos;
void main(){
  vec2 c=cos(angle),s=sin(angle);
  mat3 yaw=mat3(c.x,0.,s.x, 0.,1.,0., -s.x,0.,c.x);
  mat3 pitch=mat3(1.,0.,0., 0.,c.y,s.y, 0.,-s.y,c.y);
  mat3 r=pitch*yaw;
  vec3 p=r*pos/radius;
  gl_Position=vec4(p.xy*scale,-.3*p.z,1.-p.z*.115);
  st=uv; n=r*normal; viewPos=p;
}`;
const fs=`#version 300 es
precision highp float;
in vec2 st;
in vec3 n,viewPos;
uniform sampler2D skin,normalMap;
uniform bool relief;
uniform float metal,rough;
uniform bool clay,unlit;
uniform float opacity;
uniform bool transparent;
uniform float cutoff;
out vec4 color;
void main(){
 if(!clay && cutoff>0. && texture(skin,st).a<cutoff)discard;
 vec3 N=normalize(n),L=normalize(vec3(-.65,.86,.74));
 if(!gl_FrontFacing && (clay || !transparent)) N=-N;
 if(relief && !clay && !unlit){
   vec3 dp=dFdx(viewPos),dq=dFdy(viewPos);
   vec2 ux=dFdx(st),uy=dFdy(st);
   float det=ux.x*uy.y-ux.y*uy.x;
   vec3 map=texture(normalMap,st).xyz*2.-1.;
   if(abs(det)>1.e-12){
     vec3 T=normalize((dp*uy.y-dq*ux.y)*sign(det));
     T=normalize(T-N*dot(T,N));
     vec3 B=cross(N,T)*sign(det);
     N=normalize(T*map.x+B*map.y+N*map.z);
   }
 }
 float d=max(dot(N,L),0.),rim=max(dot(N,normalize(vec3(.75,.5,-.2))),0.);
 float spec=pow(max(dot(N,normalize(L+vec3(0,0,1))),0.),42.);
 vec3 rgb=clay ? vec3(.84,.82,.77)*(.47+.57*d+.27*rim)+.04*spec :
 texture(skin,st).rgb*(.82+.24*d+.15*rim)+.092*spec;
 if(!clay && relief){
   float fuzz=clamp((rough-.6)/.35,0.,1.);
   float edge=1.-clamp(N.z,0.,1.);
   rgb+=vec3(.065*edge*edge*fuzz-.072*fuzz*spec);
 }
 if(!clay && metal>0.){
   vec3 R=reflect(vec3(0.,0.,-1.),N);
   float stripe=pow(max(0.,1.-abs(R.x+.68)),mix(32.,6.,rough));
   float edge=1.-clamp(N.z,0.,1.);
   rgb+=metal*(.55*stripe+.23*edge*edge-.115);
 }
 float a=1.;
 if(!clay && transparent){
   float edge=pow(1.-clamp(abs(N.z),0.,1.),2.);
   a=mix(opacity*texture(skin,st).a,1.,edge);
   rgb+=.65*spec+.10*edge;
 }
 color=vec4(unlit ? texture(skin,st).rgb : rgb,a);
}`;
const program=gl.createProgram();
for(let [type,src] of [[gl.VERTEX_SHADER,vs],[gl.FRAGMENT_SHADER,fs]]){
 const s=gl.createShader(type);gl.shaderSource(s,src);gl.compileShader(s);
 if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(s));
 gl.attachShader(program,s)
}
gl.linkProgram(program);
if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(program));
gl.useProgram(program);gl.enable(gl.DEPTH_TEST);gl.enable(gl.CULL_FACE);
const loc=k=>gl.getUniformLocation(program,k);
// The export has one indexed primitive, a base PNG and optional tangent normal PNG.
async function load(asset){
 const buf=Uint8Array.from(atob(asset),c=>c.charCodeAt(0)),len=new DataView(buf.buffer).getUint32(12,true);
 const file=JSON.parse(new TextDecoder().decode(buf.slice(20,20+len))),prim=file.meshes[0].primitives[0];
 const block=i=>{let v=file.bufferViews[i],start=28+len+(v.byteOffset||0);return buf.subarray(start,start+v.byteLength)};
 const buffers=[];
 const buffer=()=>{const b=gl.createBuffer();buffers.push(b);return b};
 const vao=gl.createVertexArray();gl.bindVertexArray(vao);
 for(let [idx,key] of ['POSITION','NORMAL','TEXCOORD_0'].entries()){
   const a=file.accessors[prim.attributes[key]];
   gl.bindBuffer(gl.ARRAY_BUFFER,buffer());gl.bufferData(gl.ARRAY_BUFFER,block(a.bufferView),gl.STATIC_DRAW);
   gl.vertexAttribPointer(idx,idx==2?2:3,gl.FLOAT,false,0,0);gl.enableVertexAttribArray(idx);
 }
 const indices=file.accessors[prim.indices];
 gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,buffer());gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,block(indices.bufferView),gl.STATIC_DRAW);
 async function loadMap(slot){
   const img=file.images[file.textures[slot.index].source];
   const bitmap=await createImageBitmap(new Blob([block(img.bufferView)],{type:img.mimeType}),{colorSpaceConversion:'none',premultiplyAlpha:'none'});
   const tex=gl.createTexture();gl.bindTexture(gl.TEXTURE_2D,tex);
   gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,bitmap);gl.generateMipmap(gl.TEXTURE_2D);
   for(const key of [gl.TEXTURE_WRAP_T,gl.TEXTURE_WRAP_S])gl.texParameteri(gl.TEXTURE_2D,key,gl.CLAMP_TO_EDGE);
   bitmap.close();
   return tex;
 }
 const material=file.materials[prim.material],pbr=material.pbrMetallicRoughness;
 const tex=await loadMap(pbr.baseColorTexture);
 const normalMap=material.normalTexture?await loadMap(material.normalTexture):null;
 const transparent=material.alphaMode==='BLEND',opacity=pbr.baseColorFactor?.[3]??1;
 return {vao,tex,opacity,transparent,doubleSided:material.doubleSided===true,cutoff:material.alphaMode==="MASK"?(material.alphaCutoff??.5):0,normalMap,metal:pbr.metallicFactor??0,rough:pbr.roughnessFactor??.56,count:indices.count,dispose(){
   if(normalMap)gl.deleteTexture(normalMap);
   gl.deleteTexture(tex); gl.deleteVertexArray(vao); buffers.forEach(b=>gl.deleteBuffer(b));
 }};
}
function paint(active,radius,yaw,pitch,zoom,clay,unlit=false){
 if(!active)return;
 const canvas=gl.canvas;
 gl.viewport(0,0,canvas.width,canvas.height);
 gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
 gl.bindVertexArray(active.vao);
 gl.activeTexture(gl.TEXTURE1);gl.bindTexture(gl.TEXTURE_2D,active.normalMap||active.tex);
 gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D,active.tex);
 gl.uniform1i(loc('normalMap'),1);gl.uniform1i(loc('relief'),!!active.normalMap);
 gl.uniform1f(loc('rough'),active.rough);gl.uniform1f(loc('metal'),active.metal);
 const f=.86*zoom*Math.min(canvas.width,canvas.height);
 gl.uniform2f(loc('scale'),f/canvas.width,f/canvas.height);
 gl.uniform2f(loc('angle'),yaw,pitch);
 gl.uniform1f(loc('radius'),radius);gl.uniform1i(loc('clay'),clay);
 gl.uniform1i(loc('unlit'),unlit);
 gl.uniform1f(loc('opacity'),active.opacity);
 gl.uniform1i(loc('transparent'),active.transparent);
 gl.uniform1f(loc('cutoff'),active.cutoff);
 const clear=!clay && active.transparent;
 if(active.doubleSided&&!clear)gl.disable(gl.CULL_FACE);else gl.enable(gl.CULL_FACE);
 const draw=()=>gl.drawElements(gl.TRIANGLES,active.count,gl.UNSIGNED_INT,0);
 if(!clear){draw();return}
 // Approximate a clear shell by compositing its far and near visible surfaces.
 // Each depth prepass is independent of triangle order.
 gl.enable(gl.BLEND);
 gl.blendFuncSeparate(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA,gl.ONE,gl.ONE_MINUS_SRC_ALPHA);
 for(const far of [true,false]){
   gl.cullFace(far?gl.FRONT:gl.BACK);
   gl.clearDepth(far?0:1);gl.clear(gl.DEPTH_BUFFER_BIT);
   gl.depthFunc(far?gl.GREATER:gl.LESS);
   gl.colorMask(false,false,false,false);draw();
   gl.colorMask(true,true,true,true);gl.depthFunc(gl.EQUAL);draw();
 }
 gl.disable(gl.BLEND);gl.depthFunc(gl.LESS);
}
return {load,paint};
}
