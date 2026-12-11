// Included by publish_corridor.py inside the playback module.
function clearanceChart(s){
  if(!data.separation){data.separation=data.path.map(p=>{let minimum=Infinity;for(let a=0;a<p.length;a++)for(let b=a+1;b<p.length;b++)minimum=Math.min(minimum,Math.hypot(p[a][0]-p[b][0],p[a][1]-p[b][1]));return minimum;});}
  const {g,w,h}=context('clearance'),m=23,top=Math.max(.35,...data.separation)*1.1;
  const xy=(i,v)=>[m+i/(data.path.length-1)*(w-2*m),h-m-v/top*(h-m-6)];
  g.font='10px system-ui';g.fillStyle='#7a8799';[0,.2,top*.8].forEach(v=>{let p=xy(0,v);g.fillText(v.toFixed(2),0,p[1]);});
  [[2*data.config.robot_radius,'#c14e5b'],[data.config.minimum_separation,'#b88628']].forEach(([v,c])=>{g.setLineDash([4,3]);g.strokeStyle=c;g.beginPath();g.moveTo(...xy(0,v));g.lineTo(...xy(data.path.length-1,v));g.stroke();});g.setLineDash([]);
  g.strokeStyle='#486c95';g.beginPath();data.separation.forEach((v,i)=>i?g.lineTo(...xy(i,v)):g.moveTo(...xy(i,v)));g.stroke();g.strokeStyle='#72819688';g.beginPath();g.moveTo(...xy(time/data.config.sampling_time,0));g.lineTo(...xy(time/data.config.sampling_time,top));g.stroke();
}
async function mountScene(){
 try{
  const T=await import('https://esm.sh/three@0.170.0');
  const {OrbitControls}=await import('https://esm.sh/three@0.170.0/examples/jsm/controls/OrbitControls.js');
  const root=$('three'),scene=new T.Scene();scene.background=new T.Color('#f4f6f8');scene.fog=new T.FogExp2('#f4f6f8',.014);
  const camera=new T.PerspectiveCamera(42,innerWidth/innerHeight,.02,160);
  const renderer=new T.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});renderer.shadowMap.enabled=true;renderer.shadowMap.type=T.PCFSoftShadowMap;renderer.setPixelRatio(Math.min(devicePixelRatio,2));renderer.setSize(innerWidth,innerHeight);renderer.toneMapping=T.ACESFilmicToneMapping;renderer.toneMappingExposure=1.0;root.append(renderer.domElement);
  const orbit=new OrbitControls(camera,renderer.domElement);orbit.enableDamping=true;orbit.dampingFactor=.13;orbit.maxPolarAngle=Math.PI*.48;orbit.minDistance=1.;orbit.maxDistance=65.;
  scene.add(new T.HemisphereLight(0xffffff,0xcbd5e1,1.7));const key=new T.DirectionalLight(0xffffff,2.3);key.position.set(-4,12,6);key.castShadow=true;key.shadow.mapSize.set(1024,1024);Object.assign(key.shadow.camera,{left:-18,right:18,top:14,bottom:-14,near:1,far:45});key.shadow.bias=-.0003;scene.add(key);
  const ground=new T.Mesh(new T.PlaneGeometry(90,60),new T.MeshBasicMaterial({color:0xf4f6f8,toneMapped:false}));ground.receiveShadow=true;ground.rotation.x=-Math.PI/2;ground.position.y=-.012;scene.add(ground);
  const shadows=new T.Mesh(new T.PlaneGeometry(90,60),new T.ShadowMaterial({color:0x52677e,opacity:.12}));shadows.rotation.x=-Math.PI/2;shadows.position.y=-.010;shadows.receiveShadow=true;scene.add(shadows);
  const grid=new T.GridHelper(60,120,0xd6dee8,0xe5eaf0);grid.position.y=.001;for(const m of (Array.isArray(grid.material)?grid.material:[grid.material])){m.transparent=true;m.opacity=.45;m.toneMapped=false;m.depthWrite=false;}scene.add(grid);
  const staticGroup=new T.Group(),moving=new T.Group();scene.add(staticGroup,moving);
  let drones=[],labels=[],trails=[],arrows=[],links=null,previousCenter=null,headings=[],lastKey='';
  const sphere=new T.SphereGeometry(.038,12,8),rotor=new T.TorusGeometry(.021,.004,5,12),arm=new T.BoxGeometry(.15,.009,.009);
  const metal=new T.MeshStandardMaterial({color:0x334155,metalness:.5,roughness:.3});
  const red=new T.MeshStandardMaterial({color:0xc42e47,emissive:0x4b0b16,emissiveIntensity:.12,roughness:.4});
  const leaderBlue=red.clone();leaderBlue.color.set(0x2878c8);leaderBlue.emissive.set(0x092543);
  const rotorMat=new T.MeshStandardMaterial({color:0xb83850,emissive:0x47101d,emissiveIntensity:.10});
  function textSprite(text,color='#34465d',size=.27){const c=document.createElement('canvas');c.width=128;c.height=64;const g=c.getContext('2d');g.font='600 40px system-ui';g.textAlign='center';g.textBaseline='middle';g.strokeStyle='#ffffff';g.lineWidth=5;g.strokeText(text,64,32);g.fillStyle=color;g.fillText(text,64,32);const texture=new T.CanvasTexture(c),m=new T.SpriteMaterial({map:texture,transparent:true,depthTest:false});const sprite=new T.Sprite(m);sprite.scale.set(size,size/2,1);return sprite;}
  function disposeGroup(group){group.traverse(o=>{if(o.geometry&&!([sphere,rotor,arm].includes(o.geometry)))o.geometry.dispose();if(o.material&&!([metal,red,rotorMat,leaderBlue].includes(o.material))){if(o.material.map)o.material.map.dispose();o.material.dispose();}});group.clear();}
  function center(s){return s.p.reduce((sum,p)=>sum.add(new T.Vector3(p[0],0,-p[1])),new T.Vector3()).divideScalar(s.p.length);}
  function fitSwarm(s,c){
   if(!data.visualization?.fit_swarm||$('camera').value!=='group')return;
   const radius=Math.max(...s.p.map(p=>Math.hypot(p[0]-c.x,-p[1]-c.z)))+.2;
   const distance=Math.max(4.8,1.25*radius/Math.sin(camera.fov*Math.PI/360));
   const offset=camera.position.clone().sub(orbit.target).normalize().multiplyScalar(distance);
   orbit.target.copy(c);camera.position.copy(c).add(offset);
  }
  function resetCamera(){const s=state(),mode=$('camera').value;previousCenter=center(s);orbit.enabled=mode!=='fpv';
   if(mode==='overview'){orbit.target.set(0,0,0);camera.position.set(...(data.visualization?.overview_position||[2,16,19]));}
   else if(mode==='passage'){orbit.target.set(0,0,0);camera.position.set(3.3,5.8,6.5);}
   else{const c=previousCenter;orbit.target.copy(c);camera.position.copy(c).add(new T.Vector3(2.0,3.4,4.2));}
   fitSwarm(s,previousCenter);orbit.update();lastKey='';
  }
  function rebuild(){disposeGroup(staticGroup);disposeGroup(moving);drones=[];labels=[];trails=[];arrows=[];headings=data.start.map(()=>new T.Vector3(1,0,0));links=null;
   data.config.rectangular_obstacles.forEach(b=>{const m=new T.Mesh(new T.BoxGeometry(b[2]-b[0],.45,b[3]-b[1]),new T.MeshStandardMaterial({color:0xb6c2d0,roughness:.5,transparent:true,opacity:.78}));m.position.set((b[0]+b[2])/2,.225,-(b[1]+b[3])/2);m.userData.kind='wall';m.castShadow=true;m.receiveShadow=true;staticGroup.add(m);const outline=new T.LineSegments(new T.EdgesGeometry(m.geometry),new T.LineBasicMaterial({color:0x8f9eaf,transparent:true,opacity:.45}));outline.position.copy(m.position);staticGroup.add(outline);});
   for(const [x,y,r] of (data.config.circular_obstacles||[])){
    const h=.8+.18*r,material=new T.MeshStandardMaterial({color:0xb6c2d0,roughness:.65});
    const pillar=new T.Mesh(new T.CylinderGeometry(r,r,h,48),material);pillar.position.set(x,h/2,-y);pillar.userData.kind='pillar';pillar.castShadow=true;pillar.receiveShadow=true;staticGroup.add(pillar);
    const rim=new T.Mesh(new T.TorusGeometry(r,.008,5,48),new T.MeshBasicMaterial({color:0x8b9eb0}));rim.rotation.x=Math.PI/2;rim.position.set(x,h+.003,-y);staticGroup.add(rim);
   }
   const bounds=data.config.workspace_bounds;
   const boundary=new T.LineLoop(new T.BufferGeometry().setFromPoints([[bounds[0],bounds[1]],[bounds[2],bounds[1]],[bounds[2],bounds[3]],[bounds[0],bounds[3]]].map(p=>new T.Vector3(p[0],.02,-p[1]))),new T.LineBasicMaterial({color:0xa0afbf,transparent:true,opacity:.5}));staticGroup.add(boundary);
   (data.task?.coverage_targets||data.goal).forEach((p,i)=>{if(data.task?.leader_indices&&!data.task.leader_indices.includes(i))return;const ring=new T.Mesh(new T.RingGeometry(.065,.095,24),new T.MeshBasicMaterial({color:0x25845f,side:T.DoubleSide,transparent:true,opacity:.75}));ring.rotation.x=-Math.PI/2;ring.position.set(p[0],.015,-p[1]);staticGroup.add(ring);const leaderOrdinal=data.task?.leader_indices?.indexOf(i);const id=textSprite(data.task?.coverage_targets?['E','N','W','S'][i]:(leaderOrdinal>=0?['E','N','W','S'][leaderOrdinal]:String(i+1)),'#236b51',.2);id.position.set(p[0],.11,-p[1]);id.userData.goal=true;id.userData.leaderGoal=leaderOrdinal>=0||!!data.task?.coverage_targets;staticGroup.add(id);});
   data.start.forEach((p,i)=>{const isLeader=!!data.task?.leader_indices?.includes(i);const drone=new T.Group();const body=new T.Mesh(sphere,isLeader?leaderBlue:red);body.scale.set(1.1,.6,1.1);body.castShadow=true;drone.add(body);const led=new T.Mesh(new T.TorusGeometry(.079,.003,5,24),new T.MeshBasicMaterial({color:0xce4059,toneMapped:false}));led.rotation.x=Math.PI/2;drone.add(led);
    for(const angle of [Math.PI/4,-Math.PI/4]){const bar=new T.Mesh(arm,metal);bar.rotation.y=angle;bar.castShadow=true;drone.add(bar);}
    for(const x of [-.052,.052])for(const z of [-.052,.052]){const r=new T.Mesh(rotor,rotorMat);r.rotation.x=Math.PI/2;r.position.set(x,.009,z);drone.add(r);}
    const dot=new T.Mesh(new T.SphereGeometry(.012,8,6),new T.MeshBasicMaterial({color:0xf0b8be}));dot.position.set(.052,.012,0);drone.add(dot);
    const id=textSprite(isLeader?['E','N','W','S'][data.task.leader_indices.indexOf(i)]:String(i+1),isLeader?'#2265a7':'#34465d');id.position.y=.19;drone.add(id);labels.push(id);
    const radiusRing=new T.Mesh(new T.RingGeometry(data.config.robot_radius-.004,data.config.robot_radius+.004,24),new T.MeshBasicMaterial({color:0xb85466,transparent:true,opacity:.12,side:T.DoubleSide}));radiusRing.rotation.x=-Math.PI/2;radiusRing.position.y=-.195;drone.add(radiusRing);
    moving.add(drone);drones.push(drone);
    const persistent=!!data.visualization?.persistent_paths;
    const color=data.task?.leader_indices?(isLeader?new T.Color([0x3973ad,0xbf7b28,0x8b55a3,0x238579][data.task.leader_indices.indexOf(i)]):new T.Color(0x879da9)):(data.task?.group_ids?new T.Color([0x3973ad,0xbf7b28,0x8b55a3,0x238579][data.task.group_ids[i]]):(persistent?new T.Color().setHSL((.56+i*.61803398875)%1,.58,.27):new T.Color(0xb84a61)));
    const geometry=new T.BufferGeometry();
    if(persistent){geometry.setFromPoints(data.path.map(p=>new T.Vector3(p[i][0],.21,-p[i][1])));geometry.setDrawRange(0,0);}
    const trail=new T.Line(geometry,new T.LineBasicMaterial({color,transparent:true,opacity:persistent?.70:.24}));trail.userData.interpolatedIndex=null;moving.add(trail);trails.push(trail);
    const arrow=new T.ArrowHelper(new T.Vector3(1,0,0),new T.Vector3(),.25,0xb87924,.06,.035);moving.add(arrow);arrows.push(arrow);
   });resetCamera();
  }
  function render(s){const mode=$('camera').value,centroid=center(s),follow=$('follow').checked;document.body.classList.toggle('fpv',mode==='fpv');
   if(mode==='group'&&!follow){if(previousCenter){const delta=centroid.clone().sub(previousCenter);camera.position.add(delta);orbit.target.add(delta);}previousCenter=centroid;}
   if(mode==='group'&&!follow)fitSwarm(s,centroid);
   drones.forEach((drone,i)=>{const p=s.p[i],v=s.u[i];drone.position.set(p[0],.21,-p[1]);if(Math.hypot(...v)>.015)headings[i].set(v[0],0,-v[1]).normalize();drone.rotation.y=Math.atan2(-headings[i].z,headings[i].x);drone.visible=!(mode==='fpv'&&i===Math.max(focus,0));labels[i].visible=$('ids').checked||focus===i||!!data.task?.leader_indices?.includes(i);
    const arrow=arrows[i];arrow.visible=$('arrows').checked;arrow.position.copy(drone.position);arrow.setDirection(headings[i]);arrow.setLength(Math.max(.05,Math.hypot(...v)*.22),.06,.03);
   });staticGroup.children.forEach(o=>{if(o.userData.goal)o.visible=$('ids').checked||o.userData.leaderGoal;});
   const dynamicKey=`${s.i}/${focus}/${$('links').checked}/${$('trails').checked}`;
   if(dynamicKey!==lastKey){lastKey=dynamicKey;if(links){moving.remove(links);links.geometry.dispose();links.material.dispose();links=null;}
    if($('links').checked){const pts=[];data.graphs.edges[s.i].forEach(([a,b])=>{if(focus>=0&&focus!==a&&focus!==b)return;[a,b].forEach(i=>pts.push(new T.Vector3(s.p[i][0],.21,-s.p[i][1])));});links=new T.LineSegments(new T.BufferGeometry().setFromPoints(pts),new T.LineDashedMaterial({color:0xa7b3c1,transparent:true,opacity:.5,dashSize:.07,gapSize:.07}));links.computeLineDistances();moving.add(links);}
    if(!data.visualization?.persistent_paths)trails.forEach((line,i)=>{line.visible=$('trails').checked&&(focus<0||focus===i);if(line.visible){line.geometry.dispose();const pts=[];for(let k=Math.max(0,s.i-24);k<=s.i;k++)pts.push(new T.Vector3(data.path[k][i][0],.21,-data.path[k][i][1]));pts.push(drones[i].position.clone());line.geometry=new T.BufferGeometry().setFromPoints(pts);}});
   }
   if(links){const attr=links.geometry.attributes.position;let vertex=0;data.graphs.edges[s.i].forEach(([a,b])=>{if(focus>=0&&focus!==a&&focus!==b)return;for(const i of [a,b])attr.setXYZ(vertex++,s.p[i][0],.21,-s.p[i][1]);});attr.needsUpdate=true;}
   trails.forEach((line,i)=>{
    const attr=line.geometry.attributes.position;
    if(data.visualization?.persistent_paths){
     line.visible=$('trails').checked;line.material.opacity=focus<0?(data.task?.leader_indices&&!data.task.leader_indices.includes(i)?.35:.70):focus===i?.98:.10;
     if(line.userData.interpolatedIndex!==null){const k=line.userData.interpolatedIndex,p=data.path[k][i];attr.setXYZ(k,p[0],.21,-p[1]);}
     const k=Math.min(s.i+1,data.path.length-1),p=drones[i].position;
     attr.setXYZ(k,p.x,p.y,p.z);attr.needsUpdate=true;line.userData.interpolatedIndex=k;line.geometry.setDrawRange(0,Math.min(s.i+2,data.path.length));
    }else if(line.visible&&attr?.count){const p=drones[i].position;attr.setXYZ(attr.count-1,p.x,p.y,p.z);attr.needsUpdate=true;}
   });
   if(mode==='fpv'){const i=Math.max(focus,0),p=drones[i].position;camera.position.copy(p).add(new T.Vector3(0,.10,0));camera.lookAt(p.clone().addScaledVector(headings[i],3).add(new T.Vector3(0,.05,0)));orbit.enabled=false;}
   else if(follow){const p=drones[Math.max(focus,0)].position;orbit.enabled=false;camera.position.copy(p).add(new T.Vector3(-1.5,1.4,1.8));camera.lookAt(p);}
   else{orbit.enabled=true;orbit.update();}
   renderer.render(scene,camera);
  }
  three={rebuild,draw:render,resetCamera,stats(){return {pillars:staticGroup.children.filter(o=>o.userData.kind==='pillar').length,borderObstacles:staticGroup.children.filter(o=>o.userData.kind==='wall').length,persistentPaths:!!data.visualization?.persistent_paths,visiblePaths:trails.filter(l=>l.visible).length,pathVertexCounts:trails.map(l=>l.geometry.drawRange.count),pathColors:trails.map(l=>l.material.color.getHexString()),pathsStartAtZero:trails.every((l,i)=>{const a=l.geometry.attributes.position;return a&&Math.abs(a.getX(0)-data.start[i][0])<1e-5&&Math.abs(a.getZ(0)+data.start[i][1])<1e-5;})};},idle(){if(orbit.enabled&&orbit.update())renderer.render(scene,camera);}};rebuild();$('loading').classList.add('loaded');$('hint').textContent='Drag to orbit · scroll to zoom · right-drag to pan';
  $('camera').onchange=()=>{resetCamera();draw();};$('view3d').onclick=()=>{resetCamera();draw();};
  addEventListener('resize',()=>{camera.aspect=innerWidth/innerHeight;camera.updateProjectionMatrix();renderer.setSize(innerWidth,innerHeight);draw();});
  renderer.domElement.addEventListener('pointerdown',e=>{if(e.button!==0)return;const mouse=new T.Vector2(e.clientX/innerWidth*2-1,-e.clientY/innerHeight*2+1),ray=new T.Raycaster();ray.setFromCamera(mouse,camera);const hit=ray.intersectObjects(drones,true)[0];if(hit){let o=hit.object;while(o.parent&&!drones.includes(o))o=o.parent;const i=drones.indexOf(o);if(i>=0){focus=i;$('robot').value=i;draw();}}});
  draw();
 }catch(error){document.body.classList.add('fallback');$('loading').classList.add('loaded');$('hint').textContent='3D could not load. Showing saved trajectories in 2D.';console.error(error);draw();}
}
