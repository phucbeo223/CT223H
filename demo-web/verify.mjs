import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';

const root=path.dirname(fileURLToPath(import.meta.url));
const read=p=>fs.readFileSync(path.join(root,p),'utf8');
const dataContext={window:{}};
vm.runInNewContext(read('data.js'),dataContext);
const data=dataContext.window.LAB_DATA;
assert.equal(data.routes.length,9);
assert.equal(data.models.length,8);
assert.equal(data.samples.length,9);
assert.equal(data.dataset.splits.test.images,990);
for(const scenario of new Set(data.routes.map(r=>r.scenario))){
  const routes=data.routes.filter(r=>r.scenario===scenario);
  assert.equal(routes.length,3);
  for(const r of routes){
    assert.equal(r.valid,true);
    assert.equal(r.path.length,r.coordinates.length);
    assert.ok(r.path.length>1);
    assert.ok(Math.abs(r.distance_m-routes[0].distance_m)<.001);
    assert.ok(r.states>0&&r.total_ms>0);
    for(const p of r.coordinates)assert.ok(p.length===2&&p.every(Number.isFinite));
  }
}
for(const condition of ['before','after']){
  for(const m of data.models){
    const rows=data.matrices[condition][m.model];
    assert.equal(rows.length,7);
    const total=rows.reduce((a,r)=>a+data.labels.reduce((b,l)=>b+Number(r[l]),0),0);
    const correct=rows.reduce((a,r)=>a+Number(r[r.true_class]),0);
    assert.equal(total,990);
    assert.ok(Math.abs(correct/990*100-m[`Accuracy_${condition}_percent`])<.0001);
  }
}
for(const s of data.samples){
  assert.ok(fs.existsSync(path.join(root,'assets/samples',s.id+'.jpg')));
  for(const m of data.models){
    const pred=s.predictions[m.model];
    assert.equal(pred.probabilities.length,7);
    assert.ok(pred.probabilities.every(p=>Number.isFinite(p)&&p>=0&&p<=1));
    assert.ok(Math.abs(pred.probabilities.reduce((a,b)=>a+b,0)-1)<.00001);
    assert.equal(pred.label,data.labels[pred.probabilities.indexOf(Math.max(...pred.probabilities))]);
  }
}
console.log('PASS: 9 optimal route records, 16 confusion matrices (990 images each), and 72 saved predictions.');

// Exercise page generation and interaction handlers without needing a browser,
// GPU, network, or new packages. The real visual layout is inspected in Chrome.
const events={},elements=new Map(),frames=[];
const classList=()=>{const set=new Set();return{add:v=>set.add(v),remove:v=>set.delete(v),contains:v=>set.has(v),toggle(v,force){const on=force??!set.has(v);on?set.add(v):set.delete(v);return on;}};};
const context2d={measureText:t=>({width:t.length*6})};
for(const method of ['scale','fillRect','beginPath','moveTo','lineTo','stroke','arc','fill','roundRect'])context2d[method]=(...args)=>{for(const a of args)if(typeof a==='number')assert.ok(Number.isFinite(a),`Canvas ${method} contains non-finite coordinate`);};
context2d.fillText=(text,x,y)=>{assert.ok(Number.isFinite(x)&&Number.isFinite(y));};
function element(id){if(!elements.has(id))elements.set(id,{innerHTML:'',textContent:'',value:'',disabled:false,dataset:{},classList:classList(),setAttribute(){},removeAttribute(){},focus(){},scrollIntoView(){},getBoundingClientRect:()=>({width:900,height:390}),getContext:()=>context2d,click(){},remove(){},showModal(){this.open=true;},close(){this.open=false;}});return elements.get(id);}
const document={querySelector(selector){if(selector==='#route-canvas'&&!element('#main').innerHTML.includes('id="route-canvas"'))return null;return element(selector);},querySelectorAll:()=>[],addEventListener:(k,fn)=>{events[k]=fn;},body:{classList:classList(),append(){}},createElement:()=>element('created'),title:''};
const location={hash:'#home'};
let now=0;
const sandbox={window:{LAB_DATA:data,scrollTo(){},addEventListener(){},devicePixelRatio:1},document,location,navigator:{},performance:{now:()=>now},requestAnimationFrame:fn=>frames.push(fn),setTimeout:()=>0,clearTimeout(){},URL,Blob,console};
const context=vm.createContext(sandbox);
vm.runInContext(read('app.js'),context,{filename:'app.js'});
const run=code=>vm.runInContext(code,context);
const pages=['home','route/overview','route/method','route/demo','route/docs','skin/overview','skin/method','skin/demo','skin/docs','topic3','documents'];
let localLinks=0;
for(const page of pages){
  location.hash='#'+page;
  run('render()');
  const html=element('#main').innerHTML;
  assert.ok(html.length>100);
  assert.ok(!html.includes('undefined')&&!html.includes('NaN'),`Bad rendered value in ${page}`);
  for(const match of html.matchAll(/(?:src|href|data-image)="(assets\/[^"#]+)"/g)){
    assert.ok(fs.existsSync(path.join(root,match[1])),`Missing ${match[1]} in ${page}`);
    localLinks++;
  }
}
location.hash='#route/demo';run('render()');
for(const scenario of ['nearest_food','home_via_stops','library_via_stops'])for(const algorithm of ['UCS','Astar_straight','Astar_no_waypoints']){
  events.change({target:{id:'scenario-select',value:scenario}});
  events.change({target:{id:'algorithm-select',value:algorithm}});
  assert.ok(element('#main').innerHTML.includes(`${run('fmt(selectedRoute().distance_m,3)')} m`));
}
run('replay()');assert.equal(element('#replay-button').disabled,true);
for(const time of [0,1200,2500]){now=time;const fn=frames.shift();assert.ok(fn);fn(time);}
assert.equal(element('#replay-button').disabled,false);
assert.ok(element('#replay-status').textContent.startsWith('Hoàn tất'));
location.hash='#skin/demo';run('render()');
for(const metric of Object.keys(run('metrics'))){events.change({target:{id:'metric-select',value:metric}});assert.ok(!element('#comparison-chart').innerHTML.includes('NaN'));}
for(const model of data.models){events.change({target:{id:'model-select',value:model.model}});for(const condition of ['before','after'])events.change({target:{id:'condition-select',value:condition}});}
for(let i=0;i<data.samples.length;i++){events.change({target:{id:'sample-select',value:String(i)}});assert.ok(element('#sample-content').innerHTML.includes(data.samples[i].id));}
const targetFor=(selector,dataset)=>({closest:s=>s===selector?{dataset}:null});
events.click({target:targetFor('[data-sort]',{sort:'Accuracy_after_percent'})});
assert.ok(element('#comparison-table').innerHTML.indexOf('MobileNetV4-Conv-Small')<element('#comparison-table').innerHTML.indexOf('ViT-B/16'));
events.click({target:targetFor('#next-sample',{})});assert.equal(element('#sample-select').value,0);
location.hash='#home';run('render()');
events.click({target:targetFor('[data-filter]',{filter:'pending'})});
assert.ok(!element('#main').innerHTML.includes('class="topic-card'));
events.click({target:targetFor('[data-filter]',{filter:'complete'})});
assert.ok(!element('#main').innerHTML.includes('class="pending-card'));
console.log(`PASS: ${pages.length} pages, ${localLinks} local resource references, all route selectors, playback, 9 metrics, 8 model selectors, 9 samples, sorting and filters.`);
