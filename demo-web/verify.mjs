import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';

const root=path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const read=p=>fs.readFileSync(path.join(root,p),'utf8');
const dataContext={window:{}};
const entry=read('index.html');
const scripts=[...entry.matchAll(/<script defer src="([^"]+)"/g)].map(m=>m[1]);
for(const file of scripts.filter(f=>f.endsWith('/data.js')))vm.runInNewContext(read(file),dataContext);
const data={...dataContext.window.ROUTE_DATA,...dataContext.window.SKIN_DATA};
vm.runInNewContext(read('03-logic/web/logic-data.js'),dataContext);
vm.runInNewContext(read('03-logic/web/logic-engine.js'),dataContext);
const logic=dataContext.window.LOGIC_DATA, engine=dataContext.window.LogicEngine;
assert.equal(logic.grading.score,30);
assert.equal(logic.grading.extraScore,6);
assert.equal(logic.grading.tests,35);
for(const p of logic.propositions){
  assert.deepEqual(JSON.parse(JSON.stringify(engine.truthTable(p.ast,p.atoms))),JSON.parse(JSON.stringify(p.truthTable)));
}
for(const row of logic.liar.assignments){
  const facts=new Set();
  for(let i=0;i<4;i++)for(const [offset,predicate] of [[0,'TellTruth'],[4,'CrashedServer']])if(row.values[offset+i])facts.add(`${predicate}(${logic.liar.people[i]})`);
  for(let i=0;i<6;i++)assert.equal(engine.evaluate(logic.liar.formulas[i],facts,logic.liar.people),row.laws[i]);
}
for(const f of logic.folCases)assert.equal(engine.evaluate(logic.firstOrder.find(x=>x.id===f.formula).ast,new Set(f.facts.map(([n,args])=>engine.key(n,args))),f.domain),f.result);
for(const example of [...logic.parserCorpus,...logic.parserExamples])assert.deepEqual(JSON.parse(JSON.stringify(engine.parse(example.sentence).ast)),JSON.parse(JSON.stringify(example.ast)));
for(const sentence of ['', 'Every robot hacks some machine.', '<script>alert(1)</script>.','Every person likes some cat'])assert.throws(()=>engine.parse(sentence));
const originalModels=engine.liarModels(logic.liar);
assert.equal(originalModels.length,1);
assert.deepEqual(JSON.parse(JSON.stringify(originalModels[0].facts)),JSON.parse(JSON.stringify(logic.liar.models[0])));
assert.equal(engine.classify(originalModels,'mark'),'ENTAILMENT');
assert.equal(engine.classify([],'mark'),'INCONSISTENT');
for(const truthCount of [0,1,2,3,4,'any'])for(const culpritCount of [0,1,2,3,4,'any'])for(const enabled of [[true,true,true,true],[false,true,true,true],[false,false,false,false]]){
  const expected=logic.liar.assignments.filter(row=>enabled.every((on,i)=>!on||row.laws[i])&&(truthCount==='any'||row.values.slice(0,4).filter(Boolean).length===truthCount)&&(culpritCount==='any'||row.values.slice(4).filter(Boolean).length===culpritCount));
  assert.equal(engine.liarModels(logic.liar,truthCount,culpritCount,enabled).length,expected.length);
}
console.log('PASS: JavaScript logic matches Python for truth tables, all 256 assignments × 6 laws, 24 FOL cases, 137 parser cases, and 108 altered-premise scenarios.');
assert.equal(data.routes.length,9);
assert.equal(data.models.length,13);
assert.equal(data.benchmark,'benchmark_801010');
assert.equal(new Set(data.models.map(m=>m.model)).size,13);
assert.ok(data.models.every(m=>m['Macro-F1_delta_pp']<0));
const leaders=key=>[...data.models].sort((a,b)=>b[key]-a[key])[0].model;
assert.equal(leaders('Accuracy_before_percent'),'ViT-B/16');
assert.equal(leaders('Macro-F1_before_percent'),'Swin-T');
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
  assert.ok(fs.existsSync(path.join(root,'02-phan-loai-da/web/samples',s.id+'.jpg')));
  for(const condition of ['before','after'])for(const m of data.models){
    const pred=s.predictions[condition][m.model];
    assert.equal(pred.probabilities.length,7);
    assert.ok(pred.probabilities.every(p=>Number.isFinite(p)&&p>=0&&p<=1));
    assert.ok(Math.abs(pred.probabilities.reduce((a,b)=>a+b,0)-1)<.00001);
    assert.equal(pred.label,data.labels[pred.probabilities.indexOf(Math.max(...pred.probabilities))]);
  }
}
console.log('PASS: 9 optimal route records, 26 confusion matrices (990 images each), and 234 saved predictions.');

// Exercise page generation and interaction handlers without needing a browser,
// GPU, network, or new packages. The real visual layout is inspected in Chrome.
const events={},elements=new Map(),frames=[];
const classList=()=>{const set=new Set();return{add:v=>set.add(v),remove:v=>set.delete(v),contains:v=>set.has(v),toggle(v,force){const on=force??!set.has(v);on?set.add(v):set.delete(v);return on;}};};
const context2d={measureText:t=>({width:t.length*6})};
for(const method of ['scale','fillRect','beginPath','moveTo','lineTo','stroke','arc','fill','roundRect'])context2d[method]=(...args)=>{for(const a of args)if(typeof a==='number')assert.ok(Number.isFinite(a),`Canvas ${method} contains non-finite coordinate`);};
context2d.fillText=(text,x,y)=>{assert.ok(Number.isFinite(x)&&Number.isFinite(y));};
function element(id){if(!elements.has(id))elements.set(id,{innerHTML:'',textContent:'',value:'',disabled:false,dataset:{},classList:classList(),setAttribute(){},removeAttribute(){},focus(){},scrollIntoView(){},getBoundingClientRect:()=>({width:900,height:390}),getContext:()=>context2d,click(){},remove(){},showModal(){this.open=true;},close(){this.open=false;}});return elements.get(id);}
const document={querySelector(selector){if(selector==='#route-canvas'&&!element('#main').innerHTML.includes('id="route-canvas"'))return null;return element(selector);},querySelectorAll:()=>[],addEventListener:(k,fn)=>{const previous=events[k];events[k]=event=>{previous?.(event);return fn(event);};},body:{classList:classList(),append(){}},createElement:()=>element('created'),title:''};
const location={hash:'#home'};
let now=0;
const sandbox={window:{LAB_DATA:data,LOGIC_DATA:logic,LogicEngine:engine,scrollTo(){},addEventListener(){},devicePixelRatio:1},document,location,navigator:{},performance:{now:()=>now},requestAnimationFrame:fn=>frames.push(fn),setTimeout:()=>0,clearTimeout(){},URL,Blob,console};
const context=vm.createContext(sandbox);
for(const file of scripts) vm.runInContext(read(file),context,{filename:file});
const run=code=>vm.runInContext(code,context);
const pages=['home','route/overview','route/method','route/demo','route/docs','skin/overview','skin/method','skin/demo','skin/docs','topic3','topic3/method','topic3/demo','topic3/docs','documents'];
let localLinks=0;
for(const page of [...pages,"entry"]){
  location.hash='#'+page;
  run('render()');
  const html=page==='entry'?entry:element('#main').innerHTML;
  assert.ok(html.length>100);
  assert.ok(!html.includes('undefined')&&!html.includes('NaN'),`Bad rendered value in ${page}`);
  for(const match of html.matchAll(/(?:src|href|data-image)="([^"#]+)"/g)){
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
assert.ok(element('#main').innerHTML.includes('826 / 990 ảnh'));
assert.ok(element('#main').innerHTML.includes('&gt;99,99%') && element('#main').innerHTML.includes('99,62%'));
for(const model of data.models){
  events.change({target:{id:'model-select',value:model.model}});
  for(const condition of ['before','after']){
    events.change({target:{id:'condition-select',value:condition}});
    const correct=Math.round(model[`Accuracy_${condition}_percent`]*9.9);
    assert.ok(element('#matrix-content').innerHTML.includes(`${correct} / 990 ảnh`));
    assert.ok(element('#sample-content').innerHTML.includes(run('skinConditions[state.condition]')));
    for(const sample of data.samples){
      events.change({target:{id:'sample-select',value:String(data.samples.indexOf(sample))}});
      const html=element('#sample-content').innerHTML;
      assert.ok(html.includes(sample.id)&&html.includes(model.model)&&!html.includes('undefined')&&!html.includes('NaN'));
    }
  }
}
for(let i=0;i<data.samples.length;i++){events.change({target:{id:'sample-select',value:String(i)}});assert.ok(element('#sample-content').innerHTML.includes(data.samples[i].id));}
const targetFor=(selector,dataset)=>({closest:s=>s===selector?{dataset}:null});
events.click({target:targetFor('[data-sort]',{sort:'Accuracy_before_percent'})});
assert.ok(element('#comparison-table').innerHTML.indexOf('MobileNetV4-Conv-Small')<element('#comparison-table').innerHTML.indexOf('ViT-B/16'));
events.click({target:targetFor('#next-sample',{})});assert.equal(element('#sample-select').value,0);
location.hash='#home';run('render()');
const home=element('#main').innerHTML;
for(const id of ['route','skin','topic3'])for(const section of ['overview','method','demo'])assert.ok(home.includes(`href="#${id}/${section}"`));
for(const result of ['4.864','826/990','70,60%','35/35']) assert.ok(home.includes(result));
location.hash='#topic3/demo';run('render()');
for(const p of logic.propositions)events.change({target:{id:'logic-proposition',value:p.id,dataset:{}}});
events.click({target:targetFor('[data-truth-row]',{truthRow:'3'})});
assert.ok(element('#logic-truth').innerHTML.includes('Sai · FALSE'));
for(const f of logic.firstOrder)events.change({target:{id:'logic-fol',value:f.id,dataset:{}}});
events.change({target:{id:'logic-truth-count',value:'4',dataset:{}}});
assert.ok(element('#logic-liar').innerHTML.includes('Không có mô hình'));
events.click({target:targetFor('#logic-reset',{})});
assert.ok(element('#logic-liar').innerHTML.includes('Nghiệm duy nhất'));
element('#logic-sentence').value='There is some cat that every person likes.';
events.submit({target:{id:'logic-parser-form'},preventDefault(){}});
assert.ok(element('#logic-parser-result').innerHTML.includes('∃y'));
element('#logic-sentence').value='<img src=x onerror=alert(1)>.';
events.submit({target:{id:'logic-parser-form'},preventDefault(){}});
assert.ok(!element('#logic-parser-result').innerHTML.includes('<img'));
events.change({target:{id:'logic-integer',value:'5',dataset:{}}});
assert.ok(element('#logic-integer-content').innerHTML.includes('y = 6'));
events.change({target:{id:'logic-integer',value:'1.5',dataset:{}}});
assert.ok(element('#logic-integer-content').innerHTML.includes('role="alert"'));
events.change({target:{id:'logic-integer',value:'',dataset:{}}});
assert.ok(element('#logic-integer-content').innerHTML.includes('role="alert"'));
console.log(`PASS: ${pages.length} pages, ${localLinks} local resource references, all route selectors, playback, 9 metrics, 13 model selectors, 9 samples, sorting and home links.`);
