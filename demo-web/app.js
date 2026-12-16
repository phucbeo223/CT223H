'use strict';
const D = {...window.ROUTE_DATA, ...window.SKIN_DATA};
const $ = (s, root = document) => root.querySelector(s);
const $$ = (s, root = document) => [...root.querySelectorAll(s)];
const escapeHTML = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const fmt = (n, places = 0) => Number(n).toLocaleString('vi-VN', { minimumFractionDigits: places, maximumFractionDigits: places });
const state = { scenario: 'home_via_stops', algorithm: 'Astar_no_waypoints', metric: 'Accuracy', condition: 'after', model: 'ViT-B/16', sample: 0, sort: 'Accuracy_after_percent', descending: true, mapZoom: 1 };
let currentPage = 'home', currentTab = 'overview', animationToken = 0, replayProgress = 1;
const icons = {
  grid: '<rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/>',
  route: '<circle cx="5" cy="5" r="2"/><circle cx="19" cy="19" r="2"/><path d="M7 5h9a4 4 0 0 1 0 8H8a3 3 0 0 0 0 6h9"/>',
  scan: '<path d="M3 8V5a2 2 0 0 1 2-2h3m8 0h3a2 2 0 0 1 2 2v3M3 16v3a2 2 0 0 0 2 2h3m8 0h3a2 2 0 0 0 2-2v-3M3 12h18"/><circle cx="12" cy="12" r="4"/>',
  folder: '<path d="M3 7V5a2 2 0 0 1 2-2h5l2 3h7a2 2 0 0 1 2 2v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V7Z"/><path d="M3 9h18"/>',
  file: '<path d="M14 3H6a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V9Z"/><path d="M14 3v6h6M8 13h8m-8 4h6"/>',
  play: '<circle cx="12" cy="12" r="9"/><path d="m10 8 6 4-6 4Z"/>',
  arrow: '<path d="M4 12h16m-6-6 6 6-6 6"/>',
  expand: '<path d="M8 3H3v5m13-5h5v5M3 16v5h5m13-5v5h-5"/>',
  check: '<path d="m5 12 4 4L19 6"/>',
  lock: '<rect x="5" y="10" width="14" height="11" rx="2"/><path d="M8 10V6a4 4 0 0 1 8 0v4m-4 5v2"/>',
  code: '<path d="m8 5-6 7 6 7m8-14 6 7-6 7m-3-17-2 20"/>',
  chart: '<path d="M4 3v17h17M8 16v-4m5 4V8m5 8V5"/>',
  clock: '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
  layers: '<path d="m12 3 10 5-10 5L2 8Zm-10 9 10 5 10-5M2 16l10 5 10-5"/>',
  info: '<circle cx="12" cy="12" r="9"/><path d="M12 11v6m0-10v.2"/>',
  book: '<path d="M12 5v16M3 3h5a4 4 0 0 1 4 2 4 4 0 0 1 4-2h5v16h-5a4 4 0 0 0-4 2 4 4 0 0 0-4-2H3Z"/>',
  download: '<path d="M12 3v12m-5-5 5 5 5-5M4 16v5h16v-5"/>',
  external: '<path d="M14 3h7v7m0-7L10 14M10 3H5a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-5"/>',
  menu: '<path d="M4 6h16M4 12h16M4 18h16"/>',
};
function icon(name) { return `<svg class="icon" viewBox="0 0 24 24" aria-hidden="true">${icons[name] || icons.file}</svg>`; }
function hydrateIcons() { $$('[data-icon]').forEach(el => { el.outerHTML = icon(el.dataset.icon); }); }
function code(text) { return `<div class="code-block"><button class="copy-button" data-copy> Sao chép </button><pre>${escapeHTML(text)}</pre></div>`; }
function metricBox(label, value, note) { return `<div class="metric-box"><small>${label}</small><strong>${value}</strong><p>${note}</p></div>`; }
function nextTopic(page) { return `<div class="next-topic"><a href="#${page==='route'?'home':'route'}">← ${page==='route'?'Về tổng quan':'Chủ đề 01 · Tìm đường tối ưu'}</a><a href="#${page==='route'?'skin':'topic3'}">${page==='route'?'Chủ đề 02 · Phân loại tổn thương da':'Chủ đề 03 · Từ ngôn ngữ đến logic'} ${icon('arrow')}</a></div>`; }
function optionList(obj, value) { return Object.entries(obj).map(([k,t])=>`<option value="${escapeHTML(k)}" ${value===k?'selected':''}>${escapeHTML(t)}</option>`).join(''); }
function figure(file, title) { return `<button class="figure-button" data-image="${projects[currentPage].folder}/figures/${file}" data-caption="${escapeHTML(title)}"><img src="${projects[currentPage].folder}/figures/${file}" alt="${escapeHTML(title)}" loading="lazy"><span>${title}${icon('expand')}</span></button>`; }


const projects = {route:routeProject, skin:skinProject, topic3:logicProject};
const names = {home:'Tổng quan', documents:'Tài liệu', ...Object.fromEntries(Object.values(projects).map(p=>[p.id,p.title]))};
const tabNames = [['overview','Tổng quan'],['method','Cách làm'],['demo','Demo & kết quả'],['docs','Tài liệu']];

function homePage() {
  return `<h1>Báo cáo bài tập</h1>
    <div class="report">
      <div class="report-head"><span>Chủ đề và mục tiêu</span><span>Kết quả chính</span></div>
      ${Object.values(projects).map(p=>`
        <article class="report-row">
          <div class="project">
            <span class="number">${p.number}</span>
            <div><h2><a href="#${p.id}/overview">${p.title}</a></h2>
            <p>${p.objective}</p>
            <div class="links"><a href="#${p.id}/overview">Nội dung</a><a href="#${p.id}/method">Cách làm</a></div></div>
          </div>
          <div class="result"><strong>${p.result}</strong><p>${p.detail}</p></div>
          <a class="button demo-link" href="#${p.id}/demo" aria-label="Xem demo bài ${p.number}">Xem demo ${icon('arrow')}</a>
        </article>`).join('')}
    </div>`;
}

function topicHeader(page,tab) {
  const p=projects[page];
  return `<a class="back" href="#home">← Tất cả bài tập</a>
    <h1>${p.number}. ${p.title}</h1>
    <nav class="tabs" aria-label="Nội dung bài tập">
      ${tabNames.map(([id,label])=>`<a href="#${page}/${id}" ${tab===id?'aria-current="page"':''}>${label}</a>`).join('')}
    </nav>
    ${tab==='overview'?`<dl class="summary">
      <dt>Mục tiêu</dt><dd>${p.objective}</dd>
      <dt>Cách làm</dt><dd>${p.method}</dd>
      <dt>Kết quả</dt><dd><strong>${p.result}.</strong> ${p.detail}</dd>
    </dl>`:''}`;
}

function documentsPage() {
  return `<h1>Tài liệu và mã nguồn</h1>
    ${Object.values(projects).map(p=>`<details class="doc-group" open>
      <summary>${p.number}. ${p.title}</summary>${documentRows(p.id)}
    </details>`).join('')}`;
}

function documentRows(topic) { return projects[topic].docs.map(([file,title,description])=>`<a class="document-row" href="${projects[topic].folder}/docs/${file}" target="_blank" rel="noopener"><span class="document-icon">${icon(file.endsWith('.py')?'code':file.endsWith('.csv')?'chart':'file')}</span><span class="document-info"><strong>${title}</strong><small>${description} · ${file}</small></span>${icon('external')}</a>`).join(''); }
function topicDocs(topic) {
  return `<div class="docs-grid"><section class="panel"><span class="eyebrow">TÀI LIỆU GỐC</span><h2>${topic==='route'?'Route Planning':'SkinCancerViT'}</h2>${documentRows(topic)}</section><div><section class="panel"><span class="eyebrow">CÁCH SỬ DỤNG</span><h3>Minh chứng cho phần trình bày</h3><p>Các liên kết mở file gốc đã sao chép vào gói web. Bạn có thể xem hoặc tải về để đối chiếu với số liệu hiển thị.</p><div class="highlight-box">${topic==='route'?'Cần trình bày cách giải? Mở lời giải đầy đủ và submission.py. Cần giải thích thời gian? Dùng comparison.csv cùng environment.json.':'Cần giải thích bộ chia và công thức huấn luyện? Mở hướng dẫn. Cần chứng minh so sánh cùng test? Mở verification và hai file provenance.'}</div><p class="table-note">Một số tài liệu giữ đường dẫn D:\\SkinCancerViT của máy tạo kết quả. Đây là thông tin nguồn trong bài gốc; tài nguyên hiển thị trên web đều dùng đường dẫn tương đối.</p></section><section class="panel"><h3>${topic==='route'?'Nguồn và phạm vi kiểm chứng':'Lưu ý khi đọc kết quả'}</h3><p>${topic==='route'?'Mã khung, UCS, dữ liệu bản đồ và grader có nguồn Stanford CS221. Log lưu 15,5/15,5 điểm công khai và 6 kiểm thử bổ sung; đây không phải điểm toàn bài hoặc kết quả chấm ẩn chính thức.':'Bảng trên web dùng bộ benchmark_8models_before_after. Không sử dụng tỷ lệ 97,35% trong README nguồn làm kết quả của các lượt thực nghiệm hiện tại. Cùng test không có nghĩa là mọi lượt train có điều kiện giống nhau.'}</p></section></div></div>${nextTopic(topic)}`;
}
function render(keepScroll=false) {
  animationToken++; replayProgress=1;
  const [page='home', tab='overview'] = (location.hash.slice(1)||'home').split('/');

  currentPage=page;currentTab=tabNames.some(t=>t[0]===tab)?tab:'overview';

  let content;
  if(page==='home') content=homePage();
  else if(page==='route') content=topicHeader(page,currentTab)+({overview:routeOverview,method:routeMethod,demo:routeDemo,docs:()=>topicDocs('route')}[currentTab])();
  else if(page==='skin') content=topicHeader(page,currentTab)+({overview:skinOverview,method:skinMethod,demo:skinDemo,docs:()=>topicDocs('skin')}[currentTab])();
  else if(page==='topic3') content=topicHeader(page,currentTab)+({overview:logicOverview,method:logicMethod,demo:logicDemo,docs:logicDocs}[currentTab])();
  else if(page==='documents') content=documentsPage();
  else content='<section class="error-page"><h1>Chưa tìm thấy trang.</h1><a class="button primary" href="#home">Quay lại tổng quan</a></section>';
  $('#main').innerHTML=content;

  document.title=`${names[page]||'Báo cáo'} — CT223H`;
  $$('[data-nav]').forEach(el=>{const active=el.dataset.nav===page;el.classList.toggle('active',active);if(active)el.setAttribute('aria-current','page');else el.removeAttribute('aria-current');});
  if(!keepScroll)window.scrollTo({top:0,behavior:'instant'});

  if($('#route-canvas'))drawMap();
  updatePresentationLabel();
}

let toastTimeout;
function toast(message){$('#toast').textContent=message;$('#toast').classList.add('visible');clearTimeout(toastTimeout);toastTimeout=setTimeout(()=>$('#toast').classList.remove('visible'),3000);}

const presentationSteps=['home','route/overview','route/method','route/demo','skin/overview','skin/method','skin/demo','topic3/overview','topic3/method','topic3/demo'];
function updatePresentationLabel(){const label=$('#presentation-label');if(label){const i=presentationSteps.indexOf(Object.hasOwn(projects,currentPage)?`${currentPage}/${currentTab}`:currentPage);label.textContent=i<0?'Tài liệu tham khảo':`${i+1} / ${presentationSteps.length} · ${names[currentPage]}`;}}
function togglePresentation(force){const active=force===undefined?!document.body.classList.contains('presentation'):force;document.body.classList.toggle('presentation',active);$('#present-button').innerHTML=icon('expand')+`<span>${active?'Thoát trình chiếu':'Trình chiếu'}</span>`;if(active&&!$('.presentation-controls')){const bar=document.createElement('div');bar.className='presentation-controls';bar.innerHTML='<button data-slide="-1" aria-label="Phần trước">←</button><span id="presentation-label"></span><button data-slide="1" aria-label="Phần tiếp theo">→</button><button class="exit-present" data-exit-present>Thoát · Esc</button>';document.body.append(bar);}else if(!active)$('.presentation-controls')?.remove();updatePresentationLabel();requestAnimationFrame(()=>drawMap());}
function slide(direction){const here=presentationSteps.indexOf(Object.hasOwn(projects,currentPage)?`${currentPage}/${currentTab}`:currentPage);const next=Math.max(0,Math.min(presentationSteps.length-1,here+direction));location.hash=presentationSteps[next];}

document.addEventListener('click',async event=>{
  const target=event.target;
  if(target.closest('.skip-link')){event.preventDefault();$('#main').focus();$('#main').scrollIntoView();return;}
  const close=target.closest('[data-close]');if(close)$('#'+close.dataset.close)?.close();

  const image=target.closest('[data-image]');if(image){$('#expanded-image').src=image.dataset.image;$('#expanded-image').alt=image.dataset.caption;$('#expanded-caption').textContent=image.dataset.caption;$('#image-dialog').showModal();return;}
  const copy=target.closest('[data-copy]');if(copy){const text=$('pre',copy.parentElement).textContent;try{if(navigator.clipboard&&window.isSecureContext)await navigator.clipboard.writeText(text);else{const area=document.createElement('textarea');area.value=text;document.body.append(area);area.select();if(!document.execCommand('copy'))throw new Error('Copy unavailable');area.remove();}toast('Đã sao chép lệnh.');}catch{toast('Hãy chọn và sao chép lệnh trực tiếp trong khung.');}return;}
  const sort=target.closest('[data-sort]');if(sort){state.descending=state.sort===sort.dataset.sort?!state.descending:true;state.sort=sort.dataset.sort;$('#comparison-table').innerHTML=comparisonTable();return;}
  if(target.closest('#guide-button'))$('#guide-dialog').showModal();

  if(target.closest('#present-button'))togglePresentation();
  if(target.closest('#replay-button'))replay();
  if(target.closest('#download-route'))downloadRoute();
  if(target.closest('#next-sample')){state.sample=(state.sample+1)%D.samples.length;$('#sample-select').value=state.sample;$('#sample-content').innerHTML=sampleMarkup();}
  const move=target.closest('[data-slide]');if(move)slide(Number(move.dataset.slide));
  if(target.closest('[data-exit-present]'))togglePresentation(false);
});
document.addEventListener('change',event=>{
  const {id,value}=event.target;
  if(id==='scenario-select'||id==='algorithm-select'){state[id==='scenario-select'?'scenario':'algorithm']=value;render(true);$('#'+id).focus({preventScroll:true});}
  if(id==='metric-select'){state.metric=value;$('#comparison-chart').innerHTML=comparisonChart();}
  if(id==='model-select'){state.model=value;$('#matrix-content').innerHTML=matrixMarkup();$('#sample-content').innerHTML=sampleMarkup();$('#comparison-table').innerHTML=comparisonTable();}
  if(id==='condition-select'){state.condition=value;$('#matrix-content').innerHTML=matrixMarkup();}
  if(id==='sample-select'){state.sample=Number(value);$('#sample-content').innerHTML=sampleMarkup();}
});
document.addEventListener('keydown',event=>{
  if(event.key==='Escape'){togglePresentation(false);}
  if(document.body.classList.contains('presentation')&&!event.target.matches('select,input,textarea,button')&&!$$('dialog[open]').length){if(event.key==='ArrowRight'){event.preventDefault();slide(1);}if(event.key==='ArrowLeft'){event.preventDefault();slide(-1);}}
});
$$('dialog').forEach(dialog=>dialog.addEventListener('click',event=>{if(event.target===dialog){const r=dialog.getBoundingClientRect();if(event.clientX<r.left||event.clientX>r.right||event.clientY<r.top||event.clientY>r.bottom)dialog.close();}}));
window.addEventListener('hashchange',()=>{render();$('#main').focus({preventScroll:true});});
let resizeTimer;window.addEventListener('resize',()=>{clearTimeout(resizeTimer);resizeTimer=setTimeout(()=>drawMap(),100);});
hydrateIcons();
render();
