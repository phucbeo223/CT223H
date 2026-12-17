'use strict';
const skinConditions = {before:'0% · Học toàn bộ', after:'80% · Đóng băng một phần backbone'};
const skinProject = {
  id: 'skin', folder: '02-phan-loai-da/web', number: '02',
  title: 'Phân loại tổn thương da',
  objective: 'Phân loại ảnh HAM10000 thành 7 nhóm. So sánh 13 mô hình trên cùng 990 ảnh kiểm thử.',
  method: 'Mỗi mô hình chạy hai lần với cùng bộ chia 80/10/10. Một lần học toàn bộ, một lần đóng băng 80% tham số của phần trích xuất đặc trưng.',
  result: 'ViT-B/16 đạt độ chính xác 83,43%',
  detail: 'ViT-B/16 phân loại đúng 826/990 ảnh. Swin-T dẫn đầu về Macro-F1 với 70,60%. Cả hai đều ở mức đóng băng 0%.',
  docs: [
    ['skin-comparison.csv','So sánh 13 mô hình','9 chỉ số, chênh lệch và epoch được chọn'],
    ['skin-summary.csv','Bảng kết quả gốc · 26 lượt','Xuất trực tiếp từ benchmark_801010'],
    ['skin-history.csv','Lịch sử từng epoch','Loss, Accuracy và Macro-F1 xác thực'],
    ['skin-training.md','Cách huấn luyện','Bộ chia, tham số và cách đóng băng backbone'],
    ['skin-benchmark.md','Cách đọc kết quả','So sánh ViT-B/16 và Swin-T trên tập kiểm thử'],
    ['skin-verification.json','Đối chiếu 25.740 dự đoán','ID ảnh, nhãn thật và các chỉ số tính lại'],
    ['skin-before-provenance.json','Nguồn kết quả · 0%','Mô hình, chỉ số và mã kiểm tra tệp'],
    ['skin-after-provenance.json','Nguồn kết quả · 80%','Đối chiếu tham số đóng băng và kết quả từng lượt'],
  ],
};

function selectedSkinModel() {
  return D.models.find(m=>m.model===state.model);
}

function classResult(rows,label) {
  const row=rows.find(r=>r.true_class===label);
  const total=D.labels.reduce((sum,l)=>sum+row[l],0);
  return {total, tp:row[label], fp:rows.reduce((sum,r)=>sum+r[label],0)-row[label]};
}

function skinOverview() {
  const counts=D.dataset.splits.train.classes;
  return `<div class="metric-row">
    ${metricBox('HOÀN TẤT LÚC '+D.completedAt,'26/26 lượt','13 mô hình × 2 cấu hình')}
    ${metricBox('ACCURACY CAO NHẤT','83,43%','ViT-B/16 · 0% đóng băng')}
    ${metricBox('MACRO-F1 CAO NHẤT','70,60%','Swin-T · 0% đóng băng')}
  </div>
  <section class="panel">
    <h2>Vì sao hai mô hình khác nhau dẫn đầu?</h2>
    <p>Accuracy tính mỗi ảnh một lần. Macro-F1 cho mỗi lớp trọng số ngang nhau, dù lớp nv có 669 ảnh kiểm thử còn df chỉ có 14 ảnh.</p>
    <div class="table-wrap"><table>
      <thead><tr><th>Không đóng băng</th><th>ViT-B/16</th><th>Swin-T</th></tr></thead>
      <tbody>${[
        ['Macro-F1 trên tập xác thực','72,80%','71,26%'],
        ['Accuracy trên tập kiểm thử','83,43%','82,12%'],
        ['Macro-F1 trên tập kiểm thử','68,96%','70,60%'],
        ['Tổng số ảnh đúng','826/990','813/990'],
        ['Nhận đúng lớp mel','58/102','80/102'],
        ['Ảnh lớp khác bị gán nhầm thành mel','41','94']
      ].map(row=>`<tr>${row.map(v=>`<td>${v}</td>`).join('')}</tr>`).join('')}</tbody>
    </table></div>
    <p>ViT-B/16 dự đoán đúng nhiều hơn 13 ảnh trên toàn bộ tập kiểm thử. Riêng lớp mel, Swin-T nhận đúng thêm 22 ảnh nhưng cũng gán nhầm thêm 53 ảnh khác vào lớp này.</p>
    <a href="#skin/demo" class="button primary">So sánh 13 mô hình ${icon('arrow')}</a>
  </section>
  <div class="content-grid mt">
    <section class="panel"><h2>Chia dữ liệu theo tổn thương</h2>
      <p>10.015 ảnh của 7.470 tổn thương, chia theo mã tổn thương để các ảnh cùng một tổn thương luôn ở cùng tập.</p>
      <div class="dataset-split" aria-hidden="true"><span></span><span></span><span></span></div>
      <div class="split-legend"><span><i style="background:#335c48"></i>Học 8.020</span><span><i style="background:#a7b58e"></i>Xác thực 1.005</span><span><i style="background:#c9bea5"></i>Kiểm thử 990</span></div>
      <p class="table-note mt">Số ảnh huấn luyện theo lớp</p>
      <div class="class-distribution">${D.labels.map(label=>`<div class="class-column"><div style="height:${Math.max(5,counts[label]/5368*78)}%"><span>${fmt(counts[label])}</span></div><small>${label}</small></div>`).join('')}</div>
    </section>
    <section class="panel"><h2>Ảnh hưởng của việc đóng băng</h2>
      <p>Trong cả 13 cặp, Macro-F1 kiểm thử cao hơn ở mức 0%. Riêng YOLOv8n-cls tăng Accuracy từ 74,44% lên 75,66% khi đóng băng 80%, trong khi Macro-F1 giảm nhẹ.</p>
      <p>Đây là kết quả của một bộ chia với seed 42. Cần chạy thêm nhiều seed để đánh giá độ ổn định.</p>
      <a class="compact-link" href="#skin/method">Xem cách huấn luyện ${icon('arrow')}</a>
    </section>
  </div>${nextTopic('skin')}`;
}

function skinMethod() {
  return `<div class="content-grid">
    <section class="panel">
      <div class="method-step"><span class="step-num">01</span><div>
        <h3>Chuẩn bị ảnh HAM10000</h3>
        <p>Giữ nguyên các tập học, xác thực và kiểm thử theo tỷ lệ gần 80/10/10. Đối chiếu ID ảnh, mã tổn thương và mã SHA-256 để phát hiện trùng lặp giữa các tập.</p>
        <p>Chuyển ảnh RGB về 224 × 224. Khi huấn luyện, lật ảnh ngang hoặc dọc, xoay tối đa 15°, phóng tối đa 10%, thay đổi độ sáng và độ tương phản. Tập xác thực và kiểm thử không dùng các biến đổi ngẫu nhiên.</p>
      </div></div>
      <div class="method-step"><span class="step-num">02</span><div>
        <h3>Huấn luyện hai cấu hình cho từng mô hình</h3>
        <p><b>0%</b> cho phép cập nhật toàn bộ trọng số. <b>80%</b> cố định 80% tham số đầu của backbone. Đầu phân loại 7 lớp vẫn được học ở cả hai cấu hình.</p>
        <p>Khi mốc 80% nằm giữa một tensor, chương trình chặn gradient của phần cần giữ và khôi phục phần đó sau mỗi bước AdamW. Cả 13 lần kiểm tra mã băm trước và sau huấn luyện đều khớp.</p>
        <p>Ví dụ ViT-B/16 giữ cố định 68.638.925 trên 85.798.656 tham số backbone. 80% ở đây là tỷ lệ tham số, khác với tỷ lệ dữ liệu huấn luyện.</p>
      </div></div>
      <div class="method-step"><span class="step-num">03</span><div>
        <h3>Chọn phiên bản mô hình</h3>
        <p>Lưu epoch có Macro-F1 xác thực cao nhất. Nếu bằng điểm, giữ epoch sớm hơn. Sau ít nhất 10 epoch, có thể dừng sớm khi 5 epoch liên tiếp không cải thiện đủ 0,002.</p>
        <p>Chỉ đánh giá phiên bản được chọn trên 990 ảnh kiểm thử. Dùng cùng ID và nhãn cho 26 lượt để đối chiếu kết quả.</p>
      </div></div>
    </section>
    <div>
      <section class="panel"><h3>Cấu hình huấn luyện</h3>
        <ul class="readable-list"><li>Seed 42, tối đa 30 epoch, GPU RTX 4050 Laptop.</li>
          <li>AdamW, giảm tốc độ học theo cosine. Tốc độ ban đầu của backbone là 10⁻⁵, đầu phân loại là 10⁻⁴.</li>
          <li>Batch 2, 4 hoặc 16 ảnh. Tích lũy gradient để đạt 16 ảnh mỗi lần cập nhật đầy đủ.</li>
          <li>Cross-entropy có trọng số theo nghịch đảo tần suất lớp trong tập học.</li>
        </ul><p class="table-note">Nguồn trên máy gốc</p>
        <div class="formula">scripts/prepare_original_801010.py<br>scripts/run_801010.py<br>skincancer_vit/benchmark_801010.py<br>results/benchmark_801010/summary.csv</div>
        <a href="#skin/docs" class="compact-link">Xem dữ liệu đối chiếu ${icon('arrow')}</a>
      </section>
      <section class="panel"><h3>Ý nghĩa 7 nhãn</h3><ul class="clean-list">
        ${[['akiec','Actinic keratoses / intraepithelial carcinoma'],['bcc','Basal cell carcinoma'],['bkl','Benign keratosis-like lesions'],['df','Dermatofibroma'],['mel','Melanoma'],['nv','Melanocytic nevi'],['vasc','Vascular lesions']].map(([k,t])=>`<li><strong style="width:44px;flex:none">${k}</strong><span>${t}</span></li>`).join('')}
      </ul><p class="table-note">Ví dụ học tập trên ảnh có nhãn sẵn, không dùng để chẩn đoán.</p></section>
    </div>
  </div>${nextTopic('skin')}`;
}

const metrics = { 'Accuracy':'Accuracy', 'Macro-F1':'Macro-F1', 'Precision (macro)':'Precision (macro)', 'Recall (macro)':'Recall (macro)', 'ROC-AUC (macro)':'ROC-AUC (macro)', 'PR-AUC (macro)':'PR-AUC (macro)', 'F1 (weighted)':'F1 (weighted)', 'Specificity (macro)':'Specificity (macro)', 'AP (macro)':'AP (macro)' };
function modelOptions() { return D.models.map(m=>`<option ${m.model===state.model?'selected':''}>${escapeHTML(m.model)}</option>`).join(''); }

function comparisonChart() {
  const leaders=['before','after'].map(c=>{
    const key=state.metric+'_'+c+'_percent';
    const top=[...D.models].sort((a,b)=>b[key]-a[key])[0];
    return `<span><i></i>${c==='before'?'0%':'80%'} · Dẫn đầu: <b>${top.model} (${fmt(top[key],2)}%)</b></span>`;
  });
  return `<div class="chart-legend">${leaders.join('')}</div>
    <div class="chart" role="img" aria-label="So sánh ${state.metric} khi đóng băng 0% và 80% backbone">
      ${D.models.map(m=>`<div class="chart-row"><span class="chart-name">${m.model}</span><div class="paired-bars">
        ${['before','after'].map(c=>{
          const value=m[`${state.metric}_${c}_percent`];
          return `<div class="bar-line"><div class="bar-fill ${c}" style="width:${value}%"><span class="bar-value">${fmt(value,2)}</span></div></div>`;
        }).join('')}</div></div>`).join('')}
    </div>`;
}

function comparisonTable() {
  const values=[...D.models].sort((a,b)=>(a[state.sort]-b[state.sort])*(state.descending?-1:1));
  const columns=[['Accuracy_before_percent','Acc. 0%'],['Accuracy_after_percent','Acc. 80%'],
    ['Macro-F1_before_percent','F1 0%'],['Macro-F1_after_percent','F1 80%'],
    ['Accuracy_delta_pp','Δ Acc.'],['Macro-F1_delta_pp','Δ F1']];
  return `<div class="table-wrap"><table id="models-table">
    <thead><tr><th>Mô hình</th>${columns.map(([k,t])=>`<th><button class="sort-button" data-sort="${k}" aria-label="Sắp xếp theo ${t}">${t}${state.sort===k?(state.descending?' ↓':' ↑'):''}</button></th>`).join('')}</tr></thead>
    <tbody>${values.map(m=>`<tr class="${m.model===state.model?'selected':''}"><td>${m.model}</td>
      ${columns.map(([key])=>{
        const value=m[key];
        if(key.endsWith('_pp'))return `<td class="${value>0?'delta-up':'delta-down'}">${value>0?'+':''}${fmt(value,2)}</td>`;
        const score=fmt(value,2)+'%';
        return `<td>${value===Math.max(...D.models.map(row=>row[key]))?`<b>${score}</b>`:score}</td>`;
      }).join('')}</tr>`).join('')}</tbody></table></div>`;
}
function matrixMarkup() {
  const rows=D.matrices[state.condition][state.model], total=rows.reduce((sum,r)=>sum+D.labels.reduce((a,l)=>a+Number(r[l]),0),0), correct=rows.reduce((sum,r)=>sum+Number(r[r.true_class]),0);
  const m=selectedSkinModel(), c=state.condition, mel=classResult(rows,"mel");
  return `<div class="matrix-layout"><div><table class="matrix-table" aria-label="Ma trận nhầm lẫn ${state.model} ${skinConditions[state.condition]}"><thead><tr><th class="axis-label">Thật ↓<br>Dự đoán →</th>${D.labels.map(l=>`<th scope="col">${l}</th>`).join('')}</tr></thead><tbody>${rows.map(r=>{const sum=D.labels.reduce((s,l)=>s+Number(r[l]),0);return `<tr><th scope="row">${r.true_class}</th>${D.labels.map(l=>{const v=Number(r[l]),alpha=v/sum;return `<td style="background:rgba(24,78,145,${.04+alpha*.84});color:${alpha>.5?'#fff':'#172c43'}" title="Thật ${r.true_class}, dự đoán ${l}: ${v} ảnh (${fmt(alpha*100,1)}% hàng)">${v}</td>`;}).join('')}</tr>`;}).join('')}</tbody></table><p class="matrix-caption">Hàng: nhãn thật · Cột: nhãn dự đoán · Màu chuẩn hóa theo hàng</p></div><div class="matrix-explainer"><span class="eyebrow">${skinConditions[state.condition]}</span><h3>${state.model}</h3><p><strong>${fmt(correct)} / ${fmt(total)} ảnh</strong> được phân loại đúng (${fmt(correct/total*100,2)}%).</p><p>Chọn epoch <strong>${m["best_epoch_"+c]}/${m["completed_epochs_"+c]}</strong> theo Macro-F1 xác thực (${fmt(m["validation_macro_f1_"+c]*100,2)}%). Macro-F1 kiểm thử đạt <strong>${fmt(m["Macro-F1_"+c+"_percent"],2)}%</strong>.</p><p>Ô trên đường chéo là dự đoán đúng; các ô còn lại cho biết mô hình nhầm lớp nào với lớp nào. Di chuột vào ô để xem số ảnh và tỷ lệ dự đoán theo hàng.</p><div class="highlight-box">Với lớp <b>mel</b>, mô hình nhận đúng <b>${mel.tp}/${mel.total}</b> ảnh (recall ${fmt(100*mel.tp/mel.total,2)}%) và gán nhầm ${mel.fp} ảnh lớp khác thành mel.</div><p class="table-note">Đã kiểm tra từng ô bằng cách đếm lại dự đoán trên 990 ảnh.</p></div></div>`;
}

function scoreLabel(p) {
  return p > .9999 && p < 1 ? '>99,99%' : (p < .0001 && p > 0 ? '<0,01%' : fmt(p*100,2)+'%');
}

function sampleMarkup() {
  const sample=D.samples[state.sample];
  const p=sample.predictions[state.condition][state.model];
  const max=Math.max(...p.probabilities);
  return `<div class="sample-layout"><div>
    <img class="sample-image" src="02-phan-loai-da/web/samples/${sample.id}.jpg" alt="Ảnh kiểm thử HAM10000 ${sample.id}, nhãn ${sample.label}">
    <div class="sample-caption"><span>${sample.id}</span><span>Nhãn thật: <b>${sample.label}</b></span></div>
  </div><div>
    <h3>${state.model} · Nhãn thật ${sample.label}</h3>
    <div class="table-wrap"><table><thead><tr><th>Đóng băng</th><th>Dự đoán</th><th>Xác suất</th><th>Đối chiếu</th></tr></thead>
    <tbody>${['before','after'].map(c=>{
      const pred=sample.predictions[c][state.model];
      const right=pred.label===sample.label;
      return `<tr class="${c===state.condition?'selected':''}"><td>${c==='before'?'0%':'80%'}</td><td>${pred.label}</td><td>${escapeHTML(scoreLabel(Math.max(...pred.probabilities)))}</td><td class="${right?'delta-up':'delta-down'}">${right?'Đúng':'Sai'}</td></tr>`;
    }).join('')}</tbody></table></div>
    <p class="section-subtitle">Xác suất từng lớp · ${skinConditions[state.condition]}</p>
    ${D.labels.map((l,i)=>`<div class="prob-row ${p.probabilities[i]===max?'top':''}"><span>${l}</span><div class="prob-track"><div style="width:${p.probabilities[i]*100}%"></div></div><span>${escapeHTML(scoreLabel(p.probabilities[i]))}</span></div>`).join('')}
  </div></div>`;
}

function skinDemo() {
  const plots=[['learning_curves','Macro-F1 theo epoch'],['roc_curves','Đường ROC'],['precision_recall_curves','Precision và Recall'],['per_class_metrics','F1 từng lớp'],['confusion_matrices','Ma trận nhầm lẫn']];
  return `<section class="panel">
    <div class="panel-heading"><div><h2>So sánh 13 mô hình</h2><p>Đóng băng 0% và 80% tham số backbone · 990 ảnh kiểm thử</p></div>
      <a class="button subtle" href="02-phan-loai-da/web/docs/skin-comparison.csv" download>${icon('download')}Tải CSV</a></div>
    <p class="table-note">Hoàn tất ${D.completedAt} · 26 lượt. Bấm tên cột để sắp xếp. F1 là Macro-F1. Δ tính bằng điểm phần trăm ở mức 80% trừ mức 0%.</p>
    <div id="comparison-table">${comparisonTable()}</div>
    <p><b>13/13 mô hình có Macro-F1 cao hơn khi học toàn bộ.</b> ViT-B/16 dẫn đầu về Accuracy, còn Swin-T dẫn đầu về Macro-F1 ở cấu hình 0%.</p>
    <details><summary>Biểu đồ so sánh 9 chỉ số</summary>
      <div class="controls"><div class="control" style="max-width:320px"><label for="metric-select">CHỈ SỐ (%)</label>
        <select id="metric-select">${optionList(metrics,state.metric)}</select></div></div>
      <div id="comparison-chart">${comparisonChart()}</div>
    </details>
  </section>
  <section class="panel mt">
    <h2>Kiểm tra dự đoán theo từng mô hình</h2>
    <div class="controls"><div class="control"><label for="model-select">MÔ HÌNH</label><select id="model-select">${modelOptions()}</select></div>
      <div class="control"><label for="condition-select">TỶ LỆ ĐÓNG BĂNG</label><select id="condition-select">${optionList(skinConditions,state.condition)}</select></div>
    </div>
    <div class="controls"><div class="control"><label for="sample-select">ẢNH KIỂM THỬ</label><select id="sample-select">
      ${D.samples.map((s,i)=>`<option value="${i}" ${state.sample===i?'selected':''}>${s.id} · Nhãn ${s.label}${i===0?' · Ví dụ ViT-B/16 dự đoán sai':''}</option>`).join('')}</select></div>
      <button class="button subtle" id="next-sample">Mẫu tiếp theo ${icon('arrow')}</button></div>
    <div id="sample-content">${sampleMarkup()}</div>
    <p class="table-note mt">Chín ảnh minh họa dùng dự đoán đã lưu. Một mô hình có thể dự đoán sai dù gán xác suất rất cao. Kết quả này chỉ phục vụ bài tập phân loại.</p>
    <h2 class="mt">Ma trận nhầm lẫn</h2><div id="matrix-content">${matrixMarkup()}</div>
  </section>
  <section class="panel mt"><h2>Biểu đồ thực nghiệm</h2>
    <div class="figure-grid">${figure('comparison.png','9 chỉ số · 13 mô hình')}
      ${plots.map(([key,title])=>figure('before_'+key+'.png',title+' · 0%')+figure('after_'+key+'.png',title+' · 80%')).join('')}
    </div>
  </section>${nextTopic('skin')}`;
}
