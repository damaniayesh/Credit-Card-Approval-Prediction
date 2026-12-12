const $=id=>document.getElementById(id), pct=n=>n==null?'—':(n*100).toFixed(1)+'%', num=n=>Number(n).toLocaleString('en-US'), dec=n=>Number(n).toFixed(3);
const names={AMT_INCOME_TOTAL:'Annual income (dataset units)',YEARS_EMPLOYED:'Employment years',CNT_CHILDREN:'Children',CNT_FAM_MEMBERS:'Family members',FLAG_OWN_CAR:'Owns car',FLAG_OWN_REALTY:'Owns property',NAME_INCOME_TYPE:'Income type',NAME_EDUCATION_TYPE:'Education',NAME_FAMILY_STATUS:'Family status',NAME_HOUSING_TYPE:'Housing',OCCUPATION_TYPE:'Occupation'};
const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const card=(label,v)=>'<div class="metric"><span>'+esc(label)+'</span><b>'+esc(v)+'</b></div>';
function table(head,rows){return '<div class="tablewrap"><table><thead><tr>'+head.map(h=>'<th>'+esc(h)+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr'+(r.win?' class="win"':'')+'>'+r.cells.map(c=>'<td>'+esc(c)+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>'}
function chart(id,points,x,y,diagonal){const X=v=>42+310*v,Y=v=>226-190*v;let grid='';for(let i=0;i<=4;i++){let v=i/4;grid+='<path d="M42 '+Y(v)+'H352 M'+X(v)+' 36V226" stroke="#dfe3d9"/><text x="'+X(v)+'" y="244" text-anchor="middle">'+v.toFixed(2)+'</text><text x="33" y="'+(Y(v)+4)+'" text-anchor="end">'+v.toFixed(2)+'</text>'}const d=points.map((p,i)=>(i?'L':'M')+X(p[0])+' '+Y(p[1])).join(' ');$(id).innerHTML='<svg viewBox="0 0 390 270" role="img" aria-label="'+esc(y+' versus '+x)+'"><g font-size="10" fill="#68766a">'+grid+'<text x="197" y="263" text-anchor="middle">'+esc(x)+'</text><text x="15" y="17">'+esc(y)+'</text></g>'+(diagonal?'<path d="M42 226L352 36" stroke="#aab9ae" stroke-dasharray="5 5"/>':'')+'<path d="'+d+'" fill="none" stroke="#235d50" stroke-width="2.6"/></svg>'}
function drivers(id,list,key,format){let max=Math.max(.000001,...list.map(d=>Math.abs(d[key])));$(id).innerHTML=list.map(d=>'<div class="driver"><span>'+esc(names[d.feature]||d.feature)+'</span><div class="bar '+(d[key]<0?'neg':'')+'"><i style="width:'+Math.abs(d[key])/max*100+'%"></i></div><b>'+esc(format(d[key]))+'</b></div>').join('')}
function show(page){if(!document.getElementById(page)?.classList.contains('page'))page='overview';document.querySelectorAll('.page').forEach(x=>x.hidden=x.id!==page);document.querySelectorAll('nav button').forEach(b=>{const a=b.dataset.page===page;b.classList.toggle('active',a);if(a)b.setAttribute('aria-current','page');else b.removeAttribute('aria-current')});location.hash=page;window.scrollTo(0,0)}
document.querySelectorAll('[data-page],[data-go]').forEach(b=>b.onclick=()=>show(b.dataset.page||b.dataset.go));window.addEventListener('hashchange',()=>show(location.hash.slice(1)));
let report;
async function init(){try{const r=await fetch('/api/report');if(!r.ok)throw Error('Evaluation unavailable');report=await r.json();const d=report.dataset,t=report.test;$('champion').textContent=report.champion+' · CV selected';$('metrics').innerHTML=card('Average precision',dec(t.average_precision))+card('ROC-AUC',dec(t.roc_auc))+card('High-risk recall',pct(t.recall))+card('F1-score',dec(t.f1));
$('comparison').innerHTML=table(['Model','CV AP','Test AP','Test AUC'],report.comparison.map(m=>({win:m.model===report.champion,cells:[m.model,dec(m.cv_ap),dec(m.test_ap),dec(m.test_auc)]})));
$('dataset').innerHTML=[['Application records',d.application_rows],['Monthly credit records',d.credit_rows],['Initially matched IDs',d.initial_matched_ids],['Eligible historical profiles',d.cohort],['Unique model input groups',d.unique_profiles],['Positive class',d.positive]].map(([k,v])=>'<div class="data-row"><span>'+k+'</span><b>'+num(v)+'</b></div>').join('');
$('split').innerHTML=Object.entries(report.splits).map(([k,v])=>card(k+' records',num(v.rows))).join('')+card('Test positive prevalence',pct(report.splits.test.positive/report.splits.test.rows));
chart('pr',report.curves.pr,'Recall','Precision',false);chart('roc',report.curves.roc,'False-positive rate','True-positive rate',true);chart('calibration',report.curves.calibration,'Predicted probability','Observed frequency',true);
$('brier').textContent='Brier score: '+dec(t.brier)+' calibrated vs '+dec(t.raw_brier)+' raw (lower is better).';
$('cm').innerHTML=[['True negative',t.tn],['False positive',t.fp],['False negative',t.fn],['True positive',t.tp]].map(([a,b])=>'<div><span>'+a+'</span><b>'+num(b)+'</b></div>').join('');
$('threshold').textContent='Fixed threshold '+pct(report.threshold)+' · chosen on validation F1 ('+dec(report.validation_f1)+'). Test precision '+pct(t.precision)+' · balanced accuracy '+pct((t.recall+t.tn/(t.tn+t.fp))/2)+'.';
drivers('importance',report.importance,'mean',v=>v.toFixed(4));$('fairtable').innerHTML=table(['Audit attribute','Group','N','Positives','Recall','FPR','Flag rate','Small sample'],report.fairness.map(m=>({cells:[m.field==='CODE_GENDER'?'Gender':'Age band',m.group,num(m.n),num(m.positives),pct(m.recall),pct(m.fpr),pct(m.flag_rate),m.small_sample?'Yes':'No']})));
$('fields').innerHTML=Object.entries(report.schema).map(([f,s])=>'<div><label for="'+f+'">'+esc(names[f]||f)+'</label>'+(s.type==='number'?'<input id="'+f+'" type="number" step="any" required min="'+s.min+'" max="'+s.max+'" value="'+s.example+'">':'<select id="'+f+'">'+s.options.map(o=>'<option '+(o===s.example?'selected':'')+'>'+esc(o)+'</option>').join('')+'</select>')+'</div>').join('');
$('threshold-marker').style.left=(report.threshold*100)+'%';await initForecast();$('loading').hidden=true;$('content').hidden=false;show(location.hash.slice(1)||'overview');
}catch(e){$('loading').textContent='Unable to load research results: '+e.message}}
$('reset').onclick=()=>{$('profile').reset();$('score').textContent='—';$('fill').style.width='0';$('flag').textContent='No profile evaluated';$('decision').textContent='Submit a synthetic profile to calculate a calibrated score.';$('drivers').innerHTML='';$('timing').textContent='';$('error').textContent=''};
$('profile').onsubmit=async e=>{e.preventDefault();$('error').textContent='';let p={};for(const [k,s] of Object.entries(report.schema))p[k]=s.type==='number'?Number($(k).value):$(k).value;try{let r=await fetch('/api/assess',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(p)}),v=await r.json();if(!r.ok)throw Error(v.error);$('score').textContent=pct(v.score);$('fill').style.width=v.score*100+'%';$('flag').textContent=v.flagged?'Above research threshold':'Below research threshold';$('decision').textContent='Research threshold '+pct(v.threshold)+' · this is a historical delinquency proxy, not an approval decision.';drivers('drivers',v.drivers.slice(0,6),'delta',n=>(n>=0?'+':'')+(n*100).toFixed(2)+' pp');$('timing').textContent=report.champion+' · '+v.elapsed_ms+' ms (includes sensitivity variants)';}catch(e){$('error').textContent=e.message}};

let forecastReport;
async function initForecast(){
  const response=await fetch('/api/forecast-report');
  if(!response.ok)throw Error('Forecast evaluation unavailable');
  forecastReport=await response.json();
  const f=forecastReport,t=f.test;
  $('hero-auc').textContent=dec(t.roc_auc);
  $('forecast-summary').innerHTML=card('Forecast holdout customers',num(f.splits.test.rows))+card('Forecast average precision',dec(t.average_precision))+card('Forecast balanced accuracy',pct(t.balanced_accuracy))+card('Forecast model',f.champion);
  $('f-metrics').innerHTML=card('ROC-AUC',dec(t.roc_auc))+card('Average precision',dec(t.average_precision))+card('Precision / Recall',pct(t.precision)+' / '+pct(t.recall))+card('F1-score',dec(t.f1));
  $('f-champion').textContent=f.champion+' · CV selected';
  $('f-comparison').innerHTML=table(['Model','CV AP','Test AP','Test AUC','Fit s'],[...f.comparison.map(m=>({win:m.model===f.champion,cells:[m.model,dec(m.cv_ap),dec(m.test_ap),dec(m.test_auc),m.fit_seconds.toFixed(2)]})),{cells:['History count rule','—',dec(f.rule.test_ap),dec(f.rule.test_auc),'—']}]);
  $('f-splits').innerHTML=table(['Partition','Rows','Positives','History','Target'],Object.entries(f.splits).map(([k,v])=>({cells:[k,num(v.rows),num(v.positive),v.history_months[0]+' to '+v.history_months.at(-1),v.target_months[0]+' to '+v.target_months.at(-1)]})));
  chart('f-pr',f.curves.pr,'Recall','Precision',false);
  chart('f-roc',f.curves.roc,'False-positive rate','True-positive rate',true);
  chart('f-calibration',f.curves.calibration,'Predicted probability','Observed frequency',true);
  $('f-brier').textContent='Brier — calibrated '+t.brier.toFixed(4)+' · raw '+t.raw_brier.toFixed(4)+' · constant-prevalence baseline '+t.constant_brier.toFixed(4)+'.';
  $('f-cm').innerHTML=[['True negative',t.tn],['False positive',t.fp],['False negative',t.fn],['True positive',t.tp]].map(([a,b])=>'<div><span>'+a+'</span><b>'+num(b)+'</b></div>').join('');
  $('f-threshold').textContent='Threshold '+pct(f.threshold)+' · balanced accuracy '+pct(t.balanced_accuracy)+' · 30 synthetic inference calls: median '+f.latency.median_ms.toFixed(1)+' ms.';
  for(let j=0;j<6;j++)names['status_'+j]='Month '+(j+1)+' status';
  for(const [s,label] of Object.entries(f.status_labels))names['count_'+s]='Count · '+label;
  Object.assign(names,{past_30plus:'Prior 30+ days',past_60plus:'Prior 60+ days',max_severity:'Maximum severity'});
  drivers('f-importance',f.importance,'mean',v=>v.toFixed(4));
  $('f-fairness').innerHTML=table(['Attribute','Group','N','Positives','Recall','FPR','Small N'],f.fairness.map(m=>({cells:[m.field==='CODE_GENDER'?'Gender':'Age band',m.group,num(m.n),num(m.positives),pct(m.recall),pct(m.fpr),m.small_sample?'Yes':'No']})));
  $('history-fields').innerHTML=Array.from({length:6},(_,i)=>'<div><label for="month-'+i+'">Month '+(i+1)+(i===0?' · oldest':i===5?' · latest':'')+'</label><select id="month-'+i+'">'+Object.entries(f.status_labels).map(([k,v])=>'<option value="'+esc(k)+'" '+(k===(i===2?'0':'C')?'selected':'')+'>'+esc(v)+'</option>').join('')+'</select></div>').join('');
  $('f-marker').style.left=(f.threshold*100)+'%';
}
$('f-reset').onclick=()=>{
  $('history').reset();$('f-score').textContent='—';$('f-fill').style.width='0';$('f-flag').textContent='No history evaluated';$('f-decision').textContent='Submit a synthetic history to see a calibrated research probability.';$('f-error').textContent='';$('f-timing').textContent='';
};
$('history').onsubmit=async e=>{
  e.preventDefault();$('f-error').textContent='';
  const statuses=Array.from({length:6},(_,i)=>$('month-'+i).value);
  try{
    const r=await fetch('/api/forecast',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({statuses})});
    const v=await r.json();if(!r.ok)throw Error(v.error);
    $('f-score').textContent=(v.score*100).toFixed(2)+'%';$('f-fill').style.width=v.score*100+'%';
    $('f-flag').textContent=v.flagged?'Above research threshold':'Below research threshold';
    $('f-decision').textContent='Threshold '+pct(v.threshold)+' · '+v.prior_late_months+' prior 30+ day delinquent months.';
    $('f-timing').textContent=forecastReport.champion+' · '+v.elapsed_ms+' ms';
  }catch(e){$('f-error').textContent=e.message}
};
init();
