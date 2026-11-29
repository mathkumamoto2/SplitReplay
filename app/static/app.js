'use strict';
const $ = id => document.getElementById(id);
const esc = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const icons = {layers:'<path d="m12 3 9 5-9 5-9-5 9-5Zm-9 9 9 5 9-5M3 16l9 5 9-5"/>',grid:'<rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/>',flag:'<path d="M5 21V4m0 1c5-4 9 4 14 0v10c-5 4-9-4-14 0"/>',chart:'<path d="M3 3v18h18M8 15v-4m5 4V6m5 9V9"/>',database:'<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v14c0 4 16 4 16 0V5M4 12c0 4 16 4 16 0"/>',book:'<path d="M12 6v15M3 4c4-1 7 0 9 2 2-2 5-3 9-2v14c-4-1-7 0-9 2-2-2-5-3-9-2V4Z"/>','arrow-up-right':'<path d="M7 17 17 7M7 7h10v10"/>',download:'<path d="M12 3v12m-5-5 5 5 5-5M4 16v5h16v-5"/>',upload:'<path d="M12 16V4m-5 5 5-5 5 5M4 16v5h16v-5"/>',lock:'<rect x="5" y="10" width="14" height="11" rx="2"/><path d="M8 10V7a4 4 0 0 1 8 0v3m-4 5v2"/>',info:'<circle cx="12" cy="12" r="9"/><path d="M12 11v5m0-8h.01"/>',plus:'<path d="M12 5v14M5 12h14"/>',x:'<path d="m6 6 12 12M18 6 6 18"/>',play:'<path d="m8 5 12 7-12 7V5Z"/>',arrow:'<path d="M5 12h14m-6-6 6 6-6 6"/>',check:'<path d="m5 12 4 4L19 6"/>',alert:'<path d="M12 3 2 20h20L12 3Zm0 6v5m0 3h.01"/>',split:'<path d="M12 21v-9m0 0-7-7m7 7 7-7M5 11V5h6m2 0h6v6"/>'};
function icon(name){return `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${icons[name]||''}</svg>`;}
function initIcons(root=document){root.querySelectorAll('[data-icon]').forEach(el=>el.innerHTML=icon(el.dataset.icon));}
const fmt=n=>Number(n).toLocaleString('en-US');
const pct=n=>`${(n*100).toFixed(1)}%`;
const pp=n=>`${n>0?'+':''}${(n*100).toFixed(1)} pp`;
const severityLabel={critical:'Critical',high:'High',review:'Review',clear:'Clear'};
const demoColumns=['subject_id','delta','theta','alpha','beta','gamma','entropy','label'];
let uploadGeneration=0;
let busy = false;
const roleKeys = ['target', 'group', 'time', 'split'];
let report=null, currentName='synthetic-eeg.csv', currentView='overview', selected='GRP-01', filter='all', pendingFile=null, schemaReady=true, auditCounter=0;
const pageInfo={overview:['Model integrity','Find hidden overlap. Evaluate on the data that matters.'],findings:['Audit findings','Inspect observed overlap and review the supporting evidence.'],evaluation:['Evaluation comparison','Compare two training and testing protocols with the same model.'],dataset:['Dataset','Inspect the input schema and the declared role of each column.']};
function severity(f){return `<span class="severity ${esc(f.severity)}"><i></i>${severityLabel[f.severity]}</span>`;}
function panelHead(title,desc,action=''){return `<div class="panel-head"><div><h2>${title}</h2><p>${desc}</p></div>${action}</div>`;}
function metric(label,val,note,i,cls=''){return `<div class="metric"><div class="metric-label">${label}<span data-icon="${i}"></span></div><div class="metric-value ${cls}">${val}</div><div class="metric-note">${note}</div></div>`;}
function meta(label,value){return `<div class="meta-row"><span>${label}</span><strong>${value}</strong></div>`;}
function chart() {
  const original = report.original;
  const alternative = report.alternative;
  const metrics = [
    ['Accuracy', 'accuracy'], ['Balanced accuracy', 'balanced_accuracy'], ['Macro F1', 'macro_f1'],
  ];
  const bottom = 181;
  const scale = 130;
  const grid = [0, .25, .5, .75, 1].map(value => {
    const y = bottom - value * scale;
    return `<line x1="42" x2="526" y1="${y}" y2="${y}" stroke="#e6e9ed" stroke-dasharray="${value ? '3 3' : '0'}"/>
      <text x="32" y="${y+3}" text-anchor="end" fill="#687386" font-size="10">${value*100}%</text>`;
  }).join('');
  const bars = metrics.map(([label, key], index) => {
    const x = 80 + index * 158;
    const pair = [original[key], alternative[key]].map((value, j) => {
      const bx = x + j * 43;
      const height = value * scale;
      return `<rect x="${bx}" y="${bottom-height}" width="36" height="${height}" rx="2" fill="${j ? '#2859c5' : '#99a6b9'}"/>
        <text x="${bx+18}" y="${bottom-height-7}" text-anchor="middle" fill="${j ? '#2859c5' : '#556477'}" font-size="10" font-weight="600">${pct(value)}</text>`;
    }).join('');
    return `${pair}<text x="${x+39}" y="202" text-anchor="middle" fill="#667085" font-size="10.5">${label}</text>`;
  }).join('');
  const description = metrics.map(([label, key]) => `${label}: original ${pct(original[key])}, comparison ${pct(alternative[key])}`).join('; ');
  const mobileRows = metrics.map(([label, key]) => `<div class="mobile-metric">
    <div class="mobile-metric-label">${label}</div>
    ${[original[key], alternative[key]].map((value, index) => `<div class="mobile-metric-row">
      <span class="mobile-bar-track"><span class="mobile-bar ${index ? 'new' : 'old'}" style="width:${value*100}%"></span></span>
      <strong>${pct(value)}</strong>
    </div>`).join('')}
  </div>`).join('');
  return `<div class="chart-wrap"><div class="chart-legend"><span><i class="swatch old"></i>${esc(original.name)}</span><span><i class="swatch new"></i>${esc(alternative.name)}</span></div>
    <svg class="bar-chart" viewBox="0 0 540 213" role="img" aria-label="${esc(description)}">${grid}${bars}</svg>
    <div class="mobile-chart" role="img" aria-label="${esc(description)}">${mobileRows}</div>
  </div><div class="chart-caption"><span data-icon="info"></span><span>Different test sets: a score difference is not proof of leakage or its causal impact.</span></div>`;
}
function comparison(f){return f.remaining===null?`<span class="muted">${fmt(f.count)} ${f.count?'to review':'candidates'}</span>`:`<div class="comparison-cell">${fmt(f.count)}<span data-icon="arrow"></span><strong class="${f.remaining===0?'resolved':''}">${fmt(f.remaining)}</strong></div>`;}
function rowsTable(items,compact=false){if(!items.length)return '<div class="empty">No findings match this filter.</div>';return `<div class="table-wrap"><table><thead><tr><th>Finding</th><th>Severity</th>${compact?'<th>Original → comparison</th>':'<th>Original → comparison</th>'}</tr></thead><tbody>${items.map(f=>`<tr class="${!compact&&selected===f.id?'selected-row':''}"><td><button class="finding-name" data-finding="${esc(f.id)}">${esc(f.title)}</button><div class="finding-sub">${esc(f.id)} · ${esc(f.unit)}</div></td><td>${severity(f)}</td><td>${comparison(f)}</td></tr>`).join('')}</tbody></table></div>`;}
function datasetSummary(){const c=report.config;return `<div class="dataset-meta">${meta('Dataset',esc(currentName))}${meta('Rows',fmt(report.schema.rows))}${meta('Candidate features',fmt(report.features.length))}${meta('Target',`<span class="mono">${esc(c.target)}</span>`)}${meta('Group identifier',c.group?`<span class="mono">${esc(c.group)}</span>`:'Not selected')}${meta('Seed / test fraction',`${c.seed} / ${Math.round(c.test_fraction*100)}%`)}</div><div class="link-row"><button class="text-button" data-go="dataset">View dataset schema <span data-icon="arrow"></span></button></div>`;}
function overlapMap(){const a=report.original,b=report.alternative;let items=[];if(a.evidence.group_overlap!==null){items.push(['Test groups shared with training',a.evidence.group_overlap,a.evidence.group_test_count,b.evidence.group_overlap,b.evidence.group_test_count]);}items.push(['Test rows with matching features',a.evidence.duplicate_test_rows,a.test_rows,b.evidence.duplicate_test_rows,b.test_rows]);if(a.evidence.time_violations!==null){items.push(['Test rows at/before training end',a.evidence.time_violations,a.test_rows,b.evidence.time_violations,b.test_rows]);}return `<div class="panel-body">${items.map(([label,n1,d1,n2,d2])=>`<div class="overlap-item"><div class="subhead">${label}</div>${[[a.name,n1,d1,'old'],[b.name,n2,d2,'new']].map(([name,n,d,cls])=>`<div class="overlap-row"><span>${esc(name)}</span><div class="track" aria-hidden="true"><div class="fill ${cls}" style="width:${Math.min(100,100*n/Math.max(d,1))}%"></div></div><strong>${fmt(n)} / ${fmt(d)}</strong></div>`).join('')}</div>`).join('')}</div>`;}
function renderOverview(){const a=report.original,b=report.alternative;const flagged=report.findings.filter(f=>f.severity!=='clear').length;const overlap=a.evidence.group_overlap; $('overview-content').className='';$('overview-content').innerHTML=`<div class="summary">${metric('Original accuracy',pct(a.accuracy),esc(a.name),'chart')}${metric('Comparison accuracy',pct(b.accuracy),esc(b.name),'split')}${metric('Accuracy difference',pp(b.accuracy-a.accuracy),'Comparison minus original','chart')}${metric('Open findings',fmt(flagged),`${report.findings.length} checks performed`,'flag',flagged?'critical':'green')}</div><div class="grid-main"><section class="panel">${panelHead('Model evaluation','Same estimator · independent training per split','<button class="text-button" data-go="evaluation">Details <span data-icon="arrow"></span></button>')}${chart()}</section><section class="panel">${panelHead('Audit context','Data roles and run parameters')}${datasetSummary()}</section></div><section class="panel findings-panel">${panelHead('Integrity checks',`${flagged} findings require attention · observed evidence and review candidates`,'<button class="text-button" data-go="findings">All findings <span data-icon="arrow"></span></button>')}${rowsTable(report.findings,true)}</section>`;}
function renderFindings(){const list=report.findings.filter(f=>filter==='all'||(filter==='open'?f.severity!=='clear':f.severity==='clear'));const f=list.find(f=>f.id===selected)||list[0];if(f)selected=f.id;const detail=f?`<div class="detail"><div class="eyebrow">${esc(f.id)} · EVIDENCE</div><h2>${esc(f.title)}</h2>${severity(f)}<div class="evidence-values"><div><small>Original</small><strong>${fmt(f.count)}</strong><small>${esc(f.unit)}</small></div><div><small>Comparison</small><strong>${f.remaining===null?'—':fmt(f.remaining)}</strong><small>${f.remaining===null?'Review required':esc(f.unit)}</small></div></div><h3>What this means</h3><p>${esc(f.description)}</p>${f.examples.length?`<h3>Example evidence</h3><div class="chips">${f.examples.map(e=>`<span class="chip">${esc(e)}</span>`).join('')}</div><p class="finding-sub">${f.id==='DUP-01'?'1-based CSV data-row numbers; header excluded.':f.id==='GRP-01'?'Up to eight group identifiers. Treat these as potentially sensitive.':'Up to eight examples.'}</p>`:''}<h3>Recommended action</h3><p>${esc(f.action)}</p><h3>Interpretation</h3><p>Validate the intended deployment and data provenance before declaring a model invalid.</p></div>`:'<div class="empty">Select a finding to inspect evidence.</div>';$('findings-content').innerHTML=`<div class="split-detail"><section class="panel">${panelHead('Findings inventory','Select a finding to inspect evidence')}<div class="filter-bar">${[['all','All'],['open','Needs attention'],['clear','Clear']].map(([key,label])=>`<button class="filter ${filter===key?'active':''}" data-filter="${key}" aria-pressed="${filter===key}">${label}</button>`).join('')}</div>${rowsTable(list)}</section><section class="panel">${detail}</section></div><section class="panel spaced">${panelHead('Overlap map','Actual overlap by evaluation boundary')}${overlapMap()}</section>`;}
function evaluationDiagnostics(original, comparison) {
  const classes = Object.keys(original.train_classes);
  const classRows = classes.map(label => `<tr>
    <td class="mono">${esc(label)}</td>
    <td class="num">${fmt(original.train_classes[label])}</td>
    <td class="num">${fmt(original.test_classes[label])}</td>
    <td class="num">${fmt(comparison.train_classes[label])}</td>
    <td class="num">${fmt(comparison.test_classes[label])}</td>
  </tr>`).join('');
  const diagnostics = [
    ['Numeric features', p => p.numeric_features.length],
    ['Categorical features', p => p.categorical_features.length],
    ['Excluded training features', p => p.excluded_features.length],
    ['Invalid numeric cells (train)', p => p.invalid_numeric_train_cells],
    ['Invalid numeric cells (test)', p => p.invalid_numeric_test_cells],
  ];
  const diagnosticRows = diagnostics.map(([label, value]) => `<tr>
    <td>${label}</td><td class="num">${fmt(value(original.preprocessing))}</td>
    <td class="num">${fmt(value(comparison.preprocessing))}</td>
  </tr>`).join('');
  return `<section class="panel spaced">${panelHead('Class coverage', 'All target classes are present in each partition.')}
    <div class="table-wrap"><table><thead><tr><th>Class</th><th>Original train</th><th>Original test</th><th>Comparison train</th><th>Comparison test</th></tr></thead><tbody>${classRows}</tbody></table></div>
  </section><section class="panel spaced">${panelHead('Preprocessing diagnostics', 'Types and imputation are derived independently from each training partition.')}
    <div class="table-wrap"><table><thead><tr><th>Check</th><th>Original</th><th>Comparison</th></tr></thead><tbody>${diagnosticRows}</tbody></table></div>
  </section>`;
}
function jointDiagnostics(partition) {
  if (!partition) return '';
  const rows = [
    ['Enforced boundaries', 'Entity + exact fingerprint'],
    ['Connected components', fmt(partition.component_count)],
    ['Largest component (rows)', fmt(partition.largest_component_rows)],
    ['Train / test components', fmt(partition.train_components) + ' / ' + fmt(partition.test_components)],
    ['Requested test rows', pct(partition.requested_test_fraction)],
    ['Actual test rows', pct(partition.actual_test_fraction)],
    ['Search attempts', fmt(partition.search_attempts) + ' / ' + fmt(partition.search_limit)],
  ];
  return `<section class="panel spaced">${panelHead('Joint holdout boundary','Connected components stay together; test fraction is approximate')}<div class="table-wrap"><table><thead><tr><th>Diagnostic</th><th>Value</th></tr></thead><tbody>${rows.map(([label,value])=>`<tr><td>${esc(label)}</td><td>${esc(value)}</td></tr>`).join('')}</tbody></table></div></section>`;
}
function repeatedDiagnostics(repeated) {
  if (!repeated) return '';
  const labels = [['Accuracy', 'accuracy'], ['Balanced accuracy', 'balanced_accuracy'], ['Macro F1', 'macro_f1']];
  const formatStats = stats => [pct(stats.mean), stats.sample_sd === null ? '—' : pct(stats.sample_sd), pct(stats.min) + ' – ' + pct(stats.max)];
  const rows = labels.flatMap(([label, key]) => ['original', 'alternative'].map(side =>
    `<tr><td>${label}</td><td>${side === 'original' ? 'Original' : 'Comparison'}</td>${formatStats(repeated.summary[side][key]).map(value => `<td class="num">${value}</td>`).join('')}</tr>`)).join('');
  const seeds = repeated.runs.map(run => esc(run.seed)).join(', ');
  const skipped = repeated.skipped.map(run => esc(run.seed)).join(', ');
  return `<section class="panel spaced">${panelHead('Repeated holdouts', `${fmt(repeated.completed)} / ${fmt(repeated.requested)} paired evaluations completed · ${fmt(repeated.class_count)} classes in both partitions of every completed split`)}
    <div class="table-wrap"><table><thead><tr><th>Metric</th><th>Protocol</th><th>Mean</th><th>Sample SD</th><th>Range</th></tr></thead><tbody>${rows}</tbody></table></div>
    <div class="panel-body"><p>Completed seeds: ${seeds}.${skipped ? ` Skipped seeds (invalid partition or training): ${skipped}.` : ''}</p>
    <p>${repeated.fixed_original ? 'The supplied original split is fixed across runs. ' : ''}Holdouts reuse observations; these descriptive statistics are not confidence intervals or causal leakage estimates.</p></div></section>`;
}
function renderEvaluation(){const a=report.original,b=report.alternative,c=report.config;let snippet;if(c.strategy==='time'){snippet=`# Sort by timestamp; keep all equal timestamps on one side.\ntimes = pd.to_datetime(df[${JSON.stringify(c.time)}], utc=True)\n# Select a chronological cutoff before fitting any preprocessing.\ntrain = df[times < cutoff]\ntest = df[times >= cutoff]`;}else if(c.strategy==='group'){snippet=`from sklearn.model_selection import GroupShuffleSplit\n\ncv = GroupShuffleSplit(n_splits=1,\n    test_size=${c.test_fraction}, random_state=${c.seed})\ntrain, test = next(cv.split(X, y,\n    groups=df[${JSON.stringify(c.group)}]))\n# Fit preprocessing and estimator only on train.`;}else if(c.strategy==='joint'){snippet=`from app.audit import _fingerprints\nfrom app.partition import joint_holdout\n\n# X contains the original feature columns only.\ntrain, test, details = joint_holdout(\n    df[${JSON.stringify(c.group)}], _fingerprints(X), y,\n    seed=${c.seed}, test_fraction=${c.test_fraction})\n# Fit preprocessing and estimator only on train.`;}else{snippet=`from sklearn.model_selection import GroupShuffleSplit\nfrom app.audit import _fingerprints\n\n# X contains the original feature columns only.\nfingerprints = _fingerprints(X)\ncv = GroupShuffleSplit(n_splits=1,\n    test_size=${c.test_fraction}, random_state=${c.seed})\ntrain, test = next(cv.split(X, y, groups=fingerprints))`;}$('evaluation-content').innerHTML=`<div class="grid-main"><section class="panel">${panelHead('Model performance',esc(report.model))}${chart()}</section><section class="panel">${panelHead('Run details','Metrics calculated from each held-out test set')}<div class="table-wrap"><table><thead><tr><th>Metric</th><th>Original</th><th>Comparison</th></tr></thead><tbody>${[['Accuracy','accuracy'],['Balanced accuracy','balanced_accuracy'],['Macro F1','macro_f1'],['Train rows','train_rows'],['Test rows','test_rows']].map(([label,key])=>`<tr><td>${label}</td><td class="num">${key.endsWith('rows')?fmt(a[key]):pct(a[key])}</td><td class="num">${key.endsWith('rows')?fmt(b[key]):pct(b[key])}</td></tr>`).join('')}</tbody></table></div></section></div>${evaluationDiagnostics(a,b)}${jointDiagnostics(b.partition)}${repeatedDiagnostics(report.repeated)}<section class="panel spaced">${panelHead('Reproduce the split','Illustrative Python excerpt; use the exported report for the exact configuration')}<div class="panel-body"><pre class="code" id="code-snippet">${esc(snippet)}</pre><button class="button secondary small copy-code" id="copy-code">Copy snippet</button></div></section><section class="panel spaced">${panelHead('Evaluation limitations','Read before making claims')}<ul class="limitations">${report.limitations.map(l=>`<li>${esc(l)}</li>`).join('')}</ul></section>`;}
function renderDataset(){const c=report.config;const roles=Object.fromEntries([['target','Target'],['group','Group ID'],['time','Timestamp'],['split','Partition']].filter(([key])=>c[key]).map(([key,name])=>[c[key],name]));$('dataset-content').innerHTML=`<div class="summary">${metric('Rows',fmt(report.schema.rows),'Data observations','database')}${metric('Columns',fmt(report.schema.columns.length),'Original CSV columns','grid')}${metric('Features',fmt(report.features.length),'Candidate model inputs','chart')}${metric('Missing cells',fmt(report.schema.columns.reduce((a,c)=>a+c.missing,0)),'Across all columns','info')}</div><section class="panel">${panelHead('Column schema',esc(currentName))}<div class="table-wrap"><table><thead><tr><th>Column</th><th>Role</th><th>Type</th><th>Unique</th><th>Missing</th></tr></thead><tbody>${report.schema.columns.map(col=>`<tr><td class="mono">${esc(col.name)}</td><td>${esc(Object.hasOwn(roles,col.name)?roles[col.name]:'Feature')}</td><td>${esc(col.kind)}</td><td class="num">${fmt(col.unique)}</td><td class="num">${fmt(col.missing)}</td></tr>`).join('')}</tbody></table></div></section>`;}
function show(view) {
  currentView = Object.hasOwn(pageInfo, view) ? view : 'overview';
  document.querySelectorAll('.view').forEach(el => { el.hidden = el.id !== currentView; });
  document.querySelectorAll('[data-view]').forEach(el => {
    const active = el.dataset.view === currentView;
    el.classList.toggle('active', active);
    if (active) el.setAttribute('aria-current', 'page');
    else el.removeAttribute('aria-current');
  });
  $('breadcrumb').textContent = currentView[0].toUpperCase() + currentView.slice(1);
  [$('page-title').textContent, $('page-description').textContent] = pageInfo[currentView];
  if (report) {
    const render = {overview: renderOverview, findings: renderFindings, evaluation: renderEvaluation, dataset: renderDataset};
    render[currentView]();
    initIcons();
    document.querySelectorAll(`#${currentView} .table-wrap`).forEach(wrapper => {
      wrapper.tabIndex = 0;
      wrapper.setAttribute('role', 'region');
      wrapper.setAttribute('aria-label', wrapper.closest('.panel')?.querySelector('h2')?.textContent || 'Data table');
    });
  }
  if (location.hash !== `#${currentView}`) history.replaceState(null, '', `#${currentView}`);
}
function focusViewHeading() {
  $('page-title').focus({preventScroll: true});
  $('page-title').scrollIntoView({block: 'start'});
}
function notify(message,error=false){$('notice').classList.toggle('error-notice',error);$('notice-text').textContent=message;}
async function request(path, data) {
  const res = await fetch(path, {method: 'POST', body: data});
  let body;
  try { body = await res.json(); }
  catch { throw new Error(`The server returned an unexpected response (${res.status}). Try again.`); }
  if (!res.ok) {
    const detail = typeof body.detail === 'string' ? body.detail : 'Check the audit configuration and retry.';
    throw new Error(detail);
  }
  return body;
}

function formData() {
  const data = new FormData();
  for (const key of [...roleKeys, 'strategy', 'seed', 'repeats']) data.append(key, $(key).value);
  data.append('test_fraction', $('fraction').value);
  if (pendingFile) data.append('file', pendingFile);
  return data;
}

function validateConfiguration() {
  const roles = roleKeys.map(key => $(key).value).filter(Boolean);
  let message = '';
  if (schemaReady && new Set(roles).size !== roles.length) {
    message = 'Choose a different column for each role.';
  } else if (schemaReady && ['group', 'joint'].includes($('strategy').value) && !$('group').value) {
    message = 'Choose a group / entity ID for unseen-group or joint comparison.';
  } else if (schemaReady && $('strategy').value === 'time' && !$('time').value) {
    message = 'Choose a timestamp for future-observation comparison.';
  }
  if (!message && $('strategy').value === 'time' && $('repeats').value !== '1') {
    message = 'Chronological holdout requires one evaluation; seeds do not change its cutoff.';
  }
  $('validation-note').textContent = message;
  $('validation-note').hidden = !message;
  const valid = schemaReady && !!$('target').value && !message;
  $('run').disabled = busy || !valid;
  return valid;
}

function setBusy(value) {
  busy = value;
  $('new-audit').disabled = busy;
  $('config-form').setAttribute('aria-busy', String(busy));
  $('config-form').querySelectorAll('input, select, #use-demo').forEach(el => { el.disabled = busy; });
  $('config-dialog').querySelector('[data-close]').disabled = busy;
  $('run-label').textContent = busy ? 'Running audit…' : 'Run audit';
  $('engine-status').textContent = busy ? 'Audit in progress' : 'Audit engine ready';
  validateConfiguration();
}

async function run(data, name, isDemo, destination = 'overview') {
  if (busy) return;
  setBusy(true);
  try {
    const next = await request('/api/audit', data);
    report = next;
    currentName = name;
    auditCounter++;
    $('audit-id').textContent = `${isDemo ? 'DEMO' : 'RUN'}-${String(auditCounter).padStart(3, '0')}`;
    $('nav-count').textContent = report.findings.filter(f => f.severity !== 'clear').length;
    $('export').disabled = false;
    selected = report.findings[0].id;
    filter = 'all';
    const wasDialogOpen = $('config-dialog').open;
    if (wasDialogOpen) $('config-dialog').close();
    notify(isDemo ? 'Synthetic EEG-style demo · calculated live. No real patient data.' : `Audit complete · ${fmt(report.schema.rows)} rows · no external AI API calls.`);
    show(destination);
    if (wasDialogOpen) focusViewHeading();
  } catch (error) {
    if ($('config-dialog').open) {
      $('form-error').textContent = error.message;
      $('form-error').hidden = false;
    } else {
      notify(error.message, true);
      $('overview-content').className = 'loading-state';
      $('overview-content').textContent = 'Audit unavailable. Select New audit to retry.';
      show('overview');
    }
  } finally {
    setBusy(false);
  }
}

function options(columns, defaults = {}) {
  for (const key of roleKeys) {
    const el = $(key);
    el.replaceChildren();
    if (key !== 'target') el.add(new Option('None', ''));
    for (const col of columns) el.add(new Option(col, col));
    el.value = defaults[key] ?? (key === 'target' ? columns.at(-1) : '');
  }
}

function useDemo() {
  if (busy) return;
  uploadGeneration++;
  pendingFile = null;
  schemaReady = true;
  $('file').value = '';
  $('file-label').textContent = 'Select a CSV file';
  $('schema-status').textContent = 'Included synthetic EEG-style dataset selected.';
  options(demoColumns, {target: 'label', group: 'subject_id'});
  $('strategy').value = 'group';
  $('repeats').value = '1';
  $('form-error').hidden = true;
  validateConfiguration();
}

$('new-audit').addEventListener('click', () => {
  useDemo();
  $('config-dialog').showModal();
});
$('use-demo').addEventListener('click', useDemo);
$('config-dialog').addEventListener('cancel', event => {
  if (busy) event.preventDefault();
});
$('config-dialog').addEventListener('close', () => { uploadGeneration++; });
for (const key of [...roleKeys, 'strategy', 'repeats']) $(key).addEventListener('change', validateConfiguration);

$('file').addEventListener('change', async () => {
  const file = $('file').files[0];
  if (!file || busy) return;
  const generation = ++uploadGeneration;
  pendingFile = null;
  schemaReady = false;
  validateConfiguration();
  $('form-error').hidden = true;
  $('file-label').textContent = file.name;
  $('schema-status').textContent = 'Reading column schema…';
  try {
    if (file.size > 8 * 1024 * 1024) throw new Error('File exceeds the 8 MiB limit.');
    const form = new FormData();
    form.append('file', file);
    const schema = await request('/api/schema', form);
    if (generation !== uploadGeneration) return;
    pendingFile = file;
    schemaReady = true;
    const columns = schema.columns.map(column => column.name);
    const group = columns.find(name => /^(subject|patient|user|group|device|entity)_?id$/i.test(name)) || '';
    const target = columns.find(name => /^(label|target|class|outcome)$/i.test(name)) || columns.at(-1);
    options(columns, {target, group});
    $('strategy').value = group ? 'group' : 'duplicate';
    $('schema-status').textContent = `${fmt(schema.rows)} rows · ${columns.length} columns. Confirm the roles below.`;
  } catch (error) {
    if (generation !== uploadGeneration) return;
    $('schema-status').textContent = 'Could not read this file.';
    $('form-error').textContent = error.message;
    $('form-error').hidden = false;
  } finally {
    if (generation === uploadGeneration) validateConfiguration();
  }
});
$('config-form').addEventListener('submit', async event => {
  event.preventDefault();
  if (busy || !validateConfiguration()) return;
  $('form-error').hidden = true;
  await run(formData(), pendingFile ? pendingFile.name : 'synthetic-eeg.csv', !pendingFile);
});
function downloadReport(scope) {
  if (!report) return;
  const output = buildAuditExport(report, currentName, scope, new Date().toISOString());
  const url = URL.createObjectURL(new Blob([JSON.stringify(output, null, 2)], {type: 'application/json'}));
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = scope === 'full' ? 'splitreplay-audit.json' : 'splitreplay-aggregate.json';
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  $('export-dialog').close();
}
$('export').addEventListener('click', () => {
  if (report) $('export-dialog').showModal();
});
$('export-aggregate').addEventListener('click', () => downloadReport('aggregate'));
$('export-full').addEventListener('click', () => downloadReport('full'));
for(const id of ['guide','help'])$(id).addEventListener('click',()=>$('method-dialog').showModal());
document.addEventListener('click', async event => {
  const button = event.target.closest('button[data-view],button[data-go],button[data-finding],button[data-filter],button[data-close],#copy-code');
  if (!button) return;
  if (button.dataset.close) {
    if (button.dataset.close !== 'config-dialog' || !busy) $(button.dataset.close).close();
  } else if (button.dataset.view || button.dataset.go) {
    show(button.dataset.view || button.dataset.go);
    focusViewHeading();
  } else if (button.dataset.finding) {
    selected = button.dataset.finding;
    if (currentView !== 'findings') filter = 'all';
    show('findings');
    const detail = document.querySelector('#findings .detail h2');
    if (detail) { detail.tabIndex = -1; detail.focus({preventScroll: true}); detail.scrollIntoView({block: 'nearest'}); }
  } else if (button.dataset.filter) {
    filter = button.dataset.filter;
    show('findings');
    document.querySelector(`#findings button[data-filter="${filter}"]`)?.focus({preventScroll: true});
  } else if (button.id === 'copy-code') {
    try {
      await navigator.clipboard.writeText($('code-snippet').textContent);
      button.textContent = 'Copied';
    } catch { button.textContent = 'Select and copy the snippet'; }
  }
});
window.addEventListener('hashchange', () => {
  // The skip link is a real document anchor, not a workspace route.
  if (location.hash !== '#main') show(location.hash.slice(1));
});
initIcons();
useDemo();
run(formData(), 'synthetic-eeg.csv', true, location.hash.slice(1));
