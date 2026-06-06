INDEX_HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>Private PDF RAG</title>
  <style>
    :root { --ink:#17211b; --muted:#647067; --paper:#f4f1e8; --card:#fffdf7;
      --accent:#246b4b; --line:#d9d5c9; --warm:#d87b3f; }
    * { box-sizing:border-box } body { margin:0; font-family:Inter,system-ui,sans-serif;
      color:var(--ink); background:var(--paper); }
    header { padding:28px max(24px,calc((100% - 1120px)/2)); border-bottom:1px solid var(--line);
      display:flex; justify-content:space-between; align-items:end; }
    h1 { margin:0; font-family:Georgia,serif; font-size:32px } header p { color:var(--muted); margin:5px 0 0 }
    .status { font-size:13px; padding:7px 12px; border-radius:99px; background:#e3eee6 }
    main { max-width:1120px; margin:28px auto; padding:0 24px; display:grid;
      grid-template-columns:2fr 1fr; gap:22px } .card { background:var(--card); border:1px solid var(--line);
      border-radius:14px; padding:20px; box-shadow:0 5px 20px #28352c0a }
    h2 { font-size:17px; margin:0 0 14px } textarea { width:100%; min-height:110px; resize:vertical;
      padding:14px; border:1px solid var(--line); border-radius:9px; background:white; font:inherit }
    button { border:0; border-radius:8px; padding:10px 16px; background:var(--accent);
      color:white; font-weight:650; cursor:pointer } button.secondary { background:#e9e5d9; color:var(--ink) }
    button:disabled { opacity:.55; cursor:wait } .actions { display:flex; gap:9px; margin-top:10px }
    .answer { line-height:1.65; white-space:pre-wrap; min-height:100px }
    .metrics { display:flex; gap:16px; color:var(--muted); font-size:13px; margin-top:16px }
    .source { border-top:1px solid var(--line); padding:14px 0 }
    .source:first-child { border-top:0 } .source-head { display:flex; justify-content:space-between;
      font-size:13px; font-weight:700 } .source p { color:#435047; font-size:13px; line-height:1.45;
      max-height:115px; overflow:auto; margin-bottom:0 }
    input[type=file] { width:100%; margin:8px 0 12px } .hint { color:var(--muted); font-size:13px; line-height:1.45 }
    #notice { color:var(--warm); font-size:13px; margin-top:10px }
    @media(max-width:800px){ main{grid-template-columns:1fr} header{align-items:start;gap:15px;flex-direction:column} }
  </style>
</head>
<body>
<header><div><h1>Private PDF RAG</h1><p>Grounded answers with page-level evidence.</p></div>
  <span class="status" id="status">Loading corpus...</span></header>
<main>
  <section>
    <div class="card">
      <h2>Ask the knowledge base</h2>
      <textarea id="question" placeholder="What do the documents say about..."></textarea>
      <div class="actions"><button id="ask" onclick="ask()">Ask</button></div>
      <div id="notice"></div>
    </div>
    <div class="card" style="margin-top:22px">
      <h2>Answer</h2><div class="answer" id="answer">Your answer will appear here.</div>
      <div class="metrics" id="metrics"></div>
    </div>
  </section>
  <aside>
    <div class="card">
      <h2>Add documents</h2>
      <p class="hint">Upload PDFs, then index them. Scanned pages use OCR when Tesseract is installed.</p>
      <input id="files" type="file" accept=".pdf,application/pdf" multiple>
      <div class="actions"><button onclick="uploadAndIndex()">Upload & index</button>
      <button class="secondary" onclick="indexExisting()">Index folder</button></div>
      <div id="ingest" class="hint" style="margin-top:12px"></div>
    </div>
    <div class="card" style="margin-top:22px">
      <h2>Retrieved evidence</h2><div id="sources" class="hint">No retrieval yet.</div>
    </div>
  </aside>
</main>
<script>
const esc=s=>String(s).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
async function stats(){try{const r=await fetch('/api/stats'),d=await r.json();
 document.querySelector('#status').textContent=`${d.indexed_chunks.toLocaleString()} chunks · ${d.pdf_files} PDFs`;
}catch(e){document.querySelector('#status').textContent='Service starting';}}
async function ask(){const q=document.querySelector('#question').value.trim();if(!q)return;
 const b=document.querySelector('#ask');b.disabled=true;document.querySelector('#notice').textContent='Retrieving and generating...';
 try{const r=await fetch('/api/query',{method:'POST',headers:{'Content-Type':'application/json'},
 body:JSON.stringify({question:q,use_reranker:true})});const d=await r.json();if(!r.ok)throw Error(d.detail||'Query failed');
 document.querySelector('#answer').textContent=d.answer;
 document.querySelector('#metrics').innerHTML=`<span>Total ${d.total_latency_ms} ms</span><span>Retrieval ${d.retrieval_latency_ms} ms</span><span>${esc(d.model)}</span>`;
 document.querySelector('#sources').innerHTML=d.sources.map(s=>`<div class="source"><div class="source-head">
 <span>[${s.citation_id}] ${esc(s.filename)} · p. ${s.page_start}${s.page_end!==s.page_start?'-'+s.page_end:''}</span>
 <span>${(s.rerank_score??s.score).toFixed(3)}</span></div><p>${esc(s.text)}</p></div>`).join('')||'No matching evidence.';
 document.querySelector('#notice').textContent='';
 }catch(e){document.querySelector('#notice').textContent=e.message}finally{b.disabled=false}}
async function uploadAndIndex(){const files=document.querySelector('#files').files;if(!files.length)return;
 const f=new FormData();for(const file of files)f.append('files',file);setIngest('Uploading...');
 try{let r=await fetch('/api/upload',{method:'POST',body:f}),d=await r.json();if(!r.ok)throw Error(d.detail);
 setIngest('Indexing documents. This can take several minutes...');await ingest(d.saved);
 }catch(e){setIngest(e.message)}}
async function indexExisting(){setIngest('Indexing PDF folder...');await ingest(null)}
async function ingest(paths){try{const r=await fetch('/api/ingest',{method:'POST',headers:{'Content-Type':'application/json'},
 body:JSON.stringify({paths,force:false})}),d=await r.json();if(!r.ok)throw Error(d.detail);
 setIngest(`${d.documents.filter(x=>x.status==='indexed').length} indexed, ${d.total_chunks} chunks in ${d.elapsed_seconds}s`);stats();
 }catch(e){setIngest(e.message)}}
function setIngest(t){document.querySelector('#ingest').textContent=t}
document.querySelector('#question').addEventListener('keydown',e=>{if(e.ctrlKey&&e.key==='Enter')ask()});stats();
</script></body></html>"""

