import os, time
from fastapi import FastAPI, Form
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse, FileResponse
from pydantic import BaseModel

import config
from surveillance_core import PROCESSOR, STATE
from ai_chat import answer_question

app = FastAPI(title="AI Smart Surveillance BI - Final Live")

class ChatRequest(BaseModel):
    question: str

HTML = f"""
<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>
<title>AI Smart Surveillance BI</title>
<style>
body{{margin:0;background:#07111f;color:#e5e7eb;font-family:Inter,Arial,sans-serif}} .top{{padding:16px 22px;background:#0f172a;border-bottom:1px solid #263449}}
.top h1{{margin:0;font-size:24px}} .main{{display:grid;grid-template-columns:minmax(0,2fr) minmax(360px,1fr);gap:16px;padding:16px}}
.card{{background:#0f172a;border:1px solid #263449;border-radius:18px;padding:14px;box-shadow:0 10px 30px #0006}} .video{{width:100%;background:#000;border-radius:14px;display:block}}
.kpis{{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-bottom:12px}} .kpi{{background:#020617;border:1px solid #1e293b;border-radius:14px;padding:12px}}
.v{{font-size:24px;font-weight:800;color:#22c55e}} .l{{font-size:12px;color:#94a3b8}} .row{{display:flex;gap:8px;margin-top:10px}} input,button{{border-radius:12px;border:1px solid #334155;background:#020617;color:#e5e7eb;padding:11px}} input{{flex:1}} button{{background:#2563eb;border:0;font-weight:700;cursor:pointer}} .stop{{background:#dc2626}} .reset{{background:#64748b}}
#chat{{height:430px;overflow:auto;background:#020617;border:1px solid #1e293b;border-radius:14px;padding:12px}} .msg{{margin:10px 0;line-height:1.45}} .user{{color:#93c5fd}} .bot{{color:#bbf7d0}}
table{{width:100%;border-collapse:collapse;font-size:12px}}td,th{{border-bottom:1px solid #263449;padding:7px;text-align:left}} .small{{font-size:12px;color:#94a3b8}} pre{{white-space:pre-wrap;background:#020617;border-radius:14px;padding:12px}}
@media(max-width:980px){{.main{{grid-template-columns:1fr}}.kpis{{grid-template-columns:repeat(2,1fr)}}}}
</style></head><body>
<div class='top'><h1>🚗 AI Smart Surveillance BI — Live Video + AI Chat + DataFrame</h1><div class='small'>Video chapda, AI chat va Live DataFrame o‘ngda. Transport boxga olinishi bilan sanaladi; virtual line ko‘rinmaydi.</div></div>
<div class='main'>
<section class='card'><div class='kpis'><div class='kpi'><div id='count' class='v'>0</div><div class='l'>Detected Vehicles</div></div><div class='kpi'><div id='fps' class='v'>0</div><div class='l'>FPS</div></div><div class='kpi'><div id='frames' class='v'>0</div><div class='l'>Frames</div></div><div class='kpi'><div id='events' class='v'>0</div><div class='l'>Events</div></div></div>
<img id='video' class='video' src='/video_feed'>
<div class='row'><input id='source' value='{config.DEFAULT_SOURCE}' placeholder='YouTube URL / local video path / webcam index 0'><button onclick='start()'>Start</button><button class='stop' onclick='stopit()'>Stop</button><button class='reset' onclick='resetit()'>Reset</button></div><p class='small'>Live stream uchun Start bosing. Webcam uchun 0 yozing. Local video uchun to'liq path kiriting. Sanash: boxga olingan unique transportlar.</p></section>
<aside class='card'><h2>🤖 AI Chat Assistant</h2><div id='chat'></div><div class='row'><input id='q' placeholder='Savol: nechta transport aniqlandi? FPS qancha? Sanash qanday ishlaydi?' onkeydown='if(event.key==="Enter")ask()'><button onclick='ask()'>Ask</button></div><h3>📊 Live DataFrame</h3><div id='eventsTable'>No data yet.</div><div class='row'><button onclick='location.href="/download_report"'>Download CSV</button></div><h3>⚙️ Status</h3><pre id='status'>Loading...</pre></aside>
</div>
<script>
function msg(c,t){{let box=document.getElementById('chat');let d=document.createElement('div');d.className='msg '+c;d.innerHTML='<b>'+(c==='user'?'You':'Assistant')+':</b> '+t;box.appendChild(d);box.scrollTop=box.scrollHeight;}}
async function start(){{let f=new FormData();f.append('source',document.getElementById('source').value);await fetch('/start',{{method:'POST',body:f}});document.getElementById('video').src='/video_feed?ts='+Date.now();}}
async function stopit(){{await fetch('/stop',{{method:'POST'}})}} async function resetit(){{await fetch('/reset',{{method:'POST'}})}}
async function ask(){{let q=document.getElementById('q').value.trim();if(!q)return;msg('user',q);document.getElementById('q').value='';let r=await fetch('/chat',{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify({{question:q}})}});let j=await r.json();msg('bot',j.answer)}}
async function tick(){{let r=await fetch('/stats');let s=await r.json();count.innerText=s.total_count;fps.innerText=s.fps;frames.innerText=s.frame_number;events.innerText=s.events;status.innerText=JSON.stringify(s,null,2);let er=await fetch('/events');let e=await er.json();if(!e.length){{eventsTable.innerText='No data yet.';return}}let h='<table><tr><th>ID</th><th>Track</th><th>Type</th><th>Conf</th><th>Time</th></tr>';e.slice(-10).reverse().forEach(x=>h+=`<tr><td>${{x.event_id}}</td><td>${{x.track_id}}</td><td>${{x.object_type}}</td><td>${{x.confidence}}</td><td>${{x.date_time}}</td></tr>`);eventsTable.innerHTML=h+'</table>';}}
setInterval(tick,1000);tick();msg('bot','Salom! Men BI assistantman. Transportlar boxga olinganda sanaladi, virtual line ko‘rinmaydi. Savol bering.');
</script></body></html>
"""

@app.get('/', response_class=HTMLResponse)
def home(): return HTML

@app.post('/start')
def start(source: str = Form(...)):
    src = source.strip() or config.DEFAULT_SOURCE
    PROCESSOR.start_background(src)
    return {'ok': True}

@app.post('/stop')
def stop(): PROCESSOR.stop(); return {'ok': True}

@app.post('/reset')
def reset(): PROCESSOR.reset(); return {'ok': True}

@app.get('/stats')
def stats(): return JSONResponse(STATE.snapshot())

@app.get('/events')
def events():
    with STATE.lock: return JSONResponse(STATE.events[-100:])

@app.post('/chat')
def chat(req: ChatRequest): return {'answer': answer_question(req.question)}

def gen():
    while True:
        with STATE.lock:
            frame = STATE.latest_frame_jpeg
        if frame is None:
            time.sleep(.08); continue
        yield b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame + b'\r\n'
        time.sleep(.025)

@app.get('/video_feed')
def video_feed(): return StreamingResponse(gen(), media_type='multipart/x-mixed-replace; boundary=frame')

@app.get('/download_report')
def download_report():
    if not os.path.exists(config.REPORT_PATH):
        PROCESSOR.reset()
    return FileResponse(config.REPORT_PATH, filename='vehicle_events.csv', media_type='text/csv')
