import json, os, queue, subprocess, threading, sys, time, ctypes as C
from collections import deque
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
import webrtcvad
from pipeline import ASR, MT, ROOT, reason
from models import Result

os.umask(0o077)
replay = len(sys.argv)>1
log = sys.stdout if replay else (Path.home()/'translation.log').open('a', encoding='utf8', buffering=1)
def emit(line):
    stamp = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%m-%d %H:%M:%S')
    print(f'[{stamp}] {line}', file=log, flush=True)

cfg = json.loads((ROOT/'config.json').read_text())
asr = ASR(cfg['hotwords'])
mt = MT()
callback = C.CFUNCTYPE(C.c_bool,C.c_char_p,C.c_void_p)

def stream(text,lang,label,final):
    if final and text in cfg['fixed']:
        emit(label+cfg['fixed'][text])
        return
    src,dst = (b'en',b'zh') if lang=='en' else (b'zh',b'en')
    previous = ''
    @callback
    def update(data,_):
        nonlocal previous
        current=data.decode()
        if current.startswith(previous):
            print(current[len(previous):],end='',file=log,flush=True)
        else:
            print('\n'+label+current,end='',file=log,flush=True)
        previous=current
        return True
    r=Result()
    stamp=datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%m-%d %H:%M:%S')
    print(f'[{stamp}] {label}',end='',file=log,flush=True)
    try:
        status=mt.lib.voxnexus_mt_translate_stream(mt.ctx,text.encode(),src,dst,update,None,C.byref(r))
        if status or r.truncated:
            print(' [未完成]',end='',file=log)
        elif r.text.decode()!=previous:
            update(r.text,None)
    finally:
        print(file=log,flush=True)
        mt.lib.voxnexus_mt_result_free(C.byref(r))

frames = queue.Queue(1500)
source = (['ffmpeg','-v','error','-re','-i',sys.argv[1],'-ac','1','-ar','16000','-f','s16le','-']
          if replay else ['arecord','-q','-D','plughw:UACDemoV10,0','-t','raw',
                        '-f','S16_LE','-c','1','-r','16000','--period-time=20000'])
mic = subprocess.Popen(source,stdout=subprocess.PIPE)
def capture():
    try:
        while True:
            raw = mic.stdout.read(640)
            if len(raw)!=640: break
            frames.put(raw,timeout=1)
    finally:
        frames.put(None)

threading.Thread(target=capture,daemon=True).start()
vad = webrtcvad.Vad(2)
pre = deque(maxlen=45)
buf = []
held = carry = False
quiet = 0
ready = False
number = 0
gain = 1 if replay else 10**(13.5/20)
while True:
    raw = frames.get(timeout=6)
    if raw is None and replay: break
    if raw is None: raise RuntimeError('USB input stopped')
    if not ready:
        emit('回放开始' if replay else 'USB 话筒已就绪，流式中英互译已启动')
        ready = True
    part = np.clip(np.frombuffer(raw,'<i2').astype(np.float32)*gain,
                   -32768,32767).astype('<i2')
    speech = vad.is_speech(part.tobytes(),16000)
    if not buf:
        pre.append(part)
        if not speech:
            carry = False
            continue
        if not carry and np.mean(part.astype(float)**2)<32768**2*10**(-15/10):
            continue
        buf = list(pre)
        number += 1
        next_preview = len(buf)+60
        prev_text = ''
        pre.clear()
        carry = False
    else:
        buf.append(part)
    quiet = 0 if speech else quiet+1
    if speech: held = False
    why = reason(len(buf),quiet,held,False)
    if not why:
        if quiet or len(buf)<next_preview or len(buf)>405 or frames.qsize()>8: continue
        why='preview'
        next_preview=len(buf)+100
    final=why!='preview'
    try:
        pcm = np.concatenate(buf[:len(buf)-max(0,quiet-5)])
        lang,sv = asr.sense(pcm)
        text = sv if lang=='en' else asr.para(pcm)
        if (why=='pause' and lang in ('zh','yue') and
            text.rstrip('，。！？、,!? ').endswith(tuple(cfg['unfinished']))):
            held=True
            continue
        if text and (final or text!=prev_text):
            direction = '英→中' if lang=='en' else '中→英'
            label=f'#{number} '+('定稿' if final else '暂译')
            emit(f'{label} {direction}  {text}')
            stream(text,lang,label+' 译文  ',final)
            prev_text=text
    except Exception as exc:
        emit('本段处理失败 '+type(exc).__name__)
    if not final: continue
    carry = why=='cap' and speech
    buf, quiet, held = [], 0, False
