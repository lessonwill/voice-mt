import argparse, json, math, resource, subprocess, time
from pathlib import Path
import numpy as np
import webrtcvad
from models import ROOT, ASR, MT

RATE=16000
FRAME=320

def audio(path, gain):
    data=subprocess.check_output(['ffmpeg','-nostdin','-v','error','-i',str(path),
        '-ac','1','-ar','16000','-f','s16le','-'])
    x=np.frombuffer(data,dtype='<i2')
    if gain=='auto':
        # File test calibration. Fit strongest 20 ms frame to -12 dBFS.
        f=x[:len(x)//FRAME*FRAME].astype(float).reshape(-1,FRAME)
        peak=np.sqrt((f*f).mean(1)).max(initial=1)
        gain=min(24,-12-20*math.log10(peak/32768))
    return np.clip(x.astype(float)*10**(float(gain)/20),-32768,32767).astype(np.int16),float(gain)

def reason(length,quiet,held,eof):
    if length>=500: return 'cap'
    if eof: return 'eof'
    if quiet>=(10 if length>=400 else 20) and not held: return 'pause'

def segments(x,recognize,cfg):
    vad=webrtcvad.Vad(2)
    threshold=32768*10**(-15/20)
    start=None
    quiet=0
    held=False
    carry=False
    candidate=None
    last=0
    attempts=[]
    for pos in range(0,len(x),FRAME):
        part=x[pos:pos+FRAME]
        end=pos+len(part)
        speech=vad.is_speech(part.tobytes().ljust(640,b'\0'),RATE)
        if start is None:
            if not speech:
                carry=False
                candidate=None
                continue
            if candidate is None: candidate=pos
            if not carry and np.sqrt(np.mean(part.astype(float)**2))<threshold: continue
            start=max(last,candidate-10*FRAME,pos-499*FRAME)
            candidate=None
            quiet=0
            held=False
            carry=False
        quiet=0 if speech else quiet+1
        if speech: held=False
        why=reason((end-start)//FRAME,quiet,held,end==len(x))
        if not why: continue
        cut=max(start+FRAME,end-max(0,quiet-5)*FRAME)
        result=recognize(x[start:cut])
        attempts.append(result)
        if (why=='pause' and result['lang'] in ('zh','yue') and result['text']
            and result['text'].rstrip('，。！？、,!? ').endswith(tuple(cfg['unfinished']))):
            held=True
            continue
        yield dict(start_s=start/RATE,end_s=end/RATE,reason=why,
                   silence_ms=quiet*20,attempts=attempts)
        attempts=[]
        last=end
        start=None
        carry=why=='cap' and speech

def now():
    return time.monotonic_ns()/1e6

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('files',nargs='+',type=Path)
    ap.add_argument('--config',type=Path,default=ROOT/'config.json')
    ap.add_argument('--gain',default='0',help='gain in dB or auto for offline calibration')
    args=ap.parse_args()
    cfg=json.loads(args.config.read_text())
    start=now()
    asr=ASR(cfg['hotwords'])
    mt=MT()
    print(json.dumps(dict(load_ms=round(now()-start,1))),flush=True)
    def recognize(samples):
        t=now()
        lang,sv=asr.sense(samples)
        u=now()
        text=sv if lang=='en' else asr.para(samples)
        return dict(lang=lang,text=text,sv_text=sv,sv_ms=round(u-t,1),
                    para_ms=round(now()-u,1) if lang!='en' else 0)
    try:
        for path in args.files:
            samples,gain=audio(path,args.gain)
            t=now()
            cpu=time.process_time()
            count=0
            for row in segments(samples,recognize,cfg):
                a=row['attempts'][-1]
                text=a['text']
                fixed=cfg['fixed']
                u=now()
                if not text: out,route='','empty'
                elif text in fixed: out,route=fixed[text],'fixed'
                else: out,route=mt.translate(text,a['lang']),'model'
                row.update(file=path.name,translation=out,route=route,mt_ms=round(now()-u,1))
                print(json.dumps(row,ensure_ascii=False),flush=True)
                count+=1
            elapsed=now()-t
            print(json.dumps(dict(file=path.name,segments=count,gain_db=round(gain,2),
                duration_s=round(len(samples)/RATE,3),compute_ms=round(elapsed,1),
                cpu_share_pct=round((time.process_time()-cpu)*25000/max(elapsed,0.01),1),
                peak_mib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,1))),flush=True)
    finally:
        mt.close()

if __name__=='__main__':
    main()
