from pipeline import *
import wave
from unittest.mock import patch

cfg=json.loads((ROOT/'config.json').read_text())
cfg['hotwords']=['魔搭']
cfg['fixed']={'欢迎大家来到魔搭社区进行体验':'Welcome to the ModelScope community!'}
(ROOT/'demo.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2))
def simulated(frames,words):
    with patch('pipeline.webrtcvad.Vad') as vad:
        vad.return_value.is_speech.side_effect=frames
        return list(segments(np.full(len(frames)*FRAME,10000,np.int16),
                             lambda x:dict(lang='zh',text=next(words)),cfg))
on,off=[True],[False]
assert simulated(on*80+off*25,iter(['正常']))[0]['silence_ms']==400
assert simulated(on*403+off*15,iter(['正常']))[0]['silence_ms']==200
assert simulated(on*520,iter(['甲','乙']))[0]['end_s']==10
held=simulated(on*50+off*25+on*50+off*23,iter(['因为','因为天气好']))
assert len(held)==1 and len(held[0]['attempts'])==2
assert simulated(on*50+off*470,iter(['因为','因为']))[0]['reason']=='cap'
print('5 segmentation tests passed')
def save(name,blocks):
    with wave.open(str(ROOT/name),'wb') as w:
        w.setparams((1,2,16000,0,'NONE','NONE'))
        w.writeframes(np.concatenate(blocks).astype('<i2').tobytes())
en,zh=[audio(ROOT/f'sv/test_wavs/{lang}.wav','0')[0] for lang in ['en','zh']]
gap=np.zeros(16000,np.int16)
save('mixed.wav',[en,gap,zh,gap])
if (ROOT/'hot.wav').is_file():
    save('hold.wav',[audio(ROOT/'hot.wav','auto')[0],gap,zh,gap])
