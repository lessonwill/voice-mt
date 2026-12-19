import ctypes as C
import json, re
from pathlib import Path
import numpy as np
import kaldi_native_fbank as knf
import onnxruntime as ort
import sherpa_onnx

ROOT = Path(__file__).resolve().parent

class ASR:
    def __init__(self, words):
        self.sv = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(ROOT/'sv/model.int8.onnx'), tokens=str(ROOT/'sv/tokens.txt'),
            num_threads=3, language='auto', use_itn=True)
        folder = ROOT/'para'
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = 3
        opt.inter_op_num_threads = 1
        opt.add_session_config_entry("session.intra_op.allow_spinning", "0")
        def session(name):
            return ort.InferenceSession(str(folder/name), opt, providers=['CPUExecutionProvider'])
        self.bb = session('model_quant.onnx')
        self.eb = session('model_eb.onnx')
        self.tokens = json.loads((folder/'tokens.json').read_text())
        self.cmvn = np.array([line.split()[3:-1] for line in (folder/'am.mvn').read_text().splitlines()
                              if line.startswith('<LearnRateCoef>')],dtype=np.float32)
        assert self.cmvn.shape == (2,560)
        self.set_words(words)

    def set_words(self, words):
        ids = {s:i for i,s in enumerate(self.tokens)}
        if any(not w or len(w)>10 or any(c not in ids for c in w) for w in words):
            raise ValueError('热词须为词表内的 1 至 10 个字符')
        seq = [[ids[c] for c in w] for w in words]+[[1]]
        idx = np.array([len(w)-1 for w in seq],np.int32)
        padded = np.array([w+[0]*(10-len(w)) for w in seq],np.int32)
        emb = self.forward(self.eb,padded)[0]
        self.bias = emb[idx,np.arange(len(seq))][None]

    @staticmethod
    def forward(net,*args):
        return net.run(None,{x.name:a for x,a in zip(net.get_inputs(),args,strict=True)})

    def sense(self, pcm):
        s = self.sv.create_stream()
        s.accept_waveform(16000, pcm.astype(np.float32)/32768)
        self.sv.decode_stream(s)
        return s.result.lang.strip('<|>'), s.result.text.strip()

    def para(self,pcm):
        opts = knf.FbankOptions()
        opts.frame_opts.window_type='hamming'
        opts.frame_opts.dither=0
        opts.mel_opts.num_bins=80
        bank=knf.OnlineFbank(opts)
        bank.accept_waveform(16000,pcm.astype(np.float32).tolist())
        n=bank.num_frames_ready
        if n==0: return ''
        f=np.stack([bank.get_frame(i) for i in range(n)])
        indices=np.arange(0,n,6)[:,None]+np.arange(-3,4)
        x=f[indices.clip(0,n-1)].reshape(-1,560)
        x=((x+self.cmvn[0])*self.cmvn[1]).astype(np.float32)
        logits,length=self.forward(self.bb,x[None],np.array([len(x)],np.int32),self.bias)[:2]
        pieces=[self.tokens[i] for i in logits[0,:int(length.flat[0])].argmax(-1) if i not in (0,1,2)]
        return re.sub(r'(?<=[a-zA-Z]) (?=[^a-zA-Z])|(?<=[^a-zA-Z]) ', '', ' '.join(pieces).replace('@@ ', '')).strip()

class Params(C.Structure):
    _fields_=[(name,C.c_int) for name in ('threads','batch','gpu','input','output')]+[
        ('penalty',C.c_float),('mmap',C.c_bool),('poll',C.c_int)]
class Result(C.Structure):
    _fields_=[('text',C.c_char_p),('nin',C.c_int),('nout',C.c_int),('truncated',C.c_bool)]+[
        (k,C.c_double) for k in ('encode','first','decode','total')]

class MT:
    def __init__(self):
        home=ROOT.parent/'voxnexus-test'
        lib=self.lib=C.CDLL(str(home/'voxnexus-mt.cpp/build/bin/libvoxnexus-mt.so'))
        lib.voxnexus_mt_default_params.restype=Params
        p=lib.voxnexus_mt_default_params()
        p.threads,p.batch=2,4
        self.ctx=C.c_void_p()
        if lib.voxnexus_mt_init(bytes(home/'VoxNexus-MT-0.6B-Q4_0.gguf'),C.byref(p),C.byref(self.ctx)):
            raise RuntimeError('MT init failed')

    def translate(self,text,lang):
        src,dst=(b'en',b'zh') if lang=='en' else (b'zh',b'en')
        r=Result()
        try:
            if self.lib.voxnexus_mt_translate(self.ctx,text.encode(),src,dst,C.byref(r)) or r.truncated:
                raise RuntimeError('MT failed or truncated')
            return r.text.decode()
        finally:
            self.lib.voxnexus_mt_result_free(C.byref(r))
    def close(self):
        if self.ctx:
            self.lib.voxnexus_mt_free(self.ctx)
            self.ctx=None
