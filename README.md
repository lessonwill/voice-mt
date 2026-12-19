# Voice MT · 树莓派 5 离线中英同传

连续朗读时，程序会分段更新暂译，在停顿或达到 10 秒后输出定稿。相同编号的暂译可能随上下文变化。中文未完句会继续收音，最长仍为 10 秒，强切可能截断单词。

## 已部署的树莓派

在 SSH 中运行 `tail -f ~/translation.log` 查看原文和译文。可用 `systemctl --user status voice-mt-live` 查看服务。程序只写文字日志，不保存话筒音频。日志包含谈话内容，请自行管理保留时间。

## 从源码部署

测试环境为 Raspberry Pi 5、Debian 12 ARM64、Python 3.11。以下命令在仓库根目录运行。

```bash
sudo apt install python3-venv alsa-utils ffmpeg cmake g++ git
python3 -m venv venv
venv/bin/pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1
git clone https://github.com/VoxNexusAI/voxnexus-mt.cpp.git ../voxnexus-test/voxnexus-mt.cpp
cmake -S ../voxnexus-test/voxnexus-mt.cpp -B ../voxnexus-test/voxnexus-mt.cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build ../voxnexus-test/voxnexus-mt.cpp/build -j 3 --target voxnexus-mt-cli
```

请按各模型的授权要求单独获取权重。仓库中不含模型、密钥或录音。

1. 解压 [SenseVoice Small](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17.tar.bz2)，把解压目录命名为 `sv`。确认其中有 `model.int8.onnx`、`tokens.txt` 及 `test_wavs`。
2. 将 [Contextual Paraformer-Large](https://www.modelscope.cn/models/iic/speech_paraformer-large-contextual_asr_nat-zh-cn-16k-common-vocab8404-onnx) 中的 `model_quant.onnx`、`model_eb.onnx`、`am.mvn` 和 `tokens.json` 放到 `para/`。
3. 将 [VoxNexus-MT-0.6B Q4_0](https://huggingface.co/voxnexusai/VoxNexus-MT-0.6B-GGUF) 放到 `../voxnexus-test/VoxNexus-MT-0.6B-Q4_0.gguf`。Python 使用 ctypes 调用原生库，升级时需核对 models.py 中的结构体与 voxnexus-mt.h。

## 运行

```bash
venv/bin/python checks.py
venv/bin/python pipeline.py mixed.wav
venv/bin/python live.py mixed.wav
arecord -l
venv/bin/python live.py
```

最后一条命令启动话筒，按 Ctrl+C 停止。已运行后台服务时避免重复启动。默认设备为 `plughw:UACDemoV10,0`，软件增益为 +13.5 dB。更换话筒时按 arecord 输出修改 live.py 中的设备和增益。

后台运行可用以下命令。该临时服务不会在重启后自行恢复。

```bash
systemd-run --user --unit=voice-mt-live --collect --property=Restart=on-failure --property=RestartSec=4 --property=UMask=0077 --working-directory="$PWD" --setenv=OPENBLAS_NUM_THREADS=1 "$PWD/venv/bin/python" -u "$PWD/live.py"
tail -f ~/translation.log
# 停止服务
systemctl --user stop voice-mt-live
```

## 配置和测试

修改 `config.json` 后重新启动。SenseVoice 自动判语种，英文直接译成中文，其余语音交由 Paraformer 按中文转写并译成英文。只针对中英两种语言测试过。

- `hotwords` 中每个中文热词为 1 到 10 个词表字符。
- `fixed` 仅在定稿时按整段原文精确匹配。示例见 demo.json。
- `unfinished` 配置中文未完句后缀。

WebRTC VAD 使用 20 ms 帧和 −15 dBFS 启动门限。停顿 400 ms 切段，满 8 秒后缩短至 200 ms。暂译约每 2 秒重算，负载高时会跳过暂译，VoxNexus 按生成进度输出。

checks.py 运行五个断句检查并重建 demo.json、mixed.wav。如需测试中文续收，将[中文热词样音](https://www.modelscope.cn/models/iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch)中的 asr_example_hotword.wav 另存为 hot.wav 后再运行检查生成 hold.wav。
