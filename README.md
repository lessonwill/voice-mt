# Voice MT · 树莓派离线中英同传
**Offline Chinese–English interpreting on Raspberry Pi 5**

对着 USB 话筒连续朗读，在 SSH 终端查看原文和译文。程序会在说话过程中更新暂译，停顿后给出定稿。模型安装完成后，识别和翻译都在树莓派本地运行。

Speak into a USB microphone and follow the transcript and translation over SSH. Drafts update while you speak. A pause triggers a final translation. Once the models are installed, speech recognition and translation run locally on the Pi.

```text
#1 定稿 中→英  今天下午三点开会
#1 定稿 译文  There's a meeting at 3 p.m. today.
```

## 查看实时字幕 · Follow live translations

服务运行时，在 SSH 终端执行以下命令。同一编号的“暂译”可能修订，以“定稿”为准。

With the service running, use this command over SSH. Lines marked **暂译** are drafts. **定稿** replaces earlier drafts with the same segment number.

```bash
tail -f ~/translation.log
```

话筒模式只保存文字，日志会持续追加。请按需清理包含谈话内容的日志。

Microphone audio stays in memory. The text log grows as you speak and contains conversation history. Manage its retention accordingly.

## 安装 · Installation

测试环境为树莓派 5、Debian 12 ARM64 和 Python 3.11。以下命令在仓库根目录执行。

Tested on Raspberry Pi 5 with Debian 12 ARM64 and Python 3.11. Run these commands from the repository root.

```bash
sudo apt install python3-venv alsa-utils ffmpeg cmake g++ git
python3 -m venv venv
venv/bin/pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1
git clone https://github.com/VoxNexusAI/voxnexus-mt.cpp.git ../voxnexus-test/voxnexus-mt.cpp
cmake -S ../voxnexus-test/voxnexus-mt.cpp -B ../voxnexus-test/voxnexus-mt.cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build ../voxnexus-test/voxnexus-mt.cpp/build -j 3 --target voxnexus-mt-cli
```

### 模型文件 · Model files

请按各模型的许可条款单独下载权重。路径相对于仓库根目录。

Download each model separately under its own license terms. All paths are relative to the repository root.

| 模型 / Model | 目标目录 / Directory | 所需文件 / Required files |
|---|---|---|
| [SenseVoice Small][sv] | `sv/` | `model.int8.onnx`, `tokens.txt`, `test_wavs/` |
| [Contextual Paraformer-Large][para] | `para/` | `model_quant.onnx`, `model_eb.onnx`, `am.mvn`, `tokens.json` |
| [VoxNexus-MT-0.6B][mt] | `../voxnexus-test/` | `VoxNexus-MT-0.6B-Q4_0.gguf` |

将 SenseVoice 解压目录重命名为 `sv`。升级 VoxNexus 原生库时，请核对 `models.py` 的 ctypes 结构体与 `voxnexus-mt.h`。

Rename the extracted SenseVoice folder to `sv`. When upgrading the native VoxNexus library, check the ctypes structures in `models.py` against `voxnexus-mt.h`.

## 试运行 · Test and run

`checks.py` 执行五项断句检查并重建 `demo.json` 和 `mixed.wav`。第二条命令按文件处理，第三条按原速回放，便于观察暂译更新。

`checks.py` runs five segmentation checks and regenerates `demo.json` and `mixed.wav`. The second command processes the file offline. The third replays it at normal speed to demonstrate draft updates.

```bash
venv/bin/python checks.py
venv/bin/python pipeline.py mixed.wav
venv/bin/python live.py mixed.wav
```

要测试中文未完句，将[中文样音][sample]中的 `asr_example_hotword.wav` 保存为 `hot.wav`，再运行检查生成 `hold.wav`。

To test an unfinished Chinese sentence, save `asr_example_hotword.wav` from the [sample files][sample] as `hot.wav` and rerun the checks to generate `hold.wav`.

### USB 话筒 · USB microphone

先用 `arecord -l` 查看设备。默认设备为 `plughw:UACDemoV10,0`，软件增益为 +13.5 dB。请根据话筒调整 `live.py` 中的设备和增益。

List capture devices with `arecord -l`. The default device is `plughw:UACDemoV10,0` with +13.5 dB of software gain. Adjust the device and gain in `live.py` for your microphone.

```bash
arecord -l
venv/bin/python live.py
```

按 Ctrl+C 停止前台进程。请勿同时启动前台进程和后台服务。

Press Ctrl+C to stop the foreground process. Run only one microphone instance at a time.

### 后台服务 · Background service

以下命令启动临时用户服务，重启系统后需重新启动。

Start a transient user service with the command below. Run it again after a reboot.

```bash
systemd-run --user --unit=voice-mt-live --collect --property=Restart=on-failure --property=RestartSec=4 --property=UMask=0077 --working-directory="$PWD" --setenv=OPENBLAS_NUM_THREADS=1 "$PWD/venv/bin/python" -u "$PWD/live.py"
systemctl --user status voice-mt-live
```

停止服务 · Stop the service

```bash
systemctl --user stop voice-mt-live
```

## 配置 · Configuration

编辑 [config.json](config.json) 后重新启动程序。示例见 [demo.json](demo.json)。

Restart the program after editing [config.json](config.json). See [demo.json](demo.json) for examples.

| 字段 / Field | 中文 | English |
|---|---|---|
| `hotwords` | 中文热词，每项 1 至 10 个词表字符 | Chinese terms with 1–10 characters from the vocabulary |
| `fixed` | 定稿时按整段原文精确匹配指定译文 | Exact full-segment translations applied only at finalization |
| `unfinished` | 命中这些中文句尾时继续收音 | Chinese suffixes that defer finalization |

## 工作方式与限制 · Behavior and limits

SenseVoice 判断语种并转写英文。其他语音交给 Paraformer 按中文转写，再译成英文。仅测试过中英文。VoxNexus 在生成译文时逐步输出，暂译约每 2 秒重算一次，负载高时可能跳过更新。

SenseVoice detects the language and transcribes English. All other speech goes to Paraformer for Chinese transcription and English translation. Only English and Chinese have been tested. VoxNexus streams text as it generates it. Drafts refresh roughly every two seconds, with some updates skipped under load.

WebRTC VAD 使用 20 ms 帧，启动门限为 −15 dBFS。通常停顿 400 ms 后断句，片段达到 8 秒后缩短为 200 ms。即使中文句子未完，10 秒也会强制切片，可能截断词语。

WebRTC VAD uses 20 ms frames and a −15 dBFS start threshold. A 400 ms pause ends a segment. After eight seconds, the pause threshold drops to 200 ms. The ten-second hard limit can split a word even when a Chinese sentence is unfinished.

[sv]: https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17.tar.bz2
[para]: https://www.modelscope.cn/models/iic/speech_paraformer-large-contextual_asr_nat-zh-cn-16k-common-vocab8404-onnx
[mt]: https://huggingface.co/voxnexusai/VoxNexus-MT-0.6B-GGUF
[sample]: https://www.modelscope.cn/models/iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch
