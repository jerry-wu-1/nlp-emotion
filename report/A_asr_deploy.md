# A　語音辨識與部署

> 原 NLP 版的語音模組與實測紀錄。深度學習版另擷取標籤選出前的分數，詳見[四種方法比較](../README.md#compare)。

## 上台說明

使用者提供錄音後，FFmpeg 先把第一條音軌轉成每秒 16,000 個取樣點的單聲道波形。系統接受 0.2 至 300 秒的音檔，避免極短輸入及長時間占用主機。FunASR 以 FSMN-VAD 找出有人說話的區間，單段長度上限為 30 秒。SenseVoiceSmall 接著輸出逐字稿、語言、情緒和聲音事件。

我們負責音訊轉換、模型重用、標籤解析、合併規則和錯誤回報。模型第一次載入後便留在同一個 Python 程序中。第一次請求可能包含下載和初始化時間，所以報告執行時間時應分開記錄第一次與後續請求。

例如用測試字串 `<|zh|><|ANGRY|><|Speech|><|withitn|>你太厲害了！` 測試解析器，會得到下列欄位。這是人工設計的測資，無法用來證明模型辨識準確率。

| 欄位 | 解析結果 | 後續用途 |
|---|---|---|
| language | zh | 標明語言 |
| text | 你太厲害了！ | 交給 B 分析文字 |
| speech_emotion | ANGRY | 交給 C 比對語氣 |
| events | Speech | 介面顯示事件 |
| raw_output | 完整原文（含標籤） | 核對解析結果 |

## 網頁語音情緒判讀依據

正式網頁會在最終判讀與文字分數中間顯示「語音模型 · SenseVoiceSmall」資訊卡。它直接讀取原始輸出中的 `<|HAPPY|>`、`<|NEUTRAL|>` 等標籤，列出每種情緒的出現次數，並說明本組採用的「非中立優先、次數最多、同票先出現」彙整規則；若是模擬模式，卡片會另行標示。音訊事件也會列出，但不參與情緒投票。

FunASR 的 `generate()` 直接提供情緒標籤。標籤次數無法當成情緒機率。深度學習版另外讀取 SenseVoiceSmall 選標籤前的分數，搭配 emotion2vec+ 與文字模型，供 F、I、L19 比較。

## CPU 實跑記錄

下列資料來自 Linux x86_64、Python 3.12.16、PyTorch 2.8.0+cpu、FunASR 1.4.29 與 FFmpeg 7.1.6。使用 [SenseVoiceSmall 中文範例](https://huggingface.co/FunAudioLLM/SenseVoiceSmall/blob/3847d57b6bdf2dd8875cb1508d2af43d80a16bf7/example/zh.mp3) 和 [FSMN-VAD](https://huggingface.co/funasr/fsmn-vad/tree/df20e6b30c653645fa4ff125cacfcabd1020a669) 本機權重，設定 `ASR_DEVICE=cpu`、`OMP_NUM_THREADS=2`、`MKL_NUM_THREADS=2`。時間為單次觀察，包含音訊解碼和呼叫模型的時間，未包含檔案下載。

| 輸入 | 實測結果 | 語音模組耗時 |
|---|---|---:|
| 官方範例 5.616 秒，首次推論 | zh、NEUTRAL、Speech | 8,657 ms |
| 同一程序再次分析同一檔案 | 與首輪逐字稿、標籤一致 | 448 ms |
| 重複播放 10 次，每次後補一秒靜音，總長 66.16 秒 | 回傳 5 組標籤，10 次內容均有保留，語言變為 yue | 4,549 ms |
| 2 秒低音量白噪音 | nospeech、UNKNOWN、空逐字稿，無錯誤 | 另開程序測試 |

短檔的原始輸出為 `<|zh|><|NEUTRAL|><|Speech|><|withitn|>开放时间早上9点至下午5点。`。在重複播放的長檔中，原始語言標籤從 zh 變成 yue，時間也由阿拉伯數字轉成中文數字。長短檔內容相同，但切段和上下文可能影響輸出，因此保留原始標籤供檢查。單一範例的重複錄音只能測試切段流程，不能視為十位獨立受試者或語氣辨識準確率的證據。

## 可重現的兩項問題與驗證

1. 同一個輸出可能含多段情緒。只讀第一個標籤會漏掉後面的變化。我們保留原始輸出，用正規表示式找出全部標籤，優先選取已知且非中立的眾數，同票取先出現者。已知情緒全為中立時回傳 NEUTRAL，完全沒有可用情緒則回傳 UNKNOWN。`test_merge_segments` 測試先中立、後開心、難過、再開心的情況，預期結果為 HAPPY。這是組內簡化規則，可能放大短暫情緒。
2. 使用者可能上傳立體聲、不同取樣率的音檔或純靜音。`test_downmix_and_resample` 用一秒 44.1 kHz 雙聲道 WAV 確認送進模型的陣列恰有 16,000 個取樣值。`test_silence_short_and_corrupt` 確認全零靜音回傳 nospeech、UNKNOWN 及空逐字稿，損壞和過短的檔案則提供錯誤訊息。這些測試會實際呼叫 FFmpeg，語音模型部分以替身驗證呼叫流程。

## 如何重現

從專案根目錄依 README 建立環境、安裝相同版本的 torch 和 torchaudio 及系統 FFmpeg，接著執行以下指令。

```sh
python scripts/check_env.py
python -m unittest tests.test_asr -v
python scripts/download_models.py
python scripts/download_models.py --emotion-only
python app.py --offline
```

`ASR_DEVICE` 預設為 `auto`。可用 CUDA 時會選 `cuda:0`，其他情況使用 CPU。若顯示卡記憶體不足，可先設 `ASR_DEVICE=cpu` 再重啟。若只想先下載語音模型，可使用 `python scripts/download_models.py --asr-only`。首次載入需要網路，請在展示電腦實際試跑錄音。模型快取不會隨 Git 專案轉移。已有完整本機權重時，可先把 `ASR_MODEL_DIR`、`VAD_MODEL_DIR` 分別設為 SenseVoiceSmall 和 FSMN-VAD 的模型資料夾（含 `configuration.json`、`config.yaml`、`model.pt` 等檔案），再啟動程式。

## 實際評測需補上的證據

- 記錄 Python 版本、裝置、模型版本、同一音檔初次及再次推論耗時，附環境檢查和操作截圖。
- 從 C 的評測集選出逐字稿正確但語氣誤判的錄音，並和逐字稿出錯的錄音分開討論。保留檔案代號、預期語氣、原始標籤、最後判讀與可能原因。不要用模擬資料冒充實測。
- [SenseVoice 官方說明](https://github.com/QwenAudio/SenseVoice#usage) 提供模型呼叫範例。[授權說明](https://github.com/QwenAudio/SenseVoice#license) 分別列出程式碼和模型權重的條款。專案不附第三方基礎模型權重。已附本組訓練的 [F、I、L19 推論權重](../src/phase3_weights.json)。
