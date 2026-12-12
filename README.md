# 聲情對照 · 雙模態情緒分析

輸入一段錄音，同時查看語音情緒、逐字稿、文字正中負分數與判讀原因。當文字和語氣方向相反，系統會標出值得回聽的地方。「疑似反諷」是一項規則提示，不能直接證明說話人的意圖。

**第一次打開專案**　想快速了解操作可先跑示範版。想看第二章講稿、文字模型結果與問答，直接開啟 [應用介紹與文本實驗](report/B_text_conclusion.md)。要一起維護程式，請閱讀 [組員 Git 操作](OWNERS.md)。

![真實網頁輸入一段語音，查看語氣與文字分數](report/screenshots/audio.png)

## 1　選擇啟動方式

在 VS Code 開啟包含 `app.py` 的專案根目錄，選「終端機 → 新增終端機」。已經取得專案的人不需再執行 git init。使用 Python 3.11 或 3.12，以下以 3.12 為例。

| 模式 | 安裝套件 | 能做什麼 |
|---|---|---|
| 示範 | requirements/app.txt | 6 個固定情境，模擬語音與文字，執行真正的融合規則。不用下載 AI 模型 |
| 文字實驗 | requirements/text.txt | 執行 2 模型 × 2 種文字形式的自動評測，模型使用 CPU |
| 完整 | requirements.txt 加系統 FFmpeg | 錄音、上傳、文字分類、規則融合、評測與網頁 |

### Windows PowerShell 快速示範

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements/app.txt
.\.venv\Scripts\python.exe app.py --demo
```

### macOS 快速示範

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements/app.txt
python app.py --demo
```

開啟 [http://127.0.0.1:7860](http://127.0.0.1:7860)。點「稱讚與遲到」觀察 R3，再選「沒有說話」觀察 R0。右上角會標出模擬模式，分數為示範設定。按 Ctrl+C 結束。連接埠已占用可加 `--port 7861`。

## 2　實際模型

使用前面建立的同一個虛擬環境。下列 `python` 均指虛擬環境中的 Python。**Windows 可直接把它寫成 `.\.venv\Scripts\python.exe`**，或在 PowerShell 執行 `.\.venv\Scripts\Activate.ps1` 後使用 `python`。macOS 開新視窗時執行 `source .venv/bin/activate`。

1. 確認終端機可執行 `ffmpeg -version`。缺少時請安裝 [FFmpeg](https://ffmpeg.org/download.html) 並讓系統能從 PATH 找到執行檔。macOS 若已使用 Homebrew，可執行 `brew install ffmpeg`。
2. macOS 可直接執行下面的安裝指令。Windows 或 Linux 若要用 NVIDIA 顯示卡，先參照 [PyTorch 官方版本表](https://pytorch.org/get-started/previous-versions/) 選擇與驅動相容的 torch 和 torchaudio，兩者版本相同。本專案測過 2.8.0 CPU。若只想在 Windows 或 Linux 用 CPU，可先執行 `python -m pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cpu`。
3. 接著安裝其餘套件、檢查環境並預載權重。第一次需要連網，請預留數 GB 磁碟空間和下載時間。

```bash
python -m pip install -r requirements.txt
python -m pip check
python scripts/check_env.py
python scripts/download_models.py
python app.py
```

開啟本機網址，先上傳短 WAV 或 MP3，或選麥克風錄一句話，再按「開始分析」。可用 [SenseVoice 官方中文範例](https://huggingface.co/FunAudioLLM/SenseVoiceSmall/blob/main/example/zh.mp3) 測試。這次實測得到「開放時間早上9點至下午5點。」與 NEUTRAL。再次執行會重用模型。支援上傳至 30 MB，解碼後允許 0.2 至 300 秒。放在 `data/demo_samples/` 的 WAV、MP3、WEBM 最多會有六段列為網頁範例，請只放可以讓訪客存取的錄音。

**只有報告文字部分**可跳過語音模型、FFmpeg 和 Gradio，直接使用下一節的文字實驗。要在網頁實測文字但不下載語音模型，請同時安裝 app 和 text 套件，將 `MOCK_ASR=1` 設好後執行 `python app.py`，切到「文字分類實驗」。此時不要加 `--demo`，避免文字模型也切成模擬。

## 3　驗收及數據

```bash
python -m unittest discover -v
python -m eval.run_eval --mock
```

以上兩行可離線驗證。未裝 NumPy 或 FFmpeg 時，音訊解碼相關測試會略過。網頁與執行時間的實測記錄見 [介面展示](report/D_app_demo.md)。

### 文本實驗 B

```bash
python -m pip install -r requirements/text.txt
python -m eval.eval_text --smoke
python -m eval.eval_text
```

第一輪三句快速檢查，完整評測使用 [60 句自編測資](data/text_cases.csv)，正面、中立、負面各 20 句。已實際完成四組推論。正式重跑會輸出到本機的 `eval/text_results/`，可和 [原始實驗彙整](report/benchmarks/summary.csv)、[240 筆明細](report/benchmarks/predictions.csv)、[誤判清單](report/benchmarks/errors.csv) 對照。

| 文字模型 | 繁體輸入 | 簡體輸入 |
|---|---:|---:|
| DistilBERT | 35/60（58.33%） | 34/60（56.67%） |
| XLM-RoBERTa | 54/60（90.00%） | 55/60（91.67%） |

因此預設採 XLM-RoBERTa 與簡體輸入，仍以台灣繁體顯示。兩種字體僅差一題。四句特別標成反諷的例子，這組都判錯了。這 60 句同時參與模型選擇，數字僅描述該份文字測資。**目前沒有 40 段小組錄音的融合準確率**。

### 語音與融合 C

依照 [錄音腳本](data/eval_set.csv) 分配給四人，每人錄製十段，標準答案先請其他人複核。錄音放在 `data/eval_audio/`，檔名依清單 A01.wav 至 D10.wav。詳細說明見 [規則與評測](report/C_motivation_fusion.md)。備齊音檔並關閉模擬開關後執行下列命令，查看 `eval/results/` 的 CSV 與混淆矩陣。

```bash
python -m eval.run_eval --compare 0.7
```

## 4　程式地圖

| 模組 | 對外入口 | 自行實作 |
|---|---|---|
| A [語音與部署](report/A_asr_deploy.md) | `src/asr_sensevoice.py` 的 transcribe | 使用 FunASR、SenseVoiceSmall、FSMN-VAD。整合 16 kHz 單聲道轉換、標籤解析、合併與模型重用 |
| B [文本情緒](report/B_text_conclusion.md) | `src/text_preprocess.py` 的 normalize 與 `src/text_sentiment.py` 的 predict | OpenCC 清理與繁簡對照、CPU 推論、標籤對應、比較實驗 |
| C [融合與評測](report/C_motivation_fusion.md) | `src/fusion.py` 的 fuse | 語氣對應、文字低信心門檻、R0 至 R4、完整評測 |
| D [介面與整合](report/D_app_demo.md) | `src/pipeline.py` 的 analyze 與 `app.py` | Gradio 介面、資料格式、計時、模擬開關、展示腳本 |

`src/contracts.py` 定義四個模組交接時的欄位。語氣模型與文字模型分開推論，C 在融合時才將最高分低於 0.6 的文字暫作中立。B 保留原始分數。長句只取前 512 個 token，長音檔只呈現一個彙總情緒。

## 5　進階選項

| 環境變數 | 預設 | 用途 |
|---|---|---|
| ASR_DEVICE | auto | 語音優先使用可用的 CUDA，或指定 cpu |
| ASR_MODEL_DIR、VAD_MODEL_DIR | 留空 | 留空時用 FunASR 預設下載，也可指定完整本機模型資料夾，詳見 A 報告 |
| TEXT_MODEL | xlmr | 也可改 distilbert |
| TEXT_SCRIPT | cn | 也可改 tw，畫面始終用台灣繁體 |
| MOCK_ASR、MOCK_TEXT、MOCK_FUSION | 0 | 單獨設為 1 可切換對應模組 |

PowerShell 設定範例為 `$env:MOCK_ASR="1"`，macOS 為 `export MOCK_ASR=1`。改回 0 後重啟。模型失敗時系統會顯示錯誤，不會自動改用假資料。

### 展示給同學

預設只開本機。GitHub 私人儲存庫管理程式碼存取，網頁展示是另一項功能。需要臨時網址時，可手動執行 `python scripts/run_public.py --provider gradio`，或先在本機環境設定 NGROK_AUTHTOKEN 再執行 `python scripts/run_public.py`。依提示設定一次性的展示密碼，帳號為 demo。可附加 `--demo` 分享模擬版。請只分享給預定參與者，完成後按 Ctrl+C 結束。外部通道需要網路及第三方服務，本次僅實測本機網頁。

不要把個人帳密、模型、未獲授權的錄音、學號或個人心得提交 Git。第三方模型使用條款請見 [SenseVoice](https://github.com/QwenAudio/SenseVoice)、[DistilBERT](https://huggingface.co/lxyuan/distilbert-base-multilingual-cased-sentiments-student) 和 [XLM-RoBERTa](https://huggingface.co/cardiffnlp/twitter-xlm-roberta-base-sentiment)。專案不包含模型權重。
