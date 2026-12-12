# 聲情對照｜雙模態情緒分析

我們把一段錄音轉成文字，再比對說話的語氣和文字情緒，找出值得回聽的落差。

**把 [AI_START.md](AI_START.md) 下載後傳給 AI。** 它會先問你負責哪一組、想做什麼。也可以直接說你需要什麼。

> 我是 C，現在要收錄音，請帶我做第一步。

換成自己的代號與任務即可。只交錄音可直接看 [A](data/RECORDING.md#a) ／ [B](data/RECORDING.md#b) ／ [C](data/RECORDING.md#c) ／ [D](data/RECORDING.md#d)，用手機就能完成。

[安裝與操作](TEAM.md) · [實驗架構與方法](EXPERIMENTS.md) · [簡報用圖](report/experiment-design.svg) · [分工與提交](OWNERS.md)

<details>
<summary>需要程式才下載或更新</summary>

先接受私人儲存庫邀請。第一次下載可用 Code → Download ZIP 解壓縮，或執行以下兩行。

```sh
git clone https://github.com/jerry-wu-1/nlp-emotion.git
cd nlp-emotion
```

已用 Git 下載的人，在專案裡用 `git status` 確認位於 `main` 且沒有待提交修改，再用 `git pull --ff-only` 更新。

</details>

<details>
<summary>展開詳細指令、測試數據與各組講稿</summary>

**目前有 60 句文字的四組實測資料。** [查看基準結果](report/benchmarks/summary.csv)。40 段錄音的部分已有台詞、標註與評測程式，實際結果待收音後產生。

![真實網頁輸入一段語音，查看語氣與文字分數](report/screenshots/audio.png)


## 可選功能：emotion2vec+ 第二語音模型（實驗版）

這項功能在[獨立開發分支](https://github.com/jerry-wu-1/nlp-emotion/tree/feature/speech-emotion-evidence-ui-20261212) 中，**預設關閉**，不影響已完成的 60 句文字實驗或原本的 SenseVoice 融合結果。第一次使用須下載額外模型。建議先用 base／CPU，避免 RTX 4070 8GB 顯存與 SenseVoice 同時載入造成不足。

在 Windows PowerShell、專案根目錄操作：

```powershell
# 若使用此開發分支，先確認 git status 沒有尚未提交的修改
git fetch origin
git switch feature/speech-emotion-evidence-ui-20261212

# 首次下載／驗證第二模型（只下載 emotion2vec+，不用重載其他模型）
$env:EMOTION2VEC_MODEL = "base"
$env:EMOTION2VEC_DEVICE = "cpu"
.\.venv\Scripts\python.exe scripts/download_models.py --emotion-only

# 開啟第二模型並用比較模式（原本融合判讀不變）
$env:MOCK_ASR = "0"
$env:MOCK_TEXT = "0"
$env:MOCK_FUSION = "0"
$env:EMOTION2VEC_ENABLED = "1"
$env:EMOTION2VEC_FUSION = "compare"
.\.venv\Scripts\python.exe app.py
```

開啟 `http://127.0.0.1:7860`，錄音後會看到原本的 SenseVoice 情緒及融合結果，下面另外顯示 emotion2vec+ 各類情緒分數與兩個語音模型是否同屬正／中／負方向。**分數屬於第二模型自身的分類輸出，不能與 SenseVoice 分數混加。**

如果想試**雙模型保守融合**，在啟動前改成 `$env:EMOTION2VEC_FUSION = "consensus"`：兩個語音模型的正／中／負方向相同時沿用既有融合結果，不同時改為「無法判讀」R0。模型失敗或無法比較時保留原結果。這是新增的**規則式試驗**，沒有經過 40 段錄音驗證，不能直接宣稱準確率更高。長音檔的第二模型只讀前 30 秒。

若要恢復原版行為：`$env:EMOTION2VEC_ENABLED = "0"` 並重新啟動 `app.py`。若切換回 main，須先在 Git 分支上處理好自己的修改，不要強制覆蓋組員程式。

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

**只跑文字實驗**可跳過語音模型、FFmpeg 和 Gradio，直接使用下一節的文字實驗。要在網頁實測文字，請同時安裝 app 和 text 套件，執行 `python app.py --text-only`，切到「文字分類實驗」。這個模式只模擬語音，`--demo` 則會連文字一起模擬。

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

四位組員依[個人錄音單](data/RECORDING.md)各錄十段，放進 `data/eval_audio/`。C 核對[評測清單](data/eval_set.csv)與實際錄音，先跑第一行檢查。40 段齊全、標註複核、關閉模擬開關後再跑第二行。結果放在 `eval/results/`，詳見[如何看懂混淆矩陣與誤判](EXPERIMENTS.md#audio)。

```bash
python scripts/check_recordings.py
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

</details>
