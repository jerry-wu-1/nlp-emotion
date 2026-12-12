# 組員操作手冊

**只要錄音或準備報告，可以直接用手機打開連結。** 想試網頁就做第 1、2 節。要跑實驗再選第 3 或 4 節，已經裝好完整環境的同學直接看[實驗架構與實作步驟](EXPERIMENTS.md)。

| 我負責 | 先看這裡 | 最後要交什麼 |
|---|---|---|
| A 語音與部署 | [A 錄音單](data/RECORDING.md#a) · [程式](src/asr_sensevoice.py) · [講稿](report/A_asr_deploy.md) | 原始標籤和解析後欄位對照、環境與耗時紀錄、轉錄或語氣誤判案例 |
| B 文本情緒 | [B 錄音單](data/RECORDING.md#b) · [前處理](src/text_preprocess.py) · [模型](src/text_sentiment.py) · [講稿](report/B_text_conclusion.md) | 四組準確率和 Macro-F1、繁簡差異、反諷誤判案例 |
| C 融合與評測 | [C 錄音單](data/RECORDING.md#c) · [融合規則](src/fusion.py) · [評測](eval/run_eval.py) · [講稿](report/C_motivation_fusion.md) | 核對 40 段錄音、兩個門檻的結果和混淆矩陣、誤判原因 |
| D 網頁與整合 | [D 錄音單](data/RECORDING.md#d) · [介面](app.py) · [串接](src/pipeline.py) · [講稿](report/D_app_demo.md) | 示範流程、分段耗時、錯誤畫面及備用影片 |

[全部錄音台詞](data/RECORDING.md) · [實驗設計與流程圖](EXPERIMENTS.md) · [文字實驗數據](report/benchmarks/summary.csv) · [Git 分支與合併](OWNERS.md)

## 1　取得程式

接受 GitHub 私庫邀請，使用受邀帳號登入。只想執行可以選 **Code → Download ZIP**，完整解壓縮後開啟含 `app.py` 的資料夾。要共同編輯建議用 Git。第一次在想存放專題的位置開終端機，執行以下兩行。

```sh
git clone https://github.com/jerry-wu-1/nlp-emotion.git
cd nlp-emotion
```

已用 Git 下載的人，在原資料夾執行 `git status`。若位於 `main` 且沒有待提交修改，用 `git pull --ff-only` 更新。若在自己的分支或有修改，先看[分工與 Git 操作](OWNERS.md)，不要刪掉原資料夾。

**準備環境**　在 VS Code 選「檔案 → 開啟資料夾」，找到 `app.py` 後選「終端機 → 新增終端機」。建議用 [Python 3.12](https://www.python.org/downloads/)。初次在自己的電腦建立 `.venv`，已有環境可略過建立步驟。

**Windows PowerShell**　以下指令都指定專案的 Python，無須啟用 PowerShell 腳本或更改系統 PATH。

```powershell
py -3.12 --version
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

**macOS / Linux**　建立後啟用環境。之後每次重開終端機，在專案內再執行一次 `source .venv/bin/activate`。

```bash
python3.12 --version
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

下文與實驗手冊的 Python 指令預設為 Windows。**macOS / Linux 啟用後將每行開頭的 `.\.venv\Scripts\python.exe` 換成 `python`**。實驗手冊另列 macOS / Linux 的環境變數指令。新電腦需自行安裝套件，模型第一次使用才會下載。

## 2　試用網頁，不用顯示卡或錄音

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements/app.txt
.\.venv\Scripts\python.exe app.py --demo
```

1. 看到 `Running on local URL` 後，從**執行程式的電腦**開啟 [http://127.0.0.1:7860](http://127.0.0.1:7860)。這個網址只連到自己的電腦。
2. 看右上角「模擬資料 · 語音、文字」。在「語音與文字」選「稱讚與遲到」，按「查看判讀」，預期看到 R3 疑似反諷。換「沒有說話」應顯示 R0 無法判讀。[看示範畫面](report/screenshots/demo.png)
3. 切到「文字分類實驗」，輸入一句話並按「分析文字」。這個模式只用關鍵字模擬分數，正式數據請用第 3 節。
4. 操作時讓終端機保持開啟。切換模式前先回到終端機按 **Ctrl+C**。若 7860 被占用，在啟動指令後加 `--port 7861`，改開 [http://127.0.0.1:7861](http://127.0.0.1:7861)。

只想驗證 C 的規則，已裝 Python 就能執行下列指令。預期依序看到 R1、R1、R2、R3、R4、R0。這六個情境只用於檢查程式流程。

```powershell
.\.venv\Scripts\python.exe -m eval.run_eval --mock
```

## 3　用真實 AI 分析文字

**只跑 60 句實驗**可直接安裝文字套件，不需 FFmpeg 或語音模型。若已有完整環境就從 `--smoke` 開始。預計之後要用 NVIDIA 跑語音的同學，先依第 4 節選好 PyTorch，避免重裝。

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements/text.txt
.\.venv\Scripts\python.exe -m eval.eval_text --smoke
.\.venv\Scripts\python.exe -m eval.eval_text
```

第一次需連網。程式依序載入兩個模型，顯示 `Device set to use cpu` 是預期行為。等到「結果已寫入」後，打開 `eval/text_results/summary.csv`，應有四列，每列 `n=60`。[查看計分與判讀方式](EXPERIMENTS.md#text)

**想在網頁自由輸入句子**，需同時裝第 2 節的介面和本節文字套件。下面的設定只在這次啟動的程式內生效，離開後不影響正式錄音實驗。

```powershell
.\.venv\Scripts\python.exe app.py --text-only
```

打開 [本機網頁](http://127.0.0.1:7860)。右上角應只列出「模擬資料 · 語音」。切到「文字分類實驗」，分別測「今天考試過了，好開心！」和「太棒了，今天又要重做整份報告。」觀察正中負分數、實際送入模型的文字和模型名稱。[看實測畫面](report/screenshots/text.png)

## 4　啟動完整系統

這一步適合要測麥克風、上傳音檔或跑 40 段評測的組員。先確認 `ffmpeg -version` 可執行。若尚未安裝，Windows 可執行 `winget install --id Gyan.FFmpeg --exact --source winget` 後重開終端機。macOS 已有 Homebrew 可用 `brew install ffmpeg`。第一次下載模型需連網並保留數 GB 空間。

**選擇 PyTorch**　已安裝並測過 GPU 的電腦直接跳到「安裝其餘套件」。同學用一般 Windows 或 Linux x86-64 電腦只需 CPU 時，可先執行下列一行。macOS 跳過這行。

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cpu
```

本組 RTX 4070 主機採用的安裝方案為 PyTorch 與 TorchAudio 2.7.1 的 cu118 組合。其他 NVIDIA 電腦請依自己的驅動選用[官方配套版本](https://pytorch.org/get-started/previous-versions/)，專案接受 `2.6 ≤ 版本 < 2.9`。兩個套件需同版。

**安裝其餘套件**　已裝完整套件的同學可直接從 `pip check` 開始。請在新開的終端機執行，避免沿用先前手動設的模擬模式。

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe scripts/check_env.py
.\.venv\Scripts\python.exe scripts/download_models.py
.\.venv\Scripts\python.exe app.py
```

1. 應看到「基礎環境檢查通過」和語音、文字模型已載入。這裡預載語音模型、VAD 和目前選用的一個文字模型，跑兩種文字模型請用第 3 節。
2. 進入[本機網頁](http://127.0.0.1:7860)，確認右上角是 **實際模型**。在「語音與文字」上傳短 WAV 或 MP3，也可切換麥克風、允許存取、錄一句話並停止。按「開始分析」。
3. 展開「查看原始標籤與執行細節」。對照逐字稿、語氣、正中負分數、規則編號、模型名稱及各階段耗時。[看實測畫面](report/screenshots/audio.png)
4. 還沒收到組員錄音，可以先下載 [SenseVoice 官方中文音檔](https://huggingface.co/FunAudioLLM/SenseVoiceSmall/blob/main/example/zh.mp3) 測試。正式評測依[錄音實驗步驟](EXPERIMENTS.md#audio)執行。

## 5　遇到問題先看這裡

| 現象 | 處理方式 |
|---|---|
| 找不到 `app.py` 或 `requirements/app.txt` | 確認終端機在專案根目錄。Windows 執行 `Get-ChildItem` 應同時看到 `app.py`、`src` 和 `requirements` |
| 找不到 `py -3.12` 或 `.venv` | Windows 用 `py -0p` 查看有沒有 Python 3.12，再回第 1 節建立環境 |
| 私庫顯示 404 或 clone 失敗 | 確認已接受邀請、GitHub 使用受邀帳號、網址為 `jerry-wu-1/nlp-emotion` |
| `ModuleNotFoundError` | 確認 pip 與執行程式都使用本專案的 `.venv`，重跑所選模式的安裝指令 |
| 下載模型中斷 | 確認網路、磁碟空間與終端機第一個錯誤，重試同一指令。只想彩排可先用示範版 |
| 畫面仍寫「模擬資料」 | 按 Ctrl+C，按實驗手冊清除模擬開關，再執行 `app.py`，不要加 `--demo` |
| 沒有麥克風或權限被拒 | 先改用檔案上傳。單檔最多 30 MB，解碼後為 0.2～300 秒 |
| 想重跑或交結果 | 先備份本次輸出。新一輪會寫到同名檔案。請交實驗設定、摘要和誤判例，錄音與憑證留在授權範圍內 |
