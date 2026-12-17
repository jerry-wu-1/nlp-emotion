# 聲情對照｜雙模態情緒分析

本專題將同一段語音分別進行「**語氣情緒分析（聲學路）**」與「**逐字稿情緒分析（文本路）**」，再透過可解釋的融合規則與可選的雙語音模型加權機制，找出「說了什麼」與「聽起來怎樣」之間的一致或落差，協助使用者回聽確認值得注意的對話片段。

> **組員快速入口**：[AI 助手指引](AI_START.md) · [安裝與操作手冊](TEAM.md) · [實驗架構與方法](EXPERIMENTS.md) · [簡報用圖](report/experiment-design.svg) · [分工與 Git 規範](OWNERS.md) · [錄音台詞（A/B/C/D）](data/RECORDING.md)

![真實網頁輸入一段語音，查看語氣與文字分數](report/screenshots/audio.png)

---

## 一、專案內容與系統架構

### 核心功能（Gradio 三分頁網頁）

1. **語音與文字**：上傳音檔或使用麥克風錄音（上限 30 MB、長度 0.2～300 秒），同時呈現：
   - **融合判讀（R0～R4）**：支援「原始模式／啟動設定（`compare` / `consensus`）」與「**加權融合（`weighted`）**」，可在介面上即時調整 SenseVoice 與 emotion2vec+ 權重滑桿。
   - **三張模型證據卡**：`SenseVoiceSmall` 原始情緒標籤統計、`emotion2vec+` 多類機率分布（選用）、文字模型（`XLM-RoBERTa` / `DistilBERT`）正／中／負分數條。
   - **補充觀察卡（不參與融合）**：聲音特徵統計（音高、能量、停頓、中文語速）與文字表面線索（情緒詞、否定詞、轉折詞、標點）。
   - **頁內歷史紀錄與執行細節**：保留本頁最近 20 筆分析方便對照同一句不同語氣，並可展開查看原始標籤與分段耗時（ms）。
2. **文字分類實驗**：單獨輸入一句中文，檢查 OpenCC 繁簡轉換結果、模型三類分數與推論耗時。
3. **自動評測**：自動讀取本機評測結果（`eval/results/predictions.csv` 與 `eval/text_results/predictions.csv`；若本機尚未重跑文字評測，則讀取專案基準 `report/benchmarks/predictions.csv`），呈現準確率、Macro-F1、衝突精確率／召回率／F1、FP/FN 與 4×4 混淆矩陣。

### 模組分工與程式地圖

| 分工模組 | 採用的現成模型／工具 | 本組實作重點 | 程式碼與報告 |
|---|---|---|---|
| **A 語音辨識** | FFmpeg、FunASR、FSMN-VAD、SenseVoiceSmall | 共用 16 kHz 單聲道解碼（`AudioSource`）、長度／靜音檢查、正規表示式標籤解析、多段非中立眾數合併、模型單例快取 | [src/asr_sensevoice.py](src/asr_sensevoice.py) · [A 報告](report/A_asr_deploy.md) |
| **A+ 第二語音（選用）** | FunASR、`emotion2vec_plus_base` / `large` | 前 30 秒截斷保護、9 類機率正規化校驗、與 SenseVoice 方向一致性比對 | [src/emotion2vec_plus.py](src/emotion2vec_plus.py) |
| **B 文本情緒** | OpenCC、Transformers、`XLM-RoBERTa`、`DistilBERT` | 清除殘留標籤、`s2twp` 繁體顯示／`t2s` 簡體推論、反向標籤編號統一對應、CPU 512-token 推論、60 句 2×2 評測 | [src/text_preprocess.py](src/text_preprocess.py) · [src/text_sentiment.py](src/text_sentiment.py) · [eval/eval_text.py](eval/eval_text.py) · [B 報告](report/B_text_conclusion.md) |
| **C 融合與評測** | pandas、scikit-learn、matplotlib | 語氣極性映射、文字低信心門檻（預設 `0.60`）、R0～R4 規則、共識模式與語音加權融合（含自動回退）、40 段批次評測與儀表板統計 | [src/fusion.py](src/fusion.py) · [eval/run_eval.py](eval/run_eval.py) · [eval/metrics.py](eval/metrics.py) · [C 報告](report/C_motivation_fusion.md) |
| **D 介面與整合** | Gradio、NumPy、TorchAudio、pyngrok | 資料合約、獨立模擬開關、五段耗時追蹤、聲學與文字補充觀察、頁內 20 筆歷史紀錄、三分頁介面與選用密碼分享 | [app.py](app.py) · [src/pipeline.py](src/pipeline.py) · [src/contracts.py](src/contracts.py) · [src/explain_features.py](src/explain_features.py) · [src/evaluation_ui.py](src/evaluation_ui.py) · [D 報告](report/D_app_demo.md) |

### R0～R4 融合判讀規則

- **語氣極性映射**：`HAPPY` → 正面；`SAD / ANGRY / FEARFUL / DISGUSTED` → 負面；`NEUTRAL / SURPRISED` → 中立。
- **文字門檻**：融合階段將文字最高分 `< 0.60` 暫作中立（文字模型本身的原始分數保留不變）。
- **判讀分類**：
  - **R0（`UNDETERMINED` 無法判讀）**：無語音、空白逐字稿、語氣未知、模型錯誤，或 `consensus` 模式下兩語音模型方向衝突。
  - **R1（`CONSISTENT` 情緒一致）**：文字與語氣同正或同負。
  - **R2（`NEUTRAL_FLAT` 中立）**：至少一邊中立（含文字信心低於門檻）。
  - **R3（`CONFLICT` 疑似反諷）**：文字正面、語氣負面。
  - **R4（`CONFLICT` 可能苦笑或自嘲）**：文字負面、語氣正面。

> 畫面上的百分比為各自模型的分類分數，**不能**解讀為「反諷機率」；出現衝突代表兩路訊號有落差，仍需回聽原音並結合上下文判斷。

---

## 二、從頭部署指南

### 前置需求

- **作業系統**：Windows 10/11、macOS 或 Linux
- **Python**：**3.11 或 3.12**（專案已於 Python 3.11 / 3.12 實測通過）
- **FFmpeg**：執行完整語音模式與錄音解碼時必須安裝並加入系統 `PATH`
- **硬碟與網路**：完整模式首次下載 AI 模型需連網並預留數 GB 磁碟空間（支援 CPU；若有 NVIDIA GPU 可安裝 CUDA 版 PyTorch 加速語音推論）

### 步驟 1：取得專案原始碼

先接受 GitHub 私人儲存庫邀請，再於終端機複製專案（或使用 GitHub 的 **Code → Download ZIP** 解壓縮）：

```bash
git clone https://github.com/jerry-wu-1/nlp-emotion.git
cd nlp-emotion
```

若要使用含 `emotion2vec+`、語音加權融合與自動評測頁的開發分支：

```bash
git fetch origin
git switch feature/speech-emotion-evidence-ui-20261212
```

已複製過專案者，請先在專案根目錄執行 `git status` 確認沒有未提交修改，再用 `git pull --ff-only` 更新。

### 步驟 2：建立 Python 虛擬環境（`.venv`）

#### Windows PowerShell

```powershell
# 若系統有安裝 py 啟動器，使用 Python 3.12（或 3.11）
py -3.12 -m venv .venv
# 若提示找不到 py（例如 Microsoft Store 版 Python），請改用：
# python3.11 -m venv .venv   或   python3.12 -m venv .venv

.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

#### macOS / Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

> 下文若寫 `python`，在 Windows PowerShell 請使用 `.\.venv\Scripts\python.exe`（或先執行 `.\.venv\Scripts\Activate.ps1`）；在 macOS / Linux 請先執行 `source .venv/bin/activate`。

### 步驟 3：選擇安裝模式

依你的使用目的選擇下列其中一種模式即可：

| 模式 | 需安裝內容 | 適用情境 |
|---|---|---|
| **1. 快速示範（免模型）** | `requirements/app.txt` | 6 個固定情境測試介面與 R0–R4 規則，免下載 AI 模型 |
| **2. 純文字實驗** | `requirements/text.txt`（加 `app.txt` 可開網頁） | 執行 60 句文字基準評測或在網頁測試文字分類（CPU） |
| **3. 完整系統（推薦）** | FFmpeg + PyTorch + `requirements.txt` | 麥克風錄音、上傳音檔、雙語音模型、融合、自動評測與完整網頁 |

#### 模式 1：快速示範（免下載模型）

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements/app.txt
.\.venv\Scripts\python.exe app.py --demo
```

開啟 [http://127.0.0.1:7860](http://127.0.0.1:7860)，確認右上角顯示「模擬資料 · 語音、文字」，點選「稱讚與遲到」可觀察 **R3**、「沒有說話」可觀察 **R0**。按 `Ctrl+C` 停止（若 7860 被占用可加 `--port 7861`）。

#### 模式 2：純文字實驗（僅 CPU）

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements/text.txt
.\.venv\Scripts\python.exe -m eval.eval_text --smoke
.\.venv\Scripts\python.exe -m eval.eval_text
```

若想在網頁「文字分類實驗」分頁自由輸入句子（同時需安裝 `requirements/app.txt`）：

```powershell
.\.venv\Scripts\python.exe app.py --text-only
```

#### 模式 3：完整系統（語音 + 文字 + 融合 + 網頁 + 評測）

**1. 安裝系統 FFmpeg**（裝完後請**重新開啟終端機／VS Code**，執行 `ffmpeg -version` 確認有輸出）：

- Windows PowerShell：
  ```powershell
  winget install --id Gyan.FFmpeg --exact --source winget
  ```
- macOS（Homebrew）：
  ```bash
  brew install ffmpeg
  ```

**2. 先安裝 PyTorch 與 TorchAudio**（版本須符合 `2.6 ≤ 版本 < 2.9` 且兩者同版；macOS 可直接跳第 3 步）：

- **Windows / Linux 使用 NVIDIA GPU**（請依驅動對照 [PyTorch 官方版本表](https://pytorch.org/get-started/previous-versions/)；本專案已在 RTX 4070 / RTX 3050 實測 `2.7.1+cu118`）：
  ```powershell
  .\.venv\Scripts\python.exe -m pip install torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu118
  ```
- **Windows / Linux 僅使用 CPU**：
  ```powershell
  .\.venv\Scripts\python.exe -m pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cpu
  ```

**3. 安裝其餘專案套件並驗證基礎環境**：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe scripts/check_env.py
```

確認輸出 `No broken requirements found.` 與 `基礎環境檢查通過。`（若有 NVIDIA GPU 也會顯示 CUDA 裝置名稱）。

### 步驟 4：下載與預載 AI 模型

#### 標準下載方式

```powershell
# 預載 SenseVoiceSmall、FSMN-VAD 與 XLM-RoBERTa
.\.venv\Scripts\python.exe scripts/download_models.py

# （選用）若要啟用第二語音模型 emotion2vec+，另行預載：
$env:EMOTION2VEC_MODEL = "base"
$env:EMOTION2VEC_DEVICE = "cpu"
.\.venv\Scripts\python.exe scripts/download_models.py --emotion-only
```

#### 實務排雷：ModelScope 下載過慢與 Windows 中文路徑

FunASR 預設從 ModelScope 下載 `SenseVoiceSmall` 與 `FSMN-VAD`。若在台灣連線速度過慢，可改從 HuggingFace 下載到**純英文路徑**（**注意：Windows 上 SentencePiece 無法讀取含中文的路徑如 `OneDrive\桌面\`**，請放在使用者快取目錄 `C:\Users\<你的帳號>\.cache\nlp-emotion-models\`）：

```powershell
# 1. 從 HuggingFace 下載 SenseVoiceSmall 與 FSMN-VAD 到純英文目錄
.\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('funasr/fsmn-vad', local_dir=r'C:\Users\$env:USERNAME\.cache\nlp-emotion-models\fsmn-vad'); snapshot_download('FunAudioLLM/SenseVoiceSmall', local_dir=r'C:\Users\$env:USERNAME\.cache\nlp-emotion-models\SenseVoiceSmall')"

# 2. 永久設定使用者環境變數（設定後重開終端機／VS Code 生效）
[Environment]::SetEnvironmentVariable("ASR_MODEL_DIR", "C:\Users\$env:USERNAME\.cache\nlp-emotion-models\SenseVoiceSmall", "User")
[Environment]::SetEnvironmentVariable("VAD_MODEL_DIR", "C:\Users\$env:USERNAME\.cache\nlp-emotion-models\fsmn-vad", "User")

# 3. 驗證模型皆可正常載入
.\.venv\Scripts\python.exe scripts/download_models.py
```

### 步驟 5：啟動網頁系統

#### 深度學習版｜原版規則、F、I、L19 同時比較

在專案目錄使用本機已快取的 SenseVoiceSmall、FSMN-VAD、emotion2vec+ base 與 XLM-RoBERTa 啟動。

```powershell
.\.venv\Scripts\python.exe app.py --offline
```

開啟 [本機網頁](http://127.0.0.1:7860)，上傳或錄製 **30 秒內**的短句，按「開始分析」。同一份語音和文字結果會產生四欄判讀。手動加權只改變上方判讀，方便與固定的四欄對照。

| 方法 | 如何判讀聲文關係 |
| --- | --- |
| 原版規則 | 使用 SenseVoice 語氣標籤和文字分類，保留 0.60 門檻與 R0～R4。 |
| F | 以 11 維分數輸入基礎 MLP（11 → 32 → 3）。 |
| I | 語音與文字各自編碼，再加入 8 個聲文交互特徵，經 MLP 分類。輔助任務只用於訓練。 |
| L19 | 以相同的 11 維分數加上 8 個交互特徵做線性分類。 |

11 個輸入包含兩個語音模型各自的正面、中立、負面與未分配分數，以及文字的三類分數。SenseVoice 直接讀取選擇情緒標籤前的分數。8 個交互特徵是各語音模型正負分數與文字正負分數的兩兩乘積。模型取最高分類別，分數代表本句的分類結果，無法據此比較整體準確率。

網頁固定使用第三階段第 1 輪、種子 11、完整反比加權、依早停組 Macro-F1 選出的回合（F 26、I 17、L19 16），每個方法各一份權重。推論程式見 [dl_fusion.py](src/dl_fusion.py)，[權重](src/phase3_weights.json) 含原始檔雜湊及回合。這是單一組合的示範，整體表現仍以多輪實驗為準。

超過 30 秒時，emotion2vec+ 只取前 30 秒，網站保留原版規則並暫停三個模型的比較。缺少必要分數、模型版本不符或模擬模式時也不會補造結果。比較需要 `TEXT_MODEL=xlmr`、`TEXT_SCRIPT=cn` 與 `EMOTION2VEC_MODEL=base`，這些都是預設值。若使用自訂快取目錄，可指定 `ASR_MODEL_DIR`、`VAD_MODEL_DIR` 與 `EMOTION2VEC_MODEL_DIR`。

#### 一般啟動（缺少快取時可能下載基礎模型）

```powershell
.\.venv\Scripts\python.exe app.py
```

#### 手動指定語音模型設定（比較／共識／網頁加權滑桿）

```powershell
$env:MOCK_ASR = "0"
$env:MOCK_TEXT = "0"
$env:MOCK_FUSION = "0"
$env:EMOTION2VEC_ENABLED = "1"
$env:EMOTION2VEC_FUSION = "compare"   # 預設 compare；改為 consensus 可測試保守共識（衝突時判 R0）
.\.venv\Scripts\python.exe app.py
```

啟動後開啟 [http://127.0.0.1:7860](http://127.0.0.1:7860)，確認右上角顯示「**實際模型**」即可錄音或上傳音檔測試（可先用 [SenseVoice 官方中文範例](https://huggingface.co/FunAudioLLM/SenseVoiceSmall/blob/main/example/zh.mp3) 測試，預期逐字稿為「開放時間早上9點至下午5點。」與 `NEUTRAL`）。

- 放在 `data/demo_samples/` 的 WAV、MP3、WEBM 最多會有 6 段顯示於網頁「示範音檔」區，請只放入已取得授權的音檔。
- 使用 `app.py` 啟動真實語音模式時預設啟用 `emotion2vec+`。若只需原版規則，可在啟動前設定 `$env:EMOTION2VEC_ENABLED = "0"`。

---

## 三、驗收測試與實驗評測

### 離線自動化測試

```powershell
.\.venv\Scripts\python.exe -m unittest discover -v
.\.venv\Scripts\python.exe -m eval.run_eval --mock
```

### 實驗一：文本情緒 2×2 評測（B）

使用 [60 句自編測資](data/text_cases.csv)（正／中／負各 20 句），比較 DistilBERT 與 XLM-RoBERTa 搭配繁／簡輸入共 240 筆預測：

```powershell
.\.venv\Scripts\python.exe -m eval.eval_text --smoke
.\.venv\Scripts\python.exe -m eval.eval_text
```

專案基準結果（詳見 [summary.csv](report/benchmarks/summary.csv)、[predictions.csv](report/benchmarks/predictions.csv)、[errors.csv](report/benchmarks/errors.csv) 與 [B 報告](report/B_text_conclusion.md)）：

| 文字模型 | 繁體輸入（準確率 / Macro-F1） | 簡體輸入（準確率 / Macro-F1） |
|---|---:|---:|
| DistilBERT | 35/60（58.33% / 0.531） | 34/60（56.67% / 0.500） |
| XLM-RoBERTa | 54/60（90.00% / 0.898） | **55/60（91.67% / 0.915）** |

因此系統預設採 **XLM-RoBERTa + 簡體推論、台灣繁體顯示**。該組答錯的 5 句包含全部 4 句標記為反諷的例子（例如 N17「太棒了，今天又要重做整份報告。」正面分數達 82.2%）。這 60 句同時用於選模，數字僅描述此批自編測資。

### 實驗二：40 段小組錄音與融合評測（C）

四位組員依 [個人錄音單](data/RECORDING.md) 各錄 10 段放入 `data/eval_audio/`，核對 [eval_set.csv](data/eval_set.csv) 後依序執行：

```powershell
# 1. 檢查缺檔、格式、長度與異常靜音（可加 --speaker B 查單人）
.\.venv\Scripts\python.exe scripts/check_recordings.py

# 2. 關閉模擬開關，執行門檻 0.60 vs 0.70 評測（若同時設 EMOTION2VEC_ENABLED=1 會一併比較加權融合）
$env:MOCK_ASR = "0"; $env:MOCK_TEXT = "0"; $env:MOCK_FUSION = "0"
.\.venv\Scripts\python.exe -m eval.run_eval --compare 0.70 --sense-weight 0.4
```

結果會輸出到 `eval/results/`（`metrics.csv`、`predictions.csv`、`errors.csv`、`confusion.png`），並可在網頁「**自動評測**」分頁即時檢視。**目前尚未收齊 40 段真實錄音，尚未產出最終融合準確率。**

---

## 四、環境變數一覽

| 環境變數 | 預設值 | 說明 |
|---|---|---|
| `ASR_DEVICE` | `auto` | 語音推論裝置：`auto`（優先 CUDA）、`cpu`、`cuda`、`cuda:0` |
| `ASR_MODEL_DIR`、`VAD_MODEL_DIR` | 留空 | 指定本機 `SenseVoiceSmall` 與 `fsmn-vad` 資料夾（Windows 須為純英文路徑） |
| `EMOTION2VEC_ENABLED` | `app.py` 真實模式為 `1`，批次評測為 `0` | 設為 `1` 啟用 `emotion2vec+` 第二語音模型（僅真實語音模式有效，限前 30 秒） |
| `EMOTION2VEC_MODEL` | `base` | `base`（建議，較省資源）或 `large` |
| `EMOTION2VEC_DEVICE` | `cpu` | `cpu`（預設避免佔滿顯存）、`auto`、`cuda`、`cuda:0` |
| `EMOTION2VEC_FUSION` | `compare` | `compare`（不改原判讀，僅對照）或 `consensus`（兩語音方向不同時保守判 R0） |
| `TEXT_MODEL` | `xlmr` | `xlmr`（XLM-RoBERTa）或 `distilbert` |
| `TEXT_SCRIPT` | `cn` | 送入文字模型的字體：`cn`（簡體）或 `tw`（繁體）；畫面始終以台灣繁體顯示 |
| `MOCK_ASR`、`MOCK_TEXT`、`MOCK_FUSION` | `0` | 單獨設為 `1` 可切換對應模組為模擬資料 |

PowerShell 暫時設定範例為 `$env:TEXT_MODEL = "xlmr"`，macOS / Linux 為 `export TEXT_MODEL=xlmr`。模型失敗時系統會回報錯誤，不會自動假冒模擬輸出。

---

## 五、課堂臨時對外分享與隱私授權

- **對外分享（選用）**：預設僅監聽本機 `127.0.0.1`。課堂展示需要臨時公開網址時，可手動執行 `python scripts/run_public.py --provider gradio`，或設定 `NGROK_AUTHTOKEN` 後執行 `python scripts/run_public.py`（可附加 `--demo`）。啟動時須設定一次性展示密碼（帳號 `demo`），結束後按 `Ctrl+C` 關閉通道。
- **隱私與版本控制**　請勿將個人帳密、第三方模型權重、未獲授權的錄音、學號或個人心得提交至 Git（`.gitignore` 已預設忽略 `.venv/`、`models/`、`*.wav`、`eval/results/` 等）。
- **第三方模型授權**　此分支只附本組訓練的 F、I、L19 融合推論權重。第三方基礎模型的使用條款請參見 [SenseVoice](https://github.com/QwenAudio/SenseVoice)、[emotion2vec](https://github.com/ddlBoJack/emotion2vec)、[DistilBERT](https://huggingface.co/lxyuan/distilbert-base-multilingual-cased-sentiments-student) 與 [XLM-RoBERTa](https://huggingface.co/cardiffnlp/twitter-xlm-roberta-base-sentiment)。
