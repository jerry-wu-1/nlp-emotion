# 實驗架構與執行方法

[深度學習版](#learned) · [原版架構](#system) · [文字實驗](#text) · [錄音與融合實驗](#audio) · [展示與計時](#demo) · [交付檢查](#evidence) · [環境安裝](TEAM.md)

<a name="learned"></a>

## 深度學習版　同一段語音如何產生四個結果

```mermaid
flowchart LR
    wav["錄音"] --> sv["SenseVoiceSmall"]
    wav --> ev["emotion2vec+ base"]
    sv -->|逐字稿| nlp["XLM-RoBERTa"]
    sv -->|語氣標籤| rule["原版規則 R0～R4"]
    nlp -->|類別與信心門檻| rule
    sv -->|4 個分數| x["共用 11 個分數"]
    ev -->|4 個分數| x
    nlp -->|3 個分數| x
    x --> f["F 基礎 MLP"]
    x --> mix["另算 8 個聲文乘積"]
    mix --> i["I 雙分支 MLP"]
    mix --> l["L19 線性分類器"]
    rule --> view["聲文關係比較"]
    f --> view
    i --> view
    l --> view
```

1. 依[完整模式](TEAM.md#full)啟動。使用 30 秒內的清楚錄音，讓兩個語音模型處理同一段聲音。
2. 在「聲文關係比較」核對原版規則、F、I、L19。展開「輸入分數與模型設定」，可核對兩組語音各 4 個分數及文字的 3 個分數。[推論程式](src/dl_fusion.py)會保留語音中未分配給正、中、負的部分。
3. F 直接使用這 11 個分數。I 分別處理語音和文字後再加入 8 個交互特徵。L19 用原始 11 個分數和相同 8 個交互特徵做線性分類。[選用的權重與回合](README.md#compare)在網站上固定不變。

網頁呈現單次推論。`eval.run_eval --compare 0.70` 比較規則門檻，可另啟用手動加權。網頁「自動評測」顯示現有評測檔案。這些步驟無法重現 CH-SIMS 的完整訓練或計算三個分類器的整體表現。

## 原 NLP 專題的兩個實驗

文字實驗用 60 句自編文字挑選模型和繁簡格式。錄音實驗規劃用 40 段小組錄音檢查逐字稿、語氣和文字的判讀。以下圖表、A～D 分工與指令僅適用於這兩個實驗。

![兩組實驗的資料、比較條件與評測指標](report/experiment-design.svg)

[開啟簡報用架構圖](report/experiment-design.svg) · [查看文字實測結果](report/benchmarks/summary.csv) · [取得錄音台詞](data/RECORDING.md)

**進度**　60 句的實驗已有可複查的基準。40 段部分已備妥腳本和評測程式，需另收真實錄音。示範頁的六組模擬情境只檢查規則，不列入任何實測指標。

<a name="system"></a>

## 原版規則如何判讀一段錄音

```mermaid
flowchart TD
    clip["D　上傳音檔或麥克風錄音"] --> decode["A　FFmpeg 轉 16 kHz 單聲道"]
    decode --> asr["A　FSMN-VAD 切段，SenseVoiceSmall 辨識"]
    asr --> tone["語氣標籤"]
    asr --> transcript["逐字稿"]
    tone --> polarity["C　語氣對應正面、中立、負面"]
    transcript --> clean["B　清理標籤與 OpenCC 繁簡轉換"]
    clean --> sentiment["B　文字模型輸出三類分數"]
    polarity --> combine["C　套用文字門檻與 R0～R4"]
    sentiment --> combine
    combine --> display["D　網頁顯示判讀原因及耗時"]
    combine --> metrics["C　批次評測與混淆矩陣"]
```

網頁與批次評測共同使用 [pipeline.analyze](src/pipeline.py)。[A](src/asr_sensevoice.py) 從同一段音訊取得逐字稿與語氣。語氣標籤直接給 C，逐字稿經 [B 的清理程序](src/text_preprocess.py) 和[文字模型](src/text_sentiment.py)再給 C。[C](src/fusion.py) 比較兩邊的極性，[D](app.py) 負責操作與呈現。各模組的欄位定義見 [contracts.py](src/contracts.py)。

**課堂例子**　假設 A 聽到「你做得真棒」並回傳 ANGRY，B 給正面 0.65。在 0.60 門檻下，C 會發現正面文字和負面語氣衝突，判為 R3。改成 0.70 時，0.65 低於門檻，融合時文字暫歸中立，改判 R2。這是假設情境，適合解釋一筆結果為何改變。

### 執行前

- 所有指令都在含 `app.py` 的專案根目錄執行。Windows PowerShell 可直接複製。macOS / Linux 先執行 `source .venv/bin/activate`，再將 Python 指令開頭的 `.\.venv\Scripts\python.exe` 換成 `python`。
- 未安裝者先看[組員操作手冊](TEAM.md)。實驗一只需文字套件。實驗二要完整環境、FFmpeg 和組員音檔。先用 `Ctrl+C` 結束正在跑的網頁，可避免重複載入模型。
- 每次重跑會更新同名輸出。若要比較不同版本，先複製上次的結果資料夾並記錄日期與程式版本。若中途失敗，舊檔仍可能存在。以本次成功訊息和檔案更新時間為準。

<a name="text"></a>

## 實驗一　B 比較兩個文字模型與繁簡格式

**要回答的問題**　同一批中文句子，換模型和換繁簡輸入，哪種改變影響比較大？模型容易把哪類句子分錯？

| 實驗設計 | 做法 |
|---|---|
| 資料與標籤 | [text_cases.csv](data/text_cases.csv) 共 60 句。正面、中立、負面各 20 句。`expected` 為預先標註的答案，`kind` 可用來找反諷等案例 |
| 改變的條件 | 模型為 DistilBERT 或 XLM-RoBERTa。輸入為台灣繁體 tw 或簡體 cn |
| 固定的條件 | 同樣 60 個 ID、相同標籤、相同清理程序、CPU 推論、取三類最高分。不套用融合門檻 |
| 評估方式 | 每組各自計算 60 句的準確率、各類 F1 與 Macro-F1。總計 240 筆預測，獨立句子仍是 60 句 |

OpenCC 先用 `s2twp` 統一台灣用詞，得到 tw，再從同一版以 `t2s` 產生 cn。兩個模型的標籤編號順序不同，程式會依各自定義對應到正面、中立、負面。程式使用現成權重推論，沒有用這 60 句重新訓練模型。

### 1　試跑三句

```powershell
.\.venv\Scripts\python.exe -m eval.eval_text --smoke
```

第一次需連網下載兩個模型。每類取第一句，四組合共 12 筆。看到四行 `答對 …/3` 和「結果已寫入」表示完成。某句猜錯仍是有效輸出。試跑存放於 `eval/text_results/smoke/`，僅用來確認流程。

### 2　正式執行

```powershell
.\.venv\Scripts\python.exe -m eval.eval_text
```

確認終端機有 `distilbert/tw`、`distilbert/cn`、`xlmr/tw`、`xlmr/cn`，各自的分母都是 60。若只看到 3，請去掉 `--smoke`。在專案的 `eval/text_results/` 用 Excel 開啟以下檔案。

| 本機檔名 | 查看方式 | 已有基準 |
|---|---|---|
| `summary.csv` | 應有 4 列。先看 `n`、`correct`、`accuracy`、`macro_f1` | [四組摘要](report/benchmarks/summary.csv) |
| `predictions.csv` | 應有 240 列。篩選同一個 `id`，對照四種 `input`、`predicted`、正中負分數及 `latency_ms` | [逐句紀錄](report/benchmarks/predictions.csv) |
| `errors.csv` | 篩選模型、格式及 `kind`，核對 `expected` 和 `predicted`。同一句可能在不同條件下重複出現 | [錯誤清單](report/benchmarks/errors.csv) |

### 3　做兩次公平比較

**準確率**是答對句數除以該組 60 句。單類 F1 同時考慮把其他類錯判進來、把本類漏掉這兩種錯誤。Macro-F1 為正、中、負三個 F1 的算術平均，每類權重相同。

| 基準結果 | 繁體答對 | 簡體答對 | 繁體 Macro-F1 | 簡體 Macro-F1 |
|---|---:|---:|---:|---:|
| DistilBERT | 35/60（58.33%） | 34/60（56.67%） | 0.531 | 0.500 |
| XLM-RoBERTa | 54/60（90.00%） | 55/60（91.67%） | 0.898 | 0.915 |

1. **固定文字格式，換模型。** 以簡體為例，XLM-RoBERTa 多答對 21 句。可在明細篩選 `expected=neutral` 驗證中立句由 2/20 提升至 20/20。
2. **固定模型，換繁簡。** XLM-RoBERTa 使用簡體淨增 1 句。篩選 P20、N12、N18，會發現前兩句由錯變對，第三句由對變錯。DistilBERT 則淨減 1 句。
3. **選一個誤判講原因。** 在 XLM-RoBERTa、cn 篩選 N17「太棒了，今天又要重做整份報告。」預期負面，模型給正面約 82.2%。這個值是正面分類分數，不能拿來當反諷機率。

目前網頁預設 XLM-RoBERTa 與簡體輸入，畫面顯示繁體。上述成績只描述這份兼作模型選擇的自編資料。若要估計新句子的表現，需另收未用於選模的資料。

<a name="audio"></a>

## 實驗二　A、C 比較語氣、逐字稿情緒與融合門檻

**要回答的問題**　同一批錄音，文字信心門檻從 0.60 提高到 0.70，哪些判讀會改變？減少了幾次誤報，又漏掉幾次真正的衝突？

| 實驗設計 | 做法 |
|---|---|
| 評測單位 | 4 位錄音者各 9 句和 1 段安靜環境音。原定一致 12 段、中立 12 段、衝突 12 段、無法判讀 4 段，共 40 段 |
| 改變的條件 | 在**同一次模型輸出**上分別套用文字最高分門檻 0.60 和 0.70 |
| 固定的條件 | 同一批音檔、人工標註、語音辨識結果、XLM-RoBERTa、簡體輸入、語氣對應與融合規則 |
| 所需證據 | 兩種門檻的四類準確率、混淆矩陣、改判檔名、逐字稿和誤判原因 |

### 1　錄音、轉檔和核對標籤

每人開啟自己的錄音單，依指示完成 [A](data/RECORDING.md#a)、[B](data/RECORDING.md#b)、[C](data/RECORDING.md#c) 或 [D](data/RECORDING.md#d) 的 10 段。盡量在同一環境、相近音量與麥克風距離錄製。第 10 段保留 3 秒環境音。取得同意後交給 C。只有實際錄製的音檔可納入這份實驗。

C 將 40 個 WAV 放在 `data/eval_audio/`，不要再多包一層資料夾。若拿到手機錄製的 `B01.m4a`，可在專案根目錄執行以下範例。把輸入路徑和輸出代號換成那一段的實際名稱。`-n` 會保留已存在的輸出檔。

```sh
ffmpeg -n -i "B01.m4a" -ac 1 -ar 16000 -c:a pcm_s16le "data/eval_audio/B01.wav"
```

在看到模型結果以前，請另一位組員回聽並核對[標註表](data/eval_set.csv)。先聽語氣，再單看台詞，記下兩邊極性與預期關係。表演難以分辨時先討論、重錄或記下分歧，確定版本後才跑模型。不要依模型答案修改標註。

| 欄位 | 要檢查什麼 |
|---|---|
| `expected_speech` | 聲音聽起來偏正面、中立或負面 |
| `expected_text` | 單看台詞的文字極性。故意說反話時按腳本的表面用字標註 |
| `expected_verdict` | 兩者關係為一致、中立、衝突或無法判讀 |

注意文字實驗的反諷句可依整句語意標為負面，錄音實驗則刻意分開標註文字表面極性與語氣。解讀時要說清楚兩份資料的標註目標。

### 2　先查缺檔和格式，無須載入 AI

```powershell
.\.venv\Scripts\python.exe scripts/check_recordings.py --speaker B
.\.venv\Scripts\python.exe scripts/check_recordings.py
```

第一行只查 B，可改成 A、C、D。第二行查全組。缺檔時會列出具體檔名。正式評測前應看到使用正式流程解碼、合計 40/40。若顯示只做 PCM WAV 基本檢查，裝好 FFmpeg 和 NumPy 後再查一次。這項工具可找出格式、長度、全靜音台詞等問題，內容和演出仍需人工回聽。

### 3　固定條件後執行一次

Windows PowerShell 直接貼上這一段。設定只影響這個終端機及它啟動的程式。

```powershell
$env:MOCK_ASR = "0"
$env:MOCK_TEXT = "0"
$env:MOCK_FUSION = "0"
$env:EMOTION2VEC_ENABLED = "0"
$env:TEXT_MODEL = "xlmr"
$env:TEXT_SCRIPT = "cn"
.\.venv\Scripts\python.exe -m eval.run_eval --compare 0.70
```

macOS / Linux 可在已啟用虛擬環境的終端機執行以下一行。

```bash
MOCK_ASR=0 MOCK_TEXT=0 MOCK_FUSION=0 EMOTION2VEC_ENABLED=0 TEXT_MODEL=xlmr TEXT_SCRIPT=cn python -m eval.run_eval --compare 0.70
```

確認看到進度從 `[1/40]` 到 `[40/40]`，最後顯示「評測結果已寫入」。若只看到 happy、sad 等六個情境，表示仍在模擬模式。解碼或模型發生錯誤時先排除問題再重跑，不可把執行失敗算成靜音。

### 4　了解 R0～R4 怎麼變成四個類別

HAPPY 對應正面。ANGRY、SAD、FEARFUL、DISGUSTED 對應負面。NEUTRAL 和難以區分正負的 SURPRISED 暫歸中立。有效文字分數**低於**門檻時，只在融合階段暫作中立，等於門檻仍保留原標籤。

| 規則 | 條件 | 混淆矩陣類別 |
|---|---|---|
| R0 | 無語音、無逐字稿或語氣未知等無法比較的情形 | UNDETERMINED 無法判讀 |
| R1 | 文字與語氣同正或同負 | CONSISTENT 一致 |
| R2 | 至少一邊為中立，含低信心轉中立 | NEUTRAL_FLAT 中立 |
| R3 | 文字正面、語氣負面 | CONFLICT 衝突，疑似反諷 |
| R4 | 文字負面、語氣正面 | CONFLICT 衝突，可能自嘲 |

R3 和 R4 共用衝突類別。提示代表兩邊方向有落差，尚不足以確定說話人的意圖。兩個門檻之間可能改判的候選句，文字最高分落在 `0.60 ≤ 分數 < 0.70`。

### 5　打開 `eval/results/` 分析

| 檔案 | 怎麼看 |
|---|---|
| `metrics.csv` | `speech` 與 `text` 分別是語氣和逐字稿文字的極性準確率。原清單各計 36 段，排除 4 段 unknown。`verdict` 與 `alt_verdict` 分別是 0.60 和 0.70 的融合準確率，各計 40 段 |
| `confusion.png` | 左右各一組門檻。每列代表預期類別，每欄代表程式判讀。對角線是答對數，每張矩陣所有格子的總和應為 40 |
| `confusion_verdict.csv`、`confusion_alt_verdict.csv` | 與圖片相同的原始計數。CONFLICT 這一列落在其他欄為漏判，其他列落在 CONFLICT 欄為誤報 |
| `predictions.csv` | 每個檔案一列。用 `verdict` 和 `alt_verdict` 找改判，再查 `confidence`、`text_after_threshold`、`rule`、`alt_rule` 及 `transcript` |
| `errors.csv` | 任一項有效指標出錯就列入，列數不能直接當作單一門檻的融合錯誤數 |

在 Windows 可直接從 PowerShell 列出所有改判的錄音。若沒有輸出，請先確認檔案存在、有 40 列資料，再確認兩種門檻是否得到相同判讀。

```powershell
Import-Csv .\eval\results\predictions.csv |
    Where-Object { $_.verdict -ne $_.alt_verdict } |
    Format-Table filename, expected_verdict, confidence, verdict, alt_verdict -AutoSize
```

**分工分析**　A 先將 `prompt` 和 `transcript` 並排，找出轉錄錯誤，再看 `speech_emotion`。B 檢查三類文字分數。C 比對兩個門檻何時由錯轉對、由對轉錯，以及衝突的誤報和漏判。語氣三分類、文字三分類和融合四分類回答不同問題，不能將三個準確率直接相減，宣稱多模態一定更好。

<a name="demo"></a>

## 展示與計時　D 記錄同一段音檔的第一次與後續耗時

1. 先依[操作手冊](TEAM.md)預載模型。重新啟動正式版，確認「實際模型」。選同一個已獲同意的短音檔，記下長度、裝置和版本。
2. 第一次按「開始分析」記下語音辨識、文字、emotion2vec+、規則融合、融合模型與總耗時。不要重開程式，再按三次，記錄三次總耗時與其中位數。第一次可能含模型初始化，分開呈現。
3. 展開執行細節截圖。介面毫秒數為程式內處理時間，未含瀏覽器上傳時間。若某項為 0 ms，可能是四捨五入。
4. 用不同語氣各說一次「謝謝你喔」，比較兩次的逐字稿、語氣、文字分數和融合提示。這項額外示範獨立記錄，不混入原定 40 段。可另用模擬版展示 R0、R3、R4，畫面上保留模擬標示。

<a name="evidence"></a>

## 交付與重現

在報告附上執行日期、程式版本（Git 專案可用 `git rev-parse --short HEAD`）、Python 及套件版本、CPU 或 GPU、資料筆數與主要設定。用完整環境跑 `.\.venv\Scripts\python.exe scripts/check_env.py` 可快速取得版本資訊。

| 分工 | 交付給報告整合者 |
|---|---|
| A | 一筆原始輸出與解析結果、一筆轉錄或語氣誤判、環境截圖 |
| B | 四組文字指標、同一 ID 的對照、至少一筆反諷或口語誤判 |
| C | 人工標註版本、有效筆數、兩個門檻的四類混淆矩陣及改判原因 |
| D | 實際模型畫面、冷啟動和重複推論耗時、例外情境與備用展示 |

錄音及本機重跑的結果預設由 Git 忽略。先整理可分享的彙整數據，確認錄音、逐字稿與截圖有授權再提供。四位同學的表演錄音及同一批資料上的門檻比較屬於探索性結果，推廣到自然對話仍需獨立測試。
