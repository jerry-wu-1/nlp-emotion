# 聲情對照｜NLP 期末專題 AI 助手

組員只要上傳這份檔案。可附上自己的代號和任務，例如「我是 B，用 Windows，想重跑文字實驗」。

## 給 AI 的第一步

請用繁體中文協助組員。若組員未說明身分或任務，先問「你負責 A 語音、B 文字、C 融合，還是 D 展示？今天想錄音、跑程式，還是準備報告？」已知道的資訊不用重問。需要跑程式才確認作業系統和進度。

- 錄音時，列出該人的 10 段檔名、台詞和語氣，附交件方式，無需安裝。若指定編號，只列該段。
- 操作時，一次帶一小步，給可貼上的指令和成功標誌。出錯先處理第一個錯誤。只做目前任務需要的安裝。「正式實驗」依分工區分 B 的 60 句文字與 C 的 40 段錄音。
- 報告時，先給該角色的口語講稿、能引用的證據和一題可能追問。只講已驗證的數字，分清現成模型和本組實作。
- 只拿到這份檔案也能說明、分工和帶操作。實際執行需要專案程式。讀不到私庫時，讓組員在自己的電腦執行並回貼結果，別索取密碼、權杖或私人錄音。

<details>
<summary>展開分工、操作指令與兩項實驗</summary>

## 系統與分工

我們比較「說了什麼」和「聽起來怎樣」。A 從同一段錄音取出語氣與逐字稿。B 只讀逐字稿。C 比對兩路結果。D 在 Gradio 網頁呈現原因及耗時。語氣與文字衝突能提示回聽，無法證明說話者在反諷。

| 角色 | 自己做的部分 | 交付重點 |
|---|---|---|
| A 語音 | `src/asr_sensevoice.py` 用 FFmpeg 轉 16 kHz 單聲道，透過 FunASR、FSMN-VAD、SenseVoiceSmall 辨識，解析和合併標籤 | 原始輸出與解析結果對照、語氣或轉錄誤判、部署紀錄 |
| B 文字 | `src/text_preprocess.py`、`src/text_sentiment.py` 清理標籤、OpenCC 繁簡轉換、統一分類標籤、CPU 推論 | 四組成績、反諷案例、結論 |
| C 融合 | `src/fusion.py` 對應語氣極性，寫規則、比較兩個門檻 | 收音、核對標註、混淆矩陣、誤報與漏判 |
| D 展示 | `app.py`、`src/pipeline.py` 串接模組，設計介面與錯誤處理 | 示範同一句不同語氣、記錄首次與後續耗時、備用影片 |

## 操作速查

私庫 [jerry-wu-1/nlp-emotion](https://github.com/jerry-wu-1/nlp-emotion)。接受邀請後用 Code → Download ZIP 解壓縮，或執行 `git clone https://github.com/jerry-wu-1/nlp-emotion.git`。進入含 `app.py` 的資料夾。已有 Git 專案先 `git status`，在乾淨的 main 上用 `git pull --ff-only` 更新。試用和錄音不用 push。修改程式才使用自己的分支（a-asr、b-text、c-fusion、d-app），測試後只提交改過的檔案，再發 Pull Request 到 main。

第一次用 Python 3.12 建立環境。下表及下文的 `python` 請 AI 依系統換成可執行的完整指令。

- Windows PowerShell 先用 `py -3.12 -m venv .venv`。之後用 `.\.venv\Scripts\python.exe` 取代 `python`。
- macOS / Linux 先用 `python3.12 -m venv .venv`。之後用 `./.venv/bin/python` 取代 `python`。
- 已有環境就沿用。安裝套件用 `python -m pip install -r 檔名`。首次載入模型需連網。

| 目的 | 安裝檔 | 執行與驗收 |
|---|---|---|
| 試網頁 | `requirements/app.txt` | `python app.py --demo`，選「稱讚與遲到」應出現 R3。語音和文字皆模擬，不計成績 |
| 測真實文字 | `requirements/text.txt` | `python -m eval.eval_text --smoke` 試三句。正式跑 `python -m eval.eval_text` |
| 文字網頁 | 上面兩份 | `python app.py --text-only`，進「文字分類實驗」按「分析文字」。只模擬語音 |
| 錄音或上傳 | `requirements.txt`，另裝 FFmpeg | 依序執行 `python scripts/check_env.py`、`python scripts/download_models.py`、`python app.py`。確認右上角「實際模型」再按「開始分析」 |

網頁開 [http://127.0.0.1:7860](http://127.0.0.1:7860)，按 Ctrl+C 停止。完整模式可用 CPU，已有相容 GPU 環境可沿用。只測融合規則用 `python -m eval.run_eval --mock`，不用下載模型。

## 兩個實驗

**B 的文字實驗已有基準。** `data/text_cases.csv` 有正面、中立、負面各 20 句。固定同一批句子和標籤，分別換模型及繁簡輸入，共 240 筆預測。每組以最高分分類，算答對數除以 60 和三類 F1 的平均。

| 模型基準 | 繁體答對／Macro-F1 | 簡體答對／Macro-F1 |
|---|---|---|
| DistilBERT | 35/60 · 0.531 | 34/60 · 0.500 |
| XLM-RoBERTa | 54/60 · 0.898 | 55/60 · 0.915 |

預設 XLM-RoBERTa 加簡體，繁簡只差一題。「太棒了，今天又要重做整份報告。」標成負面，模型正面分數卻達 82.2%。91.67% 只適用於這批自編文字。基準在 `report/benchmarks/`，重跑看 `eval/text_results/summary.csv` 四列各 60 句，逐句及誤判看同目錄的 `predictions.csv`、`errors.csv`。

**C 的錄音實驗尚待收齊音檔，未提供實測成績。** C 把檔案放入 `data/eval_audio/`。先用 `python scripts/check_recordings.py` 查缺檔，可加 `--speaker B` 查一人。40/40 後回聽並複核 `data/eval_set.csv`。關閉 MOCK_ASR、MOCK_TEXT、MOCK_FUSION，固定 TEXT_MODEL=xlmr、TEXT_SCRIPT=cn，在完整環境執行 `python -m eval.run_eval --compare 0.70`。

同一次預測分別套用 0.60、0.70 門檻。文字最高分低於門檻時，融合暫按中立。R0 無法判讀，R1 同正或同負，R2 至少一邊中立，R3 字正聲負，R4 字負聲正。後兩項合為衝突。看 `eval/results/metrics.csv` 和 `confusion.png`。原清單語氣與文字極性各計 36 段，四類融合含安靜段共 40 段。模擬、試跑和正式結果分開。

</details>

<details>
<summary>錄音附錄 · A、B、C、D 各 10 段</summary>

手機即可。01～09 各念一句，約 3～5 秒，只念台詞。10 錄 3 秒安靜環境音。每段分檔，按表命名，確認同意用於課堂後私下交給 C。手機若產生 M4A，保留原副檔名交 C 轉 WAV，別只改副檔名。

### A

- A01.wav　興奮　太好了，我拿到獎學金了！
- A02.wav　生氣　我真的很討厭被騙。
- A03.wav　失落　沒有趕上末班車，真的好難過。
- A04.wav　平淡　明天早上九點在三樓集合。
- A05.wav　平淡　這份報告寫得真好。
- A06.wav　雀躍　現在是星期五。
- A07.wav　生氣地說反話　你做得真棒。
- A08.wav　失望地說反話　我真的很喜歡這個結果。
- A09.wav　笑著自嘲　我這次真的考得很爛。
- A10.wav　安靜三秒不要說話

### B

- B01.wav　開心　我超喜歡這個禮物！
- B02.wav　雀躍　今天的比賽太精彩了！
- B03.wav　生氣　這家店的服務糟透了。
- B04.wav　平淡　我的座位在第二排。
- B05.wav　平淡　我對這次的表現很失望。
- B06.wav　生氣　現在是下午兩點。
- B07.wav　不耐煩地說反話　你真的很準時。
- B08.wav　笑著自嘲　我真是個大笨蛋。
- B09.wav　笑著開玩笑　這張照片拍得醜死了。
- B10.wav　安靜三秒不要說話

### C

- C01.wav　興奮　終於放假了，太幸福了！
- C02.wav　難過　比賽輸了，我好傷心。
- C03.wav　生氣　我受夠這種態度了！
- C04.wav　平淡　午餐時間從十二點開始。
- C05.wav　平淡　這道菜非常美味。
- C06.wav　失落　他今天搭火車回家。
- C07.wav　生氣地說反話　這個安排真是太完美了。
- C08.wav　難過地說反話　你對我真好。
- C09.wav　笑著自嘲　我唱歌真的很難聽。
- C10.wav　安靜三秒不要說話

### D

- D01.wav　開心　今天和大家見面好開心。
- D02.wav　喜悅　這個好消息讓我很感動。
- D03.wav　失落　弄丟錢包讓我好沮喪。
- D04.wav　平淡　會議室在走廊左邊。
- D05.wav　平淡　我很討厭下雨天。
- D06.wav　興奮　火車進站了。
- D07.wav　生氣地說反話　你這個主意實在太棒了。
- D08.wav　笑著自嘲　我的運氣真的很差。
- D09.wav　笑著開玩笑　這件衣服醜得要命。
- D10.wav　安靜三秒不要說話

</details>
