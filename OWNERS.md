# 如何一起維護這份專案

這份清單沿用原計畫，方便分派後續修改與驗收。首次整合版由同一個人建立。請在繳交前依實際貢獻填寫報告分工與比例。

| 範圍 | 建議分支 | 維護內容 |
|---|---|---|
| A 語音與環境 | a-asr | src/asr_sensevoice.py、scripts/check_env.py、scripts/download_models.py、tests/test_asr.py、requirements/asr.txt、requirements.txt 與 README |
| B 文字 | b-text | src/text_*.py、eval/eval_text.py、data/text_cases.csv、tests/test_text.py、requirements/text.txt |
| C 融合 | c-fusion | src/fusion.py、eval/run_eval.py、data/eval_set.csv、tests/test_fusion.py、requirements/eval.txt |
| D 介面與整合 | d-app | app.py、src/contracts.py、src/pipeline.py、src/style.css、scripts/run_public.py、tests/test_pipeline.py、tests/test_app.py、requirements/app.txt |

組員各自維護 report 下對應的講稿與驗證紀錄。若要調整跨模組的欄位，先與其他使用者確認，再連同測試更新。

共用說明分成[操作手冊](TEAM.md)和[實驗架構與步驟](EXPERIMENTS.md)。更新錄音清單時，C 同步核對[手機錄音單](data/RECORDING.md)、[檢查工具](scripts/check_recordings.py)和[測試](tests/test_recordings.py)。若修改實驗條件，也請核對[簡報用圖](report/experiment-design.svg)。

## 第一次下載

接受私人儲存庫的邀請，在終端機執行下列指令。已經 clone 過的人在原本的資料夾更新即可。

```sh
git clone https://github.com/jerry-wu-1/nlp-emotion.git
cd nlp-emotion
git switch -c b-text
```

第三行以 B 為例。若分支已存在，改用 `git switch b-text`。只想試用就跳過建立分支，照 README 啟動即可。

## 提交一次修改

```sh
git status
python -m unittest discover -v
git add src/text_sentiment.py tests/test_text.py
git diff --cached --stat
git commit -m "調整文字標籤對應與測試"
git push -u origin b-text
```

檔名、訊息和分支換成實際內容。在 GitHub 開 Pull Request，以 main 為合併目標，寫出改了什麼、怎麼驗證。由整合者核對後合併。下一次開始前先在沒有未提交變更的狀態下執行以下操作。

```sh
git switch main
git pull --ff-only
git switch b-text
git merge main
```

模型快取、私密憑證、未取得授權的錄音、個人姓名和學號都不應放進版本紀錄。
