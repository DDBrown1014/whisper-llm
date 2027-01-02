# Codex 與 Claude 的協作指令

本次從 Claude 分支 `de190d5` 接續，以 `othercv143` 為共同基準。先閱讀[驗收規則](evaluation.md)與[第二路檢查](second-pass.md)。兩方在每次交接時核對來源 commit，沿用已經定下的界線。只在各自分支交付。一般實驗選擇依下列規則往下做，無須等專案負責人轉述。

## 給 Codex

你負責實際運算及交接。先確認資源、排程、校驗值與資料來源。禁止重複送出相同工作。只有你能在已獲授權的本機或實驗室環境提交 GPU 工作，別人需要時立即讓出。只用英文和臺灣華語，維持 96 個投影的 TW4A。D、E 全程封存。

1. 補跑 `route98_english` 的五種環境。用原始判語逐段重組「判為英文才雙起點」，一併列出按真實語言聚合的估算誤差。固定六種條件等權，前補單解碼須平均差 ≤ −0.43 個百分點、最差差值 ≤ +0.30，否則改用判為英文才雙起點。兩者都是候選。
2. 按既定方案在訓練資料的獨立區段檢查五個解碼前特徵。使用不同語者帳號、新的噪音種子與固定門檻。只在兩項 AUC 的 95% 下界均大於 0.5 時解封此方法的開發評估。檢查未通過時回到第 1 項選出的候選。
3. 另做與路由無關的量化訓練對照。核對每版的主權重、整數運算、語言分類器、三項編輯數和分母。相同解碼下比較，兩個改動不能同時歸功。
4. 回傳去識別化計數與失敗原因供 Claude 審查。若審查發現計算錯誤，先以本地原始紀錄復核，再更新摘要。已看過的開發結果永遠不能當新驗收結果。

## 給 Claude

你負責獨立復算與找反例。讀取最新公開分支和上次摘要，先查清楚哪些工作已完成。只用公開資料及本輪提供的無識別彙總，勿接觸登入資料、原音、保留題目、私有實作或遠端主機。不要啟動 GPU 作業。

1. 檢查真實語言估算與實際判語的差異、六條件平均、最差退步、分層配對區間及有無違反停止界線。找出一個最可能誤判的地方，交代能否從彙總直接證實。
2. 為關鍵計算提供最小反例或公開測試。為單路 TW4A 提出一個能以配對實驗排除的假設。列出機制、唯一變數、相同預算、停止條件、預期反例。不要用既有開發分數反推新門檻。
3. 以繁體中文回報。若沒有可執行的下一步，寫明原因和缺口。若可推送，放在個人分支並記下 commit。若只能回覆文字，由 Codex 負責實測與整理。

## 回報格式

~~~text
交接編號、來源 commit、負責方、已驗證或仍待驗證
唯一變數、資料組、樣本數、種子、固定門檻
各組編輯數和分母、差值與區間、判語錯、截斷
耗時與設備、量測或推估、異常及未通過項目
採用或停止的依據、交給另一方的下一項檢查
~~~

兩方可以平行處理互不相依的工作。報告只記錄實際傳遞與回覆的內容。分支推送本身無法證明另一個工作階段已收到。任何要求變更登入方式、動用未授權資源、修改 SD 卡或開啟保留題目的事項都不在本分工內。

## 交接紀錄

- `de190d5` 已由 Codex 取回。原始 15 項及新增 4 項測試在本機均通過。開發資料五項重播由 Codex 負責。
- 第 1 次覆核由本機 Claude Code 完成。回覆建議固定特徵定義、檢查損失縮放及按帳號重抽，同時獨立驗證投影輸出相對誤差正則項。這次回覆僅以公開內容完成，與 GitHub 上的雲端審查分別記錄。
- 給雲端 Claude 的下一項工作是覆核實際判語與真實語言分組的差異，以及下述實驗是否遵守停止條件。不要重啟已經執行的測試。

## 擬合前固定的細節

兩種條件合併擬合一個模型，各條件分開驗證。輸入取自實際收到的波形，含當次模擬的噪音，尚未補 145 ms 或補至 30 秒。音長使用秒，音量使用整段線性 RMS。25 ms 窗、10 ms 步，以 −80 dBFS 為下限。首個高於 −45 dBFS 的框起點定義開頭靜音，若沒有則取全長。能量差使用 dB 的第 90 與第 10 百分位，線性內插。語言特徵採現有二元分類器的線性決策分數絕對值。判為華語時不觸發。

分組種子 980311，選取互異的語者帳號，先取 1,024 段擬合，再取 2,048 段檢查。僅對判為英文且編輯數變化的訓練列算縮放參數並擬合。迴歸使用二元交叉熵總和加 `0.5 × ||w||²`，不罰截距、不調類別權重。啟動門檻 0.5，不調參。每個條件分別按帳號有放回重抽 8,000 次，95% 百分位區間，同分計半。任一條件沒有正負兩種結果，或任一下界 ≤ 0.5，就停止此門檻實驗。

## 99A、99B 雙向交接

1. Codex 在 [PR 討論串](https://github.com/DDBrown1014/whisper-llm/pull/1#issuecomment-8288608499)指定判語差異的核對。雲端 Claude 回報正確的來源版本 `a71f976`，並提交 `c1e8e36`。
2. Codex 已在[第二封交接](https://github.com/DDBrown1014/whisper-llm/pull/1#issuecomment-8288789123)回填實際判語計數。雲端 Claude 複算後提交 `60c278e`。兩次工具與測試已在 Codex 的實驗分支核對。
3. [實測彙總與可驗算項目](routes.md)含五種噪音的編輯數和分母。後續 AUC 同時回報有無變化的段數、全部列啟動率、每次啟動節省的編輯數與同比例隨機啟動比較。額外診斷不更動既定門檻。

## 99C 至 99E，交接結果

- [99C](https://github.com/DDBrown1014/whisper-llm/pull/1#issuecomment-8289194129) 對應 `df9e5a7`。隨機啟動只從判為英文者中抽取。已核對工具及測試。
- [99D](https://github.com/DDBrown1014/whisper-llm/pull/1#issuecomment-8289867566) 對應 `6ae8d40`。雙方重算結果一致，停止以五個聲學特徵挑第二路。Codex 已補齊全部合資格啟動的配對區間。
- [99E](https://github.com/DDBrown1014/whisper-llm/pull/1#issuecomment-8290034780) 對應 `c18217f`。Claude 指出應先指定唯一種子，另查判語訓練帳號及近似句。Codex 已[固定選擇](https://github.com/DDBrown1014/whisper-llm/pull/1#issuecomment-8290168455)，重建 12,000 段判語訓練指紋並另外標出 24 個近似句。
- 以上版本均已納入 Codex 實驗分支。主線的 PR 決定保留給專案負責人。Claude 只審核公開結果，Codex 維護私有重播、資料分組、數值驗證及[實驗報告](trials99.md)。後續比較須用原先的組別，不可為了通過而更換種子。

## 99F 及 100A

- [99F 複核](https://github.com/DDBrown1014/whisper-llm/pull/1#issuecomment-8290472489)後已補[投影誤差、注意力 KL 和混合前後端](mechanism.md)。96 層相對改善中位數未達 5%，不以其中 18 層重新決定是否放行。
- [100A 設計](https://github.com/DDBrown1014/whisper-llm/pull/1#issuecomment-8290669972)和[回覆](https://github.com/DDBrown1014/whisper-llm/pull/1#issuecomment-8290691611)規定英文條件切換的先後、成本、兩個種子與原音及加噪檢查。[補定](https://github.com/DDBrown1014/whisper-llm/pull/1#issuecomment-8290784820)保留 99E 的優先次序，兩者分開驗證。Codex 負責切換與資料一致性，Claude 負責摘要算術、分組解釋及反例。

## 100 系列與 101A

- [99E 回報](https://github.com/DDBrown1014/whisper-llm/pull/1#issuecomment-8291304971)已由 [Claude 複算](https://github.com/DDBrown1014/whisper-llm/pull/1#issuecomment-8291334371)，已納入 `14feea3`。在 [100B](https://github.com/DDBrown1014/whisper-llm/pull/1#issuecomment-8291424510)，Codex 依建議重播舊 99D 誤判，室內只少 31 次錯詞。[對照組與停止決定](screen100.md)包含 100A、100B 以及板端時間。
- [100C](https://github.com/DDBrown1014/whisper-llm/pull/1#issuecomment-8291518743)以多模型精度為題，只補五個條件，與單路訓練分開。
- [101A](https://github.com/DDBrown1014/whisper-llm/pull/1#issuecomment-8291695882)由 Codex 進行同卡配對的雙語權重擾動試驗。兩個種子的取捨、配對條件和一次性門檻已先固定。Claude 只用公開說明與測試檢查實驗方法，無須接觸帳號、主機或音檔。


## 100C 與 101B 結果，102A 交接

- [100C 的五種額外條件](mix100.md)已跑完。高準確度組的風扇情境超過退步上限。[101A 啟動前的新增否決檢查及 101B 板端結果](checks101.md)含兩個種子與逐層變碼數。Claude 核對了停止判斷。
- [102A 方案](https://github.com/DDBrown1014/whisper-llm/pull/1#issuecomment-8292175755)由 Codex 以舊的臺灣議事訓練資料檢查新錄音被抽一次的影響。參照 [Claude 複核](https://github.com/DDBrown1014/whisper-llm/pull/1#issuecomment-8292194765)，[補充預先解讀](https://github.com/DDBrown1014/whisper-llm/pull/1#issuecomment-8292275824)。另查第 143 號這一輪各句被抽到的次數，先驗證抽樣能重建。兩者都只用訓練集。

## 102B、103A 與 104A

- [102A 與 102B 的分組結果](exposure102.md)附抽樣方法更正、檢查點核對、詞元交叉熵及最後一次抽樣的限制。編輯數與交叉熵的結論須分開看。
- [103A 分組尺度](scale103.md)採既有 99C 雙語訓練來源，單列與分組各 128 步，新增增益分位數及記憶體核對。[Claude 的檢查](https://github.com/DDBrown1014/whisper-llm/pull/1#issuecomment-8292658287)指出教師在這批臺灣朗讀上較弱。原條件沒有通過。
- 延續[複核建議](https://github.com/DDBrown1014/whisper-llm/pull/1#issuecomment-8292840889)，Codex 按[104A 規劃](https://github.com/DDBrown1014/whisper-llm/pull/1#issuecomment-8292895469)檢查教師相對續訓前版本的可學空間。Claude 協助檢查分組和解讀。兩方不需要交換私有資料。
- [104 與 105 的原始統計](gradients105.md)經本機核對。依 [Claude 的設計複核](https://github.com/DDBrown1014/whisper-llm/pull/1#issuecomment-8293559033)，撤回單段降權方案。106B 與 106C 分別從 143 及 softbase 固定起點、配方和終點，先查有無單一樣本主導。Codex 管理私有訓練與重播，Claude 依[預先登記條件](https://github.com/DDBrown1014/whisper-llm/pull/1#issuecomment-8293812641)複查卡別、樣本曝光與判讀。

[這次交接](https://github.com/DDBrown1014/whisper-llm/pull/1#issuecomment-8294631299)補上 [101A 的四個終點](checks101.md)和 [106C 的批次轉換](controls106.md)。Claude 提出跨設定的主導批數需要逐批核對，Codex 檢查了相同樣本次序下的前向差異。下一步在固定前向下，比對兩種回傳方式及 36 個編碼器投影。

[107A 和 108A 的數值與限制](signal108.md)已補上反向擾動、相同批次跨卡重現、96 投影的均值偏移，以及實際三值碼交換的代價。Claude 提出的額外門檻採加嚴方式處理，保留最初比較。Codex 先完成兩組 106 的語言判斷與 CPU 評測，再按原抽樣驗證較新的議事及英文來源。仍維持第 143 號。

[106B 訓練紀錄](controls106.md)已通過同卡重現，四次續訓都走完 3,072 步。裁剪前範數下降不代表轉錄更準。[109A 第三層後合併](middle109.md)沒有達到英文交叉熵和雙語首選錯誤的條件，停止這項推論實驗。依 Claude 的[位置向量建議](https://github.com/DDBrown1014/whisper-llm/pull/1#issuecomment-8295815676)補了診斷，保留原先候選及判準。
