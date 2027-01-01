# 獨立重算小工具

從儲存庫根目錄使用 Python 3.10 或以上。`tools/check_results.py` 只使用標準庫，其餘參考程式與測試需 NumPy。可使用個人虛擬環境。

~~~sh
python -B tools/check_results.py --json
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests -v
~~~

[最小數值實作](../research/reference.py)獨立示範逐字、逐詞編輯距離、旋轉後 TW4A 投影、有限長度的起點補白及兩路 logits 合併。它接受已旋轉的輸入，以及已合併 gain 的輸出通道縮放。輸入的 mask 必須在合併分數之後處理。未包含學長程式、實驗室權重、完整 beam search 或硬體驅動。

## 配對重抽樣

在私有環境先依相同語音摘要、參考內容及順序對齊兩次比較。另存下列格式的 CSV 到儲存庫以外。不要把它提交至 GitHub。示例為虛構小資料，只演示格式。

~~~csv
group,position,units,baseline,candidate
twdev,0,10,2,0
twreserve,0,10,2,2
endev,0,10,2,2
reserve_en,0,10,2,2
cvdev,0,10,2,3
~~~

`position` 在每個來源內依原始順序從 0 遞增。`units` 為正整數，後兩欄是該段的編輯次數，插入可讓它超過參考長度。不要放字稿、音檔、說話者或檔名。示例加權分數從 20% 到 17.5%，差 −2.5 個百分點。

~~~sh
python -B tools/paired_counts.py ../toy.csv
python -B tools/paired_counts.py ../local_aligned_counts.csv --strict-dev
~~~

`--strict-dev` 另查核 160、126、80、69、128 段及合併的 2,221 字、3,090 詞、1,232 詞。它無法單靠數字查出兩份語音是否錯位。分組和 8,000 次配對重抽規則見[計分說明](evaluation.md)。B、C 和 Q 的抽樣單位不同，不套用此程式。

已在授權環境用第 143 號對同權重雙起點的六種條件交叉驗算。6 × 563 筆的勝、平、負次數、加權差與區間端點均與[已發布表格](../results/paired.csv)一致，精度到小數第六位。這六次重播共用相同的 563 段語音。公開表只能重算彙總值，缺少逐段對應時無法獨立重建信賴區間。
