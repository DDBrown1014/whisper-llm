# 從 Windows 或 Ubuntu 連線

本頁只用主機代號。取得實驗室授權後，從個人保管的加密 Excel 開啟「登入清單」及「連線核對」。兩份文件的代號相同。只有儲存庫存取權，無法取得實驗室登入權限。

| 代號 | 設備 | 可用範圍 |
|---|---|---|
| `lab-fast` | RTX 4090 單卡 | 訓練第一順位。空閒且未被預約時使用 |
| `lab-next` | RTX 5080 單卡 | 第二順位。空閒且未被預約時使用 |
| `lab-pair` | RTX 4070 Ti × 2 | 透過 Slurm 跑配對訓練、語言分類器、重複驗算 |
| `lab-store` | 另一台 RTX 4090 | 已解除原保留。僅臺灣時間 01:00 至 10:00，確認空閒及未被預約後使用，10:00 前結束 |
| `lab-board` | KV260 | 內網 ARM 開發板。板端操作依當次授權進行 |

其他入口同樣限上述時段，目前尚未確認可登入。不要輪試密碼。設備清單不代表即時可用狀態。

## 只連一次

1. 在同一實驗室網路先選內網。從其他已核准網路選外網。伺服器的外網入口以埠號分流，IP、埠號與帳號必須來自同一列。板子只確認內網。
2. 從 Excel「連線核對」複製對應指令，在本機 PowerShell 或終端機執行。通用寫法如下。請先替換尖括號及其中的文字。

   ~~~text
   ssh -p <對應連接埠> <帳號>@<同列IP>
   ~~~

3. 首次連線請向設備管理員或用機器本地終端核對公開主機指紋。只在相符後接受。若與既有紀錄不符，停止並請管理員查明。不要停用主機驗證，也不要直接清除舊紀錄。

   ~~~sh
   ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub
   ~~~

4. 密碼只輸入本機 SSH 的互動提示。不要將密碼放在指令、腳本、Git 記錄或模型對話。若帳號採 SSH 金鑰，沿用管理員已配置的本機方法。不要上傳私鑰。

## 多次連線

把 [範本](../examples/ssh_config.example) 複製到儲存庫以外，另存成 `~/.ssh/whisper-lab.conf`。Windows 的 `~` 代表使用者家目錄。第一次先填一個已授權的代號，逐欄替換佔位字串和預設埠。範本中的 22 只是標準 SSH 預設值，外網必須換成表內對應的埠。保留其他既有 SSH 設定。範本使用 `StrictHostKeyChecking ask`。首次請先完成上述指紋確認。

~~~sh
ssh -F ~/.ssh/whisper-lab.conf lab-fast
ssh -F ~/.ssh/whisper-lab.conf lab-next
ssh -F ~/.ssh/whisper-lab.conf lab-pair
ssh -F ~/.ssh/whisper-lab.conf lab-board
~~~

每次只選需要的一行。PowerShell 也可用 `ssh -F "$HOME/.ssh/whisper-lab.conf" lab-fast`。同一個代號使用一組完整路徑。需要內外網兩個別名時，複製一段、更改別名並同時替換 IP 和埠。

## 登入後先確認

~~~sh
whoami
hostname
pwd
df -h .
~~~

- 訓練機使用 `nvidia-smi`，並向共用者確認預約。只看到零使用率仍可能有常駐程序。單卡機遇其他人使用或需要時，保存本專案的檢查點並讓出。不能終止別人的程序。
- 雙卡機先看 `squeue` 和 `sinfo`。實際 GPU 工作走既有 Slurm 腳本，先確認工作目錄和自己提交的作業紀錄。共用帳號相同不代表是同一人的任務。
- 進入 Excel 對應的專案目錄後，先核對 `setup.json`、`run.json`、`history.json`、`best.json` 及已知模型雜湊。新實驗另建唯一名稱，保留原檢查點。大型檔案優先留在授權伺服器和指定外接碟。
- 開發板可用 `uname -m`、`cat /proc/device-tree/model`、`df -h /dev/shm` 查核狀態。若位址變更，在板上執行 `hostname -I` 再核對主機。收音、播放、寫卡、重設、切換映像和載入電路不屬於登入檢查。
- 連線逾時先查網路路徑與電源。若跳出 `Permission denied`，核對帳號及授權，停止反覆嘗試。SSH 能連上並不保證 CUDA、排程或資料權限都可用。

在 Claude 的雲端視窗讀到本庫，無法直接使用這台電腦的 SSH 設定。涉及私有環境的測試交由已授權的本機操作者執行，只回填去識別化的彙總結果。
