# 🔎 my-ocr-api (PR_Remover 遠端 OCR 後端服務)

針對 **Render Free（512 MB RAM / 0.1 vCPU）** 與低記憶體雲端容器環境最佳化的輕量 FastAPI + RapidOCR (`rapidocr_onnxruntime`) 介面，完全相容 Umi-OCR `/api/ocr` 回傳格式，供 **[PR_Remover](https://github.com/ipaipa10108-creator/PR_Remover)** 等純前端工具呼叫。

---

## ✨ 特色與穩定性最佳化

1. **防爆記憶體與非阻塞併發控管（Render 512 MB 安全運行）**：
   - 使用 `asyncio.Semaphore(1)` 序列化推論請求，避免多張圖片同時進來造成記憶體瞬間翻倍 OOM（502 / `Failed to fetch`）。
   - 使用 `asyncio.to_thread` 執行影像解碼與 ONNX Runtime CPU 推論，運算期間不阻塞 `GET /` 與 `GET /health` 健康檢查。
   - 限制 ONNX Runtime 與 BLAS 執行緒數為 `1`，將偵測邊長上限調整為原生 `OCR_DET_LIMIT_SIDE_LEN=736`（維持高品質文字區偵測同時大幅降低 DBNet 中間特徵圖記憶體與延遲）、停用 ONNX Runtime `enable_mem_pattern` 並將圖最佳化降為 `ORT_ENABLE_BASIC`（防止變動輸入尺寸造成的緩衝區累積）、預設關閉並釋放逐行 180° 方向分類模型（`OCR_USE_CLS=false`），搭配 `OCR_REC_BATCH_NUM=1`、GC 與 `malloc_trim(0)` 確保 Render 512 MB 容器多頁連續執行穩定不爆記憶體。
   - 自動將超寬／超高圖片等比例縮放至 `OCR_MAX_SIDE_LEN`（預設 `1600px`）以內，並將回傳的 4 點座標框精準還原至原圖尺度，同時保證座標皆為原生 Python `float`。

2. **影像前處理與辨識準度修正**：
   - 自動處理 `ImageOps.exif_transpose`，確保手機直拍旋轉相片維持正向。
   - 支援透明背景（`RGBA` / `LA` / `P`）自動填充純白底色，並自動偵測深色模式截圖進行反相（黑底白字 → 白底黑字）。
   - 傳遞 `PIL.Image` RGB 物件由 RapidOCR 原生轉為 `BGR` 色彩通道，修正過往直接使用 RGB 陣列造成紅藍通道反轉的問題。
   - 支援標準純 Base64 與 `data:image/...;base64,` Data URL 前綴。

3. **不卡啟動與探針相容**：
   - FastAPI `lifespan` 採非同步背景預載模型，讓雲端服務立即完成 Port 綁定（避免 Render 啟動超時），同時攔截 `PR_Remover` 的 1x1 連線測試探針立即回傳 `{"code": 100, "data": []}` 並順帶預熱模型。

---

## 🔌 API 端點說明

| 端點 | 方法 | 說明 |
| :--- | :--- | :--- |
| `/` | `GET` | 基本運行狀態與模型就緒檢查，並觸發背景預熱 |
| `/health` | `GET` | 詳細健康檢查、資源上限參數與即時 `memory_mb`（`rss_mb` / `peak_rss_mb`）記憶體觀測 |
| `/api/ocr` | `POST` | Umi-OCR 相容 JSON 介面 |

### `POST /api/ocr` 請求與回應範例

```json
// Request
{
  "base64": "<Base64 或 data:image/jpeg;base64,...>",
  "options": { "data.format": "dict" }
}

// Response (成功)
{
  "code": 100,
  "data": [
    {
      "box": [[10.0, 20.0], [180.0, 20.0], [180.0, 48.0], [10.0, 48.0]],
      "score": 0.9852,
      "text": "王小明"
    }
  ]
}
```

---

## ⚙️ 環境變數設定（皆具 Render 512 MB 安全預設值）

| 環境變數 | 預設值 | 說明 |
| :--- | :--- | :--- |
| `ALLOWED_ORIGINS` | `*` | CORS 允許來源，可用逗號分隔並自動去除尾端 `/`（例：`https://pr-remover.pages.dev,http://localhost:5173`） |
| `OCR_API_KEY` | *(空，不驗證)* | 若設定，呼叫 `/api/ocr` 須帶入 `X-API-Key` 或 `Authorization: Bearer <key>` |
| `OCR_MAX_IMAGE_MB` | `12` | 單張圖片最大大小上限（MB），超過回傳 HTTP `413` |
| `OCR_MAX_SIDE_LEN` | `1600` | 送入辨識前的影像最大邊長（超出自動等比縮圖並還原座標） |
| `OCR_DET_LIMIT_SIDE_LEN` | `736` | 文字偵測（DBNet）內部邊長上限（採用 736 顯著降低峰值 RAM 與 0.1 vCPU 延遲，辨識仍保留原圖裁切） |
| `OCR_USE_CLS` | `false` | 是否啟用逐行 180° 方向分類（預設關閉並釋放模型以省記憶體；若需辨識倒置掃描檔可設 `true`） |
| `OCR_REC_BATCH_NUM` | `1` | 文字識別推論批次大小（設為 1 可防止寬行文字補零膨脹觸發 512 MB OOM） |
| `OCR_CLS_BATCH_NUM` | `1` | 方向分類推論批次大小（僅 `OCR_USE_CLS=true` 時生效） |
| `OCR_TEXT_SCORE` | `0.45` | 文字信心度過濾門檻 |
| `OCR_INTRA_THREADS` / `OCR_INTER_THREADS` | `1` / `1` | ONNX Runtime 執行緒數上限 |
| `OCR_QUEUE_TIMEOUT_SEC` | `60.0` | 單併發佇列等待逾時秒數（逾時回傳 HTTP `503`） |
| `OCR_PRELOAD_ON_STARTUP` | `true` | 服務啟動後於背景非同步預載模型 |

---

## 🚀 Render 部署設定建議

1. **Python 版本（已透過 `.python-version` 鎖定 `3.11.11`）**：`rapidocr-onnxruntime==1.4.4` 僅支援 Python `>=3.6,<3.13`，因此透過根目錄 `.python-version` 讓 Render 自動改用 `3.11.11`（避開 Render 預設的 `3.14.x`）。若您過去曾在 Dashboard 手動設定過 `PYTHON_VERSION` 環境變數，請移除或同步設為 `3.11.11`。
2. 若使用原生 Python Runtime，建議在 Render Dashboard 確認以下欄位（已同步於 [render.yaml](render.yaml)）：
   - **Build Command**：`pip install --upgrade pip && pip install -r requirements.txt`
   - **Start Command**：`uvicorn main:app --host 0.0.0.0 --port $PORT --workers 1` *(務必保留 `--workers 1`，多 worker 會重複載入模型直接超出 512 MB)*
   - **Health Check Path**：`/health`
3. 強烈建議為環境變數加上 `ALLOWED_ORIGINS=https://pr-remover.pages.dev`（或你的前端網域）以防止外部盜連耗盡免費額度。
4. 本專案亦提供已抽換 `opencv-python-headless` 之精簡 [Dockerfile](Dockerfile)，可隨時無痛遷移至 **Google Cloud Run**（1 vCPU / 2 GiB RAM 免費額度）或任何 Docker 平台。

---

## 🧪 本地執行與自動化測試

```bash
# 安裝依賴並啟動本地開發伺服器
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 1224 --workers 1

# 執行單元與 API 端點測試
python3 -m unittest discover -s tests -v
```
