import os

# Limit native thread pools before importing math/inference libraries to keep
# peak RAM and context-switching low on 512 MB / 0.1 vCPU containers (e.g. Render Free).
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("ORT_INTRA_OP_NUM_THREADS", "1")
os.environ.setdefault("ORT_INTER_OP_NUM_THREADS", "1")

import asyncio
import base64
import binascii
import ctypes
import gc
import hmac
import io
import logging
import re
import threading
import time
import weakref
from contextlib import asynccontextmanager
from typing import Any, List, Optional, Tuple

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image, ImageOps, UnidentifiedImageError

logger = logging.getLogger("my-ocr-api")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(message)s")

APP_VERSION = "2.1.2"


def _parse_allowed_origins(raw: str) -> List[str]:
    stripped = (raw or "").strip()
    if not stripped or stripped == "*":
        return ["*"]
    cleaned = [origin.strip().rstrip("/") for origin in stripped.split(",")]
    cleaned = [origin for origin in cleaned if origin]
    if not cleaned or "*" in cleaned:
        return ["*"]
    return cleaned


_libc: Any = None
_libc_checked = False


def _trim_process_memory() -> None:
    """Ask glibc to return freed heap arenas to the OS on Linux 512 MB containers."""
    global _libc, _libc_checked
    if not _libc_checked:
        _libc_checked = True
        try:
            _libc = ctypes.CDLL("libc.so.6")
        except Exception:
            _libc = None
    if _libc is not None:
        try:
            _libc.malloc_trim(0)
        except Exception:
            pass


def _get_memory_mb() -> dict:
    """Read current and peak process RSS from Linux /proc/self/status in MB."""
    rss_mb: Optional[float] = None
    peak_rss_mb: Optional[float] = None
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    rss_mb = round(int(line.split()[1]) / 1024.0, 1)
                elif line.startswith("VmHWM:"):
                    peak_rss_mb = round(int(line.split()[1]) / 1024.0, 1)
    except Exception:
        pass
    return {"rss_mb": rss_mb, "peak_rss_mb": peak_rss_mb}


def _configure_low_memory_ort_options() -> None:
    """Disable ONNX mem_pattern growth and cap graph optimization to BASIC before RapidOCR loads."""
    try:
        from onnxruntime import ExecutionMode, GraphOptimizationLevel
        from rapidocr_onnxruntime.utils.infer_engine import OrtInferSession
    except Exception:
        return

    orig_init_sess_opts = getattr(OrtInferSession, "_init_sess_opts", None)
    if orig_init_sess_opts is None or getattr(orig_init_sess_opts, "_pr_low_mem_patched", False):
        return

    def _low_mem_init_sess_opts(config: dict):
        sess_opt = orig_init_sess_opts(config)
        sess_opt.enable_cpu_mem_arena = False
        sess_opt.enable_mem_pattern = False
        sess_opt.enable_mem_reuse = True
        sess_opt.execution_mode = ExecutionMode.ORT_SEQUENTIAL
        sess_opt.graph_optimization_level = GraphOptimizationLevel.ORT_ENABLE_BASIC
        return sess_opt

    _low_mem_init_sess_opts._pr_low_mem_patched = True
    OrtInferSession._init_sess_opts = staticmethod(_low_mem_init_sess_opts)


# --- Environment-configurable parameters tuned for Render Free (512 MB RAM / 0.1 vCPU) ---
RAW_ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "*").strip()
ALLOWED_ORIGINS = _parse_allowed_origins(RAW_ALLOWED_ORIGINS)
OCR_API_KEY = os.getenv("OCR_API_KEY", "").strip()
MAX_IMAGE_MB = max(1.0, float(os.getenv("OCR_MAX_IMAGE_MB", "12")))
MAX_IMAGE_BYTES = int(MAX_IMAGE_MB * 1024 * 1024)
MAX_SIDE_LEN = max(640, int(os.getenv("OCR_MAX_SIDE_LEN", "1600")))
DET_LIMIT_SIDE_LEN = max(320, int(os.getenv("OCR_DET_LIMIT_SIDE_LEN", "736")))
USE_CLS = os.getenv("OCR_USE_CLS", "false").strip().lower() in ("1", "true", "yes", "on")
REC_BATCH_NUM = max(1, int(os.getenv("OCR_REC_BATCH_NUM", "1")))
CLS_BATCH_NUM = max(1, int(os.getenv("OCR_CLS_BATCH_NUM", "1")))
TEXT_SCORE = float(os.getenv("OCR_TEXT_SCORE", "0.45"))
INTRA_THREADS = max(1, int(os.getenv("OCR_INTRA_THREADS", "1")))
INTER_THREADS = max(1, int(os.getenv("OCR_INTER_THREADS", "1")))
QUEUE_TIMEOUT_SEC = max(1.0, float(os.getenv("OCR_QUEUE_TIMEOUT_SEC", "60.0")))
PRELOAD_ON_STARTUP = os.getenv("OCR_PRELOAD_ON_STARTUP", "true").strip().lower() in ("1", "true", "yes", "on")

_LANCZOS = getattr(getattr(Image, "Resampling", Image), "LANCZOS")
_DATA_URL_PREFIX_RE = re.compile(r"^data:image/[^;]+;base64,", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")

_engine: Any = None
_engine_lock = threading.Lock()
_engine_error: Optional[str] = None
_warmup_tasks: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Task[Any]]" = weakref.WeakKeyDictionary()
_semaphores_by_loop: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore]" = weakref.WeakKeyDictionary()


class PayloadTooLargeError(ValueError):
    """Raised when incoming image payload exceeds configured memory limits."""


class InvalidImageError(ValueError):
    """Raised when base64 decoding or image parsing fails."""


def _create_ocr_engine() -> Any:
    """Instantiate RapidOCR with memory-bounded ONNX Runtime and batch settings."""
    _configure_low_memory_ort_options()
    from rapidocr_onnxruntime import RapidOCR

    engine = RapidOCR(
        intra_op_num_threads=INTRA_THREADS,
        inter_op_num_threads=INTER_THREADS,
        max_side_len=MAX_SIDE_LEN,
        text_score=TEXT_SCORE,
        use_cls=USE_CLS,
        det_limit_type="max",
        det_limit_side_len=DET_LIMIT_SIDE_LEN,
        cls_batch_num=CLS_BATCH_NUM,
        rec_batch_num=REC_BATCH_NUM,
    )
    if not USE_CLS and hasattr(engine, "text_cls"):
        engine.text_cls = None
        gc.collect()
        _trim_process_memory()
    return engine


def get_engine() -> Any:
    """Thread-safe lazy singleton loader for RapidOCR."""
    global _engine, _engine_error
    if _engine is not None:
        return _engine

    with _engine_lock:
        if _engine is not None:
            return _engine
        try:
            logger.info(
                "Initializing RapidOCR (max_side=%d, det_limit=%d, use_cls=%s, rec_batch=%d, threads=%d/%d)",
                MAX_SIDE_LEN,
                DET_LIMIT_SIDE_LEN,
                USE_CLS,
                REC_BATCH_NUM,
                INTRA_THREADS,
                INTER_THREADS,
            )
            _engine = _create_ocr_engine()
            _engine_error = None
            logger.info("RapidOCR engine ready.")
            return _engine
        except Exception as exc:
            _engine_error = str(exc)
            logger.exception("Failed to initialize RapidOCR engine: %s", exc)
            raise


def _get_ocr_semaphore() -> asyncio.Semaphore:
    """Return a single-concurrency semaphore scoped to the current event loop."""
    loop = asyncio.get_running_loop()
    sem = _semaphores_by_loop.get(loop)
    if sem is None:
        sem = asyncio.Semaphore(1)
        _semaphores_by_loop[loop] = sem
    return sem


async def _warmup_engine_async() -> None:
    try:
        await asyncio.to_thread(get_engine)
    except Exception as exc:
        logger.warning("Background engine warmup skipped/failed: %s", exc)


def _schedule_warmup() -> None:
    """Trigger non-blocking background warmup so Render startup port bind never stalls."""
    if _engine is not None:
        return
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    existing = _warmup_tasks.get(loop)
    if existing is None or existing.done():
        _warmup_tasks[loop] = loop.create_task(_warmup_engine_async())


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if PRELOAD_ON_STARTUP:
        _schedule_warmup()
    yield


app = FastAPI(title="my-ocr-api", version=APP_VERSION, lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def decode_base64_image(raw_b64: str) -> bytes:
    """Strip optional Data URL header, validate base64 size/syntax, and decode image bytes."""
    cleaned = _DATA_URL_PREFIX_RE.sub("", str(raw_b64).strip())
    cleaned = _WHITESPACE_RE.sub("", cleaned)
    if not cleaned:
        raise InvalidImageError("Empty image payload")

    max_b64_len = (MAX_IMAGE_BYTES * 4) // 3 + 16
    if len(cleaned) > max_b64_len:
        raise PayloadTooLargeError(f"Image payload exceeds {MAX_IMAGE_MB:g} MB limit")

    # Tolerate unpadded base64 while rejecting non-base64 garbage
    pad_len = (-len(cleaned)) % 4
    if pad_len:
        cleaned += "=" * pad_len

    try:
        img_bytes = base64.b64decode(cleaned, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise InvalidImageError(f"Invalid base64 encoding: {exc}") from exc

    if not img_bytes:
        raise InvalidImageError("Decoded image is empty")
    if len(img_bytes) > MAX_IMAGE_BYTES:
        raise PayloadTooLargeError(f"Decoded image exceeds {MAX_IMAGE_MB:g} MB limit")
    return img_bytes


def _is_dark_mode_image(rgb_img: Image.Image) -> bool:
    """Detect dark-mode / white-on-black images efficiently on a 128x128 thumbnail."""
    thumb = rgb_img.copy()
    try:
        thumb.thumbnail((128, 128))
        gray = thumb.convert("L")
        hist = gray.histogram()
        total_px = sum(hist)
        if total_px <= 0:
            return False
        half_px = total_px // 2
        acc = 0
        median_lum = 255
        for val, cnt in enumerate(hist):
            acc += cnt
            if acc >= half_px:
                median_lum = val
                break
        dark_ratio = sum(hist[:96]) / total_px
        return median_lum < 115 and dark_ratio > 0.55
    finally:
        thumb.close()


def preprocess_image_bytes(
    img_bytes: bytes, max_side_len: int = MAX_SIDE_LEN
) -> Tuple[Optional[Image.Image], float, float, bool]:
    """
    Decode, EXIF-orient, white-flatten transparency, auto-invert dark mode,
    and resize oversized images before OCR inference.

    Returns (prepared_rgb_pil_image, scale_x, scale_y, is_probe).
    """
    try:
        opened = Image.open(io.BytesIO(img_bytes))
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidImageError(f"Unsupported or corrupted image: {exc}") from exc

    img = opened
    try:
        transposed = ImageOps.exif_transpose(img)
        if transposed is not img:
            img.close()
            img = transposed

        orig_w, orig_h = img.size
        if orig_w <= 0 or orig_h <= 0:
            raise InvalidImageError("Image has zero width or height")

        # Fast-path 1x1 / tiny connection probes without running OCR inference
        if orig_w < 10 or orig_h < 10:
            return None, 1.0, 1.0, True

        # Convert alpha/palette/grayscale images into white-backed RGB
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            rgba = img.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.split()[3])
            rgba.close()
            rgb_img = bg
            img.close()
            img = rgb_img
        elif img.mode != "RGB":
            rgb_img = img.convert("RGB")
            img.close()
            img = rgb_img

        # Dark background + bright text degrades DBNet detection; invert cleanly
        if _is_dark_mode_image(img):
            inverted = ImageOps.invert(img)
            img.close()
            img = inverted

        scale_x = 1.0
        scale_y = 1.0
        max_dim = max(orig_w, orig_h)
        if max_dim > max_side_len:
            ratio = max_side_len / max_dim
            new_w = max(1, int(round(orig_w * ratio)))
            new_h = max(1, int(round(orig_h * ratio)))
            resized = img.resize((new_w, new_h), _LANCZOS)
            img.close()
            img = resized
            scale_x = orig_w / new_w
            scale_y = orig_h / new_h

        result_img = img
        img = None  # Ownership transferred to caller
        return result_img, scale_x, scale_y, False
    finally:
        if img is not None:
            try:
                img.close()
            except Exception:
                pass


def format_ocr_results(
    raw_results: Optional[List[Any]], scale_x: float = 1.0, scale_y: float = 1.0
) -> List[dict]:
    """Normalize RapidOCR outputs to pure Python floats rescaled to original image pixels."""
    if not raw_results:
        return []

    formatted = []
    for item in raw_results:
        if not item or len(item) < 3:
            continue
        box, text, score = item[0], item[1], item[2]
        rescaled_box = [
            [
                round(float(pt[0]) * scale_x, 2),
                round(float(pt[1]) * scale_y, 2),
            ]
            for pt in box
        ]
        formatted.append(
            {
                "box": rescaled_box,
                "score": round(float(score), 4),
                "text": str(text),
            }
        )
    return formatted


def _run_ocr_inference(prepared_img: Image.Image, scale_x: float, scale_y: float) -> List[dict]:
    t0 = time.perf_counter()
    img_size = prepared_img.size
    elapsed_ms = 0.0
    lines_count: Optional[int] = None
    try:
        engine = get_engine()
        raw_results, _ = engine(prepared_img)
        results = format_ocr_results(raw_results, scale_x, scale_y)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        lines_count = len(results)
        return results
    finally:
        try:
            prepared_img.close()
        except Exception:
            pass
        gc.collect()
        _trim_process_memory()
        if lines_count is not None:
            mem = _get_memory_mb()
            logger.info(
                "OCR inference completed in %.1f ms (size=%dx%d, lines=%d, rss_mb=%s)",
                elapsed_ms,
                img_size[0],
                img_size[1],
                lines_count,
                mem["rss_mb"],
            )


def _is_authorized(req: Request) -> bool:
    if not OCR_API_KEY:
        return True
    x_api_key = req.headers.get("x-api-key", "").strip()
    if x_api_key and hmac.compare_digest(x_api_key, OCR_API_KEY):
        return True
    auth_header = req.headers.get("authorization", "").strip()
    if auth_header.lower().startswith("bearer "):
        token = auth_header[7:].strip()
        if token and hmac.compare_digest(token, OCR_API_KEY):
            return True
    return False


@app.get("/")
async def root_status():
    _schedule_warmup()
    return {
        "status": "running",
        "version": APP_VERSION,
        "engine_ready": _engine is not None,
    }


@app.get("/health")
async def health_check():
    return {
        "status": "ok" if _engine_error is None else "degraded",
        "version": APP_VERSION,
        "engine_ready": _engine is not None,
        "engine_error": _engine_error,
        "memory_mb": _get_memory_mb(),
        "config": {
            "max_image_mb": MAX_IMAGE_MB,
            "max_side_len": MAX_SIDE_LEN,
            "det_limit_side_len": DET_LIMIT_SIDE_LEN,
            "use_cls": USE_CLS,
            "rec_batch_num": REC_BATCH_NUM,
            "intra_threads": INTRA_THREADS,
            "auth_required": bool(OCR_API_KEY),
        },
    }


@app.post("/api/ocr")
async def ocr_endpoint(req: Request):
    if not _is_authorized(req):
        return JSONResponse(status_code=401, content={"code": 401, "data": "Invalid or missing API key"})

    content_length_hdr = req.headers.get("content-length")
    if content_length_hdr:
        try:
            # Allow JSON wrapper + base64 overhead on raw request length check
            if int(content_length_hdr) > ((MAX_IMAGE_BYTES * 4) // 3 + 65536):
                return JSONResponse(
                    status_code=413,
                    content={"code": 413, "data": f"Request exceeds maximum allowed size ({MAX_IMAGE_MB:g} MB)"},
                )
        except ValueError:
            pass

    try:
        payload = await req.json()
    except Exception:
        return JSONResponse(status_code=400, content={"code": 400, "data": "Invalid JSON payload"})

    if not isinstance(payload, dict):
        return JSONResponse(status_code=400, content={"code": 400, "data": "JSON body must be an object"})

    img_b64 = payload.get("base64", "")
    if not img_b64 or not str(img_b64).strip():
        return {"code": 101, "data": "Empty image payload"}

    try:
        img_bytes = decode_base64_image(str(img_b64))
        prepared_img, scale_x, scale_y, is_probe = await asyncio.to_thread(
            preprocess_image_bytes, img_bytes, MAX_SIDE_LEN
        )
    except PayloadTooLargeError as exc:
        return JSONResponse(status_code=413, content={"code": 413, "data": str(exc)})
    except InvalidImageError as exc:
        return JSONResponse(status_code=400, content={"code": 400, "data": str(exc)})
    except Exception as exc:
        return JSONResponse(status_code=500, content={"code": 500, "data": str(exc)})
    finally:
        # Release raw base64/decoded buffers before entering inference queue
        payload = None
        img_b64 = None

    if is_probe or prepared_img is None:
        _schedule_warmup()
        return {"code": 100, "data": []}

    sem = _get_ocr_semaphore()
    try:
        await asyncio.wait_for(sem.acquire(), timeout=QUEUE_TIMEOUT_SEC)
    except asyncio.TimeoutError:
        try:
            prepared_img.close()
        except Exception:
            pass
        return JSONResponse(
            status_code=503,
            content={"code": 503, "data": "OCR server busy, please retry shortly"},
        )

    try:
        formatted_data = await asyncio.to_thread(_run_ocr_inference, prepared_img, scale_x, scale_y)
        return {"code": 100, "data": formatted_data}
    except Exception as exc:
        logger.exception("OCR inference error: %s", exc)
        return JSONResponse(status_code=500, content={"code": 500, "data": str(exc)})
    finally:
        sem.release()
