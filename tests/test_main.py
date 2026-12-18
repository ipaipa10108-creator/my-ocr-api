import asyncio
import base64
import io
import json
import os
import threading
import time
import unittest
from pathlib import Path
import sys

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Disable background preload during import so tests control engine mocking cleanly
os.environ.setdefault("OCR_PRELOAD_ON_STARTUP", "false")

import main


class FloatLike:
    """Mimics numpy.float32 behavior without requiring numpy during tests."""

    def __init__(self, value: float):
        self._v = float(value)

    def __float__(self) -> float:
        return self._v


async def call_asgi(app, method: str, path: str, body: bytes = b"", headers: dict | None = None):
    hdrs = [(b"content-type", b"application/json"), (b"origin", b"https://pr-remover.pages.dev")]
    if headers:
        hdrs.extend([(k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in headers.items()])

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method.upper(),
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("latin-1"),
        "query_string": b"",
        "headers": hdrs,
        "client": ("127.0.0.1", 12345),
        "server": ("testserver", 80),
    }

    sent_body = False

    async def receive():
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}

    response_status = None
    response_headers = {}
    response_chunks = []

    async def send(message):
        nonlocal response_status, response_headers
        if message["type"] == "http.response.start":
            response_status = message["status"]
            response_headers = {
                k.decode("latin-1").lower(): v.decode("latin-1")
                for k, v in message.get("headers", [])
            }
        elif message["type"] == "http.response.body":
            response_chunks.append(message.get("body", b""))

    await app(scope, receive, send)
    raw = b"".join(response_chunks)
    return response_status, response_headers, json.loads(raw.decode("utf-8"))


def make_png_b64(img: Image.Image, exif_orientation: int | None = None) -> str:
    buf = io.BytesIO()
    if exif_orientation is not None:
        exif = img.getexif()
        exif[274] = exif_orientation  # Orientation tag
        img.save(buf, format="PNG", exif=exif.tobytes())
    else:
        img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class TestMyOcrApi(unittest.TestCase):
    def setUp(self):
        self.orig_engine = main._engine
        self.orig_error = main._engine_error
        self.orig_creator = main._create_ocr_engine
        self.orig_api_key = main.OCR_API_KEY
        self.orig_max_mb = main.MAX_IMAGE_MB
        self.orig_max_bytes = main.MAX_IMAGE_BYTES
        self.orig_preload = main.PRELOAD_ON_STARTUP

        main._engine = None
        main._engine_error = None
        main.OCR_API_KEY = ""
        main.PRELOAD_ON_STARTUP = False

    def tearDown(self):
        main._engine = self.orig_engine
        main._engine_error = self.orig_error
        main._create_ocr_engine = self.orig_creator
        main.OCR_API_KEY = self.orig_api_key
        main.MAX_IMAGE_MB = self.orig_max_mb
        main.MAX_IMAGE_BYTES = self.orig_max_bytes
        main.PRELOAD_ON_STARTUP = self.orig_preload

    def test_root_and_health_endpoints(self):
        main._engine = lambda _img: ([], None)
        status_r, hdrs_r, body_r = asyncio.run(call_asgi(main.app, "GET", "/"))
        self.assertEqual(status_r, 200)
        self.assertEqual(body_r["status"], "running")
        self.assertEqual(body_r["version"], "2.1.2")
        self.assertEqual(body_r["engine_ready"], True)
        self.assertEqual(hdrs_r.get("access-control-allow-origin"), "*")

        status_h, _, body_h = asyncio.run(call_asgi(main.app, "GET", "/health"))
        self.assertEqual(status_h, 200)
        self.assertEqual(body_h["status"], "ok")
        self.assertEqual(body_h["version"], "2.1.2")
        self.assertEqual(body_h["config"]["max_side_len"], main.MAX_SIDE_LEN)
        self.assertEqual(body_h["config"]["det_limit_side_len"], 736)
        self.assertIs(body_h["config"]["use_cls"], False)
        self.assertEqual(body_h["config"]["rec_batch_num"], 1)
        self.assertEqual(body_h["config"]["intra_threads"], main.INTRA_THREADS)
        self.assertIn("memory_mb", body_h)
        self.assertIn("rss_mb", body_h["memory_mb"])
        self.assertIn("peak_rss_mb", body_h["memory_mb"])

    def test_parse_allowed_origins_sanitization(self):
        self.assertEqual(main._parse_allowed_origins(""), ["*"])
        self.assertEqual(main._parse_allowed_origins(" * "), ["*"])
        self.assertEqual(
            main._parse_allowed_origins(" https://pr-remover.pages.dev/ , http://localhost:5173/ "),
            ["https://pr-remover.pages.dev", "http://localhost:5173"],
        )
        self.assertEqual(
            main._parse_allowed_origins("https://pr-remover.pages.dev, *"),
            ["*"],
        )

    def test_get_memory_mb_and_configure_low_memory_ort_options(self):
        import types

        mem = main._get_memory_mb()
        self.assertIn("rss_mb", mem)
        self.assertIn("peak_rss_mb", mem)
        if os.path.exists("/proc/self/status"):
            self.assertIsInstance(mem["rss_mb"], float)
            self.assertGreater(mem["rss_mb"], 0.0)

        class FakeSessionOptions:
            def __init__(self):
                self.enable_cpu_mem_arena = True
                self.enable_mem_pattern = True
                self.enable_mem_reuse = False
                self.execution_mode = None
                self.graph_optimization_level = None

        init_calls = 0

        class FakeOrtInferSession:
            @staticmethod
            def _init_sess_opts(_config):
                nonlocal init_calls
                init_calls += 1
                return FakeSessionOptions()

        fake_ort = types.ModuleType("onnxruntime")
        fake_ort.ExecutionMode = types.SimpleNamespace(ORT_SEQUENTIAL="SEQ")
        fake_ort.GraphOptimizationLevel = types.SimpleNamespace(ORT_ENABLE_BASIC="BASIC")

        fake_rapid_pkg = types.ModuleType("rapidocr_onnxruntime")
        fake_rapid_utils = types.ModuleType("rapidocr_onnxruntime.utils")
        fake_infer_mod = types.ModuleType("rapidocr_onnxruntime.utils.infer_engine")
        fake_infer_mod.OrtInferSession = FakeOrtInferSession

        saved = {
            name: sys.modules.get(name)
            for name in (
                "onnxruntime",
                "rapidocr_onnxruntime",
                "rapidocr_onnxruntime.utils",
                "rapidocr_onnxruntime.utils.infer_engine",
            )
        }
        sys.modules["onnxruntime"] = fake_ort
        sys.modules["rapidocr_onnxruntime"] = fake_rapid_pkg
        sys.modules["rapidocr_onnxruntime.utils"] = fake_rapid_utils
        sys.modules["rapidocr_onnxruntime.utils.infer_engine"] = fake_infer_mod
        try:
            main._configure_low_memory_ort_options()
            # Calling a second time must be idempotent (no double-wrapping)
            main._configure_low_memory_ort_options()

            opts = FakeOrtInferSession._init_sess_opts({})
            self.assertEqual(init_calls, 1)
            self.assertIs(opts.enable_cpu_mem_arena, False)
            self.assertIs(opts.enable_mem_pattern, False)
            self.assertIs(opts.enable_mem_reuse, True)
            self.assertEqual(opts.execution_mode, "SEQ")
            self.assertEqual(opts.graph_optimization_level, "BASIC")
        finally:
            for name, orig in saved.items():
                if orig is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = orig

    def test_create_ocr_engine_passes_memory_and_speed_defaults(self):
        import types

        captured_kwargs = {}

        class FakeRapidOCR:
            def __init__(self, **kwargs):
                captured_kwargs.update(kwargs)
                self.text_cls = object()

        fake_mod = types.ModuleType("rapidocr_onnxruntime")
        fake_mod.RapidOCR = FakeRapidOCR
        orig_mod = sys.modules.get("rapidocr_onnxruntime")
        sys.modules["rapidocr_onnxruntime"] = fake_mod
        try:
            engine = main._create_ocr_engine()
            self.assertIsInstance(engine, FakeRapidOCR)
            self.assertEqual(captured_kwargs["det_limit_side_len"], 736)
            self.assertIs(captured_kwargs["use_cls"], False)
            self.assertEqual(captured_kwargs["rec_batch_num"], 1)
            self.assertEqual(captured_kwargs["cls_batch_num"], 1)
            self.assertEqual(captured_kwargs["intra_op_num_threads"], 1)
            self.assertIsNone(engine.text_cls)
        finally:
            if orig_mod is None:
                sys.modules.pop("rapidocr_onnxruntime", None)
            else:
                sys.modules["rapidocr_onnxruntime"] = orig_mod

    def test_probe_1x1_returns_fast_without_running_inference(self):
        calls = 0

        def fake_engine(_img):
            nonlocal calls
            calls += 1
            return ([], None)

        main._engine = fake_engine
        probe_b64 = make_png_b64(Image.new("RGBA", (1, 1), (0, 0, 0, 0)))
        status, _, data = asyncio.run(
            call_asgi(main.app, "POST", "/api/ocr", json.dumps({"base64": probe_b64}).encode("utf-8"))
        )
        self.assertEqual(status, 200)
        self.assertEqual(data, {"code": 100, "data": []})
        self.assertEqual(calls, 0)

    def test_data_url_prefix_and_rescaled_pure_float_boxes(self):
        seen_sizes = []

        def fake_engine(img):
            seen_sizes.append(img.size)
            box = [
                [FloatLike(50.0), FloatLike(100.0)],
                [FloatLike(250.0), FloatLike(100.0)],
                [FloatLike(250.0), FloatLike(140.0)],
                [FloatLike(50.0), FloatLike(140.0)],
            ]
            return ([(box, "王小明", FloatLike(0.98765))], None)

        main._engine = fake_engine
        large_img = Image.new("RGB", (3200, 1600), (255, 255, 255))
        b64 = "data:image/png;base64," + make_png_b64(large_img)

        status, _, res = asyncio.run(
            call_asgi(main.app, "POST", "/api/ocr", json.dumps({"base64": b64}).encode("utf-8"))
        )
        self.assertEqual(status, 200)
        self.assertEqual(seen_sizes, [(1600, 800)])
        self.assertEqual(res["code"], 100)
        self.assertEqual(len(res["data"]), 1)
        item = res["data"][0]
        self.assertEqual(item["text"], "王小明")
        self.assertIs(type(item["score"]), float)
        self.assertAlmostEqual(item["score"], 0.9877, places=4)
        self.assertEqual(
            item["box"],
            [[100.0, 200.0], [500.0, 200.0], [500.0, 280.0], [100.0, 280.0]],
        )
        self.assertIs(type(item["box"][0][0]), float)

    def test_rgba_white_flatten_and_dark_mode_auto_invert(self):
        # 1. RGBA transparent PNG -> flattened onto pure white RGB
        rgba_img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        prep_rgba, sx, sy, is_probe = main.preprocess_image_bytes(
            base64.b64decode(make_png_b64(rgba_img))
        )
        self.assertFalse(is_probe)
        self.assertEqual((sx, sy), (1.0, 1.0))
        self.assertEqual(prep_rgba.mode, "RGB")
        self.assertEqual(prep_rgba.getpixel((0, 0)), (255, 255, 255))
        prep_rgba.close()

        # 2. Dark mode image (black background with white bar) -> auto-inverted to bright background
        dark_img = Image.new("RGB", (200, 200), (10, 10, 10))
        for x in range(40, 160):
            for y in range(85, 115):
                dark_img.putpixel((x, y), (245, 245, 245))
        prep_dark, _, _, _ = main.preprocess_image_bytes(
            base64.b64decode(make_png_b64(dark_img))
        )
        bg_px = prep_dark.getpixel((0, 0))
        fg_px = prep_dark.getpixel((100, 100))
        self.assertGreater(bg_px[0], 200)
        self.assertLess(fg_px[0], 30)
        prep_dark.close()

    def test_exif_transpose_applied(self):
        # Stored 100x200 with EXIF Orientation=6 (rotate 270 CCW / 90 CW) -> 200x100 upright
        rotated = Image.new("RGB", (100, 200), (255, 255, 255))
        b64 = make_png_b64(rotated, exif_orientation=6)
        prep, sx, sy, is_probe = main.preprocess_image_bytes(base64.b64decode(b64))
        self.assertFalse(is_probe)
        self.assertEqual(prep.size, (200, 100))
        self.assertEqual((sx, sy), (1.0, 1.0))
        prep.close()

    def test_error_responses_preserve_cors_and_status_codes(self):
        # 1. Empty base64 -> code 101 contract
        st_empty, _, body_empty = asyncio.run(
            call_asgi(main.app, "POST", "/api/ocr", json.dumps({"base64": ""}).encode("utf-8"))
        )
        self.assertEqual(st_empty, 200)
        self.assertEqual(body_empty, {"code": 101, "data": "Empty image payload"})

        # 2. Invalid base64 -> 400 with CORS header
        st_bad, hdrs_bad, body_bad = asyncio.run(
            call_asgi(main.app, "POST", "/api/ocr", json.dumps({"base64": "!!!not-base64!!!"}).encode("utf-8"))
        )
        self.assertEqual(st_bad, 400)
        self.assertEqual(body_bad["code"], 400)
        self.assertEqual(hdrs_bad.get("access-control-allow-origin"), "*")

        # 3. Oversized image payload -> 413 with CORS header
        main.MAX_IMAGE_BYTES = 64
        main.MAX_IMAGE_MB = 0.0001
        big_b64 = make_png_b64(Image.new("RGB", (128, 128), (255, 255, 255)))
        st_big, hdrs_big, body_big = asyncio.run(
            call_asgi(main.app, "POST", "/api/ocr", json.dumps({"base64": big_b64}).encode("utf-8"))
        )
        self.assertEqual(st_big, 413)
        self.assertEqual(body_big["code"], 413)
        self.assertEqual(hdrs_big.get("access-control-allow-origin"), "*")

    def test_optional_api_key_authentication(self):
        main.OCR_API_KEY = "super-secret-ocr-key"
        main._engine = lambda _img: ([], None)
        probe = json.dumps({"base64": make_png_b64(Image.new("RGB", (1, 1), (255, 255, 255)))}).encode("utf-8")

        st_missing, _, _ = asyncio.run(call_asgi(main.app, "POST", "/api/ocr", probe))
        self.assertEqual(st_missing, 401)

        st_wrong, _, _ = asyncio.run(
            call_asgi(main.app, "POST", "/api/ocr", probe, headers={"X-API-Key": "wrong"})
        )
        self.assertEqual(st_wrong, 401)

        st_header, _, body_header = asyncio.run(
            call_asgi(main.app, "POST", "/api/ocr", probe, headers={"X-API-Key": "super-secret-ocr-key"})
        )
        self.assertEqual(st_header, 200)
        self.assertEqual(body_header["code"], 100)

        st_bearer, _, body_bearer = asyncio.run(
            call_asgi(
                main.app,
                "POST",
                "/api/ocr",
                probe,
                headers={"Authorization": "Bearer super-secret-ocr-key"},
            )
        )
        self.assertEqual(st_bearer, 200)
        self.assertEqual(body_bearer["code"], 100)

    def test_concurrent_ocr_requests_serialize_to_single_inference(self):
        lock = threading.Lock()
        active = 0
        max_active = 0

        def slow_engine(_img):
            nonlocal active, max_active
            with lock:
                active += 1
                if active > max_active:
                    max_active = active
            time.sleep(0.04)
            with lock:
                active -= 1
            return ([[[[0, 0], [10, 0], [10, 10], [0, 10]], "測試", 0.99]], None)

        main._engine = slow_engine
        payload = json.dumps(
            {"base64": make_png_b64(Image.new("RGB", (64, 64), (255, 255, 255)))}
        ).encode("utf-8")

        async def run_parallel():
            return await asyncio.gather(
                call_asgi(main.app, "POST", "/api/ocr", payload),
                call_asgi(main.app, "POST", "/api/ocr", payload),
                call_asgi(main.app, "POST", "/api/ocr", payload),
            )

        results = asyncio.run(run_parallel())
        for status, _, body in results:
            self.assertEqual(status, 200)
            self.assertEqual(body["code"], 100)
            self.assertEqual(body["data"][0]["text"], "測試")
        self.assertEqual(max_active, 1)


if __name__ == "__main__":
    unittest.main()
