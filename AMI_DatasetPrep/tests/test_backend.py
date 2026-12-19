import asyncio
import io
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
import numpy as np
import soundfile as sf

from src.backend import create_app


class BackendTests(unittest.IsolatedAsyncioTestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

        self.root = Path(self.temp.name)
        self.upload_root = self.root / "requests"
        self.upload_root.mkdir()

        sr = 16000
        samples = np.zeros(5 * sr, dtype=np.float32)
        t = np.arange(sr) / sr

        samples[sr:2*sr] = (
            0.3 * np.sin(2 * np.pi * 440 * t)
        )

        samples[3*sr:4*sr] = (
            0.3 * np.sin(2 * np.pi * 880 * t)
        )

        self.active = self.make_wav(samples)
        self.silent = self.make_wav(np.zeros(sr))

    def make_wav(self, samples):
        stream = io.BytesIO()

        sf.write(
            stream,
            samples,
            16000,
            format="WAV",
        )

        return stream.getvalue()

    def app(self, mode="mock", **kwargs):
        return create_app(
            mode=mode,
            temp_root=self.upload_root,
            **kwargs,
        )

    async def post(
        self,
        app,
        content=None,
        filename="meeting.wav",
        model="baseline",
        speakers="2",
    ):

        if content is None:
            content = self.active

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:

            return await client.post(
                "/api/transcribe",
                data={
                    "model_id": model,
                    "n_speakers": speakers,
                },
                files={
                    "file": (
                        filename,
                        content,
                        "application/octet-stream",
                    )
                },
            )

    def verify_cleanup(self):
        self.assertEqual(
            list(self.upload_root.iterdir()), []
        )

    def verify_error(self, response, status, code):
        self.assertEqual(response.status_code, status)
        self.assertEqual(
            response.json()["detail"]["code"],
            code,
        )

    async def test_health(self):

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(
                app=self.app(mode="real")
            ),
            base_url="http://testserver",
        ) as client:

            response = await client.get("/api/health")

        self.assertEqual(response.status_code, 200)
        result = response.json()

        self.assertTrue(result["ok"])
        self.assertEqual(result["inference_mode"], "real")
        self.assertFalse(result["real_engine_configured"])
        self.assertFalse(result["busy"])

    async def test_mock_upload(self):

        response = await self.post(self.app())

        self.assertEqual(response.status_code, 200)
        result = response.json()

        self.assertEqual(result["inference_mode"], "mock")
        self.assertEqual(result["chunk_count"], 2)
        self.assertFalse(result["empty"])

        self.assertEqual(
            set(result["plots"]),
            {"waveform", "spectrogram", "mfcc"},
        )

        self.assertTrue(
            result["segments"][0]["text"].startswith(
                "[DEMO ONLY]"
            )
        )

        self.verify_cleanup()

    async def test_real_model_unavailable(self):

        response = await self.post(
            self.app(mode="real")
        )

        self.verify_error(
            response, 503, "MODEL_UNAVAILABLE"
        )

        self.verify_cleanup()

    async def test_silent_audio(self):

        response = await self.post(
            self.app(mode="real"),
            content=self.silent,
        )

        self.assertEqual(response.status_code, 200)

        self.assertTrue(response.json()["empty"])

        self.assertEqual(
            response.json()["reason"], "NO_SPEECH"
        )

        self.verify_cleanup()

    async def test_invalid_model(self):

        response = await self.post(
            self.app(), model="invalid"
        )

        self.verify_error(
            response, 422, "INVALID_OPTIONS"
        )

    async def test_invalid_speaker_count(self):

        response = await self.post(
            self.app(), speakers="8"
        )

        self.verify_error(
            response, 422, "INVALID_OPTIONS"
        )

    async def test_unsupported_file(self):

        response = await self.post(
            self.app(), filename="test.txt"
        )

        self.verify_error(
            response, 400, "INVALID_AUDIO"
        )

    async def test_corrupted_file(self):

        response = await self.post(
            self.app(), content=b"invalid audio"
        )

        self.verify_error(
            response, 400, "INVALID_AUDIO"
        )

        self.verify_cleanup()

    async def test_empty_upload(self):

        response = await self.post(
            self.app(), content=b""
        )

        self.verify_error(
            response, 400, "INVALID_AUDIO"
        )

        self.verify_cleanup()

    async def test_file_size_limit(self):

        response = await self.post(
            self.app(max_upload_bytes=32)
        )

        self.verify_error(
            response, 413, "FILE_TOO_LARGE"
        )

        self.verify_cleanup()

    async def test_missing_file(self):

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(
                app=self.app()
            ),
            base_url="http://testserver",
        ) as client:

            response = await client.post(
                "/api/transcribe",
                data={
                    "model_id": "baseline",
                    "n_speakers": "2",
                },
            )

        self.verify_error(
            response, 400, "INVALID_AUDIO"
        )

    async def test_safe_filename(self):

        def fake_pipeline(**kwargs):

            self.assertEqual(
                kwargs["file_path"].name,
                "upload.wav",
            )

            self.assertEqual(
                kwargs["source_name"],
                "meeting.wav",
            )

            return {"empty": True}

        with patch(
            "src.backend.run_pipeline",
            side_effect=fake_pipeline,
        ):

            response = await self.post(
                self.app(),
                filename="../../meeting.wav",
            )

        self.assertEqual(response.status_code, 200)
        self.verify_cleanup()

    async def test_unexpected_error_cleanup(self):

        with patch(
            "src.backend.run_pipeline",
            side_effect=RuntimeError(
                "private internal error"
            ),
        ):

            with self.assertLogs(
                "meetingai", level="ERROR"
            ):

                response = await self.post(self.app())

        self.verify_error(
            response, 500, "PROCESSING_FAILED"
        )

        self.assertNotIn(
            "private internal error",
            response.text,
        )

        self.verify_cleanup()

    async def test_busy_request(self):

        entered = threading.Event()
        release = threading.Event()

        def slow_pipeline(**kwargs):
            entered.set()

            if not release.wait(15):
                raise RuntimeError("Test timeout.")

            return {"empty": True}

        app = self.app()

        with patch(
            "src.backend.run_pipeline",
            side_effect=slow_pipeline,
        ):

            first = asyncio.create_task(
                self.post(app)
            )

            try:
                reached = await asyncio.to_thread(
                    entered.wait, 10
                )

                self.assertTrue(reached)

                second = await self.post(app)

                self.verify_error(
                    second, 429, "BUSY"
                )

            finally:
                release.set()

                response = await asyncio.wait_for(
                    first, timeout=15
                )

        self.assertEqual(response.status_code, 200)
        self.verify_cleanup()

    async def test_mp3_upload(self):

        path = self.root / "sample.mp3"

        t = np.arange(16000) / 16000

        sf.write(
            path,
            0.3 * np.sin(2 * np.pi * 440 * t),
            16000,
            format="MP3",
        )

        response = await self.post(
            self.app(),
            content=path.read_bytes(),
            filename="sample.mp3",
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json()["inference_mode"], "mock"
        )

        self.verify_cleanup()


if __name__ == "__main__":
    unittest.main()