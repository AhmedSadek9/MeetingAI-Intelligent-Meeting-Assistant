"""Permanent backend integration tests without real model inference."""

import unittest
from unittest.mock import Mock, patch

import httpx

from src.backend import create_app


class BackendHealthIntegrationTests(unittest.IsolatedAsyncioTestCase):

    async def health(self, app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            response = await client.get("/api/health")

        self.assertEqual(response.status_code, 200)

        result = response.json()

        self.assertIs(result["ok"], True)
        self.assertIs(result["busy"], False)

        return result

    async def test_cuda_reporting(self):
        engine = Mock()
        app = create_app(mode="real", engine=engine)

        with patch("torch.cuda.is_available", return_value=True):
            result = await self.health(app)

        self.assertEqual(result["device"], "cuda")
        self.assertEqual(result["inference_mode"], "real")
        self.assertIs(result["real_engine_configured"], True)
        engine.assert_not_called()

    async def test_cpu_reporting(self):
        engine = Mock()
        app = create_app(mode="real", engine=engine)

        with patch("torch.cuda.is_available", return_value=False):
            result = await self.health(app)

        self.assertEqual(result["device"], "cpu")
        self.assertEqual(result["inference_mode"], "real")
        self.assertIs(result["real_engine_configured"], True)
        engine.assert_not_called()

    async def test_mock_device_isolation(self):
        engine = Mock()
        app = create_app(mode="mock", engine=engine)

        with patch("torch.cuda.is_available") as cuda_check:
            result = await self.health(app)

        self.assertEqual(result["device"], "cpu")
        self.assertEqual(result["inference_mode"], "mock")
        self.assertIs(result["real_engine_configured"], False)

        cuda_check.assert_not_called()
        engine.assert_not_called()

    async def test_unconfigured_real_engine(self):
        app = create_app()

        with patch("torch.cuda.is_available") as cuda_check:
            result = await self.health(app)

        self.assertEqual(result["device"], "cpu")
        self.assertEqual(result["inference_mode"], "real")
        self.assertIs(result["real_engine_configured"], False)

        cuda_check.assert_not_called()

    async def test_health_does_not_load_whisper(self):
        from src import asr
        from src.real_engine import real_inference

        app = create_app(
            mode="real",
            engine=real_inference,
        )

        with patch.object(asr, "_ENGINE", None):
            with patch.object(asr, "_Whisper") as whisper:
                with patch(
                    "torch.cuda.is_available",
                    return_value=True,
                ):
                    result = await self.health(app)

                whisper.assert_not_called()
                self.assertIsNone(asr._ENGINE)

        self.assertIs(result["real_engine_configured"], True)



class BackendApplicationWiringTests(unittest.TestCase):

    def check_mode(self, mode):
        import os
        import subprocess
        import sys
        from pathlib import Path

        code = """
import asyncio
import os
import sys
import httpx

from src.backend import app

async def main():
    mode = os.environ["MEETINGAI_MODE"]

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    ) as client:
        response = await client.get("/api/health")

    assert response.status_code == 200

    result = response.json()

    assert result["ok"] is True
    assert result["inference_mode"] == mode
    assert result["real_engine_configured"] is (mode == "real")
    assert result["busy"] is False

    if mode == "real":
        from src import asr
        assert asr._ENGINE is None
        assert "src.real_engine" in sys.modules
    else:
        assert "src.real_engine" not in sys.modules
        assert result["device"] == "cpu"

asyncio.run(main())
"""

        env = os.environ.copy()
        env["MEETINGAI_MODE"] = mode

        result = subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=Path(__file__).resolve().parents[1],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )

        self.assertEqual(
            result.returncode,
            0,
            result.stdout + result.stderr,
        )

    def test_real_application_wiring(self):
        self.check_mode("real")

    def test_mock_application_isolation(self):
        self.check_mode("mock")



class BackendRequestIntegrationTests(unittest.IsolatedAsyncioTestCase):

    def setUp(self):
        import io
        import tempfile
        from pathlib import Path

        import numpy as np
        import soundfile as sf

        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

        self.root = Path(self.temp.name)

        sr = 16000
        samples = np.zeros(3 * sr, dtype=np.float32)
        t = np.arange(sr) / sr

        samples[sr:2 * sr] = (
            0.3 * np.sin(2 * np.pi * 440 * t)
        )

        stream = io.BytesIO()
        sf.write(stream, samples, sr, format="WAV")

        self.audio = stream.getvalue()

    async def post(self, engine, model="baseline", speakers="2"):
        app = create_app(
            mode="real",
            engine=engine,
            temp_root=self.root,
        )

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            response = await client.post(
                "/api/transcribe",
                data={
                    "model_id": model,
                    "n_speakers": speakers,
                },
                files={
                    "file": (
                        "synthetic.wav",
                        self.audio,
                        "audio/wav",
                    )
                },
            )

            health = await client.get("/api/health")

        self.assertEqual(health.status_code, 200)
        self.assertIs(health.json()["busy"], False)
        self.assertEqual(list(self.root.iterdir()), [])

        return response

    async def test_real_engine_request_forwarding(self):
        for model in ("baseline", "fine_tuned"):
            for speakers in (2, 3, 4):
                with self.subTest(model=model, speakers=speakers):
                    engine = Mock(return_value=([], []))

                    response = await self.post(
                        engine,
                        model=model,
                        speakers=str(speakers),
                    )

                    self.assertEqual(response.status_code, 200)

                    engine.assert_called_once()

                    args, kwargs = engine.call_args

                    self.assertEqual(len(args), 1)

                    chunks = args[0]

                    self.assertTrue(chunks)

                    self.assertEqual(
                        kwargs,
                        {
                            "model_id": model,
                            "n_speakers": speakers,
                        },
                    )

                    for chunk in chunks:
                        self.assertEqual(
                            chunk["sample_rate"], 16000
                        )
                        self.assertEqual(chunk["channels"], 1)
                        self.assertEqual(
                            chunk["source_file"], "synthetic.wav"
                        )

                    result = response.json()

                    self.assertEqual(
                        result["inference_mode"], "real"
                    )
                    self.assertEqual(result["model_id"], model)
                    self.assertEqual(
                        result["requested_speakers"], speakers
                    )
                    self.assertIs(result["empty"], True)
                    self.assertEqual(
                        result["reason"], "NO_TRANSCRIPT"
                    )

    async def test_model_unavailable_propagation(self):
        from src.pipeline import PipelineError

        engine = Mock(
            side_effect=PipelineError(
                "MODEL_UNAVAILABLE",
                "The selected model is unavailable.",
                503,
            )
        )

        response = await self.post(engine)

        self.assertEqual(response.status_code, 503)
        self.assertEqual(
            response.json()["detail"]["code"],
            "MODEL_UNAVAILABLE",
        )

        engine.assert_called_once()

    async def test_insufficient_speech_propagation(self):
        from src.pipeline import PipelineError

        engine = Mock(
            side_effect=PipelineError(
                "INSUFFICIENT_SPEECH",
                "Unable to identify requested speakers.",
                422,
            )
        )

        response = await self.post(engine)

        self.assertEqual(response.status_code, 422)
        self.assertEqual(
            response.json()["detail"]["code"],
            "INSUFFICIENT_SPEECH",
        )

        engine.assert_called_once()

    async def test_unexpected_engine_error_is_sanitized(self):
        engine = Mock(
            side_effect=RuntimeError(
                "PRIVATE_INTERNAL_ENGINE_ERROR"
            )
        )

        with self.assertLogs("meetingai", level="ERROR"):
            response = await self.post(engine)

        self.assertEqual(response.status_code, 500)
        self.assertEqual(
            response.json()["detail"]["code"],
            "PROCESSING_FAILED",
        )

        self.assertNotIn(
            "PRIVATE_INTERNAL_ENGINE_ERROR",
            response.text,
        )

        engine.assert_called_once()


if __name__ == "__main__":
    unittest.main()
