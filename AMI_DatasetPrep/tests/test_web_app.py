import unittest

import httpx

from src.web_app import app


class WebAppTests(unittest.IsolatedAsyncioTestCase):

    async def get(self, path):

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:

            return await client.get(path)

    async def test_homepage(self):

        response = await self.get("/")

        self.assertEqual(response.status_code, 200)

        self.assertIn(
            "text/html",
            response.headers["content-type"],
        )

        for control in [
            "audioFile",
            "audioPlayer",
            "modelSelect",
            "speakerSelect",
            "transcribeButton",
            "waveformPlot",
            "spectrogramPlot",
            "mfccPlot",
            "searchInput",
            "exportTxt",
            "exportJson",
            "transcriptBody",
        ]:
            self.assertIn(
                f'id="{control}"',
                response.text,
            )

        self.assertIn(
            "Transcript speakers",
            response.text,
        )

    async def test_css(self):

        response = await self.get("/static/style.css")

        self.assertEqual(response.status_code, 200)

        self.assertIn(
            "text/css",
            response.headers["content-type"],
        )

    async def test_javascript(self):

        response = await self.get("/static/app.js")

        self.assertEqual(response.status_code, 200)

        self.assertIn("javascript",
                      response.headers["content-type"])

        self.assertIn("/api/transcribe", response.text)

    async def test_health_preserved(self):

        response = await self.get("/api/health")

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["ok"])

    async def test_unrelated_file_not_served(self):

        response = await self.get(
            "/static/requirements_backend.txt"
        )

        self.assertEqual(response.status_code, 404)


if __name__ == "__main__":
    unittest.main()