"""Offline, deterministic contract checks. No torch, weights or AMI required."""
import unittest
from unittest.mock import patch
import json
import numpy as np
from src import asr


def chunk(i=1, start=5.2, seconds=1):
    return dict(chunk_id=i, source_file="demo.wav", start_sec=start,
                end_sec=start+seconds, sample_rate=16000, channels=1,
                audio_array=np.full(round(seconds*16000), .25, dtype=np.float32))


class Tokenizer:
    def decode(self, ids, **kwargs):
        return " ".join({1:"First", 2:"Second"}.get(i,"") for i in ids).strip()


class Contract(unittest.TestCase):
    def test_silence(self):
        c = chunk()
        c["audio_array"][:] = 0
        for clips in ([], [c]):
            self.assertEqual(asr.transcribe_chunks(clips, model_id="baseline"), [])

    def test_input(self):
        for bad in [dict(channels=2), dict(sample_rate=8000), dict(end_sec=12.0),
                    dict(start_sec=-1), dict(audio_array=np.ones(16000)),
                    dict(audio_array=np.full(16000, np.nan, dtype=np.float32)),
                    dict(audio_array=np.full(16000, 1.5, dtype=np.float32))]:
            with self.assertRaises(ValueError):
                asr._validate([{**chunk(), **bad}], "baseline")
        with self.assertRaises(ValueError):
            asr._validate([chunk(seconds=31)], "fine_tuned")
        with self.assertRaises(ValueError):
            asr._validate([chunk()], "multilingual")

    def test_sequence(self):
        for other in (chunk(2, 5.5), chunk(1, 8), dict(chunk(2,8),source_file="B.wav")):
            with self.assertRaises(ValueError):
                asr._validate([chunk(),other], "baseline")

    def test_timestamp_tokens(self):
        raw = [0,1000,1,1050,1050,2,1110,0]
        p = asr._parts(raw, Tokenizer(), 1000, 2.0)
        self.assertEqual(p,[(0.,1.,"First","whisper"),(1.,2.,"Second","clipped")])

    def test_unpaired(self):
        p = asr._parts([1,2], Tokenizer(), 1000, 1.5)
        self.assertEqual(p,[(0.,1.5,"First Second","chunk_bounds")])

    def test_offset(self):
        with patch.object(asr, "_load") as load:
            load.return_value.decode.return_value = [(.30,3.20,"Can we start?","whisper"),
                                                    (3.60,7.30,"Yes, let's start.","whisper")]
            rows = asr.transcribe_chunks([chunk(seconds=7.6)],model_id="fine_tuned")
            np.testing.assert_allclose([(x["start_sec"],x["end_sec"]) for x in rows],
                                       [(5.5,8.4),(8.8,12.5)])
            self.assertEqual(rows[0]["processing_time"],rows[1]["processing_time"])
            self.assertEqual(set(rows[0]),{"chunk_id","start_sec","end_sec","text",
                                           "model_id","language","processing_time"})
            json.dumps(rows,allow_nan=False)

    def test_retry(self):
        for failed in ([], [(0,1,"th "*222,"whisper")]):
            calls=[]
            def decode(y,mode,retry):
                calls.append(retry)
                return [(0,1,"th th th th this one","whisper")] if retry else failed
            rows, log = asr._run([chunk()],"fine_tuned",decode)
            self.assertEqual(calls,[False,True])
            self.assertEqual(rows[0]["text"],"th th th th this one")
            self.assertEqual(log[0]["attempts"],2)

    def test_failed_retry(self):
        with self.assertLogs(asr.__name__,level="WARNING"):
            rows,logs=asr._run([chunk()],"fine_tuned",lambda *a:[(0,1,"th "*10,"whisper")])
        self.assertEqual(rows,[])
        self.assertEqual(logs[0]["review"],["repetition"])

    def test_boundary(self):
        for length, gap, expected in [(30,0,"again"), (30,1,"we should begin here again"),
                                      (8,0,"we should begin here again")]:
            chunks = [chunk(1,0,length),chunk(2,length+gap)]
            responses = iter([[(0,length,"we should begin here","whisper")],
                              [(0,1,"we should begin here again","whisper")]])
            rows, log = asr._run(chunks, "baseline", lambda *a:next(responses))
            self.assertEqual(rows[-1]["text"],expected)

    def test_yes(self):
        pair = [chunk(1,0,30),chunk(2,30)]
        rows, log = asr._run(pair,"fine_tuned",lambda a,*_:[(0,len(a)/16000,"yes yes","whisper")])
        self.assertEqual([x["text"] for x in rows],["yes yes","yes yes"])
