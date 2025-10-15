from fastapi.testclient import TestClient
import io
from fastapi import UploadFile
import pytest
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import app.main
client = TestClient(app.main.app)

def test_uploadfiles_endpoint(monkeypatch):

    async def dummy_speech_rec(file):
        return [("Speaker 1", 0.0, 1.0, "Hello world")]

    monkeypatch.setattr("app.main.speech_rec", dummy_speech_rec)

    fake_audio = io.BytesIO(b"FAKEAUDIOCONTENT")
    fake_audio.name = "test.wav"

    response = client.post(
        "/uploadfiles",
        files={"files": ("test.wav", fake_audio, "audio/wav")}
    )

    assert response.status_code == 200
    json_data = response.json()
    assert isinstance(json_data, list)
    assert "status" in json_data[0]
    assert "dialog" in json_data[0]
    assert json_data[0]["status"] == "ok"
    assert json_data[0]["dialog"][0] == ["Speaker 1", 0.0, 1.0, "Hello world"]