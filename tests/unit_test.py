import os
import sys
import io
import pytest
from fastapi import HTTPException, UploadFile
from unittest.mock import MagicMock
from concurrent.futures import ThreadPoolExecutor
import tempfile

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def test_prepare_audio():
    from app.main import prepare_audio

    fake_file = io.BytesIO(b"fake image data")

    upload_file = UploadFile(filename="test.png", file=fake_file)
    
    with pytest.raises(HTTPException) as exc_info:
        prepare_audio(upload_file)
    assert exc_info.value.status_code == 400
    assert "Only mp3/wav files are allowed" in exc_info.value.detail

@pytest.fixture
def dummy_files():
    tmp_fd, tmp_path = tempfile.mkstemp(suffix=".mp3")
    wav_fd, wav_path = tempfile.mkstemp(suffix=".wav")

    os.close(tmp_fd)
    os.close(wav_fd)

    with open(tmp_path, "wb") as f:
        f.write(b"dummy data")
    with open(wav_path, "wb") as f:
        f.write(b"dummy data")

    yield tmp_path, wav_path

    for path in (tmp_path, wav_path):
        if os.path.exists(path):
            os.remove(path)

def test_model_call(monkeypatch, dummy_files):
    from app.main import model_call, app
    import threading
    
    tmp_path, wav_path = dummy_files

    fake_transcription = "Hello world"
    fake_timestamps = [{"timestamp": (0.0, 1.0), "text": "Hello"}]
    fake_diarization = "FAKE_DIARIZATION_OBJECT"
    fake_alignment = [("SPEAKER_00", 0.0, 1.0, "Hello")]

    mock_model = MagicMock()
    mock_model.transcribe.return_value = (fake_transcription, fake_timestamps)

    mock_model1 = MagicMock()
    mock_model1.diarize.return_value = fake_diarization

    mock_model2 = MagicMock()
    mock_model2.align.return_value = fake_alignment

    app.state.model = mock_model
    app.state.model1 = mock_model1
    app.state.model2 = mock_model2
    app.state.model_lock = threading.Lock()
    app.state.model1_lock = threading.Lock()
    app.state.executor = ThreadPoolExecutor(max_workers=1)

    result = model_call(tmp_path, wav_path)

    assert result == fake_alignment
    mock_model.transcribe.assert_called_once_with(tmp_path)
    mock_model1.diarize.assert_called_once_with(wav_path)
    mock_model2.align.assert_called_once_with(fake_transcription, fake_timestamps, fake_diarization)

    assert not os.path.exists(tmp_path)
    assert not os.path.exists(wav_path)