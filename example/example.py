from source.source import WhisperAudioTranscriber, PyannoteDiarizer, SpeakerAligner
import subprocess
a = WhisperAudioTranscriber()
transcription, timestamps = a.transcribe("QA-01.mp3")
#print(transcription, timestamps)

a_ = PyannoteDiarizer("hf_token")
subprocess.run(
    [
        "ffmpeg",
        "-y",                 
        "-i", "QA-01.mp3",
        "-ar", "16000",       
        "-ac", "1",           
        "1.wav"
    ],
    check=True,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL
)
diarization = a_.diarize("1.wav")
a__ = SpeakerAligner()
speaker_transcriptions = a__.align(transcription, timestamps, diarization)
print(speaker_transcriptions)