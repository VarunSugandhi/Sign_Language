"""Offline Windows speech. COM and its voice objects stay on the worker thread."""
from contextlib import contextmanager


@contextmanager
def _speaker():
    import pythoncom
    from win32com.client import Dispatch

    pythoncom.CoInitialize()
    try:
        engine = Dispatch("SAPI.SpVoice")
        yield engine
        del engine
    finally:
        pythoncom.CoUninitialize()


def voices():
    with _speaker() as engine:
        return [item.GetDescription() for item in engine.GetVoices()]


def speak(text, voice="", rate=0, volume=100, stop=None):
    if stop is not None and stop.is_set():
        return
    with _speaker() as engine:
        if voice:
            for item in engine.GetVoices():
                if item.GetDescription() == voice:
                    engine.Voice = item
                    break
        engine.Rate = rate
        engine.Volume = volume
        engine.Speak(text, 3)
        while not engine.WaitUntilDone(60):
            if stop is not None and stop.is_set():
                engine.Speak("", 3)
                break
