"""Offline Windows speech. COM and its voice objects stay on the worker thread."""


def _with_speaker(action):
    import pythoncom
    from win32com.client import Dispatch

    pythoncom.CoInitialize()
    try:
        engine = Dispatch("SAPI.SpVoice")
        try:
            return action(engine)
        finally:
            del engine
    finally:
        pythoncom.CoUninitialize()


def voices():
    return _with_speaker(lambda engine: [item.GetDescription() for item in engine.GetVoices()])


def speak(text, voice="", rate=0, volume=100, stop=None):
    if stop is not None and stop.is_set():
        return

    def play(engine):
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

    _with_speaker(play)
