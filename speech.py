"""Offline Windows speech. Each caller uses its own COM objects."""


def _india_voices():
    # Windows language packs can be present only in the OneCore catalogue.
    from win32com.client import Dispatch

    category = Dispatch("SAPI.SpObjectTokenCategory")
    category.SetId(r"HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\Speech_OneCore\Voices", False)
    return list(category.EnumerateTokens("Language=4009"))


def _select_voice(engine):
    """Prefer Heera, then another Indian English voice, then the Windows default."""
    try:
        candidates = _india_voices()
    except Exception:
        candidates = []
    try:
        candidates.extend(engine.GetVoices("Language=4009"))
    except Exception:
        pass
    for token in sorted(candidates, key=lambda t: "heera" not in t.Id.lower()):
        try:
            engine.Voice = token
            return
        except Exception:
            continue


def _with_speaker(action):
    import pythoncom
    from win32com.client import Dispatch

    pythoncom.CoInitialize()
    try:
        engine = Dispatch("SAPI.SpVoice")
        try:
            _select_voice(engine)
            return action(engine)
        finally:
            del engine
    finally:
        pythoncom.CoUninitialize()


def voice_name():
    return _with_speaker(lambda engine: engine.Voice.GetDescription())


def speak(text, rate=0, volume=100, stop=None):
    if stop is not None and stop.is_set():
        return

    def play(engine):
        engine.Rate = rate
        engine.Volume = volume
        engine.Speak(text, 3)
        while not engine.WaitUntilDone(60):
            if stop is not None and stop.is_set():
                engine.Speak("", 3)
                break

    _with_speaker(play)
