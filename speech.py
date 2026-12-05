def speak(text):
    """Called on a background thread; Windows SAPI needs COM on that thread."""
    import pythoncom
    import pyttsx3

    pythoncom.CoInitialize()
    try:
        engine = pyttsx3.init("sapi5")
        for voice in engine.getProperty("voices"):
            if any("en" == str(lang).lower()[:2] for lang in voice.languages):
                engine.setProperty("voice", voice.id)
                break
        engine.say(text)
        engine.runAndWait()
        engine.stop()
        del engine
    finally:
        pythoncom.CoUninitialize()
