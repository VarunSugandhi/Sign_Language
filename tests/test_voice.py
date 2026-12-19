"""Voice choice without requiring Windows language packs during testing."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import speech


class VoiceTests(unittest.TestCase):
    def test_heera_preferred_even_when_another_indian_voice_is_first(self):
        engine = Mock()
        engine.GetVoices.return_value = []
        heera = SimpleNamespace(Id="MSTTS_V110_enIN_HeeraM")
        ravi = SimpleNamespace(Id="MSTTS_V110_enIN_RaviM")
        with patch.object(speech, "_india_voices", return_value=[ravi, heera]):
            speech._select_voice(engine)
        self.assertIs(engine.Voice, heera)

    def test_desktop_voice_when_onecore_is_missing(self):
        engine = Mock()
        ravi = SimpleNamespace(Id="enIN_Ravi")
        engine.GetVoices.return_value = [ravi]
        with patch.object(speech, "_india_voices", side_effect=OSError):
            speech._select_voice(engine)
        engine.GetVoices.assert_called_once_with("Language=4009")
        self.assertIs(engine.Voice, ravi)

    def test_preserves_windows_default_without_indian_english(self):
        engine = Mock()
        default = engine.Voice
        engine.GetVoices.return_value = []
        with patch.object(speech, "_india_voices", return_value=[]):
            speech._select_voice(engine)
        self.assertIs(engine.Voice, default)
