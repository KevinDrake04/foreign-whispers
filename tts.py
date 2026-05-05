"""Shim so legacy ``import tts`` resolves to ``api.src.services.tts_engine``.

``tests/test_tts_baseline_flag`` reloads ``tts`` after changing ``FW_ALIGNMENT``;
aliasing to the engine module keeps alignment flags in sync.
"""

import sys

from api.src.services import tts_engine

sys.modules[__name__] = tts_engine
