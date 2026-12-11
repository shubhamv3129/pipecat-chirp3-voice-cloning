"""
Pytest configuration and environment fixtures for pipecat-chirp3-voice-cloning.
Ensures server modules are importable and third-party dependencies are mocked
gracefully when not installed in the test environment.
"""

import os
import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SERVER_DIR = os.path.join(REPO_ROOT, "server")

for path in (SERVER_DIR, REPO_ROOT):
    if path not in sys.path:
        sys.path.insert(0, path)


def _register_module(name: str, attrs: dict | None = None) -> types.ModuleType:
    """Register a synthetic module and wire it onto its parent package."""
    parts = name.split(".")
    for i in range(1, len(parts) + 1):
        mod_name = ".".join(parts[:i])
        if mod_name not in sys.modules:
            mod = types.ModuleType(mod_name)
            if i < len(parts):
                mod.__path__ = []
            sys.modules[mod_name] = mod
            if i > 1:
                parent = sys.modules[".".join(parts[: i - 1])]
                setattr(parent, parts[i - 1], mod)
    target = sys.modules[name]
    if attrs:
        for key, value in attrs.items():
            setattr(target, key, value)
    return target


def _install_fallback_mocks() -> None:
    """Install lightweight mocks for third-party libraries if unavailable."""
    try:
        __import__("dotenv")
    except ImportError:
        _register_module("dotenv", {"load_dotenv": MagicMock(return_value=True)})

    try:
        __import__("websockets")
    except ImportError:
        _register_module("websockets")

    try:
        __import__("loguru")
    except ImportError:
        _register_module("loguru", {"logger": MagicMock()})

    try:
        __import__("uvicorn")
    except ImportError:
        _register_module(
            "uvicorn",
            {"Config": MagicMock(), "Server": MagicMock()},
        )

    try:
        __import__("fastapi")
    except ImportError:
        class _MockFastAPI:
            def __init__(self, *args, **kwargs):
                self.lifespan = kwargs.get("lifespan")

            def add_middleware(self, *args, **kwargs):
                return None

            def mount(self, *args, **kwargs):
                return None

            def get(self, *args, **kwargs):
                return lambda func: func

            def post(self, *args, **kwargs):
                return lambda func: func

            def websocket(self, *args, **kwargs):
                return lambda func: func

        class _MockFileResponse:
            def __init__(self, path, *args, **kwargs):
                self.path = str(path)

        _register_module(
            "fastapi",
            {
                "FastAPI": _MockFastAPI,
                "Request": MagicMock,
                "WebSocket": MagicMock,
            },
        )
        _register_module("fastapi.staticfiles", {"StaticFiles": MagicMock()})
        _register_module("fastapi.responses", {"FileResponse": _MockFileResponse})
        _register_module("fastapi.middleware.cors", {"CORSMiddleware": MagicMock()})

    try:
        __import__("pipecat")
    except ImportError:
        class _Frame:
            pass

        class _TextFrame(_Frame):
            def __init__(self, text: str = ""):
                self.text = text

        class _TranscriptionFrame(_Frame):
            pass

        class _StartInterruptionFrame(_Frame):
            pass

        class _CancelFrame(_Frame):
            pass

        class _InterimTranscriptionFrame(_Frame):
            pass

        class _TranscriptionUpdateFrame(_Frame):
            pass

        class _EndTaskFrame(_Frame):
            pass

        class _LLMMessagesAppendFrame(_Frame):
            def __init__(self, messages=None, run_llm: bool = False):
                self.messages = messages or []
                self.run_llm = run_llm

        class _ProtobufFrameSerializer:
            async def serialize(self, frame):
                return b"serialized"

        class _FrameDirection:
            DOWNSTREAM = "downstream"
            UPSTREAM = "upstream"

        class _Language(str):
            EN_US = "en-US"
            EN_GB = "en-GB"
            EN_IN = "en-IN"
            ES_ES = "es-ES"
            FR_FR = "fr-FR"
            HI_IN = "hi-IN"

        class _GeminiModalities:
            TEXT = "TEXT"
            AUDIO = "AUDIO"

        class _AdapterType:
            GEMINI = "gemini"

        _register_module("pipecat.services.gemini_multimodal_live.gemini")
        _register_module("pipecat.pipeline.pipeline", {"Pipeline": MagicMock()})
        _register_module("pipecat.pipeline.parallel_pipeline", {"ParallelPipeline": MagicMock()})
        _register_module("pipecat.pipeline.runner", {"PipelineRunner": MagicMock()})
        _register_module(
            "pipecat.pipeline.task",
            {"PipelineParams": lambda **kwargs: SimpleNamespace(**kwargs), "PipelineTask": MagicMock()},
        )
        _register_module(
            "pipecat.processors.aggregators.llm_response",
            {
                "LLMUserContextAggregator": MagicMock(),
                "LLMAssistantContextAggregator": MagicMock(),
            },
        )
        _register_module(
            "pipecat.processors.aggregators.openai_llm_context",
            {"OpenAILLMContext": MagicMock()},
        )
        _register_module("pipecat.processors.transcript_processor", {"TranscriptProcessor": MagicMock()})
        _register_module("pipecat.processors.user_idle_processor", {"UserIdleProcessor": MagicMock()})
        _register_module(
            "pipecat.processors.frame_processor",
            {"FrameDirection": _FrameDirection, "FrameProcessor": MagicMock()},
        )
        _register_module("pipecat.services.google.llm", {"GoogleLLMService": MagicMock()})
        _register_module("pipecat.services.google.stt", {"GoogleSTTService": MagicMock()})
        _register_module("pipecat.services.google.tts", {"GoogleTTSService": MagicMock()})
        _register_module(
            "pipecat.services.google.gemini_live.llm_vertex",
            {"GeminiLiveVertexLLMService": MagicMock()},
        )
        _register_module(
            "pipecat.services.google.gemini_live.llm",
            {
                "GeminiLiveLLMService": MagicMock(),
                "InputParams": lambda **kwargs: SimpleNamespace(**kwargs),
                "GeminiModalities": _GeminiModalities,
            },
        )
        _register_module("pipecat.services.llm_service", {"FunctionCallParams": SimpleNamespace})
        _register_module(
            "pipecat.transports.websocket.fastapi",
            {
                "FastAPIWebsocketParams": lambda **kwargs: SimpleNamespace(**kwargs),
                "FastAPIWebsocketTransport": MagicMock(),
            },
        )
        _register_module(
            "pipecat.serializers.protobuf",
            {"ProtobufFrameSerializer": _ProtobufFrameSerializer},
        )
        _register_module(
            "pipecat.frames.frames",
            {
                "Frame": _Frame,
                "TranscriptionFrame": _TranscriptionFrame,
                "TextFrame": _TextFrame,
                "StartInterruptionFrame": _StartInterruptionFrame,
                "CancelFrame": _CancelFrame,
                "InterimTranscriptionFrame": _InterimTranscriptionFrame,
                "TranscriptionUpdateFrame": _TranscriptionUpdateFrame,
                "EndTaskFrame": _EndTaskFrame,
                "LLMMessagesAppendFrame": _LLMMessagesAppendFrame,
            },
        )
        _register_module("pipecat.utils.text.markdown_text_filter", {"MarkdownTextFilter": MagicMock()})
        _register_module("pipecat.transcriptions.language", {"Language": _Language})
        _register_module("pipecat.audio.vad.silero", {"SileroVADAnalyzer": MagicMock()})
        _register_module(
            "pipecat.adapters.schemas.function_schema",
            {"FunctionSchema": lambda **kwargs: SimpleNamespace(**kwargs)},
        )
        _register_module(
            "pipecat.adapters.schemas.tools_schema",
            {"AdapterType": _AdapterType, "ToolsSchema": lambda **kwargs: SimpleNamespace(**kwargs)},
        )


_install_fallback_mocks()
