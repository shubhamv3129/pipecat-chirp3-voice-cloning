"""
Unit tests for server/agent_live.py.
Validates CustomProtobufSerializer, get_current_time tool callback,
AI Studio vs Vertex AI validation, voice cloning setup, idle retry escalation,
and WebSocket connect/disconnect handlers.
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import agent_live


def test_custom_protobuf_serializer_live_behavior():
    """Verify control frames return None and string payloads are UTF-8 encoded."""

    async def run():
        serializer = agent_live.CustomProtobufSerializer()
        assert await serializer.serialize(agent_live.StartInterruptionFrame()) is None
        assert await serializer.serialize(agent_live.CancelFrame()) is None

        with patch.object(
            agent_live.ProtobufFrameSerializer,
            "serialize",
            new_callable=AsyncMock,
            return_value="encoded-text",
        ):
            assert await serializer.serialize(agent_live.Frame()) == b"encoded-text"

        with patch.object(
            agent_live.ProtobufFrameSerializer,
            "serialize",
            new_callable=AsyncMock,
            return_value=b"raw-bytes",
        ):
            assert await serializer.serialize(agent_live.Frame()) == b"raw-bytes"

    asyncio.run(run())


def test_get_current_time_invokes_result_callback():
    """Verify get_current_time passes a formatted timestamp string to result_callback."""

    async def run():
        callback = AsyncMock()
        params = SimpleNamespace(result_callback=callback)
        await agent_live.get_current_time(params)
        callback.assert_awaited_once()
        payload = callback.call_args.args[0]
        assert "time" in payload
        assert isinstance(payload["time"], str)
        assert len(payload["time"]) > 10

    asyncio.run(run())


def test_run_agent_live_validation_errors(monkeypatch):
    """Verify credential validation for both AI Studio (tts=True) and Vertex AI (tts=False)."""

    async def run():
        with pytest.raises(ValueError, match="Google API key is required"):
            await agent_live.run_agent_live(
                websocket=MagicMock(),
                api_key="",
                model="gemini-2.5-flash",
                voice="Puck",
                language="en-US",
                tts=True,
            )

        monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
        monkeypatch.delenv("GCP_PROJECT_ID", raising=False)
        monkeypatch.delenv("GCP_LOCATION", raising=False)
        with pytest.raises(ValueError, match="GOOGLE_APPLICATION_CREDENTIALS"):
            await agent_live.run_agent_live(
                websocket=MagicMock(),
                api_key="",
                model="gemini-2.5-flash",
                voice="Puck",
                language="en-US",
                tts=False,
            )

        monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", "/tmp/creds.json")
        with pytest.raises(ValueError, match="GCP_PROJECT_ID"):
            await agent_live.run_agent_live(
                websocket=MagicMock(),
                api_key="",
                model="gemini-2.5-flash",
                voice="Puck",
                language="en-US",
                tts=False,
            )

        monkeypatch.setenv("GCP_PROJECT_ID", "demo-proj")
        with pytest.raises(ValueError, match="GCP_LOCATION"):
            await agent_live.run_agent_live(
                websocket=MagicMock(),
                api_key="",
                model="gemini-2.5-flash",
                voice="Puck",
                language="en-US",
                tts=False,
            )

    asyncio.run(run())


def test_run_agent_live_ai_studio_custom_male_and_callbacks(monkeypatch, tmp_path):
    """Verify AI Studio + Custom-Male cloning, idle retry callbacks, and transport events."""
    key_file = tmp_path / "male.txt"
    key_file.write_text("live-male-clone-key", encoding="utf-8")
    monkeypatch.setenv("CLONE_TTS_VOICE_KEY_MALE", str(key_file))

    async def run():
        handlers = {}
        mock_transport = MagicMock()

        def register_event_handler(event_name):
            def decorator(fn):
                handlers[event_name] = fn
                return fn

            return decorator

        mock_transport.event_handler.side_effect = register_event_handler

        mock_llm = MagicMock()
        mock_user_agg = MagicMock()
        mock_user_agg.get_context_frame.return_value = "context-frame"
        mock_aggregator = MagicMock()
        mock_aggregator.user.return_value = mock_user_agg
        mock_llm.create_context_aggregator.return_value = mock_aggregator

        mock_task = MagicMock()
        mock_task.queue_frames = AsyncMock()
        mock_task.cancel = AsyncMock()

        mock_runner = MagicMock()
        mock_runner.run = AsyncMock()

        with (
            patch.object(agent_live, "FastAPIWebsocketTransport", return_value=mock_transport),
            patch.object(agent_live, "FastAPIWebsocketParams"),
            patch.object(agent_live, "SileroVADAnalyzer"),
            patch.object(agent_live, "GoogleTTSService") as tts_cls,
            patch.object(agent_live, "GeminiLiveLLMService", return_value=mock_llm) as llm_cls,
            patch.object(agent_live, "OpenAILLMContext"),
            patch.object(agent_live, "UserIdleProcessor") as idle_cls,
            patch.object(agent_live, "Pipeline") as pipeline_cls,
            patch.object(agent_live, "PipelineTask", return_value=mock_task),
            patch.object(agent_live, "PipelineParams"),
            patch.object(agent_live, "PipelineRunner", return_value=mock_runner),
        ):
            await agent_live.run_agent_live(
                websocket=MagicMock(),
                api_key="ai-studio-key",
                model="gemini-2.5-flash-native-audio",
                voice="Custom-Male",
                language="hi-IN",
                system_instruction=None,
                tts=True,
            )

        assert tts_cls.call_args.kwargs["voice_cloning_key"] == "live-male-clone-key"
        assert llm_cls.call_args.kwargs["model"] == "models/gemini-2.5-flash-native-audio"
        assert "male voice assistant" in llm_cls.call_args.kwargs["system_instruction"]
        mock_llm.register_function.assert_called_once_with(
            "get_current_time", agent_live.get_current_time
        )
        # Pipeline includes external tts_service when tts=True
        pipeline_processors = pipeline_cls.call_args.args[0]
        assert tts_cls.return_value in pipeline_processors
        mock_runner.run.assert_awaited_once_with(mock_task)

        # Exercise captured transport event handlers
        await handlers["on_client_connected"](mock_transport, "client-1")
        mock_task.queue_frames.assert_awaited_once_with(["context-frame"])

        await handlers["on_client_disconnected"](mock_transport, "client-1")
        mock_task.cancel.assert_awaited_once()

        # Exercise captured handle_user_idle callback across all retry branches
        idle_callback = idle_cls.call_args.kwargs["callback"]
        assert idle_cls.call_args.kwargs["timeout"] == 5.0
        mock_processor = MagicMock()
        mock_processor.push_frame = AsyncMock()

        assert await idle_callback(mock_processor, 1) is True
        assert await idle_callback(mock_processor, 2) is True
        assert await idle_callback(mock_processor, 3) is True
        assert mock_processor.push_frame.await_count == 3

        assert await idle_callback(mock_processor, 4) is False
        last_call_args = mock_processor.push_frame.call_args.args
        assert isinstance(last_call_args[0], agent_live.EndTaskFrame)
        assert last_call_args[1] == agent_live.FrameDirection.UPSTREAM

        assert await idle_callback(mock_processor, 5) is False

    asyncio.run(run())


def test_run_agent_live_vertex_ai_native_voice_without_external_tts(monkeypatch):
    """Verify tts=False uses GeminiLiveVertexLLMService and omits external TTS."""
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", "/tmp/sa.json")
    monkeypatch.setenv("GCP_PROJECT_ID", "vertex-proj")
    monkeypatch.setenv("GCP_LOCATION", "us-central1")

    async def run():
        mock_transport = MagicMock()
        mock_transport.event_handler.side_effect = lambda _name: (lambda fn: fn)
        mock_llm = MagicMock()
        mock_runner = MagicMock()
        mock_runner.run = AsyncMock()

        with (
            patch.object(agent_live, "FastAPIWebsocketTransport", return_value=mock_transport),
            patch.object(agent_live, "FastAPIWebsocketParams"),
            patch.object(agent_live, "SileroVADAnalyzer"),
            patch.object(agent_live, "GoogleTTSService") as tts_cls,
            patch.object(
                agent_live, "GeminiLiveVertexLLMService", return_value=mock_llm
            ) as vertex_cls,
            patch.object(agent_live, "OpenAILLMContext"),
            patch.object(agent_live, "UserIdleProcessor"),
            patch.object(agent_live, "Pipeline") as pipeline_cls,
            patch.object(agent_live, "PipelineTask"),
            patch.object(agent_live, "PipelineParams"),
            patch.object(agent_live, "PipelineRunner", return_value=mock_runner),
        ):
            await agent_live.run_agent_live(
                websocket=MagicMock(),
                api_key="",
                model="gemini-2.5-flash-native-audio",
                voice="Puck",
                language="en-US",
                tts=False,
            )

        tts_cls.assert_not_called()
        assert vertex_cls.call_args.kwargs["project_id"] == "vertex-proj"
        assert vertex_cls.call_args.kwargs["location"] == "us-central1"
        assert vertex_cls.call_args.kwargs["model"] == "google/gemini-2.5-flash-native-audio"
        assert vertex_cls.call_args.kwargs["voice_id"] == "Puck"
        # Pipeline has 6 stages without external tts_service
        assert len(pipeline_cls.call_args.args[0]) == 6
        mock_runner.run.assert_awaited_once()

    asyncio.run(run())


def test_run_agent_live_standard_chirp3_voice_and_missing_female_key(monkeypatch):
    """Verify standard Chirp3 voice ID construction and missing female key error."""
    monkeypatch.delenv("CLONE_TTS_VOICE_KEY_FEMALE", raising=False)

    async def run():
        mock_transport = MagicMock()
        mock_transport.event_handler.side_effect = lambda _name: (lambda fn: fn)
        mock_llm = MagicMock()
        mock_runner = MagicMock()
        mock_runner.run = AsyncMock()

        with (
            patch.object(agent_live, "FastAPIWebsocketTransport", return_value=mock_transport),
            patch.object(agent_live, "FastAPIWebsocketParams"),
            patch.object(agent_live, "SileroVADAnalyzer"),
            patch.object(agent_live, "GoogleTTSService") as tts_cls,
            patch.object(agent_live, "GeminiLiveLLMService", return_value=mock_llm),
            patch.object(agent_live, "OpenAILLMContext"),
            patch.object(agent_live, "UserIdleProcessor"),
            patch.object(agent_live, "Pipeline"),
            patch.object(agent_live, "PipelineTask"),
            patch.object(agent_live, "PipelineParams"),
            patch.object(agent_live, "PipelineRunner", return_value=mock_runner),
        ):
            await agent_live.run_agent_live(
                websocket=MagicMock(),
                api_key="ai-studio-key",
                model="gemini-2.5-flash",
                voice="Aoede",
                language="en-GB",
                tts=True,
            )
            assert tts_cls.call_args.kwargs["voice_id"] == "en-GB-Chirp3-HD-Aoede"

        with (
            patch.object(agent_live, "FastAPIWebsocketTransport", return_value=mock_transport),
            patch.object(agent_live, "FastAPIWebsocketParams"),
            patch.object(agent_live, "SileroVADAnalyzer"),
        ):
            with pytest.raises(ValueError, match="CLONE_TTS_VOICE_KEY_FEMALE"):
                await agent_live.run_agent_live(
                    websocket=MagicMock(),
                    api_key="ai-studio-key",
                    model="gemini-2.5-flash",
                    voice="Custom-Female",
                    language="en-US",
                    tts=True,
                )

    asyncio.run(run())
