"""
Unit tests for server/agent.py.
Validates CustomProtobufSerializer and run_agent pipeline construction
across standard voices, cloned voices, and validation error paths.
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import agent


def test_custom_protobuf_serializer_drops_interruption_and_cancel_frames():
    """Verify StartInterruptionFrame and CancelFrame return None without serializing."""

    async def run():
        serializer = agent.CustomProtobufSerializer()
        assert await serializer.serialize(agent.StartInterruptionFrame()) is None
        assert await serializer.serialize(agent.CancelFrame()) is None

    asyncio.run(run())


def test_custom_protobuf_serializer_delegates_other_frames():
    """Verify non-control frames are delegated to ProtobufFrameSerializer.serialize."""

    async def run():
        serializer = agent.CustomProtobufSerializer()
        frame = agent.TextFrame("hello")
        with patch.object(
            agent.ProtobufFrameSerializer,
            "serialize",
            new_callable=AsyncMock,
            return_value=b"proto-bytes",
        ) as super_serialize:
            result = await serializer.serialize(frame)
        assert result == b"proto-bytes"
        super_serialize.assert_awaited_once_with(frame)

    asyncio.run(run())


def test_run_agent_requires_api_key():
    """Verify run_agent raises ValueError when api_key is empty."""

    async def run():
        with pytest.raises(ValueError, match="Google API key is required"):
            await agent.run_agent(
                websocket=MagicMock(),
                api_key="",
                tts_voice="en-US-Chirp3-HD-Aoede",
                tts_pace=0.8,
                llm_model="gemini-2.0-flash",
                stt_model="latest_long",
                stt_language="en-US",
            )

    asyncio.run(run())


def test_run_agent_standard_voice_and_chirp2_stt_location(monkeypatch):
    """Verify standard voice TTS, chirp_2 regional STT routing, and pipeline run."""
    monkeypatch.setenv("GCP_PROJECT_ID", "demo-project")
    monkeypatch.setenv("GCP_LOCATION", "us-east4")

    async def run():
        mock_transport = MagicMock()
        mock_llm = MagicMock()
        mock_aggregator = MagicMock()
        mock_llm.create_context_aggregator.return_value = mock_aggregator
        mock_runner = MagicMock()
        mock_runner.run = AsyncMock()

        with (
            patch.object(agent, "FastAPIWebsocketTransport", return_value=mock_transport),
            patch.object(agent, "FastAPIWebsocketParams"),
            patch.object(agent, "SileroVADAnalyzer"),
            patch.object(agent, "GoogleSTTService") as stt_cls,
            patch.object(agent, "GoogleLLMService", return_value=mock_llm) as llm_cls,
            patch.object(agent, "GoogleTTSService") as tts_cls,
            patch.object(agent, "MarkdownTextFilter"),
            patch.object(agent, "OpenAILLMContext"),
            patch.object(agent, "TranscriptProcessor"),
            patch.object(agent, "Pipeline") as pipeline_cls,
            patch.object(agent, "PipelineTask") as task_cls,
            patch.object(agent, "PipelineParams"),
            patch.object(agent, "PipelineRunner", return_value=mock_runner),
        ):
            await agent.run_agent(
                websocket=MagicMock(),
                api_key="valid-key",
                tts_voice="en-IN-Chirp3-HD-Aoede",
                tts_pace=0.95,
                llm_model="gemini-2.0-flash",
                stt_model="chirp_2",
                stt_language="en-US",
                system_instruction="Custom instructions",
            )

        assert stt_cls.call_args.kwargs["vertexai_project"] == "demo-project"
        assert stt_cls.call_args.kwargs["location"] == "us-central1"
        assert llm_cls.call_args.kwargs["vertexai_location"] == "us-east4"
        assert llm_cls.call_args.kwargs["system_instruction"] == "Custom instructions"
        assert tts_cls.call_args.kwargs["voice_id"] == "en-IN-Chirp3-HD-Aoede"
        assert pipeline_cls.called
        mock_runner.run.assert_awaited_once_with(task_cls.return_value)

    asyncio.run(run())


def test_run_agent_custom_male_voice_reads_key_file(monkeypatch, tmp_path):
    """Verify Custom-Male voice loads cloning key from CLONE_TTS_VOICE_KEY_MALE."""
    key_file = tmp_path / "male_key.txt"
    key_file.write_text("male-voice-cloning-key", encoding="utf-8")
    monkeypatch.setenv("CLONE_TTS_VOICE_KEY_MALE", str(key_file))

    async def run():
        mock_llm = MagicMock()
        mock_runner = MagicMock()
        mock_runner.run = AsyncMock()

        with (
            patch.object(agent, "FastAPIWebsocketTransport"),
            patch.object(agent, "FastAPIWebsocketParams"),
            patch.object(agent, "SileroVADAnalyzer"),
            patch.object(agent, "GoogleSTTService") as stt_cls,
            patch.object(agent, "GoogleLLMService", return_value=mock_llm),
            patch.object(agent, "GoogleTTSService") as tts_cls,
            patch.object(agent, "MarkdownTextFilter"),
            patch.object(agent, "OpenAILLMContext"),
            patch.object(agent, "TranscriptProcessor"),
            patch.object(agent, "Pipeline"),
            patch.object(agent, "PipelineTask"),
            patch.object(agent, "PipelineParams"),
            patch.object(agent, "PipelineRunner", return_value=mock_runner),
        ):
            await agent.run_agent(
                websocket=MagicMock(),
                api_key="valid-key",
                tts_voice="Custom-Male",
                tts_pace=0.80,
                llm_model="gemini-2.0-flash",
                stt_model="latest_long",
                stt_language="en-US",
            )

        assert stt_cls.call_args.kwargs["location"] == "us"
        assert tts_cls.call_args.kwargs["voice_cloning_key"] == "male-voice-cloning-key"
        mock_runner.run.assert_awaited_once()

    asyncio.run(run())


def test_run_agent_custom_voice_missing_env_var_raises(monkeypatch):
    """Verify missing CLONE_TTS_VOICE_KEY_FEMALE raises ValueError."""
    monkeypatch.delenv("CLONE_TTS_VOICE_KEY_FEMALE", raising=False)

    async def run():
        with (
            patch.object(agent, "FastAPIWebsocketTransport"),
            patch.object(agent, "FastAPIWebsocketParams"),
            patch.object(agent, "SileroVADAnalyzer"),
            patch.object(agent, "GoogleSTTService"),
            patch.object(agent, "GoogleLLMService"),
        ):
            with pytest.raises(ValueError, match="CLONE_TTS_VOICE_KEY_FEMALE"):
                await agent.run_agent(
                    websocket=MagicMock(),
                    api_key="valid-key",
                    tts_voice="Custom-Female",
                    tts_pace=0.80,
                    llm_model="gemini-2.0-flash",
                    stt_model="latest_long",
                    stt_language="en-US",
                )

    asyncio.run(run())
