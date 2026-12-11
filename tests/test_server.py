"""
Unit tests for server/server.py.
Validates FastAPI lifespan, /ws routing, /connect WebSocket URL construction,
and the Uvicorn main() entry point with mocked dependencies.
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import server


def test_lifespan_context_manager_yields_cleanly():
    """Verify FastAPI lifespan enters and exits without error."""

    async def run():
        async with server.lifespan(server.app):
            entered = True
        assert entered is True

    asyncio.run(run())


def test_websocket_endpoint_routes_to_tts_llm_stt_by_default():
    """Verify /ws accepts the connection and invokes run_agent for tts-llm-stt."""

    async def run():
        ws = MagicMock()
        ws.accept = AsyncMock()
        with patch.object(server, "run_agent", new_callable=AsyncMock) as mock_run_agent:
            await server.websocket_endpoint(
                ws,
                bot_type="tts-llm-stt",
                api_key="test-key",
                tts_voice="en-US-Chirp3-HD-Aoede",
                tts_pace=0.9,
                llm_model="gemini-2.0-flash",
                stt_model="latest_long",
                stt_language="en-US",
                system_instruction="Be helpful.",
            )

        ws.accept.assert_awaited_once()
        mock_run_agent.assert_awaited_once_with(
            ws,
            api_key="test-key",
            tts_voice="en-US-Chirp3-HD-Aoede",
            tts_pace=0.9,
            llm_model="gemini-2.0-flash",
            stt_model="latest_long",
            stt_language="en-US",
            system_instruction="Be helpful.",
        )

    asyncio.run(run())


def test_websocket_endpoint_routes_to_gemini_live():
    """Verify /ws invokes run_agent_live when bot_type is gemini-live."""

    async def run():
        ws = MagicMock()
        ws.accept = AsyncMock()
        with patch.object(server, "run_agent_live", new_callable=AsyncMock) as mock_live:
            await server.websocket_endpoint(
                ws,
                bot_type="gemini-live",
                api_key="live-key",
                model="gemini-2.5-flash-native-audio-preview-09-2025",
                voice="Custom-Male",
                language="hi-IN",
                system_instruction="Speak Hindi.",
                tts=True,
                tts_pace=0.85,
            )

        ws.accept.assert_awaited_once()
        mock_live.assert_awaited_once_with(
            ws,
            api_key="live-key",
            model="gemini-2.5-flash-native-audio-preview-09-2025",
            voice="Custom-Male",
            language="hi-IN",
            system_instruction="Speak Hindi.",
            tts=True,
            tts_pace=0.85,
        )

    asyncio.run(run())


def test_websocket_endpoint_catches_agent_exceptions():
    """Verify exceptions raised inside agent execution do not crash the endpoint."""

    async def run():
        ws = MagicMock()
        ws.accept = AsyncMock()
        with patch.object(
            server,
            "run_agent",
            new_callable=AsyncMock,
            side_effect=RuntimeError("pipeline failure"),
        ):
            await server.websocket_endpoint(ws, bot_type="tts-llm-stt")

        ws.accept.assert_awaited_once()

    asyncio.run(run())


def test_bot_connect_local_url_with_system_instruction_body(monkeypatch):
    """Verify /connect builds local ws:// URL and URL-encodes system_instruction."""
    monkeypatch.delenv("K_SERVICE", raising=False)

    async def run():
        request = SimpleNamespace(
            url=SimpleNamespace(hostname="localhost", query="bot_type=gemini-live&voice=Puck"),
            json=AsyncMock(return_value={"system_instruction": "Hello world & friends"}),
        )
        result = await server.bot_connect(request)
        assert result == {
            "ws_url": (
                "ws://localhost:7860/ws?bot_type=gemini-live&voice=Puck"
                "&system_instruction=Hello%20world%20%26%20friends"
            )
        }

    asyncio.run(run())


def test_bot_connect_production_cloud_run_url_without_existing_query(monkeypatch):
    """Verify /connect builds wss:// URL without port when K_SERVICE is set."""
    monkeypatch.setenv("K_SERVICE", "pipecat-voice-service")

    async def run():
        request = SimpleNamespace(
            url=SimpleNamespace(hostname="voice.example.run.app", query=""),
            json=AsyncMock(return_value={"system_instruction": "Custom prompt"}),
        )
        result = await server.bot_connect(request)
        assert result == {
            "ws_url": "wss://voice.example.run.app/ws?system_instruction=Custom%20prompt"
        }

    asyncio.run(run())


def test_bot_connect_handles_non_json_body(monkeypatch):
    """Verify /connect gracefully ignores invalid or empty request bodies."""
    monkeypatch.delenv("K_SERVICE", raising=False)

    async def run():
        request = SimpleNamespace(
            url=SimpleNamespace(hostname="127.0.0.1", query="voice=Aoede"),
            json=AsyncMock(side_effect=ValueError("invalid json")),
        )
        result = await server.bot_connect(request)
        assert result == {"ws_url": "ws://127.0.0.1:7860/ws?voice=Aoede"}

    asyncio.run(run())


def test_main_configures_uvicorn_with_port_env(monkeypatch):
    """Verify main() reads PORT from environment and awaits uvicorn Server.serve()."""
    monkeypatch.setenv("PORT", "8080")

    async def run():
        mock_config = MagicMock()
        mock_server_instance = MagicMock()
        mock_server_instance.serve = AsyncMock()
        with (
            patch.object(server.uvicorn, "Config", return_value=mock_config) as config_cls,
            patch.object(
                server.uvicorn, "Server", return_value=mock_server_instance
            ) as server_cls,
        ):
            await server.main()

        config_cls.assert_called_once_with(server.app, host="0.0.0.0", port=8080)
        server_cls.assert_called_once_with(mock_config)
        mock_server_instance.serve.assert_awaited_once()

    asyncio.run(run())
