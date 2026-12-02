# Copyright 2025 lda community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
# Implemented by [Jinhui YE / HKUST University] in [2025].

import asyncio
import hmac
import ipaddress
import logging
import time
from http import HTTPStatus

import websockets.asyncio.server
import websockets.frames

from . import msgpack_numpy


class WebsocketPolicyServer:
    """Serve a shared policy on loopback, or remotely with explicit authentication."""

    def __init__(self, policy, host="127.0.0.1", port=10093, idle_timeout=-1,
                 metadata=None, api_key=None, max_message_bytes=16 * 1024 * 1024):
        self.validate_access(host, api_key, max_message_bytes)
        self._policy = policy
        self._host = host
        self._port = port
        self._api_key = api_key
        self._max_message_bytes = max_message_bytes
        self._metadata = metadata or {}
        self._idle_timeout = idle_timeout
        self._last_active = time.time()

    @staticmethod
    def validate_access(host, api_key, max_message_bytes):
        try:
            loopback = ipaddress.ip_address(host).is_loopback
        except ValueError:
            loopback = host == "localhost"
        if api_key is not None and (
            not isinstance(api_key, str) or not api_key.strip()
            or any(ord(c) < 33 or ord(c) > 126 for c in api_key)
        ):
            raise ValueError("API key must be non-empty printable ASCII without spaces")
        if not loopback and not api_key:
            raise ValueError("Non-loopback binding requires LAWA_POLICY_API_KEY")
        if isinstance(max_message_bytes, bool) or not isinstance(max_message_bytes, int) or max_message_bytes <= 0:
            raise ValueError("max_message_bytes must be a positive integer")

    def _authenticate(self, connection, request):
        if self._api_key is None:
            return None
        try:
            supplied = request.headers.get("Authorization", "")
            valid = hmac.compare_digest(
                supplied.encode("utf-8"), ("Api-Key " + self._api_key).encode("utf-8")
            )
        except (ValueError, TypeError, UnicodeError, LookupError):
            valid = False
        if not valid:
            return connection.respond(HTTPStatus.UNAUTHORIZED, "Unauthorized\n")
        return None

    def serve_forever(self):
        asyncio.run(self.run())

    async def run(self):
        async with websockets.asyncio.server.serve(
            self._handler, self._host, self._port,
            compression=None, max_size=self._max_message_bytes,
            process_request=self._authenticate,
        ) as server:
            if self._idle_timeout > 0:
                await self._idle_watchdog(server)
            else:
                await server.serve_forever()

    async def _idle_watchdog(self, server):
        while True:
            await asyncio.sleep(5)
            if time.time() - self._last_active > self._idle_timeout:
                logging.info("Policy server idle timeout reached")
                server.close()
                await server.wait_closed()
                break

    async def _handler(self, websocket):
        packer = msgpack_numpy.Packer()
        await websocket.send(packer.pack(self._metadata))
        while True:
            try:
                msg = msgpack_numpy.unpackb(await websocket.recv())
                self._last_active = time.time()
                await websocket.send(packer.pack(self._route_message(msg)))
            except websockets.ConnectionClosed:
                break
            except Exception:
                logging.exception("Policy connection failed")
                try:
                    await websocket.send(packer.pack(self._error("default", "error", "Invalid request or internal error")))
                    await websocket.close(code=websockets.frames.CloseCode.INTERNAL_ERROR,
                                          reason="Invalid request or internal error")
                except websockets.ConnectionClosed:
                    pass
                break

    @staticmethod
    def _error(request_id, response_type, message):
        return {"status": "error", "ok": False, "type": response_type,
                "request_id": request_id, "error": {"message": message}}

    def _route_message(self, msg):
        if not isinstance(msg, dict) or not all(isinstance(k, str) for k in msg):
            return self._error("default", "error", "Request must be a dictionary with string keys")
        req_id = msg.get("request_id", "default")
        if not isinstance(req_id, (str, int)) or len(str(req_id)) > 256:
            return self._error("default", "error", "Invalid request_id")
        mtype = msg.get("type", "infer")
        if not isinstance(mtype, str):
            return self._error(req_id, "error", "Invalid request type")
        payload = msg.get("payload", msg)
        if not isinstance(payload, dict) or not all(isinstance(k, str) for k in payload):
            return self._error(req_id, "error", "Payload must be a dictionary with string keys")
        if mtype == "ping":
            return {"status": "ok", "ok": True, "type": "ping", "request_id": req_id}
        if mtype not in {"reset", "infer", "predict_action"}:
            return self._error(req_id, "unknown", "Unsupported request type")
        response_type = "reset_result" if mtype == "reset" else "inference_result"
        for name in ("episode_index", "step_index"):
            value = payload.get(name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 0):
                return self._error(req_id, response_type, f"Invalid {name}")
        try:
            if mtype == "reset":
                data = self._policy.reset(episode_index=payload.get("episode_index"))
            else:
                data = self._policy.predict_action(**payload)
        except Exception:
            logging.exception("Policy request failed")
            return self._error(req_id, response_type, "Policy request failed; see server logs")
        return {"status": "ok", "ok": True, "type": response_type,
                "request_id": req_id, "data": data}
