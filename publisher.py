"""
Windows desktop publisher for Pawsocks Live.
Install dependencies from requirements-windows.txt.
Run with: python publisher.py
Set STREAM_URL, PUBLISHER_TOKEN, and ROOM as environment variables.
This captures the primary display; stop with Ctrl+C.
"""
import os
import asyncio
import json
import time
from fractions import Fraction

import av
import dxcam
import numpy as np
import websockets
from aiortc import RTCPeerConnection, RTCSessionDescription, VideoStreamTrack
from aiortc.contrib.media import MediaRelay
from av import VideoFrame

STREAM_URL = os.environ["STREAM_URL"].rstrip("/")
PUBLISHER_TOKEN = os.environ["PUBLISHER_TOKEN"]
ROOM = os.getenv("ROOM", "main")
FPS = min(120, max(1, int(os.getenv("CAPTURE_FPS", "120"))))
WIDTH = int(os.getenv("CAPTURE_WIDTH", "1920"))
HEIGHT = int(os.getenv("CAPTURE_HEIGHT", "1080"))

class DesktopTrack(VideoStreamTrack):
    def __init__(self):
        super().__init__()
        self.camera = dxcam.create(output_idx=0, output_color="RGB")
        self.camera.start(target_fps=FPS, video_mode=True)
        self.last_frame = None
        self.started = time.time()
        self.frames = 0
        self._clock_start = time.time()
        self._frame_index = 0

    async def next_timestamp(self):
        # aiortc's default VideoStreamTrack pacing is 30 FPS.
        # Override it so the sender can pace frames up to the configured target.
        target_time = self._clock_start + (self._frame_index / FPS)
        delay = target_time - time.time()
        if delay > 0:
            await asyncio.sleep(delay)
        pts = int(self._frame_index * 90000 / FPS)
        self._frame_index += 1
        return pts, Fraction(1, 90000)

    async def recv(self):
        pts, time_base = await self.next_timestamp()
        frame = self.camera.get_latest_frame()
        if frame is None:
            await asyncio.sleep(0.005)
            frame = self.last_frame
        else:
            self.last_frame = frame
        if frame is None:
            frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        if frame.shape[1] != WIDTH or frame.shape[0] != HEIGHT:
            import cv2
            frame = cv2.resize(frame, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        video_frame = VideoFrame.from_ndarray(frame, format="rgb24")
        video_frame.pts = pts
        video_frame.time_base = time_base
        self.frames += 1
        return video_frame

    def stop(self):
        try:
            self.camera.stop()
        except Exception:
            pass
        super().stop()

async def run():
    track = DesktopTrack()
    peers = {}
    relay = MediaRelay()
    ws_url = f"{STREAM_URL.replace('https://','wss://').replace('http://','ws://')}/ws/{ROOM}?role=publisher&token={PUBLISHER_TOKEN}"
    print("Connecting publisher to signaling service...")
    async with websockets.connect(ws_url, max_size=262144, ping_interval=20) as ws:
        print("Publisher connected. Waiting for viewers.")
        async for raw in ws:
            msg = json.loads(raw)
            kind = msg.get("type")
            if kind == "viewer_joined":
                viewer_id = msg["peer_id"]
                if viewer_id in peers:
                    continue
                pc = RTCPeerConnection()
                peers[viewer_id] = pc
                pc.addTrack(relay.subscribe(track))
                offer = await pc.createOffer()
                await pc.setLocalDescription(offer)
                await ws.send(json.dumps({
                    "type":"offer", "target":viewer_id,
                    "sdp":pc.localDescription.sdp
                }))
                print(f"Negotiating viewer {viewer_id[:8]}")
            elif kind == "answer":
                pc = peers.get(msg.get("from"))
                if pc:
                    await pc.setRemoteDescription(
                        RTCSessionDescription(sdp=msg["sdp"], type="answer")
                    )
                    print("Viewer connected.")
            elif kind == "peer_left":
                pc = peers.pop(msg.get("peer_id"), None)
                if pc:
                    await pc.close()
                    print("Viewer disconnected.")
    for pc in peers.values():
        await pc.close()
    track.stop()

if __name__ == "__main__":
    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        pass
