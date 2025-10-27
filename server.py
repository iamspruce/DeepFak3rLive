import argparse
import asyncio
import json
import logging
import os
import ssl
import uuid
import numpy as np
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import cv2
from aiohttp import web
from aiortc import MediaStreamTrack, RTCPeerConnection, RTCSessionDescription
from aiortc.contrib.media import MediaBlackhole, MediaRecorder, MediaRelay
from av import VideoFrame

# Import face processing modules
from face.src.face_processor import FaceProcessor
from face.src.analyzer import get_one_face

ROOT = os.path.dirname(__file__)
logger = logging.getLogger("pc")
pcs = set()
relay = MediaRelay()
process_executor = ThreadPoolExecutor(max_workers=1)

# Global processors (initialized at startup)
face_processor = None
processor_config = {
    "face_timeout_ms": 30,
    "face_enhancement": False,
    "detection_skip_frames": 3,
    "downscale_factor": 0.7
}

class FaceSwapVideoTrack(MediaStreamTrack):
    """
    Video track that applies face swapping.
    This track is designed for minimum latency. It will NEVER buffer frames.
    - If the processor is busy, it immediately returns the original frame.
    - If processing takes too long, it returns the original frame.
    """
    
    kind = "video"
    
    def __init__(self, track, config):
        super().__init__()
        self.track = track
        self.config = config
        self.stats = {
            "frames_processed": 0,
            "frames_swapped": 0,
            "frames_skipped": 0,
            "frames_timeout": 0,
            "avg_process_time_ms": 0,
            "last_process_time_ms": 0
        }
        self.process_times = deque(maxlen=100)
        self.is_processing = False
        logger.info("FaceSwapVideoTrack initialized")
    
    async def recv(self):
        frame = await self.track.recv()
        
        # Check all fast-path exit conditions first
        if face_processor is None or face_processor.source_face is None or self.is_processing:
            if self.is_processing:
                self.stats["frames_skipped"] += 1
            return frame

        # Acquire the processing lock
        self.is_processing = True
        
        try:
            start_time = time.time()
            timeout_ms = self.config.get("face_timeout_ms", 30)
            
            # Offload the heavy computation to a thread pool
            loop = asyncio.get_event_loop()
            future = loop.run_in_executor(
                process_executor,
                face_processor.process_frame, 
                frame.to_ndarray(format="bgr24")
            )
            
            try:
                # Await the result with a strict timeout
                result_img, swapped = await asyncio.wait_for(
                    future,
                    timeout=(timeout_ms / 1000.0)
                )
                
                # Statistics Update
                process_time = (time.time() - start_time) * 1000
                self.process_times.append(process_time)
                self.stats["frames_processed"] += 1
                self.stats["last_process_time_ms"] = process_time
                self.stats["avg_process_time_ms"] = sum(self.process_times) / len(self.process_times)
                if swapped:
                    self.stats["frames_swapped"] += 1
                
                # Rebuild the VideoFrame with the processed image
                new_frame = VideoFrame.from_ndarray(result_img, format="bgr24")
                new_frame.pts = frame.pts
                new_frame.time_base = frame.time_base
                return new_frame
                
            except asyncio.TimeoutError:
                # Processing took too long, return original frame
                self.stats["frames_timeout"] += 1
                logger.warning(f"Face processing timeout ({timeout_ms}ms)")
                return frame
                
        except Exception as e:
            logger.error(f"Face processing error: {e}")
            return frame
        finally:
            # ALWAYS release the lock
            self.is_processing = False


async def index(request):
    content = open(os.path.join(ROOT, "index.html"), "r").read()
    return web.Response(content_type="text/html", text=content)


async def javascript(request):
    content = open(os.path.join(ROOT, "client.js"), "r").read()
    return web.Response(content_type="application/javascript", text=content)


async def upload_source_face(request):
    try:
        reader = await request.multipart()
        field = await reader.next()
        
        if field.name == 'face_image':
            data = await field.read()
            nparr = np.frombuffer(data, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if img is None: 
                return web.json_response({"success": False, "error": "Invalid image"})
            
            face = get_one_face(img)
            if face is None: 
                return web.json_response({"success": False, "error": "No face detected"})
            
            face_processor.set_face_mappings({"user_face_01": {"source_face": face}})
            return web.json_response({"success": True, "message": "Source face uploaded"})
        
        return web.json_response({"success": False, "error": "No face_image field"})
        
    except Exception as e:
        logger.error(f"Face upload error: {e}")
        return web.json_response({"success": False, "error": str(e)})


async def offer(request):
    params = await request.json()
    offer = RTCSessionDescription(sdp=params["sdp"], type=params["type"])
    
    # Update processor config from params
    processor_config.update({k: params[k] for k in processor_config if k in params})
    
    # Update face processor settings
    if face_processor:
        face_processor.use_face_enhancement = processor_config["face_enhancement"]
        face_processor.set_latency_params(
            detection_skip=processor_config["detection_skip_frames"],
            downscale=processor_config["downscale_factor"]
        )
    
    pc = RTCPeerConnection()
    pc_id = "PeerConnection(%s)" % uuid.uuid4()
    pcs.add(pc)
    
    def log_info(msg, *args): 
        logger.info(pc_id + " " + msg, *args)
    
    log_info("Created for %s", request.remote)
    
    recorder = MediaBlackhole()
    
    # Data channel for stats
    @pc.on("datachannel")
    def on_datachannel(channel):
        
        @channel.on("message")
        def on_message(message):
            if isinstance(message, str) and message.startswith("ping"):
                channel.send("pong" + message[4:])
        
        async def stats_loop():
            while channel.readyState == "open":
                stats = {
                    "face": pc.video_track.stats if hasattr(pc, 'video_track') else {},
                    "config": processor_config
                }
                try:
                    channel.send(json.dumps(stats))
                except Exception as e:
                    logger.warning(f"Failed to send stats: {e}")
                    break
                await asyncio.sleep(2)
        
        asyncio.create_task(stats_loop())
    
    @pc.on("connectionstatechange")
    async def on_connectionstatechange():
        log_info("Connection state is %s", pc.connectionState)
        if pc.connectionState in ["failed", "closed"]:
            await pc.close()
            pcs.discard(pc)
    
    @pc.on("track")
    def on_track(track):
        log_info("Track %s received", track.kind)
        
        if track.kind == "audio":
            # Pass through audio unchanged
            pc.addTrack(relay.subscribe(track))
        elif track.kind == "video":
            video_track = FaceSwapVideoTrack(relay.subscribe(track), processor_config)
            pc.video_track = video_track
            pc.addTrack(video_track)
        
        @track.on("ended")
        async def on_ended():
            log_info("Track %s ended", track.kind)
    
    await pc.setRemoteDescription(offer)
    answer = await pc.createAnswer()
    await pc.setLocalDescription(answer)
    
    return web.Response(
        content_type="application/json",
        text=json.dumps({"sdp": pc.localDescription.sdp, "type": pc.localDescription.type}),
    )


async def on_shutdown(app):
    coros = [pc.close() for pc in pcs]
    await asyncio.gather(*coros)
    pcs.clear()
    logger.info("Shutting down process executor...")
    process_executor.shutdown(wait=True)


async def initialize_processors():
    """Initialize and warm up face processor before starting server."""
    global face_processor
    
    logger.info("="*60)
    logger.info("Initializing Face Processor...")
    logger.info("="*60)
    
    try:
        from face.model_downloader import download_models
        download_models()
        face_processor = FaceProcessor()
        logger.info("✓ Face processor ready")
    except Exception as e:
        logger.error(f"✗ Face processor failed: {e}")
        raise
    
    logger.info("="*60)
    logger.info(f"Face processor: {'READY' if face_processor else 'DISABLED'}")
    logger.info("="*60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="WebRTC Real-time Face Swap Server")
    parser.add_argument("--cert-file", help="SSL certificate file (for HTTPS)")
    parser.add_argument("--key-file", help="SSL key file (for HTTPS)")
    parser.add_argument("--host", default="0.0.0.0", help="Host for HTTP server")
    parser.add_argument("--port", type=int, default=8080, help="Port for HTTP server")
    parser.add_argument("--verbose", "-v", action="count")
    args = parser.parse_args()
    
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO)
    
    ssl_context = None
    if args.cert_file:
        ssl_context = ssl.SSLContext()
        ssl_context.load_cert_chain(args.cert_file, args.key_file)
    
    loop = asyncio.get_event_loop()
    loop.run_until_complete(initialize_processors())
    
    app = web.Application()
    app.on_shutdown.append(on_shutdown)
    app.router.add_get("/", index)
    app.router.add_get("/client.js", javascript)
    app.router.add_post("/offer", offer)
    app.router.add_post("/upload_face", upload_source_face)
    
    logger.info(f"Starting server on {args.host}:{args.port}")
    web.run_app(app, access_log=None, host=args.host, port=args.port, ssl_context=ssl_context)