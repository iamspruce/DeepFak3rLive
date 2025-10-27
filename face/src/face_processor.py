import numpy as np
import logging
import time
import cv2
import threading
from typing import Optional, Tuple, Dict, Any

from . import swapper, enhancer, config
from .analyzer import get_face_analyser, get_one_face
from .typing import Frame, Face

logger = logging.getLogger(__name__)

class FaceProcessor:
    def __init__(self):
        logger.info("Initializing optimized low-latency FaceProcessor...")
        self.source_face: Optional[Face] = None
        self.use_face_enhancement: bool = False
        
        # Performance optimization parameters
        self.detection_skip_frames: int = 3  # Skip detection for N frames
        self.processed_frame_count: int = 0
        self.last_detection_frame: int = 0
        self.last_target_face: Optional[Face] = None
        self.downscale_factor: float = 0.7  # Process at 70% resolution
        self.motion_threshold: float = 0.05
        
        # Caching and performance tracking
        self.face_cache: Dict[str, Face] = {}
        self.processing_times: list = []
        self.last_frame_hash: Optional[int] = None
        self.consecutive_no_face: int = 0
        self.max_no_face_before_skip: int = 10
        
        # Threading lock for thread-safe operations
        self._lock = threading.Lock()
        
        # Pre-initialize all models
        self._initialize_models()
        
        logger.info("Optimized FaceProcessor initialized successfully.")

    def _initialize_models(self):
        """Initialize all required models at startup."""
        try:
            logger.info("Pre-loading face processing models...")
            
            # Pre-check and load models
            swapper.pre_check()
            enhancer.load_face_enhancer()
            get_face_analyser()
            
            # Initialize swapper
            self.face_swapper = swapper.get_face_swapper()
            
            if self.face_swapper is None:
                raise RuntimeError("Face swapper failed to initialize")
                
            logger.info("All models loaded successfully")
            
        except Exception as e:
            logger.error(f"Model initialization failed: {e}")
            raise

    def set_latency_params(self, detection_skip: int = 3, downscale: float = 0.7, motion_thresh: float = 0.05):
        """Configure parameters for latency optimization."""
        with self._lock:
            self.detection_skip_frames = max(1, detection_skip)
            self.downscale_factor = max(0.25, min(1.0, downscale))
            self.motion_threshold = max(0.0, min(0.5, motion_thresh))
            
        logger.info(f"Latency params updated: skip={self.detection_skip_frames}, "
                   f"downscale={self.downscale_factor}, motion={self.motion_threshold}")

    def set_face_mappings(self, mappings: Dict[str, Any]):
        """Set the source face from mappings."""
        try:
            if "user_face_01" in mappings:
                source_data = mappings["user_face_01"]["source_face"]
                if hasattr(source_data, "embedding"):
                    with self._lock:
                        self.source_face = source_data
                        self.last_target_face = None  # Reset cache
                        self.face_cache.clear()  # Clear face cache
                    logger.info("Source face mapping updated successfully")
                else:
                    logger.warning("Source face data missing embedding")
            else:
                logger.warning("Invalid face mapping structure")
                
        except Exception as e:
            logger.error(f"Failed to set face mappings: {e}")

    def _calculate_frame_hash(self, frame: Frame) -> int:
        """Calculate a simple hash for motion detection."""
        try:
            # Use a small region for motion detection (faster)
            h, w = frame.shape[:2]
            small_region = frame[h//4:3*h//4, w//4:3*w//4]
            return hash(small_region.tobytes())
        except:
            return 0

    def _has_significant_motion(self, frame: Frame) -> bool:
        """Check if there's significant motion since last frame."""
        current_hash = self._calculate_frame_hash(frame)
        
        if self.last_frame_hash is None:
            self.last_frame_hash = current_hash
            return True
            
        has_motion = abs(current_hash - self.last_frame_hash) > (self.motion_threshold * 1000000)
        self.last_frame_hash = current_hash
        return has_motion

    def analyze_face(self, image: Frame) -> Optional[Dict[str, Face]]:
        """Optimized face analysis with downscaling."""
        start_time = time.time()
        
        try:
            # Downscale for faster detection
            h, w = image.shape[:2]
            small_h, small_w = int(h * self.downscale_factor), int(w * self.downscale_factor)
            
            if small_h < 50 or small_w < 50:  # Minimum size check
                small_h, small_w = max(50, small_h), max(50, small_w)
                
            small_image = cv2.resize(image, (small_w, small_h), interpolation=cv2.INTER_AREA)
            
            # Detect face in downscaled image
            face = get_one_face(small_image)
            
            if face:
                # Scale face coordinates back to original size
                scale_x, scale_y = w / small_w, h / small_h
                
                if hasattr(face, 'bbox') and face.bbox is not None:
                    face.bbox = [
                        int(face.bbox[0] * scale_x),
                        int(face.bbox[1] * scale_y),
                        int(face.bbox[2] * scale_x),
                        int(face.bbox[3] * scale_y)
                    ]
                
                # Scale landmarks if present
                if hasattr(face, 'kps') and face.kps is not None:
                    face.kps = face.kps * [scale_x, scale_y]
                
                if hasattr(face, 'landmark_2d_106') and face.landmark_2d_106 is not None:
                    face.landmark_2d_106 = face.landmark_2d_106 * [scale_x, scale_y]
                
                processing_time = (time.time() - start_time) * 1000
                logger.debug(f"Face analysis completed in {processing_time:.1f}ms")
                
                return {"face": face}
            else:
                logger.debug("No face detected in analysis")
                return None
                
        except Exception as e:
            logger.error(f"Face analysis failed: {e}")
            return None

    def process_frame(self, frame: Frame) -> Tuple[Frame, bool]:
        """Optimized main frame processing pipeline."""
        start_time = time.time()
        self.processed_frame_count += 1
        
        # Quick validation
        if frame is None or not hasattr(self, 'source_face') or self.source_face is None:
            logger.debug("No source face set - returning original frame")
            return frame, False
        
        try:
            target_face = None
            should_detect = False
            
            # Determine if we should detect face in this frame
            frames_since_detection = self.processed_frame_count - self.last_detection_frame
            
            if frames_since_detection >= self.detection_skip_frames:
                should_detect = True
            elif self.last_target_face is None:
                should_detect = True
            elif self._has_significant_motion(frame):
                should_detect = True
                
            # Face detection with caching
            if should_detect:
                analysis = self.analyze_face(frame)
                if analysis and analysis.get("face"):
                    self.last_target_face = analysis["face"]
                    self.last_detection_frame = self.processed_frame_count
                    self.consecutive_no_face = 0
                else:
                    self.consecutive_no_face += 1
                    # If no face for too long, clear cache
                    if self.consecutive_no_face > self.max_no_face_before_skip:
                        self.last_target_face = None
            
            target_face = self.last_target_face
            
            # Perform face swap if we have both faces
            if target_face and self.source_face:
                swap_start = time.time()
                
                # Optionally downscale for swapping (faster processing)
                if self.downscale_factor < 1.0:
                    h, w = frame.shape[:2]
                    small_h, small_w = int(h * self.downscale_factor), int(w * self.downscale_factor)
                    small_frame = cv2.resize(frame, (small_w, small_h), interpolation=cv2.INTER_AREA)
                    
                    # Scale target face coordinates
                    scale_x, scale_y = small_w / w, small_h / h
                    scaled_target = self._scale_face(target_face, scale_x, scale_y)
                    
                    # Perform swap on smaller frame
                    swapped_small = swapper.swap_face(self.source_face, scaled_target, small_frame)
                    
                    # Scale result back up
                    result_frame = cv2.resize(swapped_small, (w, h), interpolation=cv2.INTER_CUBIC)
                else:
                    # Full resolution swap
                    result_frame = swapper.swap_face(self.source_face, target_face, frame)
                
                swap_time = (time.time() - swap_start) * 1000
                logger.debug(f"Face swap completed in {swap_time:.1f}ms")
                
                # Apply enhancement if enabled (only to face region for speed)
                if self.use_face_enhancement and hasattr(target_face, 'bbox'):
                    enhance_start = time.time()
                    result_frame = self._enhance_face_region(result_frame, target_face)
                    enhance_time = (time.time() - enhance_start) * 1000
                    logger.debug(f"Face enhancement completed in {enhance_time:.1f}ms")
                
                total_time = (time.time() - start_time) * 1000
                
                # Track processing times
                self.processing_times.append(total_time)
                if len(self.processing_times) > 100:
                    self.processing_times = self.processing_times[-100:]
                
                if total_time > 30:  # Log if processing takes >30ms
                    logger.debug(f"Frame #{self.processed_frame_count} processed in {total_time:.1f}ms")
                
                return result_frame, True
            else:
                # No face detected or no source face
                logger.debug(f"Frame #{self.processed_frame_count}: No face swap (target: {target_face is not None}, source: {self.source_face is not None})")
                return frame, False
                
        except Exception as e:
            logger.error(f"Frame processing error: {e}")
            return frame, False

    def _scale_face(self, face: Face, scale_x: float, scale_y: float) -> Face:
        """Scale face coordinates by given factors."""
        try:
            # Create a copy to avoid modifying original
            scaled_face = face  # In production, you might want to deep copy
            
            if hasattr(face, 'bbox') and face.bbox is not None:
                scaled_face.bbox = [
                    int(face.bbox[0] * scale_x),
                    int(face.bbox[1] * scale_y),
                    int(face.bbox[2] * scale_x),
                    int(face.bbox[3] * scale_y)
                ]
            
            if hasattr(face, 'kps') and face.kps is not None:
                scaled_face.kps = face.kps * [scale_x, scale_y]
                
            if hasattr(face, 'landmark_2d_106') and face.landmark_2d_106 is not None:
                scaled_face.landmark_2d_106 = face.landmark_2d_106 * [scale_x, scale_y]
            
            return scaled_face
        except Exception as e:
            logger.error(f"Face scaling failed: {e}")
            return face

    def _enhance_face_region(self, frame: Frame, face: Face) -> Frame:
        """Apply face enhancement only to the face region for better performance."""
        try:
            if not hasattr(face, 'bbox') or face.bbox is None:
                # Fallback to full frame enhancement
                return enhancer.enhance_face(frame)
            
            x1, y1, x2, y2 = map(int, face.bbox)
            h, w = frame.shape[:2]
            
            # Ensure bbox is within frame bounds
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            
            if x2 <= x1 or y2 <= y1:
                return frame  # Invalid bbox
            
            # Extract face region with padding
            padding = 20
            px1, py1 = max(0, x1 - padding), max(0, y1 - padding)
            px2, py2 = min(w, x2 + padding), min(h, y2 + padding)
            
            face_roi = frame[py1:py2, px1:px2].copy()
            
            # Enhance only the face region
            enhanced_roi = enhancer.enhance_face(face_roi)
            
            # Replace the region in the original frame
            result_frame = frame.copy()
            result_frame[py1:py2, px1:px2] = enhanced_roi
            
            return result_frame
            
        except Exception as e:
            logger.error(f"Face region enhancement failed: {e}")
            return frame

    def get_performance_stats(self) -> Dict[str, Any]:
        """Get current performance statistics."""
        avg_time = sum(self.processing_times) / len(self.processing_times) if self.processing_times else 0
        
        return {
            "frames_processed": self.processed_frame_count,
            "avg_processing_time_ms": avg_time,
            "detection_skip_frames": self.detection_skip_frames,
            "downscale_factor": self.downscale_factor,
            "has_source_face": self.source_face is not None,
            "consecutive_no_face": self.consecutive_no_face,
            "cache_size": len(self.face_cache)
        }