from __future__ import annotations

import copy
import io
import logging
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps

from ..config import Settings
from ..core.geometry import transform_bbox_back, transform_polygon_back
from .merge_service import MergeService
from .model_manager import ModelManager

logger = logging.getLogger(__name__)


class AnalysisService:
    _EXIF_ROTATIONS = {
        3: cv2.ROTATE_180,
        6: cv2.ROTATE_90_CLOCKWISE,
        8: cv2.ROTATE_90_COUNTERCLOCKWISE,
    }
    _EXIF_MIRRORS = {2, 4, 5, 7}

    def __init__(self, settings: Settings, manager: ModelManager, merger: MergeService):
        self.settings = settings
        self.manager = manager
        self.merger = merger

    def decode_image(self, payload: bytes) -> np.ndarray:
        max_bytes = self.settings.max_upload_size_mb * 1024 * 1024
        if len(payload) > max_bytes:
            raise ValueError(f"图片超过 {self.settings.max_upload_size_mb} MB 限制")
        try:
            with Image.open(io.BytesIO(payload)) as image:
                exif_orientation = image.getexif().get(274)
                if exif_orientation in self._EXIF_MIRRORS:
                    rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
                    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            decoded = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
            if decoded is None:
                raise ValueError("OpenCV 解码返回空图像")
            rotation = self._EXIF_ROTATIONS.get(exif_orientation)
            return cv2.rotate(decoded, rotation) if rotation is not None else decoded
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"无法解码图片: {exc}") from exc

    def _prepare_array(
        self,
        original: np.ndarray,
        enable_orientation: Optional[bool] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any], Dict[str, float]]:
        started = time.perf_counter()
        corrected, orientation = self.manager.orientation.correct(
            original, enabled=enable_orientation
        )
        elapsed = round((time.perf_counter() - started) * 1000, 2)
        return corrected, orientation, {"orientation_ms": elapsed}

    @staticmethod
    def _applied_angle(orientation: Dict[str, Any]) -> int:
        return int(orientation["detected_angle"]) if orientation.get("corrected") else 0

    def _restore_regions(
        self,
        regions: List[Dict[str, Any]],
        angle: int,
        width: int,
        height: int,
    ) -> List[Dict[str, Any]]:
        for region in regions:
            region["bbox"] = transform_bbox_back(region["bbox"], angle, width, height)
        return regions

    def _restore_texts(
        self,
        texts: List[Dict[str, Any]],
        angle: int,
        width: int,
        height: int,
    ) -> List[Dict[str, Any]]:
        for text in texts:
            text["bbox"] = transform_bbox_back(text["bbox"], angle, width, height)
            text["polygon"] = [
                [float(point[0]), float(point[1])]
                for point in transform_polygon_back(text["polygon"], angle, width, height)
            ]
            ref = text.get("region")
            if ref:
                ref["bbox"] = transform_bbox_back(ref["bbox"], angle, width, height)
        return texts

    def analyze(
        self,
        payload: bytes,
        region_types: Optional[Sequence[str]] = None,
        layout_threshold: Optional[float] = None,
        ocr_threshold: Optional[float] = None,
        include_text: bool = True,
        text_in_region: str = "annotate",
        region_association: str = "hybrid",
        return_markdown: bool = True,
        enable_orientation: Optional[bool] = None,
    ) -> Dict[str, Any]:
        return self.analyze_array(
            self.decode_image(payload),
            region_types=region_types,
            layout_threshold=layout_threshold,
            ocr_threshold=ocr_threshold,
            include_text=include_text,
            text_in_region=text_in_region,
            region_association=region_association,
            return_markdown=return_markdown,
            enable_orientation=enable_orientation,
        )

    def analyze_array(
        self,
        image: np.ndarray,
        region_types: Optional[Sequence[str]] = None,
        layout_threshold: Optional[float] = None,
        ocr_threshold: Optional[float] = None,
        include_text: bool = True,
        text_in_region: str = "annotate",
        region_association: str = "hybrid",
        return_markdown: bool = True,
        enable_orientation: Optional[bool] = None,
    ) -> Dict[str, Any]:
        self.manager.require()
        original = image
        corrected, orientation, timings = self._prepare_array(image, enable_orientation)
        original_h, original_w = original.shape[:2]
        angle = self._applied_angle(orientation)

        allowed = list(region_types) if region_types is not None else self.settings.region_type_list
        layout_th = self.settings.default_layout_threshold if layout_threshold is None else layout_threshold
        ocr_th = self.settings.default_ocr_threshold if ocr_threshold is None else ocr_threshold

        warnings: List[str] = []
        if orientation.get("low_confidence"):
            warnings.append("方向分类置信度较低，未执行旋转矫正")

        started = time.perf_counter()
        layout_detections = self.manager.layout.detect(corrected, layout_th, allowed)
        timings["layout_ms"] = round((time.perf_counter() - started) * 1000, 2)
        regions_corrected = self.merger.build_regions(layout_detections)
        regions = self._restore_regions(copy.deepcopy(regions_corrected), angle, original_w, original_h)
        if not regions:
            warnings.append("未检测到图片或图形区域")

        texts: List[Dict[str, Any]] = []
        if include_text:
            started = time.perf_counter()
            ocr_detections = self.manager.ocr.recognize(corrected, ocr_th)
            timings["ocr_ms"] = round((time.perf_counter() - started) * 1000, 2)
            texts = self._restore_texts(
                self.merger.build_texts(
                    ocr_detections,
                    regions_corrected,
                    association_mode=region_association,
                    text_in_region=text_in_region,
                ),
                angle,
                original_w,
                original_h,
            )
            if not texts:
                warnings.append("未识别到文字")

        markdown = ""
        if return_markdown:
            markdown = self.merger.build_markdown(regions, texts, include_texts=include_text)

        return {
            "request_id": self.merger.new_request_id(),
            "image": {"width": original_w, "height": original_h},
            "orientation": orientation,
            "regions": regions,
            "texts": texts,
            "layout_markdown": markdown,
            "timings_ms": timings,
            "warnings": warnings,
        }

    def layout_only(
        self,
        payload: bytes,
        region_types: Optional[Sequence[str]] = None,
        threshold: Optional[float] = None,
        enable_orientation: Optional[bool] = None,
    ) -> Dict[str, Any]:
        return self.layout_array(
            self.decode_image(payload),
            region_types=region_types,
            threshold=threshold,
            enable_orientation=enable_orientation,
        )

    def layout_array(
        self,
        image: np.ndarray,
        region_types: Optional[Sequence[str]] = None,
        threshold: Optional[float] = None,
        enable_orientation: Optional[bool] = None,
    ) -> Dict[str, Any]:
        self.manager.require()
        original = image
        corrected, orientation, timings = self._prepare_array(image, enable_orientation)
        original_h, original_w = original.shape[:2]
        angle = self._applied_angle(orientation)

        allowed = list(region_types) if region_types is not None else self.settings.region_type_list
        th = self.settings.default_layout_threshold if threshold is None else threshold

        started = time.perf_counter()
        detections = self.manager.layout.detect(corrected, th, allowed)
        timings["layout_ms"] = round((time.perf_counter() - started) * 1000, 2)
        regions = self._restore_regions(
            self.merger.build_regions(detections), angle, original_w, original_h
        )
        return {
            "request_id": self.merger.new_request_id(),
            "image": {"width": original_w, "height": original_h},
            "orientation": orientation,
            "regions": regions,
            "timings_ms": timings,
        }

    def ocr_only(
        self,
        payload: bytes,
        threshold: Optional[float] = None,
        enable_orientation: Optional[bool] = None,
    ) -> Dict[str, Any]:
        return self.ocr_array(
            self.decode_image(payload),
            threshold=threshold,
            enable_orientation=enable_orientation,
        )

    def ocr_array(
        self,
        image: np.ndarray,
        threshold: Optional[float] = None,
        enable_orientation: Optional[bool] = None,
    ) -> Dict[str, Any]:
        self.manager.require()
        original = image
        corrected, orientation, timings = self._prepare_array(image, enable_orientation)
        original_h, original_w = original.shape[:2]
        angle = self._applied_angle(orientation)
        th = self.settings.default_ocr_threshold if threshold is None else threshold

        started = time.perf_counter()
        detections = self.manager.ocr.recognize(corrected, th)
        timings["ocr_ms"] = round((time.perf_counter() - started) * 1000, 2)
        texts = self._restore_texts(
            self.merger.build_texts(detections, [], text_in_region="include"),
            angle,
            original_w,
            original_h,
        )
        return {
            "request_id": self.merger.new_request_id(),
            "image": {"width": original_w, "height": original_h},
            "orientation": orientation,
            "texts": texts,
            "timings_ms": timings,
        }
