"""Automatic Document & ID Scanner (CSE381 Tier 1, Project 1)."""
from .detect import Detection, detect_document, draw_detection, refine_corners
from .enhance import MODES, enhance
from .geometry import ASPECTS, homography_dlt, order_corners, output_size, warp_document
from .pdf import images_to_pdf, tesseract_available

__all__ = [
    "Detection", "detect_document", "draw_detection", "refine_corners",
    "MODES", "enhance", "ASPECTS", "homography_dlt", "order_corners",
    "output_size", "warp_document", "images_to_pdf", "tesseract_available",
]
