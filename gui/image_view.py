"""A zoomable, pannable image view (wheel = zoom at the cursor, drag = pan)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPainter, QPixmap
from PySide6.QtWidgets import QGraphicsPixmapItem, QGraphicsScene, QGraphicsView


def bgr_to_qimage(arr: np.ndarray) -> QImage:
    """OpenCV BGR (or grey) array -> QImage (a deep copy, safe to keep)."""
    arr = np.ascontiguousarray(arr)
    if arr.ndim == 2:
        h, w = arr.shape
        return QImage(arr.data, w, h, arr.strides[0], QImage.Format.Format_Grayscale8).copy()
    h, w, _ = arr.shape
    return QImage(arr.data, w, h, arr.strides[0], QImage.Format.Format_BGR888).copy()



def zoom_at(view: QGraphicsView, factor: float, pos) -> None:
    """Scale a view by `factor`, keeping the scene point under the viewport
    position `pos` (the mouse) where it is."""
    pos = pos.toPoint() if hasattr(pos, 'toPoint') else pos
    before = view.mapToScene(pos)
    anchor = view.transformationAnchor()
    view.setTransformationAnchor(QGraphicsView.ViewportAnchor.NoAnchor)
    view.scale(factor, factor)
    view.setTransformationAnchor(anchor)
    d = view.mapFromScene(before) - pos
    view.horizontalScrollBar().setValue(view.horizontalScrollBar().value() + d.x())
    view.verticalScrollBar().setValue(view.verticalScrollBar().value() + d.y())


def wheel_factor(e) -> float:
    return 1.25 if e.angleDelta().y() > 0 else 0.8

class ZoomView(QGraphicsView):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self._item = QGraphicsPixmapItem()
        self._item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self.scene().addItem(self._item)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setBackgroundBrush(Qt.GlobalColor.darkGray)
        self._fit = True
        self._text = self.scene().addText('')
        self._text.setDefaultTextColor(Qt.GlobalColor.white)

    def has_image(self) -> bool:
        return not self._item.pixmap().isNull()

    def set_pixmap(self, pm: QPixmap | None, keep_view: bool = False) -> None:
        had = self.has_image()
        old_size = self._item.pixmap().size()
        self._item.setPixmap(pm if pm is not None else QPixmap())
        self._text.setPlainText('')
        self.scene().setSceneRect(self._item.boundingRect())
        if not (keep_view and had and pm is not None and pm.size() == old_size):
            self.fit()

    def set_image_file(self, path: Path | None) -> bool:
        if path is None or not Path(path).exists():
            self.show_message(f'No image{f": {Path(path).name}" if path else ""}')
            return False
        self.set_pixmap(QPixmap(str(path)))
        return True

    def set_array(self, arr: np.ndarray, keep_view: bool = False) -> None:
        self.set_pixmap(QPixmap.fromImage(bgr_to_qimage(arr)), keep_view=keep_view)

    def show_message(self, text: str) -> None:
        self._item.setPixmap(QPixmap())
        self._text.setPlainText(text)
        self.scene().setSceneRect(self._text.boundingRect())
        self.resetTransform()

    def fit(self) -> None:
        self._fit = True
        if self.has_image():
            self.fitInView(self._item, Qt.AspectRatioMode.KeepAspectRatio)

    def wheelEvent(self, e) -> None:
        if not self.has_image():
            return
        self._fit = False
        zoom_at(self, wheel_factor(e), e.position())

    def mouseDoubleClickEvent(self, e) -> None:
        self.fit()

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        if self._fit:
            self.fit()
