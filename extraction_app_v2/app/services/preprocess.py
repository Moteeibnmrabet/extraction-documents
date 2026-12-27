"""Prétraitement OpenCV : mise à l'échelle, débruitage, redressement, binarisation."""
import cv2
import numpy as np

PASS_1 = {"binarize": "none", "denoise": False, "deskew": True, "target_width": 1600}
PASS_2 = {"binarize": "adaptive", "denoise": True, "deskew": True, "target_width": 2200}


class Preprocessor:
    def run(self, img, opts=None):
        o = {**PASS_1, **(opts or {})}
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img.copy()
        h, w = g.shape
        if w < o["target_width"]:
            s = o["target_width"] / w
            g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
        elif w > 3000:
            g = cv2.resize(g, None, fx=3000 / w, fy=3000 / w, interpolation=cv2.INTER_AREA)
        if o["denoise"]:
            g = cv2.medianBlur(g, 3)
        if o["deskew"]:
            g = self.deskew(g)
        return self.binarize(g, o["binarize"])

    @staticmethod
    def _estimate_angle(g):
        """Angle d'inclinaison par maximisation de la variance du profil horizontal."""
        small = g
        m = max(g.shape)
        if m > 700:
            s = 700 / m
            small = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        thr = cv2.threshold(cv2.bitwise_not(small), 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
        hh, ww = thr.shape
        best, best_score = 0.0, -1.0
        for a in np.arange(-6, 6.01, 0.5):
            M = cv2.getRotationMatrix2D((ww / 2, hh / 2), a, 1.0)
            rot = cv2.warpAffine(thr, M, (ww, hh), flags=cv2.INTER_NEAREST)
            score = float(np.var(rot.sum(axis=1)))
            if score > best_score:
                best, best_score = float(a), score
        return best

    def deskew(self, g):
        angle = self._estimate_angle(g)
        if abs(angle) < 0.4:
            return g
        h, w = g.shape
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        return cv2.warpAffine(g, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    @staticmethod
    def binarize(g, method):
        if method == "adaptive":
            return cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 35, 15)
        if method == "otsu":
            return cv2.threshold(cv2.GaussianBlur(g, (3, 3), 0), 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
        return g
