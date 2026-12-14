#saspro/frequency_separation.py
from __future__ import annotations
from setiastro.saspro.widgets.preview_zoom import PreviewZoomBar, zoom_step
import os
import numpy as np
from setiastro.saspro.help_support import make_help_button
# Optional deps used by the processing threads
try:
    import cv2
except Exception:
    cv2 = None

try:
    import pywt
except Exception:
    pywt = None

# CUDA detection - check if OpenCV was built with CUDA support
_CUDA_AVAILABLE = False
_CUDA_DEVICE_NAME = "N/A"
_CUDA_INITIALIZED = False
_CUDA_DENOISE_INITIALIZED = False  # Track if NLM denoise has been run once

def _warmup_cuda():
    """Initialize CUDA context and key functions with dummy operations to avoid first-call crashes."""
    global _CUDA_INITIALIZED
    if _CUDA_INITIALIZED or not _CUDA_AVAILABLE:
        return
    try:
        # Basic CUDA context initialization
        dummy = np.zeros((64, 64, 3), dtype=np.uint8)
        gpu_mat = cv2.cuda_GpuMat()
        gpu_mat.upload(dummy)
        _ = gpu_mat.download()

        # Warm up Gaussian filter
        try:
            gauss_filter = cv2.cuda.createGaussianFilter(cv2.CV_8UC3, -1, (5, 5), 1.0)
            gpu_mat.upload(dummy)
            gpu_result = gauss_filter.apply(gpu_mat)
            _ = gpu_result.download()
        except Exception:
            pass

        # Note: We skip NLM warm-up here because the first real denoise
        # must run on the main thread to properly initialize CUDA for that operation.
        # The warm-up for basic CUDA ops (upload/download, Gaussian) is still done above.

        # Synchronize to ensure all GPU operations complete
        try:
            cv2.cuda.Stream.Null().waitForCompletion()
        except Exception:
            pass

        _CUDA_INITIALIZED = True
    except Exception:
        pass

try:
    if cv2 is not None:
        _cuda_count = cv2.cuda.getCudaEnabledDeviceCount()
        if _cuda_count > 0:
            _CUDA_AVAILABLE = True
            try:
                _device_info = cv2.cuda.DeviceInfo(cv2.cuda.getDevice())
                _CUDA_DEVICE_NAME = _device_info.name()
            except Exception:
                _CUDA_DEVICE_NAME = f"{_cuda_count} device(s)"
            # Warm up CUDA immediately (basic ops only, NLM done on first use)
            _warmup_cuda()
except Exception:
    pass

# Minimum image size (pixels) to benefit from CUDA - smaller images have too much transfer overhead
_CUDA_MIN_PIXELS = 500_000  # ~700x700 or larger
# cv2.medianBlur takes 32-bit float only for a 3 or 5 px window; larger needs 8-bit.
_CPU_MEDIAN_MAX_KSIZE = 5


def _median_ksize(radius: float) -> int:
    """The Median split's window for `radius` (the thread's own formula)."""
    return max(1, int(radius) // 2 * 2 + 1)


def _describe_split(method, radius, tolerance, cuda) -> list[str]:
    """Process-console lines for a split (FrequencySeperationThread's math)."""
    r = float(radius)
    if method == 'Median':
        k = _median_ksize(r)
        if cuda:
            n = max(1, (k + 30) // 31) if k > 31 else 1
            kp = k if n == 1 else min(31, max(3, k // n) | 1)
            how = (f"CUDA, 8-bit, {k}×{k}" if n == 1 else
                   f"CUDA, 8-bit, {n} passes of {kp}×{kp}")
            lf = f"LF = median(x)   radius {r:.2f} → {how}"
        else:
            lf = f"LF = median(x, {k}×{k} window)   radius {r:.2f} · CPU, 32-bit"
    elif method == 'Bilateral':
        s = 50.0 * (int(tolerance) / 100.0)
        d = max(1, int(r))
        lf = (f"LF = bilateral(x, d = {d} px, σcolor = σspace = {s:.4g})   "
              f"radius {r:.2f}, tolerance {int(tolerance)} %")
        if cuda:
            n = max(1, (d + 30) // 31) if d > 31 else 1
            lf += (" · CUDA, 8-bit" if n == 1 else
                   f" · CUDA, 8-bit, {n} passes of d {min(31, max(5, d // n) | 1)}, "
                   f"σ {s / np.sqrt(n):.4g}")
        else:
            lf += " · CPU"
    else:
        if cuda and (int(r * 6) | 1) <= 31:
            k = int(r * 6) | 1
            how = f"CUDA, {k}×{k} kernel"
        elif cuda and int(np.ceil((r / 5.0) ** 2)) <= 25:
            n = max(1, int(np.ceil((r / 5.0) ** 2)))
            sp = r / np.sqrt(n)
            kp = min(max(3, int(sp * 6) | 1), 31)
            how = f"CUDA, {n} passes of σ {sp:.3f} ({kp}×{kp}) ≈ σ {r:.2f}"
        else:
            k = int(round(r * 8 + 1)) | 1           # cv2's float32 kernel for sigma r
            how = f"CPU, {k}×{k} kernel"
        lf = f"LF = Gaussian(x, σ = {r:.2f} px) · {how}"
    return [lf, "HF = x − LF   (signed, no offset: the +0.5 is only the preview's)"]


def _describe_hf_op(op, shape) -> str:
    """One HF Enhancements pass (HFEnhancementThread's order: scale, wavelet, denoise)."""
    _k, scale_on, s, wav_on, level, boost, den_on, strength, cuda = op
    parts = []
    if scale_on:
        parts.append(f"HF × {float(s):.2f}")
    if wav_on:
        lv = int(level)
        try:
            mx = pywt.dwt_max_level(min(shape[:2]), 'db2')
            lv = min(lv, mx) if mx > 0 else lv
        except Exception:
            pass
        parts.append(f"db2 wavelet {lv} level{'s' if lv != 1 else ''} (periodization), "
                     f"detail coeffs × {float(boost):.2f}")
    if den_on:
        st = float(strength)
        if cuda:
            parts.append(f"NLM denoise h = {st:.2f} (CUDA, 8-bit, |HF| ≤ 0.5)")
        else:
            h1 = st * 257.0 * float(np.sqrt(2.0 / np.pi))
            h2 = st * 257.0 * float(np.sqrt(4.0 / np.pi))
            rgb = len(shape) == 3 and shape[2] == 3
            parts.append(f"NLM denoise h = {st:.2f} → 16-bit L1 h = {h1:.1f}"
                         + (f" (L), {h2:.1f} (a,b)" if rgb else ""))
    return " · ".join(parts) if parts else "no enhancement enabled"

from PyQt6.QtCore import (
    Qt, QSize, QPoint, QEvent, QThread, pyqtSignal, QTimer
)
from PyQt6.QtWidgets import (
    QWidget, QHBoxLayout, QVBoxLayout, QLabel, QPushButton, QComboBox, QSlider,
    QCheckBox, QScrollArea, QToolButton, QStyle, QFileDialog, QMessageBox
)
from PyQt6.QtGui import (
    QPixmap, QImage, QMovie, QCursor, QWheelEvent
)

from .doc_manager import ImageDocument  # add this import
from setiastro.saspro.legacy.image_manager import load_image as legacy_load_image
from setiastro.saspro.thread_keeper import start_owned_thread, thread_running
from setiastro.saspro.widgets.factory_reset import snapshot_controls, restore_controls
from setiastro.saspro.widgets.guide_hint import point_at
from setiastro.saspro.widgets.action_prompt import Action, ask_action
from setiastro.saspro.view_drop import install_view_drop

# ---------------------------- Display helpers ----------------------------

def _float_to_u8(arr: np.ndarray, offset: float | None = None) -> np.ndarray | None:
    """The 8-bit preview of a float image: (clip(float32(arr [+ offset]), 0, 1) * 255)
    truncated, with one temporary instead of four. None for shapes the preview
    cannot show (anything but (H,W), (H,W,1), (H,W,3))."""
    a = np.asarray(arr)
    if not (a.ndim == 2 or (a.ndim == 3 and a.shape[2] in (1, 3))):
        return None
    if offset is not None:
        t = np.asarray(a + offset, dtype=np.float32)    # a new array: ours to modify
        np.clip(t, 0, 1, out=t)
    else:
        t = np.clip(np.asarray(a, dtype=np.float32), 0, 1)
    np.multiply(t, 255, out=t)
    u8 = t.astype(np.uint8)
    return u8[:, :, 0] if u8.ndim == 3 and u8.shape[2] == 1 else u8


def _qimage_from_u8(u8: np.ndarray) -> QImage:
    """8-bit (H,W) or (H,W,3) -> QImage owning its pixels, already in the 32-bit
    format QPixmap.fromImage keeps as is. Mono goes in as Grayscale8: the same
    pixels as the stacked RGB. Safe off the GUI thread."""
    u8 = np.ascontiguousarray(u8)
    h, w = u8.shape[:2]
    fmt = QImage.Format.Format_Grayscale8 if u8.ndim == 2 else QImage.Format.Format_RGB888
    return QImage(u8.data, w, h, int(u8.strides[0]), fmt).convertToFormat(QImage.Format.Format_RGB32)

# ---------------------------- Threads ----------------------------

class FrequencySeperationThread(QThread):
    separation_done = pyqtSignal(np.ndarray, np.ndarray)
    # dict: lf, hf, the source image object, and the LF/HF preview QImages
    # (built here so the GUI thread only wraps them in pixmaps)
    split_ready = pyqtSignal(object)
    error_signal = pyqtSignal(str)

    def __init__(self, image: np.ndarray, method='Gaussian', radius=10.0, tolerance=50,
                 use_cuda=True, parent=None):
        super().__init__(parent)
        self._src = image
        self.image = image.astype(np.float32, copy=False)
        self.method = method
        self.radius = float(radius)
        self.tolerance = int(tolerance)
        # Use CUDA if requested, available, and image is large enough
        h, w = self.image.shape[:2]
        self.use_cuda = (use_cuda and _CUDA_AVAILABLE and (h * w >= _CUDA_MIN_PIXELS))

    def run(self):
        try:
            if self.use_cuda:
                low_rgb, high_rgb = self._run_cuda()
            else:
                low_rgb, high_rgb = self._run_cpu()
            # both are new arrays (never views of the source): no copy needed
            lf = np.asarray(low_rgb, dtype=np.float32)
            hf = np.asarray(high_rgb, dtype=np.float32)
            res = {"lf": lf, "hf": hf, "image": self._src,
                   # for the process console on Combine
                   "params": (self.method, self.radius, self.tolerance, bool(self.use_cuda))}
            try:
                u8 = _float_to_u8(lf)
                if u8 is not None:
                    res["qlf"] = _qimage_from_u8(u8)
                u8 = _float_to_u8(hf, 0.5)          # HF is shown around 0.5
                if u8 is not None:
                    res["qhf"] = _qimage_from_u8(u8)
            except Exception:
                pass                                # the tab builds them itself then
            self.split_ready.emit(res)
            self.separation_done.emit(lf, hf)
        except Exception as e:
            self.error_signal.emit(str(e))

    def _run_cpu(self):
        """Original CPU implementation."""
        if cv2 is None:
            raise RuntimeError("OpenCV (cv2) is required for frequency separation.")

        if self.image.ndim == 3 and self.image.shape[2] == 3:
            bgr = cv2.cvtColor(self.image, cv2.COLOR_RGB2BGR)
        else:
            bgr = self.image.copy()

        if self.method == 'Gaussian':
            low_bgr = cv2.GaussianBlur(bgr, (0, 0), self.radius)
        elif self.method == 'Median':
            ksize = max(1, int(self.radius) // 2 * 2 + 1)
            low_bgr = cv2.medianBlur(bgr, ksize)
        elif self.method == 'Bilateral':
            sigma = 50.0 * (self.tolerance / 100.0)
            d = max(1, int(self.radius))
            low_bgr = cv2.bilateralFilter(bgr, d, sigma, sigma)
        else:
            low_bgr = cv2.GaussianBlur(bgr, (0, 0), self.radius)

        if low_bgr.ndim == 3 and low_bgr.shape[2] == 3:
            low_rgb = cv2.cvtColor(low_bgr, cv2.COLOR_BGR2RGB)
        else:
            low_rgb = low_bgr

        high_rgb = self.image - low_rgb
        return low_rgb, high_rgb

    def _run_cuda(self):
        """GPU-accelerated separation using CUDA."""
        if cv2 is None:
            raise RuntimeError("OpenCV (cv2) is required for frequency separation.")

        # CUDA has a max kernel size of 31 (must be odd and <= 32)
        # For Gaussian, kernel size is typically 6*sigma, so max sigma ~5
        # For larger radii, we need to use iterative application or CPU fallback
        CUDA_MAX_KSIZE = 31

        # Prepare image in BGR format for OpenCV
        if self.image.ndim == 3 and self.image.shape[2] == 3:
            bgr = cv2.cvtColor(self.image, cv2.COLOR_RGB2BGR)
        else:
            bgr = self.image.copy()

        if self.method == 'Gaussian':
            # Calculate ideal kernel size
            ideal_ksize = int(self.radius * 6) | 1  # ensure odd

            if ideal_ksize <= CUDA_MAX_KSIZE:
                # Single-pass CUDA Gaussian
                gpu_img = cv2.cuda_GpuMat()
                gpu_img.upload(bgr)
                gauss_filter = cv2.cuda.createGaussianFilter(
                    gpu_img.type(), -1, (ideal_ksize, ideal_ksize), self.radius
                )
                gpu_blurred = gauss_filter.apply(gpu_img)
                low_bgr = gpu_blurred.download()
            else:
                # For large radii: use iterative CUDA passes or CPU fallback
                # Iterative Gaussian: applying sigma N times ≈ sigma * sqrt(N)
                # So for target sigma, we need N passes of sigma/sqrt(N)
                # We'll use multiple passes with max allowed kernel

                # Calculate number of passes needed
                max_sigma_per_pass = (CUDA_MAX_KSIZE - 1) / 6.0  # ~5.0
                num_passes = max(1, int(np.ceil((self.radius / max_sigma_per_pass) ** 2)))
                sigma_per_pass = self.radius / np.sqrt(num_passes)
                ksize_per_pass = max(3, int(sigma_per_pass * 6) | 1)
                ksize_per_pass = min(ksize_per_pass, CUDA_MAX_KSIZE)

                if num_passes <= 25:  # Allow up to 25 passes for radius up to ~25
                    gpu_img = cv2.cuda_GpuMat()
                    gpu_img.upload(bgr)
                    gauss_filter = cv2.cuda.createGaussianFilter(
                        gpu_img.type(), -1, (ksize_per_pass, ksize_per_pass), sigma_per_pass
                    )
                    for _ in range(num_passes):
                        gpu_img = gauss_filter.apply(gpu_img)
                    low_bgr = gpu_img.download()
                else:
                    # Too many passes needed, fall back to CPU
                    low_bgr = cv2.GaussianBlur(bgr, (0, 0), self.radius)

        elif self.method == 'Bilateral':
            sigma = 50.0 * (self.tolerance / 100.0)
            d = max(1, int(self.radius))

            # CUDA bilateral requires 8-bit input
            bgr_u8 = (np.clip(bgr, 0, 1) * 255).astype(np.uint8)

            if d <= CUDA_MAX_KSIZE:
                # Single-pass CUDA bilateral
                gpu_u8 = cv2.cuda_GpuMat()
                gpu_u8.upload(bgr_u8)
                try:
                    gpu_blurred = cv2.cuda.bilateralFilter(gpu_u8, d, sigma, sigma)
                    low_bgr_u8 = gpu_blurred.download()
                    low_bgr = low_bgr_u8.astype(np.float32) / 255.0
                except Exception:
                    low_bgr = cv2.bilateralFilter(bgr, d, sigma, sigma)
            else:
                # Iterative bilateral for large radius
                # Use multiple passes with smaller d to approximate larger bilateral
                num_passes = max(1, (d + CUDA_MAX_KSIZE - 1) // CUDA_MAX_KSIZE)
                d_per_pass = min(CUDA_MAX_KSIZE, max(5, d // num_passes) | 1)  # ensure odd
                sigma_per_pass = sigma / np.sqrt(num_passes)  # reduce sigma per pass

                if num_passes <= 10:  # Allow up to 10 passes
                    gpu_u8 = cv2.cuda_GpuMat()
                    gpu_u8.upload(bgr_u8)
                    try:
                        for _ in range(num_passes):
                            gpu_u8 = cv2.cuda.bilateralFilter(gpu_u8, d_per_pass, sigma_per_pass, sigma_per_pass)
                        low_bgr_u8 = gpu_u8.download()
                        low_bgr = low_bgr_u8.astype(np.float32) / 255.0
                    except Exception:
                        low_bgr = cv2.bilateralFilter(bgr, d, sigma, sigma)
                else:
                    # Too many passes, fall back to CPU
                    low_bgr = cv2.bilateralFilter(bgr, d, sigma, sigma)

        elif self.method == 'Median':
            ksize = max(1, int(self.radius) // 2 * 2 + 1)  # ensure odd

            # Median requires 8-bit input
            bgr_u8 = (np.clip(bgr, 0, 1) * 255).astype(np.uint8)

            if ksize <= CUDA_MAX_KSIZE:
                # Single-pass CUDA median
                gpu_u8 = cv2.cuda_GpuMat()
                gpu_u8.upload(bgr_u8)
                try:
                    median_filter = cv2.cuda.createMedianFilter(gpu_u8.type(), ksize)
                    gpu_blurred = median_filter.apply(gpu_u8)
                    low_bgr_u8 = gpu_blurred.download()
                    low_bgr = low_bgr_u8.astype(np.float32) / 255.0
                except (AttributeError, cv2.error):
                    low_bgr = cv2.medianBlur(bgr, ksize)
            else:
                # Iterative median for large radius
                # Multiple passes with smaller kernel approximate larger kernel
                num_passes = max(1, (ksize + CUDA_MAX_KSIZE - 1) // CUDA_MAX_KSIZE)
                ksize_per_pass = min(CUDA_MAX_KSIZE, max(3, ksize // num_passes) | 1)  # ensure odd

                if num_passes <= 10:  # Allow up to 10 passes for larger radii
                    gpu_u8 = cv2.cuda_GpuMat()
                    gpu_u8.upload(bgr_u8)
                    try:
                        median_filter = cv2.cuda.createMedianFilter(gpu_u8.type(), ksize_per_pass)
                        for _ in range(num_passes):
                            gpu_u8 = median_filter.apply(gpu_u8)
                        low_bgr_u8 = gpu_u8.download()
                        low_bgr = low_bgr_u8.astype(np.float32) / 255.0
                    except (AttributeError, cv2.error):
                        low_bgr = cv2.medianBlur(bgr, ksize)
                else:
                    # Too many passes, fall back to CPU
                    low_bgr = cv2.medianBlur(bgr, ksize)

        else:
            # Fallback to Gaussian (same logic as above)
            ideal_ksize = int(self.radius * 6) | 1
            if ideal_ksize <= CUDA_MAX_KSIZE:
                gpu_img = cv2.cuda_GpuMat()
                gpu_img.upload(bgr)
                gauss_filter = cv2.cuda.createGaussianFilter(
                    gpu_img.type(), -1, (ideal_ksize, ideal_ksize), self.radius
                )
                gpu_blurred = gauss_filter.apply(gpu_img)
                low_bgr = gpu_blurred.download()
            else:
                low_bgr = cv2.GaussianBlur(bgr, (0, 0), self.radius)

        # Convert back to RGB
        if low_bgr.ndim == 3 and low_bgr.shape[2] == 3:
            low_rgb = cv2.cvtColor(low_bgr, cv2.COLOR_BGR2RGB)
        else:
            low_rgb = low_bgr

        high_rgb = self.image - low_rgb
        return low_rgb, high_rgb


class HFEnhancementThread(QThread):
    enhancement_done = pyqtSignal(np.ndarray)
    error_signal = pyqtSignal(str)

    def __init__(
        self,
        hf_image: np.ndarray,
        enable_scale=True,
        sharpen_scale=1.0,
        enable_wavelet=True,
        wavelet_level=2,
        wavelet_boost=1.2,
        wavelet_name='db2',
        enable_denoise=False,
        denoise_strength=3.0,
        use_cuda=True,
        parent=None
    ):
        super().__init__(parent)
        self.hf_image = hf_image.astype(np.float32, copy=False)
        self.enable_scale = bool(enable_scale)
        self.sharpen_scale = float(sharpen_scale)
        self.enable_wavelet = bool(enable_wavelet)
        self.wavelet_level = int(wavelet_level)
        self.wavelet_boost = float(wavelet_boost)
        self.wavelet_name = str(wavelet_name)
        self.enable_denoise = bool(enable_denoise)
        self.denoise_strength = float(denoise_strength)
        # Use CUDA if requested, available, and image is large enough
        h, w = self.hf_image.shape[:2]
        self.use_cuda = (use_cuda and _CUDA_AVAILABLE and (h * w >= _CUDA_MIN_PIXELS))

    def run(self):
        try:
            out = self.hf_image.copy()

            if self.enable_scale:
                if self.use_cuda and cv2 is not None:
                    out = self._scale_cuda(out, self.sharpen_scale)
                else:
                    out *= self.sharpen_scale

            if self.enable_wavelet:
                if pywt is None:
                    raise RuntimeError("PyWavelets (pywt) is required for wavelet sharpening.")
                # Note: PyWavelets is CPU-only, no CUDA support available
                out = self._wavelet_sharpen(out, self.wavelet_name, self.wavelet_level, self.wavelet_boost)

            if self.enable_denoise:
                if cv2 is None:
                    raise RuntimeError("OpenCV (cv2) is required for HF denoise.")
                if self.use_cuda:
                    out = self._denoise_hf_cuda(out, self.denoise_strength)
                else:
                    out = self._denoise_hf_cpu(out, self.denoise_strength)

            self.enhancement_done.emit(out.astype(np.float32))
        except Exception as e:
            self.error_signal.emit(str(e))

    def _scale_cuda(self, img, scale):
        """GPU-accelerated scaling using CUDA."""
        try:
            gpu_img = cv2.cuda_GpuMat()
            gpu_img.upload(img.astype(np.float32))
            # Use multiply with scalar
            gpu_scaled = cv2.cuda.multiply(gpu_img, scale)
            return gpu_scaled.download()
        except Exception:
            # Fallback to CPU
            return img * scale

    def _wavelet_sharpen(self, img, wavelet='db2', level=2, boost=1.2):
        if img.ndim == 3 and img.shape[2] == 3:
            chs = []
            for c in range(3):
                chs.append(self._wavelet_sharpen_mono(img[..., c], wavelet, level, boost))
            return np.stack(chs, axis=-1)
        else:
            return self._wavelet_sharpen_mono(img, wavelet, level, boost)

    def _wavelet_sharpen_mono(self, mono, wavelet, level, boost):
        h, w = mono.shape[:2]

        try:
            # Let pywt determine the max level automatically if needed
            max_level = pywt.dwt_max_level(min(h, w), wavelet)
            safe_level = min(level, max_level) if max_level > 0 else level

            coeffs = pywt.wavedec2(mono, wavelet=wavelet, level=safe_level, mode='periodization')
            new_coeffs = [coeffs[0]]
            for (cH, cV, cD) in coeffs[1:]:
                new_coeffs.append((cH * boost, cV * boost, cD * boost))
            rec = pywt.waverec2(new_coeffs, wavelet=wavelet, mode='periodization')

            # shape guard
            if rec.shape != mono.shape:
                rec = rec[:h, :w]

            return rec.astype(np.float32)
        except Exception as e:
            # If wavelet processing fails, return original
            return mono.astype(np.float32)

    @staticmethod
    def _denoise_hf_cpu(hf, strength=3.0):
        """CPU-based NLM denoising, on 16-bit data.

        Same steps as the 8-bit version it replaces: shift HF to [0..1]
        (+0.5, clipped), denoise, shift back; RGB in linear Lab with L and a/b
        denoised separately, as fastNlMeansDenoisingColored does. That 8-bit
        version returned HF in 1/255 steps (truncated: half a step low), which
        wiped faint detail, and dropped HF beyond +-0.5 (bright star cores);
        that part now passes through undenoised. OpenCV's 16-bit NLM needs
        NORM_L1, whose weight exp(-d1^2 / (h^2 C)) on the mean absolute patch
        difference d1 matches the 8-bit L2 weight exp(-d2 / (h^2 C)) on noise
        for h1 = h2 * 257 * sqrt(2C / pi): `strength` keeps its 8-bit meaning.
        """
        def _nlm16(u16, channels):
            h = float(strength) * 257.0 * float(np.sqrt(2.0 * channels / np.pi))
            return cv2.fastNlMeansDenoising(np.ascontiguousarray(u16), h=[h],
                                            templateWindowSize=7, searchWindowSize=21,
                                            normType=cv2.NORM_L1)

        excess = hf - np.clip(hf, -0.5, 0.5)     # outside the [0..1] working range
        if hf.ndim == 3 and hf.shape[2] == 3:
            bgr = np.ascontiguousarray(np.clip(hf[..., ::-1] + 0.5, 0, 1), dtype=np.float32)  # RGB->BGR
            # linear Lab in the 8-bit encoding (L*255/100, a+128, b+128), * 257
            gain = np.array([2.55 * 257.0, 257.0, 257.0], dtype=np.float32)
            offs = np.array([0.0, 128.0 * 257.0, 128.0 * 257.0], dtype=np.float32)
            lab = cv2.cvtColor(bgr, cv2.COLOR_LBGR2Lab)
            lab *= gain
            lab += offs
            np.rint(lab, out=lab)
            np.clip(lab, 0, 65535, out=lab)
            u16 = lab.astype(np.uint16)
            den = np.dstack([_nlm16(u16[..., 0], 1), _nlm16(u16[..., 1:], 2)]).astype(np.float32)
            den -= offs
            den /= gain
            out = np.clip(cv2.cvtColor(den, cv2.COLOR_Lab2LBGR), 0, 1) - 0.5
            return out[..., ::-1] + excess  # back to RGB
        else:
            tmp = np.clip(hf + 0.5, 0, 1).astype(np.float32, copy=False)
            u16 = np.rint(tmp * 65535.0).astype(np.uint16)
            den = _nlm16(u16, 1)
            return den.astype(np.float32) / 65535.0 - 0.5 + excess

    def _denoise_hf_cuda(self, hf, strength=3.0):
        """GPU-accelerated NLM denoising using CUDA."""
        # Check if CUDA denoising functions are available
        has_cuda_denoise = False
        has_cuda_denoise_color = False

        if hasattr(cv2, 'cuda'):
            has_cuda_denoise = hasattr(cv2.cuda, 'fastNlMeansDenoising')
            has_cuda_denoise_color = hasattr(cv2.cuda, 'fastNlMeansDenoisingColored')


        try:
            if hf.ndim == 3 and hf.shape[2] == 3:
                if not has_cuda_denoise_color:
                    return self._denoise_hf_cpu(hf, strength)
                bgr = hf[..., ::-1]  # RGB->BGR
                tmp = np.clip(bgr + 0.5, 0, 1)
                u8 = (tmp * 255).astype(np.uint8)

                # Ensure contiguous array
                u8 = np.ascontiguousarray(u8)

                # Upload to GPU - use direct upload method
                gpu_src = cv2.cuda_GpuMat(u8.shape[0], u8.shape[1], cv2.CV_8UC3)
                gpu_src.upload(u8)

                # Create destination GpuMat with same size/type
                gpu_dst = cv2.cuda_GpuMat(u8.shape[0], u8.shape[1], cv2.CV_8UC3)

                # CUDA NLM denoising for color images
                # API: fastNlMeansDenoisingColored(src, h_luminance, photo_render[, dst[, search_window[, block_size[, stream]]]]) -> dst
                gpu_dst = cv2.cuda.fastNlMeansDenoisingColored(
                    gpu_src,        # src
                    strength,       # h_luminance
                    strength,       # photo_render
                    None,           # dst (None = auto-allocate)
                    21,             # search_window
                    7               # block_size
                )

                # Ensure GPU operations complete before downloading
                try:
                    cv2.cuda.Stream.Null().waitForCompletion()
                except Exception:
                    pass

                # Download result and convert back to float RGB
                den = gpu_dst.download()

                # Make a complete copy to ensure no GPU memory references remain
                den = np.array(den, dtype=np.uint8, copy=True)
                f32 = den.astype(np.float32) / 255.0 - 0.5
                result = np.array(f32[..., ::-1], dtype=np.float32, copy=True)  # BGR to RGB

                # Clean up GPU memory explicitly
                del gpu_dst, gpu_src

                return result
            else:
                if not has_cuda_denoise:
                    return self._denoise_hf_cpu(hf, strength)
                tmp = np.clip(hf + 0.5, 0, 1)
                u8 = (tmp * 255).astype(np.uint8)

                # Ensure contiguous array
                u8 = np.ascontiguousarray(u8)

                # Upload to GPU
                gpu_src = cv2.cuda_GpuMat(u8.shape[0], u8.shape[1], cv2.CV_8UC1)
                gpu_src.upload(u8)

                # Create destination GpuMat with same size/type
                gpu_dst = cv2.cuda_GpuMat(u8.shape[0], u8.shape[1], cv2.CV_8UC1)

                # CUDA NLM denoising for grayscale
                # API: fastNlMeansDenoising(src, h[, dst[, search_window[, block_size[, stream]]]]) -> dst
                gpu_dst = cv2.cuda.fastNlMeansDenoising(
                    gpu_src,        # src
                    strength,       # h
                    None,           # dst (None = auto-allocate)
                    21,             # search_window
                    7               # block_size
                )

                # Ensure GPU operations complete before downloading
                try:
                    cv2.cuda.Stream.Null().waitForCompletion()
                except Exception:
                    pass

                # Download result and convert back to float
                den = gpu_dst.download()

                # Make a complete copy to ensure no GPU memory references remain
                den = np.array(den, dtype=np.uint8, copy=True)
                result = np.array(den.astype(np.float32) / 255.0 - 0.5, dtype=np.float32, copy=True)

                # Clean up GPU memory explicitly
                del gpu_dst, gpu_src

                return result

        except Exception as e:
            # Fallback to CPU if CUDA denoising fails
            return self._denoise_hf_cpu(hf, strength)


# ---------------------------- Widget ----------------------------

class FrequencySeperationTab(QWidget):
    """
    SASpro version:
      - Side-by-side LF/HF previews with synced panning
      - Ctrl+wheel zoom-at-mouse (no wheel-scroll)
      - Gaussian / Median / Bilateral
      - Optional HF scale, wavelet sharpen, denoise
      - Push LF/HF/Combined to new views via DocManager
    """
    def __init__(self, image_manager=None, doc_manager=None, parent=None, document: ImageDocument | None = None):
        super().__init__(parent)
        self.doc_manager = doc_manager or image_manager
        self.doc: ImageDocument | None = document 

        # state
        self.image: np.ndarray | None = None
        self.low_freq_image: np.ndarray | None = None
        self.high_freq_image: np.ndarray | None = None
        self.original_header = None
        self.is_mono = False
        self.filename = None

        self.zoom_factor = 1.0
        self._dragging = False
        self._last_pos: QPoint | None = None
        self._sync_guard = False
        self._hf_history: list[np.ndarray] = []
        self._split_history: list[tuple[np.ndarray, np.ndarray]] = []  # (LF, HF) pairs
        # What made the current LF/HF, written to the process console on Combine:
        # the split's (method, radius, tolerance, cuda), then the HF passes and
        # LF/HF loads since; _fs_hist runs beside _split_history for Undo Split.
        self._fs_split = None
        self._fs_ops: list[tuple] = []
        self._fs_hist: list[tuple] = []

        # Combined preview state
        self._show_combined = False
        self._combined_cache: np.ndarray | None = None

        # Pixmap caching for performance
        self._lf_pixmap_cache: QPixmap | None = None
        self._hf_pixmap_cache: QPixmap | None = None
        self._combined_pixmap_cache: QPixmap | None = None
        self._lf_dirty = True
        self._hf_dirty = True
        self._combined_dirty = True
        self._last_zoom = 1.0
        # Scaled pixmap cache (avoid rescaling on pan)
        self._lf_scaled_cache: QPixmap | None = None
        self._hf_scaled_cache: QPixmap | None = None
        self._combined_scaled_cache: QPixmap | None = None
        self._scaled_zoom = 1.0  # zoom level at which scaled caches were created

        # parameters
        self.method = 'Gaussian'
        self.radius = 10.0
        self.tolerance = 50
        self.enable_scale = True
        self.sharpen_scale = 1.0
        self.enable_wavelet = True
        self.wavelet_level = 2
        self.wavelet_boost = 1.2
        self.enable_denoise = False
        self.denoise_strength = 3.0

        # GPU acceleration - default to GPU if available
        self.use_gpu = _CUDA_AVAILABLE

        self.proc_thread: FrequencySeperationThread | None = None
        self._sep_pending = False   # Apply split pressed while one was running
        self.hf_thread: HFEnhancementThread | None = None
        self._source_doc = None  # Track the source document separately
        self._cuda_warmed_up = False
        self._build_ui()
        # Factory defaults for Reset All (GPU toggle: the detected default)
        self._factory = snapshot_controls(self)

    def showEvent(self, event):
        """Warm up CUDA on first show to avoid initialization delays during processing."""
        super().showEvent(event)
        if not self._cuda_warmed_up and self.use_gpu:
            _warmup_cuda()
            self._cuda_warmed_up = True

    # ---------------- UI ----------------
    def _build_ui(self):
        main = QHBoxLayout(self)
        self.setLayout(main)

        # left controls
        left = QVBoxLayout()
        left_host = QWidget(self); left_host.setLayout(left); left_host.setFixedWidth(280)

        self.fileLabel = QLabel(self.tr("(No image loaded)"), self)
        left.addWidget(self.fileLabel)

        # Load Source button
        self.btn_load_source = QPushButton(self.tr("Load Source Image"), self)
        self.btn_load_source.setToolTip(
            self.tr("Select an open view to use as the source image.\n"
            "This image will be split into LF and HF components.")
        )
        self.btn_load_source.clicked.connect(self._load_source_from_view)
        left.addWidget(self.btn_load_source)

        # GPU acceleration toggle
        self.cb_use_gpu = QCheckBox(self.tr("Use GPU Acceleration"), self)
        self.cb_use_gpu.setChecked(self.use_gpu)
        self.cb_use_gpu.setEnabled(_CUDA_AVAILABLE)
        if _CUDA_AVAILABLE:
            self.cb_use_gpu.setToolTip(
                self.tr("Enable CUDA GPU acceleration for faster processing.\n"
                "GPU detected: {0}\n\n"
                "GPU-accelerated operations:\n"
                "  • LF/HF Split: Gaussian, Bilateral, Median blur\n"
                "  • HF Scale: Multiplication\n"
                "  • HF Denoise: Non-Local Means\n\n"
                "CPU-only (no GPU support):\n"
                "  • Wavelet Sharpening (PyWavelets library)\n\n"
                "Uncheck to force CPU-only processing.").format(_CUDA_DEVICE_NAME)
            )
        else:
            self.cb_use_gpu.setToolTip(
                self.tr("GPU acceleration not available.\n"
                "OpenCV was not built with CUDA support,\n"
                "or no CUDA-capable GPU was detected.\n\n"
                "To enable GPU: reinstall OpenCV with CUDA support.")
            )
        self.cb_use_gpu.toggled.connect(self._on_gpu_toggled)
        left.addWidget(self.cb_use_gpu)

        left.addSpacing(10)

        # Method
        _method_lbl = QLabel(self.tr("Method:"), self)
        left.addWidget(_method_lbl)
        self.method_combo = QComboBox(self)
        self.method_combo.addItems(['Gaussian', 'Median', 'Bilateral'])
        self.method_combo.setToolTip(
            self.tr("Blur method for creating the Low Frequency layer:\n"
            "- Gaussian: Smooth blur, best for general use\n"
            "- Median: Preserves edges, good for noise reduction\n"
            "- Bilateral: Edge-aware blur, protects fine boundaries")
        )
        _method_lbl.setToolTip(self.method_combo.toolTip())
        self.method_combo.currentTextChanged.connect(self._on_method_changed)
        left.addWidget(self.method_combo)

        # Radius (0..100 mapped to 0.1..100)
        self.radius_label = QLabel(self.tr("Radius: {0:.2f}").format(10.0), self); left.addWidget(self.radius_label)
        self.radius_slider = QSlider(Qt.Orientation.Horizontal, self)
        self.radius_slider.setRange(1, 100); self.radius_slider.setValue(50)
        self.radius_slider.setToolTip(self.tr(
            "Size of the blur that makes the LF layer, in pixels (0.1-100): the Gaussian sigma, or the "
            "window width for Median and Bilateral. Detail smaller than this goes to HF. Larger = "
            "smoother LF, more structure in HF."))
        self.radius_label.setToolTip(self.radius_slider.toolTip())
        self.radius_slider.valueChanged.connect(self._on_radius_changed)
        left.addWidget(self.radius_slider)

        # Tolerance (for Bilateral only)
        self.tol_label = QLabel(self.tr("Tolerance: {0}%").format(50), self); left.addWidget(self.tol_label)
        self.tol_slider = QSlider(Qt.Orientation.Horizontal, self)
        self.tol_slider.setRange(0, 100); self.tol_slider.setValue(50)
        self.tol_slider.setToolTip(
            self.tr("Bilateral filter edge sensitivity (only for Bilateral method):\n"
            "- Low: Strong edge preservation, less smoothing across edges\n"
            "- High: More smoothing, edges less protected")
        )
        self.tol_label.setToolTip(self.tol_slider.toolTip())
        self.tol_slider.valueChanged.connect(self._on_tol_changed)
        left.addWidget(self.tol_slider)
        self._toggle_tol_enabled(False)

        # Apply separation with undo button
        split_row = QHBoxLayout()
        self.btn_apply_split = QPushButton(self.tr("Apply - Split HF && LF"), self)
        self.btn_apply_split.setToolTip(
            self.tr("Split the image into Low Frequency and High Frequency components.\n"
            "LF = blurred image (smooth tones, gradients)\n"
            "HF = original - LF (fine details, edges, stars)")
        )
        self.btn_apply_split.clicked.connect(self._apply_separation)
        split_row.addWidget(self.btn_apply_split)

        self.btn_undo_split = QToolButton(self)
        self.btn_undo_split.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_ArrowBack))
        self.btn_undo_split.setToolTip(self.tr("Undo last split (restore previous LF/HF)"))
        self.btn_undo_split.setEnabled(False)
        self.btn_undo_split.clicked.connect(self._undo_split)
        split_row.addWidget(self.btn_undo_split)
        left.addLayout(split_row)

        left.addWidget(QLabel(self.tr("<b>HF Enhancements</b>"), self))

        # Sharpen scale
        self.cb_scale = QCheckBox(self.tr("Enable Sharpen Scale"), self)
        self.cb_scale.setChecked(True)
        self.cb_scale.setToolTip(self.tr("Enable/disable simple multiplication of HF details"))
        left.addWidget(self.cb_scale)
        self.scale_label = QLabel(self.tr("Sharpen Scale: {0:.2f}").format(1.0), self); left.addWidget(self.scale_label)
        self.scale_slider = QSlider(Qt.Orientation.Horizontal, self)
        self.scale_slider.setRange(10, 300); self.scale_slider.setValue(100)
        self.scale_slider.setToolTip(
            self.tr("Multiplier for High Frequency details:\n"
            "- 1.0: No change\n"
            "- < 1.0: Reduce detail intensity (soften)\n"
            "- > 1.0: Amplify details (sharpen)\n"
            "Simple and fast way to adjust overall sharpness")
        )
        self.scale_label.setToolTip(self.scale_slider.toolTip())
        self.scale_slider.valueChanged.connect(lambda v: self._update_scale(v))
        left.addWidget(self.scale_slider)

        # Wavelet
        self.cb_wavelet = QCheckBox(self.tr("Enable Wavelet Sharpening"), self)
        self.cb_wavelet.setChecked(True)
        self.cb_wavelet.setToolTip(self.tr("Enable/disable multi-scale wavelet enhancement"))
        left.addWidget(self.cb_wavelet)
        self.wavelet_level_label = QLabel(self.tr("Wavelet Level: {0}").format(2), self); left.addWidget(self.wavelet_level_label)
        self.wavelet_level_slider = QSlider(Qt.Orientation.Horizontal, self)
        self.wavelet_level_slider.setRange(1, 5); self.wavelet_level_slider.setValue(2)
        self.wavelet_level_slider.setToolTip(self.tr(
            "How many wavelet levels Wavelet Boost scales, from the finest up. Level 1 holds detail of "
            "about 1-2 px and each level doubles it, so 5 reaches about 32 px."))
        self.wavelet_level_label.setToolTip(self.wavelet_level_slider.toolTip())
        self.wavelet_level_slider.valueChanged.connect(lambda v: self._update_wavelet_level(v))
        left.addWidget(self.wavelet_level_slider)

        self.wavelet_boost_label = QLabel(self.tr("Wavelet Boost: {0:.2f}").format(1.2), self); left.addWidget(self.wavelet_boost_label)
        self.wavelet_boost_slider = QSlider(Qt.Orientation.Horizontal, self)
        self.wavelet_boost_slider.setRange(50, 300); self.wavelet_boost_slider.setValue(120)
        self.wavelet_boost_slider.setToolTip(
            self.tr("Multiplier for wavelet detail coefficients:\n"
            "- 1.0: No change\n"
            "- > 1.0: Enhance details at each wavelet scale\n"
            "Works with Wavelet Level to control multi-scale sharpening")
        )
        self.wavelet_boost_label.setToolTip(self.wavelet_boost_slider.toolTip())
        self.wavelet_boost_slider.valueChanged.connect(lambda v: self._update_wavelet_boost(v))
        left.addWidget(self.wavelet_boost_slider)

        # Denoise
        self.cb_denoise = QCheckBox(self.tr("Enable HF Denoise"), self)
        self.cb_denoise.setChecked(False)
        self.cb_denoise.setToolTip(
            self.tr("Apply noise reduction to the HF layer only.\n"
            "Reduces noise while preserving the smooth LF layer intact.")
        )
        left.addWidget(self.cb_denoise)
        self.denoise_label = QLabel(self.tr("Denoise Strength: {0:.2f}").format(3.0), self); left.addWidget(self.denoise_label)
        self.denoise_slider = QSlider(Qt.Orientation.Horizontal, self)
        self.denoise_slider.setRange(0, 50); self.denoise_slider.setValue(30)  # 0..5.0 (we'll /10)
        self.denoise_slider.setToolTip(
            self.tr("Strength of Non-Local Means denoising on HF:\n"
            "- Low: Subtle noise reduction, preserves fine detail\n"
            "- High: Aggressive noise removal, may soften details\n"
            "Only affects the HF component")
        )
        self.denoise_label.setToolTip(self.denoise_slider.toolTip())
        self.denoise_slider.valueChanged.connect(lambda v: self._update_denoise(v))
        left.addWidget(self.denoise_slider)

        # HF actions row
        row = QHBoxLayout()
        self.btn_apply_hf = QPushButton(self.tr("Apply HF Enhancements"), self)
        self.btn_apply_hf.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_DialogApplyButton))
        self.btn_apply_hf.setToolTip(
            self.tr("Apply the enabled HF enhancements (scale, wavelet, denoise)\n"
            "to the High Frequency layer. Can be applied multiple times.")
        )
        self.btn_apply_hf.clicked.connect(self._apply_hf_enhancements)
        row.addWidget(self.btn_apply_hf)

        self.btn_undo_hf = QToolButton(self)
        self.btn_undo_hf.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_ArrowBack))
        self.btn_undo_hf.setToolTip(self.tr("Undo last HF enhancement (restores previous HF state)"))
        self.btn_undo_hf.setEnabled(False)
        self.btn_undo_hf.clicked.connect(self._undo_hf)
        row.addWidget(self.btn_undo_hf)
        left.addLayout(row)

        # Push buttons
        push_row = QHBoxLayout()
        self.btn_push_lf = QPushButton(self.tr("Push LF"), self)
        self.btn_push_lf.setToolTip(self.tr("Open the Low Frequency layer in a new view for separate editing"))
        self.btn_push_lf.clicked.connect(lambda: self._push_array(self.low_freq_image, "LF"))
        self.btn_push_hf = QPushButton(self.tr("Push HF"), self)
        self.btn_push_hf.setToolTip(self.tr("Open the High Frequency layer in a new view for separate editing"))
        self.btn_push_hf.clicked.connect(lambda: self._push_array(self._hf_display_for_push(), "HF"))
        push_row.addWidget(self.btn_push_lf); push_row.addWidget(self.btn_push_hf)
        left.addLayout(push_row)

        # --- Load from VIEW (active subwindow) ---
        load_row = QHBoxLayout()
        self.btn_load_lf_view = QPushButton(self.tr("Load LF (View)"), self)
        self.btn_load_lf_view.setToolTip(
            self.tr("Replace the LF layer with an image from another open view.\n"
            "Useful for loading an externally processed LF back in.")
        )
        self.btn_load_hf_view = QPushButton(self.tr("Load HF (View)"), self)
        self.btn_load_hf_view.setToolTip(
            self.tr("Replace the HF layer with an image from another open view.\n"
            "Useful for loading an externally processed HF back in.")
        )
        self.btn_load_hf_view.clicked.connect(lambda: self._load_component_from_view("HF"))
        self.btn_load_lf_view.clicked.connect(lambda: self._load_component_from_view("LF"))
        load_row.addWidget(self.btn_load_lf_view)
        load_row.addWidget(self.btn_load_hf_view)

        left.addLayout(load_row)

        # Combine output options
        combine_row = QHBoxLayout()
        self.btn_combine_update = QPushButton(self.tr("Combine → Update"), self)
        self.btn_combine_update.setToolTip(
            self.tr("Recombine LF + HF and apply back to the source document.\n"
            "Result = clip(LF + HF, 0, 1)\n"
            "If a mask is active, blends with original using the mask.")
        )
        self.btn_combine_update.clicked.connect(self._combine_and_update_source)
        combine_row.addWidget(self.btn_combine_update)

        self.btn_combine_new = QPushButton(self.tr("Combine → New"), self)
        self.btn_combine_new.setToolTip(
            self.tr("Recombine LF + HF and open in a new view.\n"
            "Result = clip(LF + HF, 0, 1)\n"
            "Leaves the source document unchanged.")
        )
        self.btn_combine_new.clicked.connect(self._combine_and_push_new)
        combine_row.addWidget(self.btn_combine_new)
        left.addLayout(combine_row)

        # Combined preview toggle
        preview_row = QHBoxLayout()
        self.cb_preview_combined = QCheckBox(self.tr("Preview Combined"), self)
        self.cb_preview_combined.setChecked(False)
        self.cb_preview_combined.setToolTip(
            self.tr("Preview the combined LF + HF result before applying.\n"
            "Shows what the final image will look like.")
        )
        self.cb_preview_combined.toggled.connect(self._on_preview_combined_toggled)
        preview_row.addWidget(self.cb_preview_combined)

        self.btn_reset_all = QPushButton(self.tr("Reset All"), self)
        self.btn_reset_all.setToolTip(
            self.tr("Reset all parameters to defaults and re-run separation.\n"
            "Clears HF enhancement history and restores initial state.")
        )
        self.btn_reset_all.clicked.connect(self._reset_to_defaults)
        preview_row.addWidget(self.btn_reset_all)
        left.addLayout(preview_row)



        # Spinner
        self.spinnerLabel = QLabel(self); self.spinnerLabel.setAlignment(Qt.AlignmentFlag.AlignCenter)
        try:
            # if you have a resource_path util in your project, use it; otherwise show text
            from setiastro.saspro.resources import resource_path  # adjust if your helper lives elsewhere
            mov = QMovie(resource_path("spinner.gif"))
            self.spinnerLabel.setMovie(mov)
            self._spinner = mov
        except Exception:
            self.spinnerLabel.setText(self.tr("Processing…"))
            self._spinner = None
        self.spinnerLabel.hide()
        left.addWidget(self.spinnerLabel)

        left.addStretch(1)
        # Grip + help: their own row at the bottom of the controls column
        from setiastro.saspro.shortcuts import ShortcutGrip
        self.btn_doc_help = make_help_button("frequency_separation", self)
        grip_row = QHBoxLayout()
        grip_row.setContentsMargins(0, 0, 0, 0)
        grip_row.addWidget(ShortcutGrip("freqsep", self))
        grip_row.addStretch(1)
        grip_row.addWidget(self.btn_doc_help)
        left.addLayout(grip_row)

        main.addWidget(left_host, 0)

        # right previews
        right = QVBoxLayout()
        top_row = QHBoxLayout()
        top_row.addStretch(1)


        zoom_position = top_row, top_row.count()


        right.addLayout(top_row)


        # two scroll areas
        self.scrollHF = QScrollArea(self); self.scrollHF.setWidgetResizable(False); self.scrollHF.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.scrollLF = QScrollArea(self); self.scrollLF.setWidgetResizable(False); self.scrollLF.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.labelHF = QLabel(self.tr("High Frequency"), self); self.labelHF.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.labelHF.setToolTip(self.tr(
            "High-frequency layer: fine detail, edges and stars, shown around mid-gray (+0.5) so negative "
            "values show. Wheel to zoom, drag to pan; both views move together."))
        self.labelLF = QLabel(self.tr("Low Frequency"), self); self.labelLF.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.labelLF.setToolTip(self.tr(
            "Low-frequency layer: smooth tones, gradients and nebulosity. With Preview Combined on, it shows "
            "LF + HF instead. Wheel to zoom, drag to pan; both views move together."))

        self.scrollHF.setWidget(self.labelHF)
        self.scrollLF.setWidget(self.labelLF)

        # install filters to support ctrl+wheel & drag pan, and to suppress wheel scrolling
        for w in (self.labelHF, self.scrollHF, self.scrollHF.viewport(),

                  self.labelLF, self.scrollLF, self.scrollLF.viewport(),
                ):
            w.installEventFilter(self)

        row_previews = QHBoxLayout()
        row_previews.addWidget(self.scrollHF, 1)
        row_previews.addWidget(self.scrollLF, 1)
        right.addLayout(row_previews, 1)

        right_host = QWidget(self); right_host.setLayout(right)
        main.addWidget(right_host, 1)

        # A view dragged by its ⧉ tab: onto Load Source Image or the name above
        # it, it becomes the source; onto Load LF/HF (View) or that preview, it
        # replaces the layer. The pickers list full images, so a Preview tab
        # gives its full image.
        for w in (self.btn_load_source, self.fileLabel):
            install_view_drop(w, lambda dv: self._load_source_from_doc(dv.base))
        for which, widgets in (("LF", (self.btn_load_lf_view, self.scrollLF, self.labelLF)),
                               ("HF", (self.btn_load_hf_view, self.scrollHF, self.labelHF))):
            for w in widgets:
                install_view_drop(
                    w, lambda dv, which=which: self._load_component_from_doc(which, dv.base))
        self.zoom_bar = PreviewZoomBar.insert(
            self,
            self.scrollLF.viewport(),
            position=zoom_position,
            actual=lambda: self._zoom_at_pair(
                1.0 / max(self.zoom_factor, 1e-09),
            ),
            zoom_out=lambda: self._zoom_at_pair(0.8),
            zoom_in=lambda: self._zoom_at_pair(1.25),
            fit=self._fit_to_preview,
            scale=lambda: self.zoom_factor,
        )
        self.scrollLF.viewport().pan_by = lambda delta: self._move_scrolls(
            self.scrollLF, self.scrollHF, delta)
        self.scrollHF.viewport().pan_by = lambda delta: self._move_scrolls(
            self.scrollHF, self.scrollLF, delta)
        self.zoom_bar.watch_viewport(self.scrollHF.viewport())

    def _try_autoload_active(self) -> bool:
        # 1) DocManager paths
        dm = self.doc_manager
        doc = None
        if dm is not None:
            # common names first
            for name in ("active_document", "current_document", "document"):
                doc = getattr(dm, name, None)
                if callable(doc):
                    doc = doc()
                if doc is not None:
                    break
            # sometimes the active subwindow is exposed
            if doc is None:
                sw = getattr(dm, "active_subwindow", None)
                if sw is not None:
                    doc = getattr(sw, "document", None)

        # 2) Fallback: sniff the main window’s active ImageSubWindow
        if doc is None:
            mw = self._find_main_window()
            if mw is not None:
                try:
                    from setiastro.saspro.subwindow import ImageSubWindow
                    subs = mw.findChildren(ImageSubWindow)
                    pick = None
                    for s in subs:
                        if s.isActiveWindow() or s.hasFocus():
                            pick = s; break
                    if pick is None and subs:
                        pick = subs[0]
                    if pick is not None:
                        doc = getattr(pick, "document", None)
                except Exception:
                    pass

        img = getattr(doc, "image", None) if doc is not None else None
        md  = getattr(doc, "metadata", {}) if doc is not None else {}
        if img is not None:
            self.set_image_from_doc(img, md, source_doc=doc)
            return True
        return False

    def _get_active_document(self, strict: bool = False) -> ImageDocument | None:
        """
        Try to get the currently active ImageDocument from the MDI.
        If strict=True: do NOT fall back to the most-recent DocManager doc.
        """
        # 1) MDI active subwindow
        mw = self._find_main_window()
        try:
            if mw and hasattr(mw, "mdi"):
                sub = mw.mdi.activeSubWindow()
                if sub:
                    w = sub.widget()
                    doc = getattr(w, "document", None)
                    if isinstance(doc, ImageDocument):
                        return doc
                # a softer fallback inside MDI only (still 'strict' to MDI)
                subs = getattr(mw.mdi, "subWindowList", lambda: [])()
                if subs:
                    # top of stacking order is usually most recent active
                    w = subs[0].widget()
                    doc = getattr(w, "document", None)
                    if isinstance(doc, ImageDocument):
                        return doc
        except Exception:
            pass

        if strict:
            return None  # ⬅️ don’t wander to “last-created” when strict

        # 2) Non-strict fallback: last opened doc in DocManager (as before)
        dm = self.doc_manager
        try:
            docs = getattr(dm, "_docs", None)
            if docs and len(docs) > 0 and isinstance(docs[-1], ImageDocument):
                return docs[-1]
        except Exception:
            pass
        return None


    def _use_doc_image_as(self, target: str):
        """
        Load image from *another* open view and assign to HF/LF.
        target: 'HF' or 'LF'
        """
        doc = self._get_active_document()
        if doc is None or doc.image is None:
            from setiastro.saspro.widgets.action_prompt import offer_open_image
            offer_open_image(self, self.tr("From View"))
            return

        # If this dialog was opened for an active document, it might be the same doc.
        # That's ok—user can still use its image as HF/LF if they want.

        ref = self._ref_shape()  # shape we want to match (base image or available HF/LF)
        try:
            imgc = self._coerce_to_ref(np.asarray(doc.image), ref)
        except Exception as e:
            QMessageBox.critical(self, self.tr("From View"), self.tr("Shape/channel mismatch:\n{0}").format(e))
            return

        if self.image is None and self.low_freq_image is None and self.high_freq_image is None:
            # adopt this as the reference image (so future loads coerce to this)
            self.set_image_from_doc(imgc, getattr(doc, "metadata", {}), source_doc=doc)

        if target == "HF":
            self.high_freq_image = imgc.astype(np.float32, copy=False)
            self.labelHF.setText(f"HF ← {doc.display_name()}")
        else:
            self.low_freq_image = imgc.astype(np.float32, copy=False)
            self.labelLF.setText(f"LF ← {doc.display_name()}")

        self._update_previews()

    def _load_hf_from_view(self):
        self._use_doc_image_as("HF")

    def _load_lf_from_view(self):
        self._use_doc_image_as("LF")

    def _collect_open_documents(self) -> list[tuple[str, object]]:
        """
        Returns [(display_name, ImageDocument), ...] for all known open docs.
        Tries DocManager first; falls back to scanning MDI subwindows.
        Active view (if found) is placed first.
        """
        items: list[tuple[str, object]] = []
        active_doc = None

        # Try to get active from main window
        mw = self._find_main_window()
        if mw and hasattr(mw, "mdi") and mw.mdi.activeSubWindow():
            try:
                active_widget = mw.mdi.activeSubWindow().widget()
                active_doc = getattr(active_widget, "document", None)
            except Exception:
                active_doc = None

        # Prefer DocManager list
        dm = self.doc_manager
        docs = []
        if dm is not None:
            for attr in ("documents", "all_documents", "_docs"):
                d = getattr(dm, attr, None)
                if d is not None:
                    # If it's a method, call it; otherwise treat as iterable
                    if callable(d):
                        try:
                            docs = list(d())
                            break
                        except Exception:
                            continue
                    else:
                        try:
                            docs = list(d)
                            break
                        except (TypeError, Exception):
                            continue

        # If no doc list, scan subwindows
        if not docs and mw is not None:
            try:
                from setiastro.saspro.subwindow import ImageSubWindow
                subs = mw.findChildren(ImageSubWindow)
                for s in subs:
                    doc = getattr(s, "document", None)
                    if doc:
                        docs.append(doc)
            except Exception:
                pass

        # Build names
        def _name_for(doc):
            name = None
            # ImageDocument has display_name(); metadata may have display_name/file_path
            for cand in ("display_name",):
                if hasattr(doc, cand) and callable(getattr(doc, cand)):
                    try:
                        name = getattr(doc, cand)()
                    except Exception:
                        name = None
            if not name:
                md = getattr(doc, "metadata", {}) or {}
                name = md.get("display_name") or md.get("file_path") or self.tr("Untitled")
                import os
                if isinstance(name, str):
                    name = os.path.basename(name)
            return name

        # Put active first
        if active_doc and active_doc in docs:
            items.append((self.tr("★ {0} (active)").format(_name_for(active_doc)), active_doc))
            docs = [d for d in docs if d is not active_doc]

        for d in docs:
            items.append((_name_for(d), d))

        return items

    def _select_document_via_dropdown(self, which: str | None = None) -> object | None:
        items = self._collect_open_documents()
        if not items:
            QMessageBox.information(self, self.tr("Select View for {0}").format(which or '').strip(),
                                    self.tr("No images are open. Open one first (File > Open, or drag "
                                            "a file onto SASpro), then try again."))
            return None
        dlg = SelectViewDialog(self, items, which=which)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            return dlg.selected_doc()
        return None


    def _image_from_doc(self, doc) -> np.ndarray | None:
        """
        Extract float32 image from an ImageDocument-like object.
        For integer sources, scale into [0..1] using width-based heuristic.
        """
        try:
            img = getattr(doc, "image", None)
            if img is None:
                return None
            arr = np.asarray(img)
            if arr.dtype == np.float32:
                return arr
            if np.issubdtype(arr.dtype, np.floating):
                return arr.astype(np.float32, copy=False)
            # Integer → normalize to [0..1]
            scale = 65535.0 if (arr.dtype.itemsize >= 2) else 255.0
            return (arr.astype(np.float32) / scale)
        except Exception as e:
            QMessageBox.warning(self, self.tr("Load from View"), self.tr("Could not read image from view:\n{0}").format(e))
            return None

    def _load_component_from_view(self, which: str):
        """
        which ∈ {"HF", "LF"}
        """
        doc = self._select_document_via_dropdown(which)
        if not doc:
            return
        self._load_component_from_doc(which, doc)

    def _load_component_from_doc(self, which: str, doc):
        """Replace the HF or LF layer with an open document's image: the
        Load HF/LF (View) choice, or a view dropped on that button or preview."""
        arr = self._image_from_doc(doc)
        if arr is None:
            return

        # Assign and update preview
        if which.upper() == "HF":
            self.high_freq_image = arr.astype(np.float32, copy=False)
            self._hf_dirty = True
            self._hf_pixmap_cache = None
            self._hf_scaled_cache = None
        else:
            self.low_freq_image = arr.astype(np.float32, copy=False)
            self._lf_dirty = True
            self._lf_pixmap_cache = None
            self._lf_scaled_cache = None
        try:
            nm = doc.display_name() if hasattr(doc, "display_name") else getattr(doc, "name", "")
            self._fs_ops.append(("load", which.upper(), f"view '{nm}'"))
        except Exception:
            pass

        # Invalidate combined cache since a component changed
        self._invalidate_combined_cache()

        # Warn on dimensional mismatch (combine needs same shape)
        if (self.low_freq_image is not None and self.high_freq_image is not None and
            self.low_freq_image.shape != self.high_freq_image.shape):
            QMessageBox.warning(
                self, self.tr("Dimension Mismatch"),
                self.tr("Loaded image dimensions do not match the other component.\n"
                "You can still view/edit, but Combine requires matching sizes.")
            )

        self._update_previews()

    def _load_source_from_view(self):
        """Load source image from an open view/document."""
        doc = self._select_document_via_dropdown("Source")
        if not doc:
            return
        self._load_source_from_doc(doc)

    def _load_source_from_doc(self, doc):
        """Make an open document the source image and split it: the Load
        Source Image choice, or a view dropped on that button or the name."""
        arr = self._image_from_doc(doc)
        if arr is None:
            return

        # Store reference to source document for later use
        self._source_doc = doc

        # Set as the main image and run separation
        self.image = arr.astype(np.float32, copy=False)
        md = getattr(doc, "metadata", {}) or {}
        self.filename = md.get("file_path", None)
        self.original_header = md.get("original_header", None)
        self.is_mono = bool(md.get("is_mono", False))

        # Update label with document name
        doc_name = getattr(doc, "name", None) or (
            os.path.basename(self.filename) if self.filename else self.tr("(from view)"))
        self.fileLabel.setText(doc_name)

        # Clear outputs and invalidate all caches
        self.low_freq_image = None
        self.high_freq_image = None
        self._lf_dirty = True
        self._hf_dirty = True
        self._lf_pixmap_cache = None
        self._hf_pixmap_cache = None
        self._lf_scaled_cache = None
        self._hf_scaled_cache = None
        self._invalidate_combined_cache()

        # Clear history
        self._split_history.clear()
        self.btn_undo_split.setEnabled(False)
        self._hf_history.clear()
        self.btn_undo_hf.setEnabled(False)

        # Run initial separation
        self._apply_separation()

    def _ref_shape(self):
        """
        Returns a reference shape to coerce incoming HF/LF to:
        - Prefer the main image's shape
        - Else prefer whichever of LF/HF exists
        - Else None (no constraint yet)
        """
        if isinstance(self.image, np.ndarray):
            return self.image.shape
        if isinstance(self.low_freq_image, np.ndarray):
            return self.low_freq_image.shape
        if isinstance(self.high_freq_image, np.ndarray):
            return self.high_freq_image.shape
        return None

    def _coerce_to_ref(self, arr: np.ndarray, ref_shape: tuple[int, ...] | None) -> np.ndarray:
        """
        Try to coerce 'arr' to match ref_shape where possible:
        - If ref is HxW and arr is HxW x3 → convert to mono (mean)
        - If ref is HxW x3 and arr is HxW → tile to 3 channels
        - H/W must match; no resize is performed (we error if they differ)
        """
        a = np.asarray(arr, dtype=np.float32)

        if ref_shape is None:
            return a  # nothing to coerce against yet

        # spatial guard
        if a.ndim == 2:
            ah, aw = a.shape
            ch = 1
        elif a.ndim == 3 and a.shape[2] in (1, 3):
            ah, aw, ch = a.shape[0], a.shape[1], a.shape[2]
        else:
            raise ValueError("Unsupported array shape for HF/LF (expect HxW or HxWx{1,3}).")

        if len(ref_shape) == 2:
            rh, rw = ref_shape
            rch = 1
        else:
            rh, rw, rch = ref_shape

        if (ah != rh) or (aw != rw):
            raise ValueError(f"Image dimensions {ah}x{aw} do not match reference {rh}x{rw}.")

        # channel reconcile
        if rch == 1 and ch == 3:
            # convert RGB→mono (luma or average; we’ll use average)
            a = a.mean(axis=2).astype(np.float32)
        elif rch == 3 and ch == 1:
            a = np.repeat(a[..., None], 3, axis=2).astype(np.float32)

        return a

    def _load_hf_from_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, self.tr("Load High-Frequency Image"), "",
            "Images (*.tif *.tiff *.fits *.fit *.png *.xisf);;All Files (*)"
        )
        if not path:
            return
        try:
            img, _, _, _ = legacy_load_image(path)
            if img is None:
                raise RuntimeError("Could not load image.")
            ref = self._ref_shape()
            imgc = self._coerce_to_ref(img, ref)
            self.high_freq_image = imgc.astype(np.float32, copy=False)
            self._fs_ops.append(("load", "HF", f"file '{os.path.basename(path)}'"))
            self._update_previews()
            QMessageBox.information(self, self.tr("HF Loaded"), os.path.basename(path))
        except Exception as e:
            QMessageBox.critical(self, self.tr("Load HF"), self.tr("Failed to load HF:\n{0}").format(e))

    def _load_lf_from_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, self.tr("Load Low-Frequency Image"), "",
            "Images (*.tif *.tiff *.fits *.fit *.png *.xisf);;All Files (*)"
        )
        if not path:
            return
        try:
            img, _, _, _ = legacy_load_image(path)
            if img is None:
                raise RuntimeError("Could not load image.")
            ref = self._ref_shape()
            imgc = self._coerce_to_ref(img, ref)
            self.low_freq_image = imgc.astype(np.float32, copy=False)
            self._fs_ops.append(("load", "LF", f"file '{os.path.basename(path)}'"))
            self._update_previews()
            QMessageBox.information(self, self.tr("LF Loaded"), os.path.basename(path))
        except Exception as e:
            QMessageBox.critical(self, self.tr("Load LF"), self.tr("Failed to load LF:\n{0}").format(e))

    # --------------- helpers ---------------
    def _toggle_tol_enabled(self, on: bool):
        self.tol_slider.setEnabled(on)
        self.tol_label.setEnabled(on)

    def _map_slider_to_radius(self, pos: int) -> float:
        if pos <= 10:
            t = pos / 10.0
            return 0.1 + t * (1.0 - 0.1)
        elif pos <= 50:
            t = (pos - 10) / 40.0
            return 1.0 + t * (10.0 - 1.0)
        else:
            t = (pos - 50) / 50.0
            return 10.0 + t * (100.0 - 10.0)

    def _update_scale(self, v: int):
        self.sharpen_scale = v / 100.0
        self.scale_label.setText(self.tr("Sharpen Scale: {0:.2f}").format(self.sharpen_scale))

    def _update_wavelet_level(self, v: int):
        self.wavelet_level = int(v)
        self.wavelet_level_label.setText(self.tr("Wavelet Level: {0}").format(self.wavelet_level))

    def _update_wavelet_boost(self, v: int):
        self.wavelet_boost = v / 100.0
        self.wavelet_boost_label.setText(self.tr("Wavelet Boost: {0:.2f}").format(self.wavelet_boost))

    def _update_denoise(self, v: int):
        self.denoise_strength = v / 10.0
        self.denoise_label.setText(self.tr("Denoise Strength: {0:.2f}").format(self.denoise_strength))

    # --------------- image I/O hooks ---------------
    def set_image_from_doc(self, image: np.ndarray, metadata: dict | None, source_doc=None):
        """Call this from the main app when there's an active image; or adapt to your ImageManager signal."""
        if image is None:
            return
        self.image = image.astype(np.float32, copy=False)
        self._source_doc = source_doc  # Track source for later update
        md = metadata or {}
        self.filename = md.get("file_path", None)
        self.original_header = md.get("original_header", None)
        self.is_mono = bool(md.get("is_mono", False))
        doc_name = getattr(source_doc, "name", None) if source_doc else None
        self.fileLabel.setText(doc_name or (os.path.basename(self.filename) if self.filename else self.tr("(from view)")))
        # clear outputs and invalidate all caches (base + scaled)
        self.low_freq_image = None
        self.high_freq_image = None
        self._lf_dirty = True
        self._hf_dirty = True
        self._lf_pixmap_cache = None
        self._hf_pixmap_cache = None
        self._lf_scaled_cache = None
        self._hf_scaled_cache = None
        self._invalidate_combined_cache()
        # Clear history
        self._split_history.clear()
        self.btn_undo_split.setEnabled(False)
        self._hf_history.clear()
        self.btn_undo_hf.setEnabled(False)
        self._apply_separation()

    # --------------- controls handlers ---------------
    def _on_method_changed(self, text: str):
        self.method = text
        self._toggle_tol_enabled(self.method == 'Bilateral')

    def _on_radius_changed(self, v: int):
        self.radius = self._map_slider_to_radius(v)
        self.radius_label.setText(self.tr("Radius: {0:.2f}").format(self.radius))

    def _on_tol_changed(self, v: int):
        self.tolerance = int(v)
        self.tol_label.setText(self.tr("Tolerance: {0}%").format(self.tolerance))

    def _on_gpu_toggled(self, checked: bool):
        self.use_gpu = checked

    # --------------- processing ---------------
    def _apply_separation(self):
        if self.image is None:
            # No source yet: open the source picker (the same as Load Source Image);
            # picking one runs this split.
            self._load_source_from_view()
            return
        if self._cpu_median_too_large() and not self._fix_cpu_median():
            return

        # Save current state for undo (if we have existing LF/HF)
        if self.low_freq_image is not None and self.high_freq_image is not None:
            self._split_history.append((self.low_freq_image.copy(), self.high_freq_image.copy()))
            self.btn_undo_split.setEnabled(True)
            try:
                self._fs_hist.append((self._fs_split, list(self._fs_ops)))
                del self._fs_hist[:-len(self._split_history)]
            except Exception:
                pass

        self._show_spinner(True)

        # One split at a time. Pressed again while one runs: that one lands and
        # is shown, then it re-runs with the settings of the moment (it used to
        # block the GUI in wait() until the first finished).
        if thread_running(self.proc_thread):
            self._sep_pending = True
            return
        self._start_split()

    def _cpu_median_too_large(self) -> bool:
        """Median with a window the CPU path can't filter in 32-bit float."""
        if self.method != 'Median' or self.image is None:
            return False
        if _median_ksize(self.radius) <= _CPU_MEDIAN_MAX_KSIZE:
            return False
        h, w = self.image.shape[:2]
        return not (self.use_gpu and _CUDA_AVAILABLE and h * w >= _CUDA_MIN_PIXELS)

    def _fix_cpu_median(self) -> bool:
        """Offer settings the CPU Median split can run. True = changed: split now."""
        s = self.radius_slider
        pos = max((p for p in range(s.minimum(), s.maximum() + 1)
                   if _median_ksize(self._map_slider_to_radius(p)) <= _CPU_MEDIAN_MAX_KSIZE),
                  default=s.minimum())
        r_ok = self._map_slider_to_radius(pos)
        choice = ask_action(
            self, self.tr("Median Radius Too Large"),
            self.tr("On the CPU, the Median split works up to radius {0:.2f} (a 5-pixel "
                    "window). This radius is {1:.2f}.").format(r_ok, self.radius),
            [Action("radius", self.tr("Use Radius {0:.2f} and Split").format(r_ok), "recommended",
                    self.tr("Keeps the Median method, at the largest radius it can run, then splits.")),
             Action("gaussian", self.tr("Use Gaussian and Split"), "advanced",
                    self.tr("Keeps radius {0:.2f}, as the Gaussian sigma: a smooth blur that "
                            "does not protect edges.").format(self.radius))])
        if choice == "radius":
            s.setValue(pos)
        elif choice == "gaussian":
            self.method_combo.setCurrentText('Gaussian')
        return choice is not None

    def _start_split(self):
        if self.image is None:
            return
        if self._cpu_median_too_large() and not self._fix_cpu_median():
            self._show_spinner(False)
            return
        self._show_spinner(True)
        thr = FrequencySeperationThread(
            image=self.image, method=self.method, radius=self.radius, tolerance=self.tolerance,
            use_cuda=self.use_gpu
        )
        thr.split_ready.connect(self._on_split_ready)
        thr.error_signal.connect(self._on_sep_error)
        thr.finished.connect(self._on_split_finished)
        self.proc_thread = thr
        start_owned_thread(thr)   # no parent; held until done, so closing mid-split is safe

    def _on_split_ready(self, res: dict):
        if getattr(self, "_memory_released", False):
            return
        if res.get("image") is not self.image:
            return          # split of an image that is no longer loaded; its re-run follows
        self._on_sep_done(res["lf"], res["hf"], res.get("qlf"), res.get("qhf"))
        self._fs_split = res.get("params")
        self._fs_ops = []

    def _on_split_finished(self):
        if self._sep_pending and not getattr(self, "_memory_released", False):
            self._sep_pending = False
            self._start_split()

    def _on_sep_done(self, lf: np.ndarray, hf: np.ndarray, qlf: QImage | None = None,
                     qhf: QImage | None = None):
        self._show_spinner(False)
        # the worker's own new arrays: no copy
        self.low_freq_image = np.asarray(lf, dtype=np.float32)
        self.high_freq_image = np.asarray(hf, dtype=np.float32)
        # Invalidate all caches (base + scaled)
        self._lf_dirty = True
        self._hf_dirty = True
        self._combined_dirty = True
        self._lf_pixmap_cache = None
        self._hf_pixmap_cache = None
        self._lf_scaled_cache = None
        self._hf_scaled_cache = None
        self._invalidate_combined_cache()
        # base pixmaps from the worker-built preview images (same pixels as
        # _numpy_to_qpix would make here, without ~1 s on the GUI thread)
        if qlf is not None:
            self._lf_pixmap_cache = QPixmap.fromImage(qlf)
            self._lf_dirty = False
        if qhf is not None:
            self._hf_pixmap_cache = QPixmap.fromImage(qhf)
            self._hf_dirty = False
        self._update_previews()

    def _on_sep_error(self, msg: str):
        self._show_spinner(False)
        QMessageBox.critical(self, self.tr("Frequency Separation"), msg)

    def _apply_hf_enhancements(self):
        global _CUDA_DENOISE_INITIALIZED

        if self.high_freq_image is None:
            self._guide_to_split()
            return

        # history for undo
        self._hf_history.append(self.high_freq_image.copy())
        self.btn_undo_hf.setEnabled(True)

        # If CUDA denoise requested and this is the first time, run synchronously on main thread
        # to initialize CUDA NLM properly (avoids crash when running in background thread first time)
        if self.use_gpu and self.cb_denoise.isChecked() and not _CUDA_DENOISE_INITIALIZED:
            self._apply_hf_sync()
            _CUDA_DENOISE_INITIALIZED = True
            return

        # Normal async path
        self._show_spinner(True)
        if thread_running(self.hf_thread):
            self.hf_thread.quit(); self.hf_thread.wait()

        self.hf_thread = HFEnhancementThread(
            hf_image=self.high_freq_image,
            enable_scale=self.cb_scale.isChecked(),
            sharpen_scale=self.sharpen_scale,
            enable_wavelet=self.cb_wavelet.isChecked(),
            wavelet_level=self.wavelet_level,
            wavelet_boost=self.wavelet_boost,
            enable_denoise=self.cb_denoise.isChecked(),
            denoise_strength=self.denoise_strength,
            use_cuda=self.use_gpu
        )
        t = self.hf_thread
        t._fs_op = ("hf", t.enable_scale, t.sharpen_scale, t.enable_wavelet, t.wavelet_level,
                    t.wavelet_boost, t.enable_denoise, t.denoise_strength, bool(t.use_cuda))
        self.hf_thread.enhancement_done.connect(self._on_hf_done)
        self.hf_thread.error_signal.connect(self._on_hf_error)
        start_owned_thread(self.hf_thread)   # no parent; held until done

    def _apply_hf_sync(self):
        """Run HF enhancements synchronously on main thread (used for first CUDA denoise)."""
        from PyQt6.QtCore import Qt
        self.setCursor(Qt.CursorShape.WaitCursor)
        try:
            out = self.high_freq_image.copy()

            # Scale
            if self.cb_scale.isChecked():
                out *= self.sharpen_scale

            # Wavelet (CPU only)
            if self.cb_wavelet.isChecked() and pywt is not None:
                out = self._wavelet_sharpen_sync(out)

            # Denoise with CUDA
            if self.cb_denoise.isChecked() and cv2 is not None:
                out = self._denoise_sync(out)

            # Update result
            self.high_freq_image = np.ascontiguousarray(out.astype(np.float32))
            try:
                self._fs_ops.append(("hf", self.cb_scale.isChecked(), self.sharpen_scale,
                                     self.cb_wavelet.isChecked() and pywt is not None,
                                     self.wavelet_level, self.wavelet_boost,
                                     self.cb_denoise.isChecked() and cv2 is not None,
                                     self.denoise_strength, out.ndim == 3))
            except Exception:
                pass
            self._hf_dirty = True
            self._hf_pixmap_cache = None
            self._hf_scaled_cache = None
            self._invalidate_combined_cache()
            self._update_previews()
        except Exception as e:
            QMessageBox.critical(self, self.tr("HF Enhancement Error"), str(e))
        finally:
            self.unsetCursor()

    def _wavelet_sharpen_sync(self, img):
        """Synchronous wavelet sharpening (RGB per channel, mono directly, as
        HFEnhancementThread does; mono used to come back unsharpened)."""
        def _sharpen(mono):
            h, w = mono.shape[:2]
            max_level = pywt.dwt_max_level(min(h, w), 'db2')
            safe_level = min(self.wavelet_level, max_level) if max_level > 0 else self.wavelet_level
            coeffs = pywt.wavedec2(mono, wavelet='db2', level=safe_level, mode='periodization')
            new_coeffs = [coeffs[0]]
            for (cH, cV, cD) in coeffs[1:]:
                new_coeffs.append((cH * self.wavelet_boost, cV * self.wavelet_boost, cD * self.wavelet_boost))
            rec = pywt.waverec2(new_coeffs, wavelet='db2', mode='periodization')
            if rec.shape != mono.shape:
                rec = rec[:h, :w]
            return rec.astype(np.float32)

        if img.ndim == 3 and img.shape[2] == 3:
            return np.stack([_sharpen(img[..., c]) for c in range(3)], axis=-1)
        return _sharpen(img)

    def _denoise_sync(self, hf):
        """Synchronous CUDA denoise on main thread."""
        strength = self.denoise_strength

        if hf.ndim == 3 and hf.shape[2] == 3:
            bgr = hf[..., ::-1]
            tmp = np.clip(bgr + 0.5, 0, 1)
            u8 = (tmp * 255).astype(np.uint8)
            u8 = np.ascontiguousarray(u8)

            gpu_src = cv2.cuda_GpuMat()
            gpu_src.upload(u8)

            gpu_dst = cv2.cuda.fastNlMeansDenoisingColored(
                gpu_src, strength, strength, None, 21, 7
            )

            cv2.cuda.Stream.Null().waitForCompletion()
            den = gpu_dst.download()

            den = np.array(den, dtype=np.uint8, copy=True)
            f32 = den.astype(np.float32) / 255.0 - 0.5
            result = np.array(f32[..., ::-1], dtype=np.float32, copy=True)

            del gpu_dst, gpu_src
            return result
        else:
            # Grayscale - use CPU for simplicity (the worker's 16-bit path)
            return HFEnhancementThread._denoise_hf_cpu(hf, strength)

    def _on_hf_done(self, new_hf: np.ndarray):
        self._show_spinner(False)
        # Ensure the array is valid and contiguous (the worker's own new array: no copy)
        self.high_freq_image = np.ascontiguousarray(new_hf, dtype=np.float32)
        try:
            op = getattr(self.sender(), "_fs_op", None) or getattr(self.hf_thread, "_fs_op", None)
            if op is not None:
                self._fs_ops.append(op)
        except Exception:
            pass
        # Invalidate HF and combined caches (base + scaled)
        self._hf_dirty = True
        self._hf_pixmap_cache = None
        self._hf_scaled_cache = None
        self._invalidate_combined_cache()
        self._update_previews()

    def _on_hf_error(self, msg: str):
        self._show_spinner(False)
        QMessageBox.critical(self, self.tr("HF Enhancements"), msg)

    def _undo_hf(self):
        if not self._hf_history:
            return
        self.high_freq_image = self._hf_history.pop()
        self.btn_undo_hf.setEnabled(bool(self._hf_history))
        for i in range(len(self._fs_ops) - 1, -1, -1):
            if self._fs_ops[i][0] == "hf":
                del self._fs_ops[i]
                break
        self._hf_dirty = True
        self._hf_pixmap_cache = None
        self._hf_scaled_cache = None
        self._invalidate_combined_cache()
        self._update_previews()

    def _undo_split(self):
        """Restore previous LF/HF separation state."""
        if not self._split_history:
            return
        lf, hf = self._split_history.pop()
        if self._fs_hist:
            self._fs_split, self._fs_ops = self._fs_hist.pop()
        self.low_freq_image = lf
        self.high_freq_image = hf
        self.btn_undo_split.setEnabled(bool(self._split_history))
        # Invalidate caches and update previews
        self._lf_dirty = True
        self._hf_dirty = True
        self._lf_pixmap_cache = None
        self._hf_pixmap_cache = None
        self._lf_scaled_cache = None
        self._hf_scaled_cache = None
        self._invalidate_combined_cache()
        self._update_previews()

    # --------------- combined preview ---------------
    def _on_preview_combined_toggled(self, checked: bool):
        self._show_combined = checked
        if checked:
            self._invalidate_combined_cache()
        self._update_previews()

    def _reset_to_defaults(self):
        """Reset all parameters to defaults and re-run separation."""
        # not while a split / HF pass runs: its result would land on the reset layers
        if thread_running(self.proc_thread) or thread_running(self.hf_thread):
            return

        # Parameters back to the factory defaults (the controls' own handlers
        # update self.method / radius / ... and the value labels)
        restore_controls(self._factory)

        if self.image is None:
            return

        # Clear HF enhancement history
        self._hf_history.clear()
        self.btn_undo_hf.setEnabled(False)

        # Clear split history
        self._split_history.clear()
        self.btn_undo_split.setEnabled(False)

        # Uncheck preview combined
        self.cb_preview_combined.setChecked(False)

        # Re-run separation with default parameters
        self._apply_separation()

    def _invalidate_combined_cache(self):
        self._combined_cache = None
        self._combined_pixmap_cache = None
        self._combined_scaled_cache = None
        self._combined_dirty = True

    def _get_combined_image(self) -> np.ndarray | None:
        """Compute or return cached combined image."""
        if self.low_freq_image is None or self.high_freq_image is None:
            return None
        # Only recompute if cache is None (invalidated)
        if self._combined_cache is None:
            # Use np.add with out parameter to avoid intermediate allocation
            self._combined_cache = np.empty_like(self.low_freq_image)
            np.add(self.low_freq_image, self.high_freq_image, out=self._combined_cache)
            np.clip(self._combined_cache, 0.0, 1.0, out=self._combined_cache)
        return self._combined_cache

    # --------------- spinner ---------------
    def _show_spinner(self, on: bool):
        if on:
            self.spinnerLabel.show()
            if self._spinner: self._spinner.start()
        else:
            self.spinnerLabel.hide()
            if self._spinner: self._spinner.stop()

    # --------------- preview rendering ---------------
    def _numpy_to_qpix(self, arr: np.ndarray, offset: float | None = None) -> QPixmap:
        """
        Convert numpy array to QPixmap.
        Args:
            arr: Input array (float32, [0-1] or signed for HF)
            offset: added before clipping (HF is shown as hf + 0.5)
        """
        if arr is None:
            return QPixmap()
        # clip to [0, 1] and truncate to 8 bits; mono stays one channel
        # (Grayscale8 shows the same pixels the stacked RGB did)
        u8 = _float_to_u8(arr, offset)
        if u8 is None:
            return QPixmap()
        return QPixmap.fromImage(_qimage_from_u8(u8))

    def _get_base_pixmap(self, which: str) -> QPixmap | None:
        """Get or create cached base pixmap for LF, HF, or Combined."""
        if which == 'lf':
            if self.low_freq_image is None:
                return None
            if self._lf_dirty or self._lf_pixmap_cache is None:
                self._lf_pixmap_cache = self._numpy_to_qpix(self.low_freq_image)
                self._lf_dirty = False
            return self._lf_pixmap_cache

        elif which == 'hf':
            if self.high_freq_image is None:
                return None
            if self._hf_dirty or self._hf_pixmap_cache is None:
                # HF needs +0.5 offset for visualization
                self._hf_pixmap_cache = self._numpy_to_qpix(self.high_freq_image, offset=0.5)
                self._hf_dirty = False
            return self._hf_pixmap_cache

        elif which == 'combined':
            combined = self._get_combined_image()
            if combined is None:
                return None
            # Regenerate pixmap if cache is None (invalidated)
            if self._combined_pixmap_cache is None:
                self._combined_pixmap_cache = self._numpy_to_qpix(combined)
                self._combined_dirty = False
            return self._combined_pixmap_cache

        return None

    def _get_scaled_pixmap(self, which: str) -> QPixmap | None:
        """
        Get scaled pixmap with caching. Only rescales if zoom changed or cache is invalidated.
        which: 'lf', 'hf', or 'combined'
        """
        base_pm = self._get_base_pixmap(which)
        if base_pm is None:
            return None

        zoom_changed = abs(self._scaled_zoom - self.zoom_factor) > 1e-6

        if which == 'lf':
            if self._lf_scaled_cache is None or zoom_changed:
                self._lf_scaled_cache = self._do_scale(base_pm)
            return self._lf_scaled_cache
        elif which == 'hf':
            if self._hf_scaled_cache is None or zoom_changed:
                self._hf_scaled_cache = self._do_scale(base_pm)
            return self._hf_scaled_cache
        elif which == 'combined':
            if self._combined_scaled_cache is None or zoom_changed:
                self._combined_scaled_cache = self._do_scale(base_pm)
            return self._combined_scaled_cache
        return None

    def _do_scale(self, pm: QPixmap) -> QPixmap:
        """Perform the actual scaling operation."""
        if self.zoom_factor == 1.0:
            return pm
        return pm.scaled(
            pm.size() * self.zoom_factor,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )

    def _invalidate_scaled_caches(self):
        """Invalidate all scaled pixmap caches (call when zoom changes)."""
        self._lf_scaled_cache = None
        self._hf_scaled_cache = None
        self._combined_scaled_cache = None

    def _update_previews(self):
        zoom_changed = abs(self._scaled_zoom - self.zoom_factor) > 1e-6
        if zoom_changed:
            self._invalidate_scaled_caches()
            self._scaled_zoom = self.zoom_factor

        if self._show_combined:
            # Combined preview mode: hide HF panel, show combined in LF panel only
            # Always recompute combined since it's a transient preview
            self.scrollHF.hide()
            combined = self._get_combined_image()
            if combined is not None:
                pm = self._numpy_to_qpix(combined)
                scaled = self._do_scale(pm)
                self.labelLF.setPixmap(scaled)
                self.labelLF.resize(scaled.size())
            else:
                self.labelLF.setText(self.tr("Combined (no data)"))
                self.labelLF.resize(self.labelLF.sizeHint())
        else:
            # Normal mode: show both panels with LF and HF separate
            self.scrollHF.show()

            # LF
            lf_scaled = self._get_scaled_pixmap('lf')
            if lf_scaled is not None:
                self.labelLF.setPixmap(lf_scaled)
                self.labelLF.resize(lf_scaled.size())
            else:
                self.labelLF.setText(self.tr("Low Frequency"))
                self.labelLF.resize(self.labelLF.sizeHint())

            # HF
            hf_scaled = self._get_scaled_pixmap('hf')
            if hf_scaled is not None:
                self.labelHF.setPixmap(hf_scaled)
                self.labelHF.resize(hf_scaled.size())
            else:
                self.labelHF.setText(self.tr("High Frequency"))
                self.labelHF.resize(self.labelHF.sizeHint())

        # center if smaller than viewport
        QTimer.singleShot(0, self._center_if_fit)

    def _center_if_fit(self):
        for sc, lbl in ((self.scrollHF, self.labelHF), (self.scrollLF, self.labelLF)):
            if lbl.width() <= sc.viewport().width():
                sc.horizontalScrollBar().setValue((sc.horizontalScrollBar().maximum() + sc.horizontalScrollBar().minimum()) // 2)
            if lbl.height() <= sc.viewport().height():
                sc.verticalScrollBar().setValue((sc.verticalScrollBar().maximum() + sc.verticalScrollBar().minimum()) // 2)

    # --------------- zoom/pan (dual scrollareas) ---------------
    def _zoom_at_pair(self, factor: float, anchor_hf_vp: QPoint | None = None, anchor_lf_vp: QPoint | None = None):
        if self.low_freq_image is None and self.high_freq_image is None:
            return

        old = self.zoom_factor
        new = zoom_step(old, factor, 1e-6, 8.0)
        ratio = new / max(1e-6, old)

        def _center(sc):
            vp = sc.viewport()
            return QPoint(vp.width() // 2, vp.height() // 2)

        if anchor_hf_vp is None: anchor_hf_vp = _center(self.scrollHF)
        if anchor_lf_vp is None: anchor_lf_vp = _center(self.scrollLF)

        HFh, HFv = self.scrollHF.horizontalScrollBar(), self.scrollHF.verticalScrollBar()
        LFh, LFv = self.scrollLF.horizontalScrollBar(), self.scrollLF.verticalScrollBar()
        hf_cx = HFh.value() + anchor_hf_vp.x()
        hf_cy = HFv.value() + anchor_hf_vp.y()
        lf_cx = LFh.value() + anchor_lf_vp.x()
        lf_cy = LFv.value() + anchor_lf_vp.y()

        self.zoom_factor = new
        self._update_previews()  # updates label sizes & scrollbar ranges

        def _restore(sc_area, anchor, cx, cy, lbl):
            hbar, vbar = sc_area.horizontalScrollBar(), sc_area.verticalScrollBar()
            vp = sc_area.viewport()
            if lbl.width() <= vp.width():
                hbar.setValue((hbar.maximum() + hbar.minimum()) // 2)
            else:
                hbar.setValue(int(cx * ratio - anchor.x()))
            if lbl.height() <= vp.height():
                vbar.setValue((vbar.maximum() + vbar.minimum()) // 2)
            else:
                vbar.setValue(int(cy * ratio - anchor.y()))

        _restore(self.scrollHF, anchor_hf_vp, hf_cx, hf_cy, self.labelHF)
        _restore(self.scrollLF, anchor_lf_vp, lf_cx, lf_cy, self.labelLF)


    def _fit_to_preview(self):
        # Fit width to the *smaller* of the two viewports; use LF size if available, else HF
        if self.image is None:
            return
        base_h, base_w = (self.low_freq_image.shape[:2]
                          if self.low_freq_image is not None else
                          (self.high_freq_image.shape[:2] if self.high_freq_image is not None else (None, None)))
        if base_w is None:
            return
        vpw = min(self.scrollHF.viewport().width(), self.scrollLF.viewport().width())
        vph = min(self.scrollHF.viewport().height(),
                  self.scrollLF.viewport().height())
        self.zoom_factor = max(
            1e-6, min(vpw / float(base_w), vph / float(base_h)))
        self._update_previews()

    # --------------- pushing to new views ---------------
    def _push_array(self, arr: np.ndarray | None, title: str):
        if arr is None:
            self._guide_to_split()
            return
        mw = self._find_main_window()
        dm = getattr(mw, "docman", None) or self.doc_manager
        if not dm:
            QMessageBox.critical(self, "UI", self.tr("DocManager not available."))
            return
        try:
            if hasattr(dm, "open_array"):
                doc = dm.open_array(arr, metadata={"is_mono": (arr.ndim == 2)}, title=title)
            elif hasattr(dm, "create_document"):
                doc = dm.create_document(image=arr, metadata={"is_mono": (arr.ndim == 2)}, name=title)
            else:
                raise RuntimeError("DocManager lacks open_array/create_document")
            if hasattr(mw, "_spawn_subwindow_for"):
                mw._spawn_subwindow_for(doc)
            else:
                from setiastro.saspro.subwindow import ImageSubWindow
                sw = ImageSubWindow(doc, parent=mw); sw.setWindowTitle(title); sw.show()
        except Exception as e:
            QMessageBox.critical(self, self.tr("Push"), self.tr("Failed to open new view:\n{0}").format(e))

    def _guide_to_split(self):
        """The LF/HF layers are needed: point at the step that makes them."""
        if self.image is None:
            point_at(self.btn_load_source, self.tr(
                "Click Load Source Image and pick the image to split into LF and HF."))
        else:
            point_at(self.btn_apply_split, self.tr(
                "Click Apply - Split HF & LF first to make the LF and HF layers."))

    def _push_to_active(self, img: np.ndarray, step_name: str, extra_md: dict | None = None):
        dm = self.doc_manager
        if dm is None:
            # try to discover from main window just in case
            mw = self.parent() or self.window()
            dm = getattr(mw, "docman", None)
        if dm is None:
            QMessageBox.critical(self, self.tr("Error"), self.tr("DocManager not available; cannot apply to active view."))
            return

        # build metadata (keep what we know so history/exports are consistent)
        md = dict(extra_md or {})
        md.setdefault("original_header", getattr(self, "original_header", None))
        md.setdefault("is_mono", (img.ndim == 2) or (img.ndim == 3 and img.shape[2] == 1))
        md.setdefault("bit_depth", "32-bit floating point")  # HF/LF math is float32 in this tool

        # try a few common method names so this works with your DocManager
        try:
            if hasattr(dm, "update_active_document"):
                dm.update_active_document(updated_image=img, metadata=md, step_name=step_name)
            elif hasattr(dm, "update_image"):
                dm.update_image(updated_image=img, metadata=md, step_name=step_name)
            elif hasattr(dm, "set_image"):
                # older API; many builds accept step_name here too
                dm.set_image(img, md, step_name=step_name)
            elif hasattr(dm, "apply_edit_to_active"):
                dm.apply_edit_to_active(img, step_name=step_name, metadata=md)
            else:
                raise RuntimeError("DocManager has no known update method")
        except Exception as e:
            QMessageBox.critical(self, self.tr("Apply Failed"), self.tr("Could not apply result to the active view:\n{0}").format(e))
            return


    def _hf_display_for_push(self) -> np.ndarray | None:
        # push the true HF (signed), but clamp for safety into viewable range around 0
        if self.high_freq_image is None:
            return None
        # keep signed HF; app stack supports float32 arrays
        return self.high_freq_image.astype(np.float32, copy=False)

    def _get_combined_result(self) -> tuple[np.ndarray, dict] | None:
        """Compute combined image and build metadata. Returns (blended_image, metadata) or None."""
        if self.low_freq_image is None or self.high_freq_image is None:
            self._guide_to_split()
            return None

        combined = np.clip(self.low_freq_image + self.high_freq_image, 0.0, 1.0).astype(np.float32)

        # Blend with active mask (if any)
        blended, mid, mname, masked = self._blend_with_active_mask(combined)

        # Build metadata
        md = {
            "bit_depth": "32-bit floating point",
            "is_mono": (blended.ndim == 2) or (blended.ndim == 3 and blended.shape[2] == 1),
            "original_header": getattr(self, "original_header", None),
        }
        if masked:
            md.update({
                "masked": True,
                "mask_id": mid,
                "mask_name": mname,
                "mask_blend": "m*out + (1-m)*src",
            })
        return blended, md

    def _fs_detail(self, md: dict, target: str = ""):
        """Process console on Combine: the split, the HF passes since, the merge."""
        try:
            from setiastro.saspro.process_console import detail
            lines = []
            if self._fs_split:
                lines += _describe_split(*self._fs_split)
            else:
                lines.append("LF / HF: not from a split in this session (loaded)")
            shape = np.shape(self.high_freq_image)
            ops = list(self._fs_ops)
            n_hf = sum(1 for o in ops if o[0] == "hf")
            if ops:
                shown = ops[-6:]
                if len(ops) > len(shown):
                    lines.append(f"… {len(ops) - len(shown)} earlier step(s) not listed")
                k = n_hf - sum(1 for o in shown if o[0] == "hf")
                for o in shown:
                    if o[0] == "hf":
                        k += 1
                        lines.append(f"HF pass {k}: {_describe_hf_op(o, shape)}")
                    else:
                        lines.append(f"{o[1]} replaced by {o[2]}")
            else:
                lines.append("HF unchanged since the split (no HF Enhancements applied)")
            merge = "out = clip(LF + HF, 0, 1)"
            if md.get("masked"):
                merge += f"   masked by '{md.get('mask_name')}': out = m·out + (1 − m)·image"
            lines.append(merge + (f"   → {target}" if target else ""))
            detail(*lines)
        except Exception:
            pass

    def _combine_and_update_source(self):
        """Combine LF+HF and apply back to the source document."""
        result = self._get_combined_result()
        if result is None:
            return
        blended, md = result
        step_name = "Frequency Separation (Combine HF+LF)"
        self._fs_detail(md)

        # Apply to the source document we loaded from
        if self._source_doc is not None:
            try:
                if hasattr(self._source_doc, 'apply_edit'):
                    self._source_doc.apply_edit(blended, metadata=md, step_name=step_name)
                elif hasattr(self._source_doc, 'set_image'):
                    self._source_doc.set_image(blended, md)
                else:
                    raise RuntimeError("Source document has no known update method")
                return
            except Exception as e:
                QMessageBox.critical(self, self.tr("Apply Failed"), self.tr("Could not apply to source document:\n{0}").format(e))
                return

        # Fallback: try the injected doc
        if isinstance(self.doc, ImageDocument):
            try:
                self.doc.apply_edit(blended, metadata=md, step_name=step_name)
            except Exception as e:
                QMessageBox.critical(self, self.tr("Apply Failed"), self.tr("Could not apply to document:\n{0}").format(e))
            return

        # Last fallback: push to active via DocManager
        self._push_to_active(blended, step_name, extra_md=md)

    def _combine_and_push_new(self):
        """Combine LF+HF and push to a new view."""
        result = self._get_combined_result()
        if result is None:
            return
        blended, md = result
        self._fs_detail(md, "new view 'Combined'")
        self._push_array(blended, "Combined")

    # --------------- event filter (wheel + drag pan + sync) ---------------
    def eventFilter(self, obj, ev):
        # -------- Mouse Wheel Zoom --------
        if ev.type() == QEvent.Type.Wheel:
            targets = {self.scrollHF.viewport(), self.labelHF,
                    self.scrollLF.viewport(), self.labelLF}
            if obj in targets:
                try:
                    dy = ev.pixelDelta().y()
                    if dy == 0:
                        dy = ev.angleDelta().y()
                    if dy == 0:
                        return False
                    factor = 1.25 if dy > 0 else 0.8

                    # Anchor positions (robust mapping child→viewport)
                    if obj is self.labelHF:
                        anchor_hf = self.labelHF.mapTo(
                            self.scrollHF.viewport(), ev.position().toPoint()
                        )
                        anchor_lf = QPoint(
                            self.scrollLF.viewport().width() // 2,
                            self.scrollLF.viewport().height() // 2
                        )
                    elif obj is self.scrollHF.viewport():
                        anchor_hf = ev.position().toPoint()
                        anchor_lf = QPoint(
                            self.scrollLF.viewport().width() // 2,
                            self.scrollLF.viewport().height() // 2
                        )
                    elif obj is self.labelLF:
                        anchor_lf = self.labelLF.mapTo(
                            self.scrollLF.viewport(), ev.position().toPoint()
                        )
                        anchor_hf = QPoint(
                            self.scrollHF.viewport().width() // 2,
                            self.scrollHF.viewport().height() // 2
                        )
                    else:  # obj is self.scrollLF.viewport()
                        anchor_lf = ev.position().toPoint()
                        anchor_hf = QPoint(
                            self.scrollHF.viewport().width() // 2,
                            self.scrollHF.viewport().height() // 2
                        )

                    self._zoom_at_pair(factor, anchor_hf, anchor_lf)
                except Exception:
                    # If anything goes weird (trackpad/gesture edge cases), center-zoom safely
                    self._zoom_at_pair(1.25 if (ev.angleDelta().y() if hasattr(ev, "angleDelta") else 1) > 0 else 0.8)
                ev.accept()
                return True

        # -------- Drag-pan inside each viewport (sync the other) --------
        if obj in (self.scrollHF.viewport(), self.scrollLF.viewport()):
            if ev.type() == QEvent.Type.MouseButtonPress and ev.button() == Qt.MouseButton.LeftButton:
                self._dragging = True
                self._last_pos = ev.position().toPoint()
                obj.setCursor(QCursor(Qt.CursorShape.ClosedHandCursor))
                return True
            if ev.type() == QEvent.Type.MouseMove and self._dragging:
                cur = ev.position().toPoint()
                delta = cur - (self._last_pos or cur)
                self._last_pos = cur
                if obj is self.scrollHF.viewport():
                    self._move_scrolls(self.scrollHF, self.scrollLF, delta)
                else:
                    self._move_scrolls(self.scrollLF, self.scrollHF, delta)
                return True
            if ev.type() == QEvent.Type.MouseButtonRelease and ev.button() == Qt.MouseButton.LeftButton:
                self._dragging = False
                self._last_pos = None
                obj.setCursor(QCursor(Qt.CursorShape.ArrowCursor))
                return True

        return super().eventFilter(obj, ev)


    def _move_scrolls(self, src_sc: QScrollArea, dst_sc: QScrollArea, delta):
        self._sync_guard = True
        try:
            sh, sv = src_sc.horizontalScrollBar(), src_sc.verticalScrollBar()
            dh, dv = dst_sc.horizontalScrollBar(), dst_sc.verticalScrollBar()
            sh.setValue(sh.value() - delta.x()); sv.setValue(sv.value() - delta.y())
            dh.setValue(sh.value()); dv.setValue(sv.value())
        finally:
            self._sync_guard = False

    # --------------- utilities ---------------
    def _find_main_window(self):
        w = self
        from PyQt6.QtWidgets import QMainWindow, QApplication
        while w is not None and not isinstance(w, QMainWindow):
            w = w.parentWidget()
        if w: return w
        for tlw in QApplication.topLevelWidgets():
            if isinstance(tlw, QMainWindow):
                return tlw
        return None


    # ---- MASK HELPERS -------------------------------------------------
    def _doc_for_mask(self):
        """Prefer the dialog-injected doc; else the active MDI doc."""
        return self.doc or self._get_active_document()

    def _active_mask_array(self):
        """
        Return (mask_float01, mask_id, mask_name) or (None, None, None).
        """
        doc = self._doc_for_mask()
        if not doc:
            return None, None, None
        mid = getattr(doc, "active_mask_id", None)
        if not mid:
            return None, None, None
        layer = (getattr(doc, "masks", {}) or {}).get(mid)
        if layer is None:
            return None, None, None

        import numpy as np
        m = np.asarray(getattr(layer, "data", None))
        if m is None or m.size == 0:
            return None, None, None

        # Test the SOURCE dtype (after the float cast the integer branch could
        # never fire), and rescale a copy: astype(copy=False) handed back the
        # document's own float32 mask, which `m /= mx` then divided in place.
        if m.dtype.kind in "ui":
            m = m.astype(np.float32) / float(np.iinfo(m.dtype).max)
        else:
            m = m.astype(np.float32)
            mx = float(m.max()) if m.size else 1.0
            if mx > 1.0:
                m /= mx
        return np.clip(m, 0.0, 1.0), mid, getattr(layer, "name", "Mask")

    def _resample_mask_if_needed(self, mask: np.ndarray, out_hw: tuple[int,int]) -> np.ndarray:
        """Nearest-neighbor resize via integer indexing."""
        import numpy as np
        mh, mw = mask.shape[:2]
        th, tw = out_hw
        if (mh, mw) == (th, tw):
            return mask
        yi = np.linspace(0, mh - 1, th).astype(np.int32)
        xi = np.linspace(0, mw - 1, tw).astype(np.int32)
        return mask[yi][:, xi]

    def _prepare_src_like(self, src, ref):
        """
        Convert document source image to float32 [0..1] and reconcile channels to match ref.
        """
        import numpy as np
        s = np.asarray(src)
        if s.dtype.kind in "ui":
            # assume 16-bit if >=2 bytes, else 8-bit
            scale = float(65535.0 if s.dtype.itemsize >= 2 else 255.0)
            s = s.astype(np.float32) / scale
        elif np.issubdtype(s.dtype, np.floating):
            s = s.astype(np.float32, copy=False)
            mx = float(s.max()) if s.size else 1.0
            if mx > 5.0:
                s = s / mx

        # channel reconcile
        if s.ndim == 2 and ref.ndim == 3:
            s = np.stack([s]*3, axis=-1)
        elif s.ndim == 3 and s.shape[2] == 1 and ref.ndim == 3 and ref.shape[2] == 3:
            s = np.repeat(s, 3, axis=2)
        elif s.ndim == 3 and ref.ndim == 2:
            s = s[..., 0]

        return s.astype(np.float32, copy=False)

    def _blend_with_active_mask(self, processed: np.ndarray):
        """
        Blend processed result with the *current* document image using active mask.
        Returns (blended, mask_id, mask_name, masked_bool).
        If no mask, returns (processed, None, None, False).
        """
        mask, mid, mname = self._active_mask_array()
        if mask is None:
            return processed, None, None, False

        import numpy as np
        out = np.asarray(processed, dtype=np.float32)   # no copy= kwarg: numpy 1.x

        doc = self._doc_for_mask()
        src = getattr(doc, "image", None)
        if src is None:
            return processed, mid, mname, True

        srcf = self._prepare_src_like(src, out)
        m = self._resample_mask_if_needed(mask, out.shape[:2])
        if out.ndim == 3:
            m = m[..., None]

        blended = (m * out + (1.0 - m) * srcf).astype(np.float32, copy=False)
        return blended, mid, mname, True
    # ---- /MASK HELPERS ------------------------------------------------

    def closeEvent(self, e):
        try:
            self._release_memory()
        except Exception:
            pass
        super().closeEvent(e)

    def _release_memory(self):
        """Drop LF/HF/history buffers and pixmap caches on close."""
        if getattr(self, "_memory_released", False):
            return
        self._memory_released = True

        self.image = None
        self.low_freq_image = None
        self.high_freq_image = None
        self.doc = None
        self.doc_manager = None
        try:
            self._hf_history.clear()
        except Exception:
            self._hf_history = []
        try:
            self._split_history.clear()
        except Exception:
            self._split_history = []

        self._combined_cache = None
        self._lf_pixmap_cache = None
        self._hf_pixmap_cache = None
        self._combined_pixmap_cache = None
        self._lf_scaled_cache = None
        self._hf_scaled_cache = None
        self._combined_scaled_cache = None

        for attr in ("labelHF", "labelLF"):
            try:
                getattr(self, attr).clear()
            except Exception:
                pass

        try:
            from setiastro.saspro.free_torch_memory import trim_process_memory
            trim_process_memory()
        except Exception:
            pass


from PyQt6.QtWidgets import QDialog, QDialogButtonBox, QFormLayout, QComboBox

class SelectViewDialog(QDialog):
    def __init__(self, parent, items: list[tuple[str, object]],
                 which: str | None = None, title: str | None = None):
        super().__init__(parent)
        # Use a nice default title if none provided
        if title is None:
            title = self.tr("Select View for {0}").format(which.upper()) if which else self.tr("Select View")
        self.setWindowTitle(title)

        self._items = items
        self.combo = QComboBox(self)
        for name, _doc in items:
            self.combo.addItem(name)

        form = QFormLayout(self)
        if which:
            form.addRow(QLabel(self.tr("Load into: {0}").format(which.upper())))
        form.addRow(self.tr("View:"), self.combo)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok |
                                QDialogButtonBox.StandardButton.Cancel, parent=self)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        form.addRow(btns)

    def selected_doc(self):
        idx = self.combo.currentIndex()
        return self._items[idx][1] if 0 <= idx < len(self._items) else None