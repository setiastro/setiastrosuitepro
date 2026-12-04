from __future__ import annotations
import os
import glob
from pathlib import Path

from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QLabel, QLineEdit, QPushButton, QComboBox, QCheckBox,
    QFileDialog, QHBoxLayout, QProgressBar, QMessageBox
)

from setiastro.saspro.legacy.image_manager import load_image as legacy_load_image, save_image as legacy_save_image
from setiastro.saspro.widgets.factory_reset import (
    make_reset_button, snapshot_controls, restore_controls)
from setiastro.saspro.widgets.guide_hint import point_at
from setiastro.saspro.widgets.action_prompt import Action, ask_action


# --- helpers ---------------------------------------------------------------

_ALL_INPUT_PATTERNS = [
    # science formats
    "*.fit", "*.fits", "*.fts", "*.fz", "*.xisf",
    # tiff/png/jpeg
    "*.tif", "*.tiff", "*.png", "*.jpg", "*.jpeg",
    # common RAWs
    "*.cr2", "*.nef", "*.arw", "*.dng", "*.orf", "*.rw2", "*.pef",
]

# Allowed bit-depths per output format (labels match your legacy.save_image)
_ALLOWED_DEPTHS = {
    "png":  {"8-bit"},
    "jpg":  {"8-bit"},
    "jpeg": {"8-bit"},
    "fits": {"32-bit floating point"},
    "fit":  {"32-bit floating point"},
    "tiff": {"8-bit", "16-bit", "32-bit unsigned", "32-bit floating point"},
    "tif":  {"8-bit", "16-bit", "32-bit unsigned", "32-bit floating point"},
    "xisf": {"16-bit", "32-bit unsigned", "32-bit floating point"},
}

from setiastro.saspro.file_utils import _normalize_ext

def _format_token_for_save(ext: str) -> str:
    """
    Map UI extension to save_image's `original_format` token.
    """
    e = _normalize_ext(ext)
    if e == "tif":  return "tiff"
    if e == "jpg":  return "jpg"
    if e == "png":  return "png"
    if e in ("fit", "fits"): return e
    if e == "xisf": return "xisf"
    # default to fits if somehow unknown
    return "fits"


# --- worker ----------------------------------------------------------------

class _BatchWorker(QThread):
    progress = pyqtSignal(int, str)   # (percent, message)
    # Not "finished": that name would shadow QThread.finished (which fires only
    # after run() returns), and this one is emitted from inside run().
    succeeded = pyqtSignal()
    failed = pyqtSignal(str)

    def __init__(self, in_dir: str, out_dir: str, out_ext: str,
                 recurse: bool, skip_existing: bool, bit_depth_choice: str):
        super().__init__()
        self.in_dir = in_dir
        self.out_dir = out_dir
        self.out_ext = out_ext  # like ".fits"
        self.recurse = recurse
        self.skip_existing = skip_existing
        self.bit_depth_choice = bit_depth_choice  # "Auto" or one of _ALLOWED_DEPTHS per format
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def _collect_files(self) -> list[str]:
        files = []
        pats = _ALL_INPUT_PATTERNS
        if self.recurse:
            for pat in pats:
                files.extend(glob.glob(os.path.join(self.in_dir, "**", pat), recursive=True))
        else:
            for pat in pats:
                files.extend(glob.glob(os.path.join(self.in_dir, pat)))
        # unique + sorted
        files = sorted(set(files))
        if self.recurse:
            # An output folder inside the input folder holds earlier results:
            # converting those again would nest them one level deeper each run.
            inp = os.path.normcase(os.path.abspath(self.in_dir))
            out = os.path.normcase(os.path.abspath(self.out_dir))
            if out != inp and out.startswith(inp.rstrip(os.sep) + os.sep):
                files = [f for f in files
                         if not os.path.normcase(os.path.abspath(f)).startswith(out + os.sep)]
        return files

    def run(self):
        try:
            files = self._collect_files()
            n = len(files)
            if not n:
                self.failed.emit(self.tr(
                    "No images to convert were found in the input folder (FITS, XISF, TIFF, "
                    "PNG, JPG or camera raw). If they are in subfolders, tick Recurse subfolders."))
                return

            Path(self.out_dir).mkdir(parents=True, exist_ok=True)
            out_token = _format_token_for_save(self.out_ext)
            allowed = _ALLOWED_DEPTHS.get(_normalize_ext(self.out_ext), set())

            for i, src in enumerate(files, start=1):
                if self._cancel:
                    break

                base = Path(src).stem
                out_dir = self.out_dir
                if self.recurse:
                    # mirror the input's subfolders, so files of one name in
                    # different subfolders don't overwrite each other
                    rel = os.path.relpath(os.path.dirname(src), self.in_dir)
                    if rel != os.curdir:
                        out_dir = os.path.join(self.out_dir, rel)
                dst = os.path.join(out_dir, f"{base}{self.out_ext}")

                if self.skip_existing and os.path.exists(dst):
                    self.progress.emit(int(i * 100 / n), self.tr("Skipping (exists): {0}").format(os.path.basename(dst)))
                    continue

                self.progress.emit(int((i - 1) * 100 / n), self.tr("Loading {0}").format(os.path.basename(src)))
                try:
                    # return_metadata=True so XISF sources hand their
                    # XISFProperties through to save_image. The FITS writer
                    # uses them to fill any WCS the header is missing, and
                    # the XISF writer needs them to carry properties across
                    # an XISF -> XISF conversion.
                    loaded = legacy_load_image(src, return_metadata=True)
                    img, header, src_bit_depth, is_mono = loaded[:4]
                    src_meta = loaded[4] if len(loaded) > 4 else {}
                    image_meta = (src_meta or {}).get("xisf_meta")
                except Exception as e:
                    self.progress.emit(int(i * 100 / n), self.tr("Skipping (load failed): {0}").format(os.path.basename(src)))
                    continue

                if img is None:
                    self.progress.emit(int(i * 100 / n), self.tr("Skipping (unreadable): {0}").format(os.path.basename(src)))
                    continue

                # Decide bit depth to use
                if self.bit_depth_choice == "Auto":
                    # Prefer source bit depth if valid for target, else pick a sane default from allowed
                    if src_bit_depth in allowed:
                        bit_depth = src_bit_depth
                    else:
                        # fallbacks by format
                        if out_token in ("png", "jpg"):
                            bit_depth = "8-bit"
                        elif out_token in ("tiff", "xisf"):
                            # prefer float if available, else first allowed
                            bit_depth = "32-bit floating point" if "32-bit floating point" in allowed else next(iter(allowed)) if allowed else None
                        else:  # fits/fit
                            bit_depth = "32-bit floating point"
                else:
                    bit_depth = self.bit_depth_choice
                    if allowed and bit_depth not in allowed:
                        # shouldn't happen because UI filters, but guard anyway
                        bit_depth = next(iter(allowed))

                # Write
                self.progress.emit(int((i - 1) * 100 / n), self.tr("Saving {0}").format(os.path.basename(dst)))
                try:
                    os.makedirs(out_dir, exist_ok=True)
                    legacy_save_image(
                        img_array=img,
                        filename=dst,
                        original_format=out_token,
                        bit_depth=bit_depth,
                        original_header=header,  # preserves FITS keywords when saving to FITS
                        is_mono=is_mono,
                        image_meta=image_meta,
                        file_meta=None,
                    )
                except Exception as e:
                    self.progress.emit(int(i * 100 / n), self.tr("ERROR: {0} → {1}").format(os.path.basename(base), e))
                    continue

                self.progress.emit(int(i * 100 / n), self.tr("Saved {0}").format(os.path.basename(dst)))

            self.succeeded.emit()
        except Exception as e:
            self.failed.emit(str(e))


# --- dialog ----------------------------------------------------------------

class BatchConvertDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Batch Convert"))
        self.setWindowFlag(Qt.WindowType.Window, True)
        import platform
        if platform.system() == "Darwin":
            self.setWindowFlag(Qt.WindowType.Tool, True)  
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setModal(False)
        self.setMinimumWidth(560)
        self.worker: _BatchWorker | None = None

        lay = QVBoxLayout(self)

        # in dir
        self.in_edit = QLineEdit()
        in_row = self._row(self.tr("Input folder:"), self.in_edit, self._browse_in, self.tr(
            "Folder with the images to convert. Reads FITS (.fit, .fits, .fts, .fz), XISF, "
            "TIFF, PNG, JPG and camera raw (CR2, NEF, ARW, DNG, ORF, RW2, PEF)."))
        lay.addLayout(in_row)

        # out dir
        self.out_edit = QLineEdit()
        out_row = self._row(self.tr("Output folder:"), self.out_edit, self._browse_out, self.tr(
            "Folder for the converted files. Each keeps its file name with the new extension; "
            "with Recurse subfolders on, the input's subfolders are recreated inside it. "
            "Created if it does not exist."))
        lay.addLayout(out_row)

        # options row
        opt_row = QHBoxLayout()

        self.recurse_cb = QCheckBox(self.tr("Recurse subfolders"))
        self.recurse_cb.setChecked(True)
        self.recurse_cb.setToolTip(self.tr("Also convert the images in every subfolder of the "
                                           "input folder. Each goes into the matching subfolder "
                                           "of the output folder."))
        opt_row.addWidget(self.recurse_cb)

        self.skip_cb = QCheckBox(self.tr("Skip existing"))
        self.skip_cb.setChecked(True)
        self.skip_cb.setToolTip(self.tr("Leave a file alone when the output folder already has one "
                                        "with the same name and format. Untick to overwrite it."))
        opt_row.addWidget(self.skip_cb)

        opt_row.addStretch(1)
        lay.addLayout(opt_row)

        # output format + bit depth
        fmt_row = QHBoxLayout()
        self.fmt = QComboBox()
        self.fmt.addItems([".fits", ".fit", ".tif", ".tiff", ".png", ".jpg", ".jpeg", ".xisf"])
        self.fmt.currentIndexChanged.connect(self._refresh_depth_choices)

        self.depth = QComboBox()
        self.depth.addItem("Auto")  # always first
        # choices will be populated based on fmt

        fmt_tip = self.tr("File type to write. FITS, XISF and TIFF can hold 32-bit float data; "
                          "PNG and JPG are 8-bit only, for sharing.")
        depth_tip = self.tr("How pixel values are stored. Auto keeps the source's bit depth when "
                            "the format allows it, otherwise 32-bit float (8-bit for PNG and JPG). "
                            "32-bit float keeps full precision.")
        self.fmt.setToolTip(fmt_tip)
        self.depth.setToolTip(depth_tip)
        lbl_fmt = QLabel(self.tr("Output format:"))
        lbl_fmt.setToolTip(fmt_tip)
        lbl_depth = QLabel(self.tr("Bit depth:"))
        lbl_depth.setToolTip(depth_tip)
        fmt_row.addWidget(lbl_fmt)
        fmt_row.addWidget(self.fmt)
        fmt_row.addSpacing(16)
        fmt_row.addWidget(lbl_depth)
        fmt_row.addWidget(self.depth)
        fmt_row.addStretch(1)
        lay.addLayout(fmt_row)

        # status/progress
        self.status = QLabel("")
        self.bar = QProgressBar()
        self.bar.setRange(0, 100)

        # buttons
        self.start_btn = QPushButton(self.tr("Start"))
        self.start_btn.setToolTip(self.tr("Convert every supported image in the input folder "
                                          "and write the results to the output folder."))
        self.cancel_btn = QPushButton(self.tr("Cancel"))
        self.cancel_btn.setEnabled(False)
        self.reset_btn = make_reset_button(self)
        btns = QHBoxLayout()
        btns.addStretch(1)
        btns.addWidget(self.start_btn)
        btns.addWidget(self.reset_btn)
        btns.addWidget(self.cancel_btn)

        lay.addSpacing(8)
        lay.addWidget(self.status)
        lay.addWidget(self.bar)
        lay.addLayout(btns)

        self.start_btn.clicked.connect(self._start)
        self.cancel_btn.clicked.connect(self._cancel)
        self.reset_btn.clicked.connect(self._reset_to_factory)

        # initialize bit-depth choices
        self._refresh_depth_choices()
        # folders are line edits, so they are not captured
        self._factory = snapshot_controls(self)

    def _reset_to_factory(self):
        if self.worker is not None and self.worker.isRunning():
            return
        restore_controls(self._factory)

    def _row(self, label: str, line: QLineEdit, browse_fn, tip: str = ""):
        hb = QHBoxLayout()
        lbl = QLabel(label)
        if tip:
            lbl.setToolTip(tip)
            line.setToolTip(tip)
        hb.addWidget(lbl)
        hb.addWidget(line, 1)
        b = QPushButton(self.tr("Browse…"))
        b.clicked.connect(browse_fn)
        hb.addWidget(b)
        return hb

    def _browse_in(self):
        d = QFileDialog.getExistingDirectory(self, self.tr("Choose Input Folder"),self.in_edit.text().strip() or "")
        if d:
            self.in_edit.setText(d)

    def _browse_out(self):
        d = QFileDialog.getExistingDirectory(self, self.tr("Choose Output Folder"),self.out_edit.text().strip() or "")
        if d:
            self.out_edit.setText(d)

    def _refresh_depth_choices(self):
        self.depth.blockSignals(True)
        cur_fmt = self.fmt.currentText().lstrip(".").lower()
        self.depth.clear()
        self.depth.addItem("Auto")
        # Map .tif/.tiff etc.
        key = _normalize_ext(cur_fmt)
        allowed = _ALLOWED_DEPTHS.get(key if key != "tif" else "tiff", set())
        for d in sorted(allowed):
            self.depth.addItem(d)
        # pick a sensible default
        self.depth.setCurrentIndex(0)
        self.depth.blockSignals(False)

    def _start(self):
        in_dir = self.in_edit.text().strip()
        out_dir = self.out_edit.text().strip()
        if not in_dir:
            point_at(self.in_edit, self.tr("Choose the folder with your images first: click "
                                           "Browse… beside it, or paste a folder path here."))
            return
        if not out_dir:
            point_at(self.out_edit, self.tr("Choose where the converted files go: click "
                                            "Browse… beside it, or paste a folder path here."))
            return

        if (os.path.abspath(in_dir) == os.path.abspath(out_dir)
                and not self.skip_cb.isChecked()):
            # you *can* convert in place, but a converted file can replace one
            # already there (with Skip existing on, nothing is replaced)
            choice = ask_action(
                self, self.tr("In-place Notice"),
                self.tr("Input and output folders are the same, and Skip existing is off, so "
                        "a converted file replaces any file there with the same name and "
                        "extension (the source itself when the format doesn't change)."),
                [Action("skip", self.tr("Skip Existing Files"), "recommended",
                        self.tr("Ticks Skip existing and converts: files already in the "
                                "folder are left as they are.")),
                 Action("folder", self.tr("Choose Another Output Folder…"), "neutral",
                        self.tr("Picks a different folder for the converted files, then "
                                "converts.")),
                 Action("overwrite", self.tr("Overwrite Existing Files"), "risky",
                        self.tr("Converts and replaces files of the same name."))])
            if choice == "skip":
                self.skip_cb.setChecked(True)
            elif choice == "folder":
                before = os.path.abspath(out_dir)
                self._browse_out()
                if os.path.abspath(self.out_edit.text().strip() or out_dir) != before:
                    self._start()
                return
            elif choice != "overwrite":
                return

        out_ext = self.fmt.currentText()
        recurse = self.recurse_cb.isChecked()
        skip_existing = self.skip_cb.isChecked()
        bit_depth_choice = self.depth.currentText()  # "Auto" or explicit

        self.worker = _BatchWorker(in_dir, out_dir, out_ext, recurse, skip_existing, bit_depth_choice)
        self.worker.progress.connect(self._on_progress)
        self.worker.succeeded.connect(self._on_finished)
        self.worker.failed.connect(self._on_failed)

        self.start_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.status.setText(self.tr("Starting…"))
        self.bar.setValue(0)
        self.worker.start()

    def _cancel(self):
        if self.worker:
            self.worker.cancel()
        self.cancel_btn.setEnabled(False)

    def _on_progress(self, pct: int, msg: str):
        self.bar.setValue(pct)
        self.status.setText(msg)

    def _on_finished(self):
        self.start_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.status.setText(self.tr("Done."))

    def _on_failed(self, err: str):
        self.start_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.status.setText(self.tr("Failed."))
        QMessageBox.critical(self, self.tr("Batch Convert"), err)
