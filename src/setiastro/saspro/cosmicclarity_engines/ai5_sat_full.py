# src/setiastro/saspro/cosmicclarity_engines/ai5_sat_full.py
# SetiAstro Suite Pro -- Cosmic Clarity 5: satellite trails, the full-size network (the released model).
#
# Copyright (c) 2026 Franklin Marek / SetiAstro
"""
AI5 satellite trails, the full-size network: the released Cosmic Clarity 5 satellite model (ai5_satellite.SAT_MODEL,
from model set 5.4.0 on; Frank 2026-12-20, "i think satellite is ready"). ai5_satellite.get_models loads it and hands
every frame over to this module. In --ai5debug the AI5 Debug menu's "AI5 Satellite checkpoint..." puts one of its
training checkpoints in the released model's place (get_models tells such a file from a finder checkpoint).
Whether a user is offered it at all: ai5_satellite.RELEASED and ai5_satellite.available().

What it does with a frame:
  1. each plane (a mono frame, or each channel of a colour picture) is read pixel phase by pixel phase (2x2), so a raw
     Bayer mosaic needs no flag: the large-scale background of each phase is taken out (block medians: vignetting and
     glows no longer hide a faint trail), then noise units, then z = asinh(units / 2)
  2. the network (FullNet, 1.7 M parameters: the finder's body at a quarter of the frame's size, a detail branch and
     three small layers at full size) answers at the frame's own size: "trail here" and the trail's own light
  3. mark(): the spots of the "trail" map that are large enough and hold a sure pixel
  3b. faint_lines(): a long straight ridge the map shows BELOW the mark threshold (a faint trail can sit at 0.1 - 0.2
     along its whole length) is taken as a mark when the image shows the ridge along it too. Never a line that passes
     through one of the frame's biggest stars (a diffraction spike, however far out), a row- or column-aligned line
     near the frame's edge (a sensor ray), or the wing left beside an already-clipped trail.
  4. complete_lines(): a marked line is carried on along itself where the map still leans to "trail" AND the image
     shows a ridge there
  5. spike_guard(): the big stars' diffraction spikes are found in the image alone (spike_stars); a mark that runs
     along one is taken back, except where a trail crosses the spike. Spikes are never trails.
  6. edge_ray_guard(): a thin row- or column-aligned mark that comes from the frame's edge and fades inward is a
     sensor ray, not a trail
  6b. glow_ray_guard(): a raw long-exposure sub carries the sensor's amp glow, a fan of light from one point on an
     edge with thin rays in it. A thin mark that runs straight in from the glow's peak on that edge is a ray; a trail
     that crosses the glow at another angle, or carries on across the frame, stays marked. A calibrated frame has no
     glow peak: nothing happens there.
  7. clip mode (what a stacker wants): the marked pixels are set to 0.0 = no data. Fill mode (clip off) subtracts the
     trail light the network reports; that mode has NOT been judged on real frames.

0.0 = no data everywhere: left out of every statistic, never answered as trail, never made by the fill.

Where it runs (chosen when the model is loaded: ai5_satellite.get_models):
  NVIDIA (CUDA)          the whole net on the card in half precision, PyTorch's own line sums: the path every result
                         was judged on.
  everything else        the "split" path, in float32: the net's front half -> the line sums on the CPU
                         (ai5_sat_beams, as the finder's) -> the body at a quarter of the frame's size -> the three
                         full-size layers in REF_TILE px tiles (they see 7 px, so the tiles change nothing and the
                         memory needed stays small). Float32 against half precision moves a few per cent of the
                         marked pixels, marginal ones; the split itself changes nothing.
      AMD / Intel, Windows   three ONNX twins (the released ai5_satellite.SAT_ONNX_FRONT / _BODY / _REF; beside
                             a debug checkpoint <name>_front.onnx, _body.onnx, _ref.onnx) on ONNX Runtime with
                             DirectML; if DirectML fails the same files run on ONNX Runtime's CPU provider.
      Apple's GPU (MPS)      checked once per session against the CPU (mps_verify) and started again on the CPU if
                             a run fails there (mps_fallback, on ai5_satellite's two public functions). NOT run on
                             a real Mac where this was written.
      the CPU                PyTorch.

Threads. The network step of every frame runs on Cosmic Clarity's one long-lived graphics-card thread
(_gpu_thread): the card's half-precision kernels are compiled per THREAD and per tile shape, about 2 s each, so a
frame handed to the net from a new thread (Blink's scan threads, a fresh worker per run) paid that again every
time and more scan threads made a scan slower. A frame's preparation (units, the asinh, quarter_stats) runs on a
few threads of its own (_pmap) and gives the same numbers bit for bit. Callers may scan several frames at once:
the net takes them in turn, the rest overlaps.

  load(model, torch, dev)           -> (net, description, device) or None when it is another kind of checkpoint
  detect_tiles(image, models, ...)  -> [(y0, x0, h, w)]: the cells of the fixed grid that hold marked trail
  remove_image(image, models, ...)  -> (image, found any[, the mask]); answers as ai5_satellite.remove_image does

numpy and OpenCV at import; torch only when a net is built or run.
"""

from __future__ import annotations

import collections
import os
import threading
import time
import warnings
import zlib

import cv2
import numpy as np

from setiastro.saspro.runtime_torch import np_to_torch, torch_to_np

R = 4                    # the body works at a quarter of the frame's size
A = 2.0                  # z = asinh(units / A)
THR = 0.35               # "trail here" above this ...
THR_SEED = 0.9           # ... in a spot that holds a pixel this sure ...
MIN_PX = 60              # ... and is at least this large
GROW = 4                 # clip mode: the mark grown by this many px where the trail's light is above 3 sigma
TILE_MP = 40.0           # frames above this many megapixels go through the network in overlapping tiles
REF_TILE = 2048          # the split path (every device but an NVIDIA card): the three full-size layers run in tiles ...
REF_OV = 32              # ... that overlap by this much; the layers see 7 px, so the tiles change nothing
FLAT = 256               # cells (full-size px) whose medians make the background taken out first; 0 = off

COMPLETE = True          # carry a marked line on along itself where the map still leans to "trail"
C_MIN_LEN = 120          # a mark is a line from this length (px) ...
C_ELONG = 6.0            # ... and this many times longer than wide
C_WIN, C_STEP = 48, 24   # the walk: windows of this length, stepped
C_P = 0.10               # a window carries the line on when the map's mean along it is above this
C_MISS = 3               # the walk stops after this many windows in a row that do not
C_IMG = 0.14             # carried-on windows must also show this ridge in the image (z units); 0 = the map only

FAINT = True             # long straight faint lines the map shows below the mark threshold, each checked in the image
F_P = 0.05               # map level (quarter size, area mean) from which a pixel may belong to a faint line
F_MINLEN = 400           # px: shortest line taken (shorter ones were rows of star tails and dragged-star streaks)
F_GAP = 40               # px: gaps bridged while looking
F_VOTES = 36             # Hough votes (quarter-size px on the line)
F_MEAN = 0.06            # the map's mean along the fitted line must reach this
F_SHARE = 0.75           # share of the line's windows in which the image shows the ridge (nebula ridges stood at 0.60 - 0.67)
F_IMG = 0.14             # ... of at least this much (z units)
F_MAXFILL = 0.02         # more candidate pixels than this share of the frame: the map is not sparse, the level is raised
F_STAR = 30.0            # a line that passes this close (px, plus half the core radius) to a big star's centre: its spike
F_EDGE_ANG = 2.0         # a line within this many degrees of a row or a column that lies wholly in the outer F_EDGE_BAND
F_EDGE_BAND = 0.25       # ... of the frame along its own direction: a sensor ray from the chip's edge
F_NODATA = 0.30          # no-data along this share of its length within 12 px: the wing beside an already-clipped trail

SPIKE_GUARD = True       # marks along a big star's diffraction spike are taken back
G_RUN = 60               # ... when they run along the spike for this many px and more

EDGE_GUARD = True        # a row- or column-aligned mark from the frame's edge that fades inward: a sensor ray
E_MIN_LEN = 80           # ... from this length (px)
E_FADE = 1.3             # ... its ridge in the third nearest the edge this many times its ridge in the far third
E_BAND = 0.20            # ... and it lies wholly in this share of the frame along one edge

GLOW_GUARD = True        # a thin mark that runs straight in from the amp glow's peak on an edge: a ray of the glow
# (every length below is a share of the frame's short side, so a binned sub behaves as the full-size one)
GL_REACH = 0.25      # the piece lies wholly within this share of the frame from the edge
GL_ANG = 6.0         # degrees from that edge's normal
GL_NEAR = 0.017      # between where the line leaves the frame and the glow's peak (96 px of 5,644)
GL_FIND = 0.053      # how far from that point the peak is looked for (300 px)
GL_SIDE = (0.106, 0.177)   # either side of the peak: where the glow must have fallen away (600 - 1,000 px)
GL_DEPTH = 0.017     # the strip along the edge the background is read in (96 px)
GL_IN = 0.115        # ... and how much further in the peak is measured again (650 px)
GL_BLOCK = 1.0 / 176 # a block along the edge (32 px)
GL_OWN = (0.0115, 4.0)   # the piece's own surroundings left out of the background: this much either side of where its
                     # line leaves (65 px), or this many times its thickness - a bright streak must not make its own peak
GL_PROM = 0.02       # the peak stands this share of the background above BOTH sides (a slope is not a peak) ...
GL_SIG = 5.0         # ... and this many times the bumps that edge's background has anyway, measured the same way,
GL_STRONG = 0.03     # or this share of the background outright (a bright dusk sky hides how far the glow stands out)
GL_FADE = 0.3        # further in, the peak has lost at least this share of its height (a glow spreads and fades; the
                     # bump vignetting makes on a raw frame is the same at any depth)
GL_MIN_LEN = 40.0
GL_GROW = 12         # px round the marks left out of the background

# the spike finder (spike_stars)
S_MAX_STARS = 10         # the biggest stars looked at
S_MIN_BLOB = 10          # ... of at least this many quarter-size px above the bright level
S_NA = 720               # angle bins (0.5 degrees)
S_R_MAX = 2600           # a spike is followed at most this far (px)
S_PEAK = 6.0             # a spike's angular peak, in sigma of the angular profile
S_PEAK_OPP = 3.0         # ... and its opposite side at least this
S_FADE = 2.5             # a spike's ridge near the star is at least this many times its ridge at its far end
S_HALF = 7               # half-width of the stretch taken back along a spike (px), plus 0.4 % of its length

# The clip masks of the frames seen lately, packed (some tens of kB a frame). Blink and the Stacking Suite SCAN a whole
# set first and take the trails out afterwards: the removal then finds its frame's mask here and the network runs
# once per frame, not twice.
_MASK_CACHE: "collections.OrderedDict" = collections.OrderedDict()
_MASK_LOCK = threading.Lock()
_MASK_MAX = 1024


def _sat():
    from setiastro.saspro.cosmicclarity_engines import ai5_satellite
    return ai5_satellite


# ----------------------------------------------------------------------------- the network
def _fullnet_class(torch):
    """FullNet: the frame goes in at its own size and two full-size maps come out, "trail here" (a logit) and the
    trail's own light (asinh noise units).
      in    the frame's pixels are averaged 4x4 in LINEAR light and re-compressed: the reduced frame the finder's body
            (ai5_satellite's TrailNet, with its line sums) works on; beside it the 16 pixels of every 4x4 cell go in
            as 16 channels through a small detail branch
      out   a small head on [the body's last features, the detail branch] gives 2 x 16 values per cell = 2 full-size
            maps (PixelShuffle), then three small 3x3 layers at full size sharpen them against the picture itself
    forward(z, g, off): z [B, 1, H, W] = asinh(units / 2), H and W multiples of 64; g = the frame's sigma over the
    sigma of its 4x4 average, off = the median of that average (quarter_stats measures both)."""
    nn = torch.nn
    F = torch.nn.functional
    TrailNet = _sat()._trailnet_class(torch)

    def _asinh(v):
        a = v.abs()
        return torch.sign(v) * torch.log(a + torch.sqrt(a * a + 1.0))

    def _sinh(v):
        return 0.5 * (torch.exp(v) - torch.exp(-v))

    class FullNet(nn.Module):
        def __init__(self, cfg=None, hc=32):
            super().__init__()
            self.body = TrailNet(cfg)
            self.cfg = self.body.cfg
            self.hc = hc
            w0 = self.cfg["widths"][0]
            self.mult = self.body.mult * R
            self.d1 = nn.Sequential(nn.Conv2d(R * R, hc, 3, padding=1), nn.GELU(),
                                    nn.Conv2d(hc, hc, 3, padding=1), nn.GELU())
            self.d2 = nn.Conv2d(hc, w0, 1)
            self.head = nn.Sequential(nn.Conv2d(w0 + hc, hc, 3, padding=1), nn.GELU(),
                                      nn.Conv2d(hc, hc, 3, padding=1), nn.GELU(), nn.Conv2d(hc, 2 * R * R, 1))
            self.ref = nn.Sequential(nn.Conv2d(3, 12, 3, padding=1), nn.GELU(), nn.Conv2d(12, 12, 3, padding=1),
                                     nn.GELU(), nn.Conv2d(12, 2, 3, padding=1))

        def forward(self, z, g=4.0, off=0.0):
            """-> [B, 2, H, W]: channel 0 the trail logit, channel 1 the trail's light (clamp at 0 for use)"""
            b = self.body
            s = self.cfg["in_scale"]
            g = torch.full((z.shape[0],), float(g), device=z.device, dtype=torch.float32)
            off = torch.full((z.shape[0],), float(off), device=z.device, dtype=torch.float32)
            z32 = z.float()
            u = (F.avg_pool2d(_sinh(z32.clamp(-9.0, 12.0)), R) - off.reshape(-1, 1, 1, 1)) * g.reshape(-1, 1, 1, 1)
            x0 = (_asinh(u) * s).to(z.dtype)
            det = self.d1(F.pixel_unshuffle(z * s, R))
            x = b.stem(x0) + self.d2(det)
            skips = []
            for i, (enc, down) in enumerate(zip(b.enc, b.down)):
                if i == 1 and b.line is not None:
                    x = x + b.line(x0).to(x.dtype)
                x = enc(x)
                skips.append(x)
                x = down(x)
            x = b.mid(x)
            for up, dec in zip(b.up, b.dec):
                x = dec(up(x) + skips.pop())
            y = F.pixel_shuffle(self.head(torch.cat([x, det], 1)), R)
            return y + self.ref(torch.cat([z * s, y[:, :1] * 0.25, y[:, 1:]], 1))

        # The same net in three parts, for every device but an NVIDIA card (the "split" path): front -> the line sums
        # (on the CPU) -> trunk -> refine. refine(z, trunk(z, line.feats(front(z)))) is forward(z). g and off may be
        # tensors of shape [B] here (the ONNX twins take them as inputs).
        def _quarter(self, z, g, off):
            if not torch.is_tensor(g):
                g = torch.full((z.shape[0],), float(g), device=z.device, dtype=torch.float32)
            if not torch.is_tensor(off):
                off = torch.full((z.shape[0],), float(off), device=z.device, dtype=torch.float32)
            u = (F.avg_pool2d(_sinh(z.float().clamp(-9.0, 12.0)), R) - off.reshape(-1, 1, 1, 1)) * g.reshape(-1, 1, 1, 1)
            return (_asinh(u) * self.cfg["in_scale"]).to(z.dtype)

        def front(self, z, g=4.0, off=0.0):
            """z -> the line evidence e [B, ce, H / 8, W / 8] (float32)"""
            return torch.tanh(self.body.line.f(self._quarter(z, g, off)).float())

        def trunk(self, z, feats, g=4.0, off=0.0):
            """z and the line features (LineFront.feats, or ai5_satellite.line_feats_cpu) -> the two maps before the
            full-size layers, [B, 2, H, W]"""
            b = self.body
            det = self.d1(F.pixel_unshuffle(z * self.cfg["in_scale"], R))
            x = b.stem(self._quarter(z, g, off)) + self.d2(det)
            skips = []
            for i, (enc, down) in enumerate(zip(b.enc, b.down)):
                if i == 1:
                    x = x + b.line.inj(4.0 * feats).to(x.dtype)
                x = enc(x)
                skips.append(x)
                x = down(x)
            x = b.mid(x)
            for up, dec in zip(b.up, b.dec):
                x = dec(up(x) + skips.pop())
            return F.pixel_shuffle(self.head(torch.cat([x, det], 1)), R)

        def refine(self, z, y):
            """the three full-size layers: (z, trunk's maps) -> forward's answer. They see 7 x 7 px."""
            return y + self.ref(torch.cat([z * self.cfg["in_scale"], y[:, :1] * 0.25, y[:, 1:]], 1))

    return FullNet


def load(model, torch, dev):
    """model: "ai5:<released model name>" (unlocked in memory through ai5_license) or the path of a training
    checkpoint of the full-size network -> (net in eval mode, description, the device it is on).
    None when it is another kind of checkpoint (the finder's: ai5_satellite.load_net takes those)."""
    released = str(model).startswith("ai5:")
    if released:
        from setiastro.saspro import ai5_license
        ck = ai5_license.load_checkpoint(str(model)[4:], torch)
    else:
        ck = torch.load(model, map_location="cpu", weights_only=False)   # a training file of one's own
    if not isinstance(ck, dict):
        return None
    ema = isinstance(ck.get("ema"), dict)
    sd = ck["ema"] if ema else ck.get("net")
    if not isinstance(sd, dict) or "d1.0.weight" not in sd or "ref.0.weight" not in sd:
        return None
    base = _sat().CFG
    cfg = dict(base)
    given = ck.get("cfg") if isinstance(ck.get("cfg"), dict) else {}
    cfg.update({k: (tuple(v) if isinstance(v, (list, tuple)) else v) for k, v in given.items() if k in base})
    if not cfg.get("line"):
        raise ValueError("this full-size checkpoint has no line front end")
    net = _fullnet_class(torch)(cfg, hc=int(sd["d1.0.weight"].shape[0]))
    net.load_state_dict(sd)
    net = net.eval()
    if released:
        tag = ck.get("ai5") if isinstance(ck.get("ai5"), dict) else {}
        step = tag.get("step")
        desc = (f"AI5 satellite {tag.get('release', '')}".strip()
                + f" ({tag.get('run', '?')}" + (f", step {step}" if step else "") + ")")
    else:
        desc = (f"{os.path.basename(os.path.dirname(model))}/{os.path.basename(model)}, "
                f"{'EMA' if ema else 'raw'}, full-size net")
    at = dev
    try:
        net.to(at)
    except Exception:
        if getattr(dev, "type", "cpu") != "mps":
            raise
        # Apple's GPU would not take the net: it stays on the CPU here, and the first run tries the move again inside
        # its fence (ai5_satellite._ready under mps_fallback), where a failure turns MPS off for the session
        at = torch.device("cpu")
        net.to(at)
    return net, desc, at


# ----------------------------------------------------------------------------- a plane in the network's units
_PP = None                # the preparation's threads
_PP_LOCK = threading.Lock()


def _pmap(fn, jobs):
    """[fn(j) for j in jobs], in order, on the preparation's threads (numpy's and OpenCV's whole-array work lets
    them run side by side). Never called from one of those threads."""
    global _PP
    if len(jobs) < 2:
        return [fn(j) for j in jobs]
    if _PP is None:
        with _PP_LOCK:
            if _PP is None:
                from concurrent.futures import ThreadPoolExecutor
                _PP = ThreadPoolExecutor(max_workers=max(2, min(16, (os.cpu_count() or 4) - 1)),
                                         thread_name_prefix="ai5satprep")
    return list(_PP.map(fn, jobs))


def _rows(n, mult=1):
    """[(first, end)]: n rows in blocks, each but the last a multiple of mult rows"""
    step = max(64, -(-n // 32))
    step += (-step) % mult
    return [(i, min(n, i + step)) for i in range(0, n, step)]


def _nanmedian2(a, axis):
    """np.nanmedian(a, axis) of a 2-D float array, the same numbers bit for bit, from one whole-array sort. numpy takes
    such a median slice by slice in Python: thousands of small calls a frame, during which no other thread's Python
    runs."""
    if a.ndim != 2 or a.size == 0:
        return np.nanmedian(a, axis=axis)
    s = np.sort(a, axis=axis)                            # NaN sorts last
    n = np.count_nonzero(~np.isnan(a), axis=axis)
    lo, hi = np.maximum((n - 1) // 2, 0), n // 2         # the middle one, or the middle two (a slice of NaN: NaN)
    if axis == 0:
        j = np.arange(a.shape[1])
        vlo, vhi = s[lo, j], s[hi, j]
    else:
        i = np.arange(a.shape[0])
        vlo, vhi = s[i, lo], s[i, hi]
    return np.where(lo == hi, vlo, (vlo + vhi) / 2)


def _stats(u, ok=None):
    s = u[::3, ::3]
    if ok is not None:
        k = ok[::3, ::3]
        s = s[k] if int(k.sum()) >= 200 else s
    s = s.ravel()
    med = float(np.median(s))
    return med, max(1.4826 * float(np.median(np.abs(s - med))), 1e-7)


def _block_medians(q, ok, cell):
    """medians of the cell x cell blocks of q over their data pixels -> (nh, nw) float32, NaN where under 5 % of a
    block is data. Blocks that are whole and all data go through one median call; the others (the plane's last row
    and column of blocks, blocks that touch no-data) one by one. The numbers are those of a NaN-median over every
    block, which this was before and which took a second a frame."""
    h, w = q.shape
    nh, nw = -(-h // cell), -(-w // cell)
    fh, fw = h // cell, w // cell
    b = np.full((nh, nw), np.nan, np.float32)
    slow = np.ones((nh, nw), bool)
    if fh and fw:
        whole = (np.ones((fh, fw), bool) if ok is None
                 else ok[:fh * cell, :fw * cell].reshape(fh, cell, fw, cell).all(axis=(1, 3)))
        if whole.any():
            inner = (q[:fh * cell, :fw * cell].reshape(fh, cell, fw, cell).transpose(0, 2, 1, 3)
                     .reshape(fh * fw, cell * cell))
            if not whole.all():
                inner = inner[whole.ravel()]
            b[:fh, :fw][whole] = np.median(inner, axis=1)
            slow[:fh, :fw] = ~whole
    ys, xs = np.nonzero(slow)
    if ys.size:
        blk = np.full((ys.size, cell, cell), np.nan, np.float32)
        for i, (by, bx) in enumerate(zip(ys.tolist(), xs.tolist())):
            y0, x0 = by * cell, bx * cell
            y1, x1 = min(h, y0 + cell), min(w, x0 + cell)
            t = q[y0:y1, x0:x1]
            blk[i, :y1 - y0, :x1 - x0] = t if ok is None else np.where(ok[y0:y1, x0:x1], t, np.nan)
        blk = blk.reshape(ys.size, cell * cell)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            v = np.nanmedian(blk, axis=1).astype(np.float32)
        v[np.isfinite(blk).mean(axis=1) < 0.05] = np.nan
        b[ys, xs] = v
    return b


def _flat(q, ok=None, cell=128):
    """one phase plane less its large-scale background: medians of cell x cell blocks (data pixels only), 3x3 median
    across blocks, cubic back up. The plane keeps its overall level. -> (plane, background)"""
    h, w = q.shape
    nh, nw = -(-h // cell), -(-w // cell)
    b = _block_medians(q, ok, cell)
    if not np.isfinite(b).any():
        return q, np.zeros_like(q)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lvl = float(np.nanmedian(b))
    b = np.where(np.isfinite(b), b, lvl).astype(np.float32)
    if min(nh, nw) >= 3:
        b = cv2.medianBlur(b, 3)
    bg = cv2.resize(b, (nw * cell, nh * cell), interpolation=cv2.INTER_CUBIC)[:h, :w]
    return (q - bg + lvl).astype(np.float32), bg


def units(p):
    """one 2-D plane -> (noise units per 2x2 phase, data mask or None, medians [2, 2], sigmas [2, 2]). The four
    phases run side by side (_pmap)."""
    p = np.ascontiguousarray(p, np.float32)
    if all(_pmap(lambda j: bool(((p[j[0]:j[1]] != 0) & np.isfinite(p[j[0]:j[1]])).all()), _rows(p.shape[0]))):
        ok = None
    else:
        ok = (p != 0) & np.isfinite(p)
        p = np.where(np.isfinite(p), p, 0.0).astype(np.float32)
    out = np.empty(p.shape, np.float32)
    M = np.empty((2, 2), np.float32)
    S = np.empty((2, 2), np.float32)

    def phase(j):
        dy, dx = j
        q = p[dy::2, dx::2]
        k = None if ok is None else ok[dy::2, dx::2]
        if FLAT > 0 and min(q.shape) >= FLAT:
            q, _bg = _flat(q, k, max(16, FLAT // 2))
        m, s = _stats(q, k)
        out[dy::2, dx::2] = (q - m) / s
        M[dy, dx] = m
        S[dy, dx] = s

    _pmap(phase, [(0, 0), (0, 1), (1, 0), (1, 1)])
    return out, ok, M, S


def quarter_stats(z, ok=None):
    """(g, off) for the network's quarter-size path: the frame's sigma over the sigma of its 4x4 average (4 for white
    noise, less when the noise is correlated; kept within 1 .. 4.5), and that average's median"""
    H4, W4 = z.shape[0] // 4, z.shape[1] // 4
    u = np.empty((H4, W4), np.float32)

    def blk(j):                                          # rows a .. b of z: a and b are multiples of 4
        a, b = j
        u[a // 4:b // 4] = (np.sinh(np.clip(z[a:b, :W4 * 4], -9.0, 12.0))
                            .reshape((b - a) // 4, 4, W4, 4).mean(axis=(1, 3)))

    _pmap(blk, _rows(H4 * 4, 4))
    sel = u[::2, ::2]
    if ok is not None:
        k = ok[:H4 * 4, :W4 * 4].reshape(H4, 4, W4, 4).all(axis=(1, 3))[::2, ::2]
        if int(k.sum()) > 200:
            sel = sel[k]
    sel = sel.ravel()
    m = float(np.median(sel))
    sg = 1.4826 * float(np.median(np.abs(sel - m)))
    return float(min(4.5, max(1.0, 0.5 / max(sg, 1e-6)))), m


def _ref_tiles(shape):
    """The tiles the three full-size layers run in on the split path -> [(y0, y1, x0, x1, and the part of the tile
    that is kept: y0, y1, x0, x1)]. Every tile of a region has the same size (one shape for DirectML to plan); the
    tiles overlap by REF_OV px or more and are cut in the middle of each overlap."""
    def starts(n):
        if n <= REF_TILE:
            return [0]
        k = -(-(n - REF_OV) // (REF_TILE - REF_OV))
        return [(i * (n - REF_TILE)) // (k - 1) for i in range(k)]

    H, W = int(shape[0]), int(shape[1])
    ys, xs = starts(H), starts(W)
    th, tw = min(H, REF_TILE), min(W, REF_TILE)
    cy = [0] + [(ys[i] + th + ys[i + 1]) // 2 for i in range(len(ys) - 1)] + [H]
    cx = [0] + [(xs[j] + tw + xs[j + 1]) // 2 for j in range(len(xs) - 1)] + [W]
    return [(y0, y0 + th, x0, x0 + tw, cy[i], cy[i + 1], cx[j], cx[j + 1])
            for i, y0 in enumerate(ys) for j, x0 in enumerate(xs)]


def _mps_check(b, x, g, off) -> None:
    """Once per session: a corner of the frame through the net's three parts on Apple's GPU and on the CPU
    (mps_verify raises when they differ, and the run is then started again on the CPU by mps_fallback)."""
    if b.get("mps_ok"):
        return
    from setiastro.saspro.cosmicclarity_engines._backend_guard import mps_verify
    torch, net = b["torch"], b["net"]

    class Part(torch.nn.Module):
        def __init__(self, n, which):
            super().__init__()
            self.n, self.which = n, which

        def forward(self, *a):
            if self.which == "front":
                return self.n.front(a[0], g, off)
            if self.which == "trunk":
                return self.n.trunk(a[0], a[1], g, off)
            return self.n.refine(a[0], a[1])

    c = x[..., :256, :256]
    mps_verify(torch, Part(net, "front"), (c,), ("satellite full", "front"))
    e = np.array(torch_to_np(net.front(c, g, off)[0].float()), np.float32)
    f = np_to_torch(_sat().line_feats_cpu(e, b["line"]), torch=torch)[None].to(c.device)
    mps_verify(torch, Part(net, "trunk"), (c, f), ("satellite full", "trunk"))
    mps_verify(torch, Part(net, "refine"), (c, net.trunk(c, f, g, off)), ("satellite full", "refine"))
    b["mps_ok"] = True


def _split_torch(b, x, g, off):
    """The split path in PyTorch (the CPU, Apple's GPU): x [1, 1, H, W] on its device -> [2, H, W] float32"""
    torch, net = b["torch"], b["net"]
    if x.device.type == "mps":
        _mps_check(b, x, g, off)
    e = net.front(x, g, off)
    if b.get("beams") == "torch":                        # no numba here (or the support switch asks for PyTorch's)
        f = net.body.line.feats(e)
    else:
        f = np_to_torch(_sat().line_feats_cpu(np.array(torch_to_np(e[0].float()), np.float32), b["line"]),
                        torch=torch)[None].to(x.device)
    del e
    y0 = net.trunk(x, f, g, off).float()
    del f
    y = torch.empty_like(y0)
    for (ya, yb, xa, xb, ka, kb, la, lb) in _ref_tiles(x.shape[-2:]):
        t = net.refine(x[..., ya:yb, xa:xb], y0[..., ya:yb, xa:xb])
        y[..., ka:kb, la:lb] = t[..., ka - ya:kb - ya, la - xa:lb - xa]
    return y[0]


def _split_ort(b, zp, g, off):
    """The split path on ONNX Runtime (DirectML, or its CPU provider): zp (H, W) float32 -> [2, H, W] float32"""
    o = b["ort"]
    x = np.ascontiguousarray(zp[None, None], np.float32)
    gg, oo = np.array([g], np.float32), np.array([off], np.float32)
    e = o["front"].run({"z": x, "g": gg, "off": oo})[0]
    f = _sat().line_feats_cpu(e[0], b["line"])
    del e
    y0 = np.asarray(o["body"].run({"z": x, "g": gg, "off": oo, "feats": f[None]})[0], np.float32)
    del f
    y = np.empty_like(y0)
    for (ya, yb, xa, xb, ka, kb, la, lb) in _ref_tiles(zp.shape):
        t = o["ref"].run({"z": np.ascontiguousarray(x[..., ya:yb, xa:xb]),
                          "y": np.ascontiguousarray(y0[..., ya:yb, xa:xb])})[0]
        y[..., ka:kb, la:lb] = t[..., ka - ya:kb - ya, la - xa:lb - xa]
    return y[0]


def _run_net_here(b, z, g, off):
    """z (H, W) float32 -> ("trail here" 0 .. 1, the trail's light) float32 (H, W). Sides padded to the network's
    multiple by reflection; frames above TILE_MP in 4096 px tiles that overlap by 256 px. On an NVIDIA card the whole
    net in half precision (the path every result was judged on); anywhere else the split path ("Where it runs")."""
    S = _sat()
    S._ready(b)                                          # Apple's GPU can be turned off during a session
    torch, net, dev, ort = b["torch"], b.get("net"), b["device"], b.get("ort")
    F = torch.nn.functional
    H, W = z.shape
    mult = int(net.mult) if net is not None else int(b.get("mult") or 16 * R)
    whole = ort is None and dev.type == "cuda" and b.get("beams", "torch") == "torch"

    def one(t):
        h, w = t.shape
        ph, pw = (-h) % mult, (-w) % mult
        if ort is not None:
            y = _split_ort(b, np.pad(t, ((0, ph), (0, pw)), mode="reflect") if (ph or pw) else t, g, off)[:, :h, :w]
            return ((0.5 * (1.0 + np.tanh(0.5 * y[0]))).astype(np.float32),      # the sigmoid, without an overflow
                    np.maximum(y[1], 0.0).astype(np.float32))
        x = np_to_torch(t, torch=torch)[None, None].to(dev)                  # DLPack: see runtime_torch
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="reflect")
        if whole:
            with torch.autocast("cuda", dtype=torch.float16):
                y = net(x, g, off)[0]
        else:
            y = _split_torch(b, x, g, off)
        y = y[:, :h, :w].float()
        return (np.array(torch_to_np(torch.sigmoid(y[0])), np.float32),
                np.array(torch_to_np(y[1].clamp(min=0)), np.float32))

    try:
        with S._NET_LOCK, torch.no_grad():
            if H * W <= TILE_MP * 1e6:
                return one(z)
            T, OV = 4096, 256
            P = np.zeros((H, W), np.float32)
            L = np.zeros((H, W), np.float32)
            for y0 in range(0, max(1, H - OV), T - OV):
                for x0 in range(0, max(1, W - OV), T - OV):
                    y1, x1 = min(H, y0 + T), min(W, x0 + T)
                    p, l = one(np.ascontiguousarray(z[y0:y1, x0:x1]))
                    cy0 = 0 if y0 == 0 else OV // 2
                    cx0 = 0 if x0 == 0 else OV // 2
                    P[y0 + cy0:y1, x0 + cx0:x1] = p[cy0:, cx0:]
                    L[y0 + cy0:y1, x0 + cx0:x1] = l[cy0:, cx0:]
            return P, L
    except Exception as e:
        if ort is not None or dev.type != "cuda":
            raise                                        # Apple's GPU: mps_fallback starts the run again on the CPU
        # the card could not run it (its memory is taken by something else, a driver error): this model stays on
        # the CPU until SASpro is restarted
        from setiastro.saspro.cosmicclarity_engines._backend_guard import safe_exception_str
        print(f"Cosmic Clarity 5 satellite: the run failed on the graphics card ({safe_exception_str(e)[:200]}). "
              f"Carrying on with the CPU.")
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        net.to("cpu")
        b["device"] = torch.device("cpu")
        b["pin_cpu"] = True
        if b["key"][3] is None:
            b["beams"] = S._cpu_beams()
        return _run_net_here(b, z, g, off)


class _OtherPath(Exception):
    """not (or no longer) the NVIDIA whole-net path"""


def _tile_on_card(b, t, g, off):
    """One tile (h, w) float32 through the whole net on an NVIDIA card, exactly as _run_net_here does it
    -> ("trail here" 0 .. 1, the trail's light), two float32 [h, w] tensors on the CPU.
    Runs on the card's thread and is all that thread is asked to do for a tile."""
    S = _sat()
    S._ready(b)
    torch, net, dev = b["torch"], b.get("net"), b["device"]
    if b.get("ort") is not None or net is None or dev.type != "cuda" or b.get("beams", "torch") != "torch":
        raise _OtherPath()
    h, w = t.shape
    mult = int(net.mult)
    ph, pw = (-h) % mult, (-w) % mult
    with S._NET_LOCK, torch.no_grad():
        x = np_to_torch(t, torch=torch)[None, None].to(dev)                  # DLPack: see runtime_torch
        if ph or pw:
            x = torch.nn.functional.pad(x, (0, pw, 0, ph), mode="reflect")
        with torch.autocast("cuda", dtype=torch.float16):
            y = net(x, g, off)[0]
        y = y[:, :h, :w].float()
        return torch.sigmoid(y[0]).cpu(), y[1].clamp(min=0).cpu()


def _run_net_tiles(b, z, g, off):
    """The NVIDIA path of _run_net_here with the same numbers, a tile at a time. The card's thread is what the frames
    of several callers wait for, and half of what it did for a frame was copying: here it is given the card's own
    work only (_tile_on_card), and this thread cuts the tiles and writes the maps into the frame's arrays.
    -> (prob, light); None when this is not that path, or when it failed (_run_net_here then: it knows what to do
    when the card cannot run the net)."""
    from setiastro.saspro.cosmicclarity_engines import _gpu_thread
    dev = b.get("device")
    if (b.get("ort") is not None or b.get("net") is None or getattr(dev, "type", None) != "cuda"
            or b.get("beams", "torch") != "torch" or b.get("pin_cpu")):
        return None
    H, W = z.shape
    try:
        if H * W <= TILE_MP * 1e6:
            p, l = _gpu_thread.run(_tile_on_card, b, z, g, off)
            return np.array(torch_to_np(p), np.float32), np.array(torch_to_np(l), np.float32)
        T, OV = 4096, 256
        P = np.zeros((H, W), np.float32)
        L = np.zeros((H, W), np.float32)
        for y0 in range(0, max(1, H - OV), T - OV):
            for x0 in range(0, max(1, W - OV), T - OV):
                y1, x1 = min(H, y0 + T), min(W, x0 + T)
                p, l = _gpu_thread.run(_tile_on_card, b, np.ascontiguousarray(z[y0:y1, x0:x1]), g, off)
                cy0 = 0 if y0 == 0 else OV // 2
                cx0 = 0 if x0 == 0 else OV // 2
                P[y0 + cy0:y1, x0 + cx0:x1] = torch_to_np(p)[cy0:, cx0:]
                L[y0 + cy0:y1, x0 + cx0:x1] = torch_to_np(l)[cy0:, cx0:]
        return P, L
    except _OtherPath:
        return None
    except Exception as e:
        from setiastro.saspro.cosmicclarity_engines._backend_guard import safe_exception_str
        print(f"Cosmic Clarity 5 satellite: a tile failed on the graphics card ({safe_exception_str(e)[:200]}). "
              f"Running the frame again in one piece.")
        return None


def _run_net(b, z, g, off):
    """The network step on Cosmic Clarity's one graphics-card thread, waited for (the module's header: Threads): on
    an NVIDIA card a tile at a time (_run_net_tiles), anywhere else _run_net_here as a whole. The
    frames of several callers are taken in turn there; an error comes back to the caller as it was raised. The
    Apple-GPU fence (mps_fallback) keeps its note "this run was given the MPS device" per thread, and the device is
    handed out over there: the note is brought back, or a failure on Apple's GPU would not start again on the CPU."""
    from setiastro.saspro.cosmicclarity_engines import _gpu_thread
    if _gpu_thread.on_gpu_thread():
        return _run_net_here(b, z, g, off)
    r = _run_net_tiles(b, z, g, off)                     # an NVIDIA card: only the card's own work on its thread
    if r is not None:
        return r
    from setiastro.saspro.cosmicclarity_engines import _backend_guard as G
    used = []

    def there():
        G._AI5_MPS_RUN.used = False
        try:
            return _run_net_here(b, z, g, off)
        finally:
            used.append(bool(getattr(G._AI5_MPS_RUN, "used", False)))

    try:
        return _gpu_thread.run(there)
    finally:
        if used and used[0]:
            G._AI5_MPS_RUN.used = True


def _asinh_units(u):
    """asinh(u / A) as float32, in row blocks on the preparation's threads"""
    z = np.empty(u.shape, np.float32)

    def blk(j):
        a, b = j
        np.divide(u[a:b], A, out=z[a:b])
        np.arcsinh(z[a:b], out=z[a:b])

    _pmap(blk, _rows(u.shape[0]))
    return z


def run_plane(b, p):
    """one plane -> dict(prob, light (asinh noise units), ok, M, S, g, off, z, seconds)"""
    t0 = time.time()
    u, ok, M, S = units(p)
    z = _asinh_units(u)
    g, off = quarter_stats(z, ok)
    prob, light = _run_net(b, z, g, off)
    if ok is not None:
        keep = cv2.erode(ok.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        prob = prob * keep
        light = light * keep
    return dict(prob=prob, light=light, ok=ok, M=M, S=S, g=g, off=off, z=z, seconds=time.time() - t0)


# ----------------------------------------------------------------------------- from the maps to the mask
def mark(prob, light=None, thr=None, seed=None, min_px=None, grow=None):
    """the "trail" map -> the mask: spots above thr that are large enough and hold a sure pixel; in clip mode grown a
    few px over the trail's wings (where its light is above 3 sigma)"""
    thr = THR if thr is None else thr
    seed = THR_SEED if seed is None else seed
    min_px = MIN_PX if min_px is None else min_px
    grow = GROW if grow is None else grow
    m = (prob > thr).astype(np.uint8)
    n, lab, st, _c = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return np.zeros(prob.shape, bool)
    big = st[:, cv2.CC_STAT_AREA] >= min_px
    sure = np.zeros(n, bool)
    sure[np.unique(lab[prob > max(seed, thr)])] = True
    keep = big & sure
    keep[0] = False
    out = keep[lab]
    if grow > 0 and light is not None and out.any():
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1))
        out = out | ((cv2.dilate(out.astype(np.uint8), k) > 0) & (light > float(np.arcsinh(3.0 / A))))
    return out


def _ridge_z(z, c, u, nrm, a_, b_, tt, dk, wk):
    """the image's evidence in one window of a line: the median along the window of the core rows, less that of rows
    6 - 12 px beyond the run on either side (z units; a star in the window does not move a median)"""
    H, W = z.shape
    hk = max(1, min(int(wk) // 2, 6))
    core = np.arange(-min(hk, 2), min(hk, 2) + 1)
    fl = np.concatenate([np.arange(-hk - 12, -hk - 5), np.arange(hk + 6, hk + 13)])
    offs = np.concatenate([core, fl]).astype(np.float64) + dk
    px = c[0] + tt[None, :] * u[0] + (a_ + b_ * tt[None, :] + offs[:, None]) * nrm[0]
    py = c[1] + tt[None, :] * u[1] + (a_ + b_ * tt[None, :] + offs[:, None]) * nrm[1]
    ix = np.round(px).astype(np.int64)
    iy = np.round(py).astype(np.int64)
    ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
    v = np.where(ok, z[np.clip(iy, 0, H - 1), np.clip(ix, 0, W - 1)], np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        med = _nanmedian2(v, 1)
        r = float(np.nanmean(med[:len(core)]) - np.nanmean(med[len(core):]))
    return r if np.isfinite(r) else 0.0


def complete_lines(mask, prob, z=None, img=None):
    """A trail that is marked over most of its length is known as a LINE: walk on along that line, past both ends and
    across gaps, for as long as the map's mean along the line stays above C_P (far below the mark threshold: the
    line is already established, so little is asked) and the image shows a ridge there. Long faint lines were marked
    over 50 - 88 % of their length without it. -> the mask with the carried-on stretches added."""
    H, W = mask.shape
    thr_img = (C_IMG if img is None else float(img)) if z is not None else 0.0
    n, lab, st, _c = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    out = mask.copy()
    add = np.zeros((H, W), np.uint8)
    for i in range(1, n):
        x0, y0, w, h, _area = (int(v) for v in st[i])
        if float(np.hypot(w, h)) < C_MIN_LEN:
            continue
        ys, xs = np.nonzero(lab[y0:y0 + h, x0:x0 + w] == i)
        xs = xs + x0
        ys = ys + y0
        if xs.size > 60000:                                       # a line's axis needs no more points than this
            k_ = xs.size // 60000 + 1
            xs = xs[::k_]
            ys = ys[::k_]
        c = np.array([xs.mean(), ys.mean()])
        q = np.stack([xs - c[0], ys - c[1]])
        _ev, evec = np.linalg.eigh(q @ q.T / q.shape[1])
        u = evec[:, 1]
        nrm = np.array([-u[1], u[0]])
        t = q[0] * u[0] + q[1] * u[1]
        d = q[0] * nrm[0] + q[1] * nrm[1]
        hw = float(np.percentile(np.abs(d), 90)) + 1.0
        if (t.max() - t.min()) < C_ELONG * 2.0 * hw:
            continue                                               # a blob or a crossing, not one line
        # the line's own drift across (a long line is fitted better by its two halves than by one PCA axis)
        b_, a_ = np.polyfit(t, d, 1)
        dd = np.arange(-int(hw) - 3, int(hw) + 4)
        for sgn, tend in ((1.0, float(t.max())), (-1.0, float(t.min()))):
            miss = 0
            ts = tend - sgn * C_WIN                                 # the first window overlaps the mark's own end
            runs = []
            while miss < C_MISS:
                ts += sgn * C_STEP
                tt = ts + sgn * np.arange(C_WIN)
                px = c[0] + tt[None, :] * u[0] + (a_ + b_ * tt[None, :] + dd[:, None]) * nrm[0]
                py = c[1] + tt[None, :] * u[1] + (a_ + b_ * tt[None, :] + dd[:, None]) * nrm[1]
                ix = np.round(px).astype(np.int64)
                iy = np.round(py).astype(np.int64)
                ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
                if float(ok.mean()) < 0.5:
                    break                                          # off the frame
                v = np.where(ok, prob[np.clip(iy, 0, H - 1), np.clip(ix, 0, W - 1)], 0.0)
                row = v.sum(axis=1) / np.maximum(ok.sum(axis=1), 1)
                k = int(np.argmax(row))
                if float(row[k]) >= C_P:
                    n_before = len(runs)
                    # only the offsets the map itself leans on are drawn, each as its own thin run: a mark that is a
                    # GROUP of parallel trails has a wide spread, and one line of that width was a 30 - 50 px band
                    sel = row >= max(0.5 * float(row[k]), 0.5 * C_P)
                    j = 0
                    while j < len(dd):
                        if not sel[j]:
                            j += 1
                            continue
                        j2 = j
                        while j2 + 1 < len(dd) and sel[j2 + 1]:
                            j2 += 1
                        dk, wk = 0.5 * float(dd[j] + dd[j2]), int(j2 - j + 1)
                        if thr_img <= 0 or _ridge_z(z, c, u, nrm, a_, b_, tt, dk, wk) >= thr_img:
                            runs.append((tt[0], tt[-1], dk, wk))
                        j = j2 + 1
                    # with the image asked, a window whose runs all fail it is a miss like any other
                    miss = 0 if len(runs) > n_before else miss + 1
                else:
                    miss += 1
            for (ta, tb, dk, wk) in runs:
                p1 = c + ta * u + (a_ + b_ * ta + dk) * nrm
                p2 = c + tb * u + (a_ + b_ * tb + dk) * nrm
                cv2.line(add, (int(round(p1[0])), int(round(p1[1]))), (int(round(p2[0])), int(round(p2[1]))), 1,
                         max(1, min(wk + 2, 15)))
    return out | (add > 0)


def faint_lines(mask, prob, z, lum):
    """Long straight ridges of the "trail" map that stay below the mark threshold, away from what is marked: each is
    re-fitted on the map and kept only when the map's mean along it reaches F_MEAN and the IMAGE shows the ridge in
    F_SHARE of its windows. Refused whatever the map says: a line through one of the frame's biggest stars (its
    diffraction spike, however far out), a row- or column-aligned line in the frame's edge band (a sensor ray) and
    the wing left beside an already-clipped trail. -> (the mask with the kept lines drawn, how many)"""
    H, W = prob.shape
    stars = _big_stars(np.asarray(lum, np.float32))
    h4, w4 = H // 4, W // 4
    q = cv2.resize(prob[:h4 * 4, :w4 * 4], (w4, h4), interpolation=cv2.INTER_AREA)
    km = cv2.dilate(mask.astype(np.uint8), np.ones((25, 25), np.uint8))
    qm = cv2.resize(km[:h4 * 4, :w4 * 4].astype(np.float32), (w4, h4), interpolation=cv2.INTER_AREA) > 0
    lvl = F_P
    b = (q > lvl) & ~qm
    while float(b.mean()) > F_MAXFILL and lvl < 0.3:
        lvl *= 1.5
        b = (q > lvl) & ~qm
    if int(b.sum()) < F_VOTES:
        return mask, 0
    segs = cv2.HoughLinesP(b.astype(np.uint8), 1, np.pi / 360.0, threshold=F_VOTES, minLineLength=F_MINLEN // 4,
                           maxLineGap=F_GAP // 4)
    if segs is None:
        return mask, 0
    segs = segs.reshape(-1, 4).astype(np.float64) * 4.0 + 1.5
    segs = segs[np.argsort(-np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1]))][:400]
    add = np.zeros((H, W), np.uint8)
    kept = 0
    dd = np.arange(-10, 11)
    cc = np.arange(-1, 2)
    for (x1, y1, x2, y2) in segs:
        L = float(np.hypot(x2 - x1, y2 - y1))
        if L < F_MINLEN:
            continue
        c = np.array([0.5 * (x1 + x2), 0.5 * (y1 + y2)])
        u = np.array([x2 - x1, y2 - y1]) / L
        nrm = np.array([-u[1], u[0]])
        if any(abs((st["x"] - c[0]) * nrm[0] + (st["y"] - c[1]) * nrm[1]) <= F_STAR + 0.5 * st["r_core"] for st in stars):
            continue                                              # on a big star's line: a spike, never a trail
        ang = float(np.degrees(np.arctan2(abs(u[1]), abs(u[0]))))   # 0 = along a row, 90 = along a column
        if ang <= F_EDGE_ANG and (max(x1, x2) <= F_EDGE_BAND * W or min(x1, x2) >= (1.0 - F_EDGE_BAND) * W):
            continue
        if ang >= 90.0 - F_EDGE_ANG and (max(y1, y2) <= F_EDGE_BAND * H or min(y1, y2) >= (1.0 - F_EDGE_BAND) * H):
            continue
        # already drawn (the Hough gives one line many times)?
        ts = np.linspace(-0.5 * L, 0.5 * L, 9)
        px = np.clip(np.round(c[0] + ts * u[0]).astype(int), 0, W - 1)
        py = np.clip(np.round(c[1] + ts * u[1]).astype(int), 0, H - 1)
        sub = cv2.dilate(add[py.min():py.max() + 1, px.min():px.max() + 1], np.ones((9, 9), np.uint8))
        if float((sub[py - py.min(), px - px.min()] > 0).mean()) > 0.5:
            continue
        # re-fit on the map: per window the offset the map leans on, then a straight fit through those
        wins = np.arange(-0.5 * L, 0.5 * L - C_WIN + 1, C_WIN)
        if len(wins) < 4:
            continue
        offs, tw, prof = [], [], []
        for t0 in wins:
            tt = t0 + np.arange(C_WIN)
            sx = c[0] + tt[None, :] * u[0] + dd[:, None] * nrm[0]
            sy = c[1] + tt[None, :] * u[1] + dd[:, None] * nrm[1]
            ix = np.round(sx).astype(np.int64)
            iy = np.round(sy).astype(np.int64)
            ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
            v = np.where(ok, prob[np.clip(iy, 0, H - 1), np.clip(ix, 0, W - 1)], 0.0)
            row = v.sum(axis=1) / np.maximum(ok.sum(axis=1), 1)
            prof.append(row)
            k = int(np.argmax(row))
            if float(row[k]) >= 0.5 * lvl:
                offs.append(float(dd[k]))
                tw.append(float(t0 + 0.5 * C_WIN))
        if len(offs) < max(4, int(0.5 * len(wins))):
            continue
        offs = np.array(offs)
        tw = np.array(tw)
        b_, a_ = np.polyfit(tw, offs, 1)
        r = offs - (a_ + b_ * tw)
        keep = np.abs(r) <= max(2.0, 2.5 * 1.4826 * float(np.median(np.abs(r - np.median(r)))))
        if int(keep.sum()) < max(4, int(0.5 * len(wins))):
            continue
        b_, a_ = np.polyfit(tw[keep], offs[keep], 1)
        # the map along the fitted line, and the image's ridge window by window
        mp, hit = [], 0
        for t0 in wins:
            tt = t0 + np.arange(C_WIN)
            sx = c[0] + tt[None, :] * u[0] + (a_ + b_ * tt[None, :] + cc[:, None]) * nrm[0]
            sy = c[1] + tt[None, :] * u[1] + (a_ + b_ * tt[None, :] + cc[:, None]) * nrm[1]
            ix = np.round(sx).astype(np.int64)
            iy = np.round(sy).astype(np.int64)
            ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
            mp.append(float(np.where(ok, prob[np.clip(iy, 0, H - 1), np.clip(ix, 0, W - 1)], 0.0).mean()))
            if _ridge_z(z, c, u, nrm, a_, b_, tt, 0.0, 3) >= F_IMG:
                hit += 1
        if float(np.mean(mp)) < F_MEAN or hit / float(len(wins)) < F_SHARE:
            continue
        tl = np.arange(-0.5 * L, 0.5 * L, 2.0)
        worst = 0.0
        for dn in range(-12, 13, 2):
            lx = np.clip(np.round(c[0] + tl * u[0] + (a_ + b_ * tl + dn) * nrm[0]).astype(int), 0, W - 1)
            ly = np.clip(np.round(c[1] + tl * u[1] + (a_ + b_ * tl + dn) * nrm[1]).astype(int), 0, H - 1)
            worst = max(worst, float((lum[ly, lx] == 0).mean()))
        if worst > F_NODATA:
            continue                                              # beside no-data: an already-clipped trail's wing
        # width: the offsets (about the fitted line) where the mean profile is above half its top
        P = np.mean(prof, axis=0)
        wk = int(np.clip(int((P >= 0.5 * float(P.max())).sum()), 3, 13))
        ta, tb = -0.5 * L, 0.5 * L
        p1 = c + ta * u + (a_ + b_ * ta) * nrm
        p2 = c + tb * u + (a_ + b_ * tb) * nrm
        cv2.line(add, (int(round(p1[0])), int(round(p1[1]))), (int(round(p2[0])), int(round(p2[1]))), 1, wk + 2)
        kept += 1
    return ((mask | (add > 0)), kept) if kept else (mask, 0)


# ----------------------------------------------------------------------------- diffraction spikes, from the image alone
def _big_stars(lum):
    f = 4
    h, w = (lum.shape[0] // f) * f, (lum.shape[1] // f) * f
    s = cv2.resize(lum[:h, :w], (w // f, h // f), interpolation=cv2.INTER_AREA)
    v = s[np.isfinite(s) & (s != 0)]
    if v.size < 1000:
        return []
    md = float(np.median(v))
    top = float(np.percentile(v, 99.999))
    if top <= md:
        return []
    b = (s >= md + 0.5 * (top - md)).astype(np.uint8)
    b = cv2.morphologyEx(b, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))   # trails through a star: gone
    n, _lab, st, cen = cv2.connectedComponentsWithStats(b, connectivity=8)
    out = []
    for i in range(1, n):
        a = int(st[i, cv2.CC_STAT_AREA])
        bw, bh = int(st[i, cv2.CC_STAT_WIDTH]), int(st[i, cv2.CC_STAT_HEIGHT])
        if a < S_MIN_BLOB or max(bw, bh) > 2.0 * min(bw, bh) or a < 0.5 * bw * bh:
            continue                                         # a line or a ragged patch (nebula core, a trail), not a star
        out.append(dict(x=float(cen[i, 0]) * f + (f - 1) / 2.0, y=float(cen[i, 1]) * f + (f - 1) / 2.0,
                        r_core=float(np.sqrt(a / np.pi)) * f, area=a))
    out.sort(key=lambda d: -d["area"])
    return out[:S_MAX_STARS]


def _spikes_of(lum, st):
    NA = S_NA
    H, W = lum.shape
    rmax = int(min(S_R_MAX, max(st["x"], W - st["x"], st["y"], H - st["y"])))
    r0 = int(st["r_core"] * 1.6 + 12)
    if rmax < r0 + 96:
        return []
    P = cv2.warpPolar(lum, (rmax, NA), (st["x"], st["y"]), rmax,
                      cv2.INTER_LINEAR + cv2.WARP_POLAR_LINEAR + cv2.WARP_FILL_OUTLIERS)     # rows angle, cols radius
    # where the unwrapping is inside the frame
    ang = (np.arange(NA) + 0.5) * (2 * np.pi / NA)
    rr = np.arange(rmax) + 0.5
    xx = st["x"] + np.cos(ang)[:, None] * rr[None]
    yy = st["y"] + np.sin(ang)[:, None] * rr[None]
    ok = (xx >= 1) & (xx <= W - 2) & (yy >= 1) & (yy <= H - 2) & np.isfinite(P) & (P != 0)
    Pm = np.where(ok, P, np.nan)
    ring = _nanmedian2(Pm, 0)
    D = Pm - ring[None]
    # the angular profile near the star: median over radius of the ring-subtracted light, each ring scaled by its spread
    sc = 1.4826 * _nanmedian2(np.abs(D), 0) + 1e-12
    Z = D / sc[None]
    r1 = min(rmax, max(r0 + 64, int(3.0 * r0)))
    prof = _nanmedian2(Z[:, r0:r1], 1)
    if not np.isfinite(prof).any():
        return []
    prof = np.nan_to_num(prof, nan=0.0)
    base = float(np.median(prof))
    sg = 1.4826 * float(np.median(np.abs(prof - base))) + 1e-9
    z = (prof - base) / sg
    zs = np.maximum(np.maximum(z, np.roll(z, 1)), np.roll(z, -1))                  # a spike may sit between two bins
    out = []
    used = np.zeros(NA, bool)
    for k in np.argsort(-z):
        if z[k] < S_PEAK:
            break
        if used[k]:
            continue
        opp = (k + NA // 2) % NA
        if zs[opp] < S_PEAK_OPP:
            continue
        jb = max(range(-8, 9), key=lambda j: z[(opp + j) % NA])     # the other side's own peak: exactly opposite (1 degree),
        if abs(jb) > 2:                                             # or it is a trail passing beside the star, not through it
            continue
        w_ = sum(1 for j in range(-12, 13) if z[(k + j) % NA] >= 0.5 * z[k])
        if w_ > 12:
            continue                                         # wider than 6 degrees: a glow or a fan, not a spike
        for j in range(-6, 7):
            used[(k + j) % NA] = True
        # follow it outward: windows of 32 px of radius, the peak bins against bins 3 .. 8 degrees to either side
        length = r0
        miss = 0
        rid = []
        for a in range(r0, rmax - 32, 32):
            core = np.nanmedian(np.concatenate([D[(k + j) % NA, a:a + 32] for j in (-1, 0, 1)]))
            side = np.concatenate([D[(k + j) % NA, a:a + 32] for j in list(range(-16, -5)) + list(range(6, 17))])
            sm = np.nanmedian(side)
            ss = 1.4826 * np.nanmedian(np.abs(side - sm)) + 1e-12
            if not np.isfinite(core) or not np.isfinite(sm):
                break                                        # off the frame
            rid.append(float(core - sm))
            if (core - sm) / (ss / np.sqrt(32.0 * 3 / 2)) >= 3.0:
                length = a + 32
                miss = 0
            else:
                miss += 1
                if miss >= 3:
                    break
        nw = (int(length) - r0) // 32
        if nw < 2:
            continue
        q = max(1, nw // 4)
        near, far = float(np.mean(rid[:q])), float(np.mean(rid[nw - q:nw]))
        fade = near / max(far, 1e-12)
        if nw >= 8 and fade < S_FADE:
            continue                                         # as bright far out as near the star: a trail through the star
        out.append(dict(angle=float(np.degrees(ang[k])), length=float(length), z=float(z[k]), fade=fade))
    return out


def spike_stars(lum):
    """Where are the diffraction spikes of the big stars in a frame? From the image alone.
    -> [dict(x, y, r_core, spikes=[dict(angle (degrees), length (px))])]

    The biggest saturated / very bright stars (quarter-size frame, blobs above half the frame's range); round each an
    unwrapping in angle and radius with every ring's median taken out (the glow goes, the spikes stay); a spike is a
    narrow peak in angle that is also there exactly on the opposite side of the star; it is followed outward until
    its ridge is lost. The spikes of one telescope share their directions: a pair that no other star has, on a star
    with no second pair, is a trail through the star and is not kept."""
    lum = np.asarray(lum, np.float32)
    found = []

    def of(st):                                              # numpy's error state is each thread's own
        with np.errstate(all="ignore"):
            return _spikes_of(lum, st)

    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        stars = _big_stars(lum)
        for st, sp in zip(stars, _pmap(of, stars)):          # the stars side by side, kept in their order
            if sp:
                found.append(dict(st, spikes=sp))

    def _d(a, b):
        return abs((a - b + 90.0) % 180.0 - 90.0)
    keep = []
    for st in found:
        ok = []
        for s in st["spikes"]:
            other_pair = any(_d(s["angle"], q["angle"]) > 20.0 for q in st["spikes"])
            shared = any(o is not st and any(_d(s["angle"], q["angle"]) <= 1.5 for q in o["spikes"]) for o in found)
            if other_pair or shared:
                ok.append(s)
        if ok:
            keep.append(dict(st, spikes=ok))
    return keep


def _crossing(sub, ang_deg, n=161, off=10.0):
    """px of sub (uint8) on a straight run of n px in a direction at least `off` degrees away from ang_deg: a trail that
    CROSSES the spike. The mark along the spike itself is too narrow to hold such a run (161 px at 10 degrees needs a
    mark 28 px wide); the long run also keeps a trail that passes a spike at a shallow angle."""
    keep = np.zeros_like(sub)
    c = n // 2
    for th in range(0, 180, 6):
        if abs((th - ang_deg + 90.0) % 180.0 - 90.0) < off:
            continue
        dx, dy = float(np.cos(np.radians(th))), float(np.sin(np.radians(th)))
        k = np.zeros((n, n), np.uint8)
        cv2.line(k, (int(round(c - c * dx)), int(round(c - c * dy))), (int(round(c + c * dx)), int(round(c + c * dy))), 1, 1)
        keep |= cv2.morphologyEx(sub, cv2.MORPH_OPEN, k)
    return keep


def spike_guard(mask, lum):
    """-> (mask, px of spike length taken back, stars with spikes). The spikes come from the image alone."""
    stars = spike_stars(lum)
    if not stars:
        return mask, 0, 0
    H, W = mask.shape
    md = cv2.dilate(mask.astype(np.uint8), np.ones((7, 7), np.uint8))
    tot = 0
    out = mask
    for st in stars:
        for sp in st["spikes"]:
            clear = None
            a = np.radians(sp["angle"])
            ca, sa = float(np.cos(a)), float(np.sin(a))
            r = np.arange(st["r_core"] * 0.5, sp["length"] + 96.0, 1.0)
            xs = np.round(st["x"] + ca * r).astype(int)
            ys = np.round(st["y"] + sa * r).astype(int)
            ok = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
            v = np.zeros(len(r), bool)
            v[ok] = md[ys[ok], xs[ok]] > 0
            if not v.any():
                continue
            d = np.diff(np.concatenate([[0], v.astype(np.int8), [0]]))
            for i0, i1 in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]):
                if i1 - i0 < G_RUN:
                    continue
                ra, rb = r[i0] - 10.0, r[i1 - 1] + 10.0
                if clear is None:
                    clear = np.zeros((H, W), np.uint8)
                cv2.line(clear, (int(round(st["x"] + ca * ra)), int(round(st["y"] + sa * ra))),
                         (int(round(st["x"] + ca * rb)), int(round(st["y"] + sa * rb))),
                         1, int(2 * (S_HALF + 0.004 * sp["length"] + 5) + 1))
                tot += int(i1 - i0)
            if clear is None:
                continue
            ys_, xs_ = np.nonzero(clear)                         # this spike's stretch: taken back, except where a trail crosses it
            y0, y1 = max(0, int(ys_.min()) - 64), min(H, int(ys_.max()) + 65)
            x0, x1 = max(0, int(xs_.min()) - 64), min(W, int(xs_.max()) + 65)
            sub_ = np.ascontiguousarray(mask[y0:y1, x0:x1]).astype(np.uint8)
            keep = _crossing(sub_, sp["angle"])
            if out is mask:
                out = mask.copy()
            out[y0:y1, x0:x1] &= ~((clear[y0:y1, x0:x1] > 0) & (keep == 0))
    return out, tot, len(stars)


# ----------------------------------------------------------------------------- sensor rays
def edge_ray_guard(mask, z):
    """-> (mask, px taken back). z: the frame in the network's units (asinh), (H, W). A thin mark along the rows
    (columns) that lies wholly in the band along one edge and is brighter toward that edge."""
    H, W = mask.shape
    n, lab, st, _c = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    out = mask
    took = 0
    for i in range(1, n):
        x, y, w, h, _a = [int(v) for v in st[i]]
        for horiz in (True, False):
            L, T = (w, h) if horiz else (h, w)
            if L < E_MIN_LEN or T > 0.012 * L + 22:
                continue                                           # not a thin run along the rows / columns
            lo, hi, full = (x, x + w, W) if horiz else (y, y + h, H)
            at_lo, at_hi = hi <= E_BAND * full, lo >= (1.0 - E_BAND) * full
            if at_lo == at_hi:
                continue                                           # not wholly in the band along one edge
            c0, c1 = (y, y + h) if horiz else (x, x + w)           # across the run
            m0, m1 = lo, hi                                        # the mark's own extent along the run
            if at_hi:
                hi = full                                          # measured on to the edge: the ray is brightest there, and
            else:                                                  # the mask often stops short of it (the glare fan is left alone)
                lo = 0
            a0, a1 = max(0, c0 - 16), min(H if horiz else W, c1 + 16)
            if horiz:
                blk = z[a0:a1, lo:hi]
            else:
                blk = z[lo:hi, a0:a1].T
            comp = (lab[a0:a1, m0:m1] == i) if horiz else (lab[m0:m1, a0:a1] == i).T
            core = comp.any(axis=1)                                 # rows of the block the mark sits on
            k0, k1 = int(np.argmax(core)), len(core) - int(np.argmax(core[::-1]))
            fl = np.concatenate([blk[max(0, k0 - 14):max(0, k0 - 5)], blk[k1 + 5:k1 + 14]], axis=0)
            if fl.shape[0] < 6:
                continue
            nw = (hi - lo) // 32
            if nw < 3:
                continue
            cr = np.array([np.median(blk[k0:k1, j * 32:(j + 1) * 32].max(axis=0)) - np.median(fl[:, j * 32:(j + 1) * 32])
                           for j in range(nw)], np.float32)
            if at_hi:
                cr = cr[::-1]                                       # from the edge inward
            q = max(1, nw // 3)
            near, far = float(cr[:q].mean()), float(cr[nw - q:].mean())
            if near > 0 and near >= E_FADE * max(far, 1e-6):
                if out is mask:
                    out = mask.copy()
                out[lab == i] = False
                took += int(_a)
                break
    return out, took


# ----------------------------------------------------------------------------- amp-glow rays
# A raw long-exposure sub carries the sensor's amplifier glow: a fan of light from one point on (just beyond) an edge,
# with thin rays in it that read as trails. A ray differs from a trail in where it points: it runs straight in from
# the glow's brightest place on that edge. The sky background along the edge is read with the marks left out, and
# the piece's own surroundings bridged, so a bright streak cannot make its own peak.
def _glow_profile(sky, edge, skip=0):
    """Median sky background of the strip along one edge (`skip` px in from it), in blocks along it.
    sky: the frame with no-data and marked pixels as NaN. -> ((n,) float32, block length px)"""
    H, W = sky.shape
    short = min(H, W)
    d = max(24, int(round(GL_DEPTH * short)))
    s = {"right": sky[:, W - d - skip:W - skip], "left": sky[:, skip:skip + d],
         "top": sky[skip:skip + d, :].T, "bottom": sky[H - d - skip:H - skip, :].T}[edge]
    step = max(8, int(round(GL_BLOCK * short)))
    n = s.shape[0] // step
    b = np.ascontiguousarray(s[:n * step]).reshape(n, step * s.shape[1])
    g = np.full(n, np.nan, np.float32)
    enough = np.isfinite(b).sum(axis=1) >= 0.3 * b.shape[1]
    if enough.any():
        with np.errstate(all="ignore"):
            g[enough] = _nanmedian2(b[enough], 1)
    return g, step


def _glow_smooth(g):
    ok = np.isfinite(g)
    if not ok.any():
        return np.zeros(len(g), np.float32)
    idx = np.arange(len(g))
    gf = np.interp(idx, idx[ok], g[ok]).astype(np.float32)             # blocks with too little sky: bridged
    return cv2.blur(cv2.medianBlur(gf.reshape(-1, 1), 5), (1, 3)).ravel()      # a star on the edge is 1 - 2 blocks: gone


def _glow_peak(g, gin, k, unit, own=0):
    """The glow on a border profile nearest block k. g: the profile at the edge, gin: the same further in; unit: the
    frame's short side in blocks; own: blocks either side of k left out (the piece's own light).
    -> (peak, in blocks, prominence, base, how much of the peak is gone further in, the edge's own bumps) or None."""
    n = len(g)
    k = int(np.clip(k, 0, n - 1))
    if own > 0:
        g = g.copy(); g[max(0, k - own):k + own + 1] = np.nan
        if gin is not None:
            gin = gin.copy(); gin[max(0, k - own):k + own + 1] = np.nan
    if int(np.isfinite(g).sum()) < 24:
        return None
    gs = _glow_smooth(g)
    w = max(2, int(round(GL_FIND * unit)))
    a, b = max(0, k - w), min(n, k + w + 1)
    j = a + int(np.argmax(gs[a:b]))
    s0, s1 = int(round(GL_SIDE[0] * unit)), int(round(GL_SIDE[1] * unit))

    def sides(v):
        out = []
        for lo, hi in ((j - s1, j - s0), (j + s0, j + s1)):
            lo, hi = max(0, lo), min(n, hi)
            if hi - lo >= 4:
                out.append(float(np.median(v[lo:hi])))
        return out

    sd = sides(gs)
    if not sd:
        return None
    base = max(sd)                                                      # the HIGHER side: a slope is not a peak
    prom = float(gs[j]) - base
    if prom <= 0:
        return j + 0.5, prom, base, 0.0, 0.0
    # the bumps this edge's background has anyway: every block against the higher of its two sides, as the peak was
    # (away from the peak itself, whose own flanks would count as bumps)
    m0 = max(1, s0)
    scat = 0.0
    if n > 2 * m0 + 8:
        dd = gs[m0:n - m0] - np.maximum(gs[:n - 2 * m0], gs[2 * m0:])
        far = np.abs(np.arange(m0, n - m0) - j) > (s1 + m0)
        if int(far.sum()) >= 16:
            dd = dd[far]
            scat = 1.4826 * float(np.median(np.abs(dd - np.median(dd))))
    lo = j                                                              # the peak's place: the middle of its upper half
    while lo > 0 and j - lo < 12 and gs[lo - 1] - base >= 0.5 * prom:
        lo -= 1
    hi = j
    while hi < n - 1 and hi - j < 12 and gs[hi + 1] - base >= 0.5 * prom:
        hi += 1
    e = np.maximum(gs[lo:hi + 1] - base, 0.0)
    pos = float((e * np.arange(lo, hi + 1)).sum() / max(float(e.sum()), 1e-12)) + 0.5
    gone = prom
    if gin is not None and len(gin) == n and int(np.isfinite(gin).sum()) >= 24:
        gi = _glow_smooth(gin)
        si = sides(gi)
        if si:
            gone = prom - max(float(gi[j]) - max(si), 0.0)
    return pos, prom, base, gone, max(scat, 0.004 * base)      # 12-bit data: the scatter can read as exactly 0


def _glow_is_ray(piece, sky, prof):
    """piece: dict(cx, cy, vx, vy, t0, t1, area). prof: the cache of border profiles. -> (bool, why)"""
    H, W = sky.shape
    cx, cy, vx, vy, t0, t1 = piece["cx"], piece["cy"], piece["vx"], piece["vy"], piece["t0"], piece["t1"]
    L = t1 - t0
    if L < GL_MIN_LEN or piece["area"] / max(L, 1.0) > 0.012 * L + 22:
        return False, "not thin"
    best = None                                                        # the edge the line leaves through, nearest the piece
    for edge, tt in (("right", (W - 1 - cx) / vx if abs(vx) > 1e-6 else None), ("left", (0 - cx) / vx if abs(vx) > 1e-6 else None),
                     ("bottom", (H - 1 - cy) / vy if abs(vy) > 1e-6 else None), ("top", (0 - cy) / vy if abs(vy) > 1e-6 else None)):
        if tt is None:
            continue
        px, py = cx + vx * tt, cy + vy * tt
        if not (-1 <= px <= W and -1 <= py <= H):
            continue
        gap = (tt - t1) if tt > t1 else ((t0 - tt) if tt < t0 else 0.0)
        if best is None or gap < best[0]:
            best = (gap, edge, px, py)
    if best is None:
        return False, "no exit"
    gap, edge, px, py = best
    side = edge in ("left", "right")
    across, short = (W if side else H), min(H, W)
    if (gap + L) > GL_REACH * across:
        return False, "reaches past the band"
    ang = float(np.degrees(np.arctan2(abs(vy), abs(vx)) if side else np.arctan2(abs(vx), abs(vy))))
    if ang > GL_ANG:
        return False, "angle %.1f" % ang
    if edge not in prof:
        g, step = _glow_profile(sky, edge)
        gin, _s = _glow_profile(sky, edge, skip=int(round(GL_IN * short)))
        prof[edge] = (g, gin, step)
    g, gin, step = prof[edge]
    s = (py if side else px) / float(step)                              # where the line leaves, in blocks
    own = int(np.ceil(max(GL_OWN[0] * short, GL_OWN[1] * piece["area"] / max(L, 1.0)) / step))
    pk = _glow_peak(g, gin, int(s), short / float(step), own)
    if pk is None:
        return False, "no profile"
    pos, prom, base, gone, scat = pk
    rel = prom / max(base, 1e-9)
    off = abs(s - pos) * step
    if rel < GL_PROM or (prom < GL_SIG * scat and rel < GL_STRONG):
        return False, "no glow peak (%.3f of the background, %.1f x the edge's own bumps)" % (rel, prom / max(scat, 1e-12))
    if gone < GL_FADE * prom:
        return False, "the peak does not fade inward (peak %.3f, %.0f %% of it left further in)" % (rel, 100.0 * (1.0 - gone / prom))
    if off > GL_NEAR * short:
        return False, "leaves %d px from the glow (peak %.3f)" % (off, rel)
    return True, "ray: %s edge, %.1f deg, leaves %d px from the glow peak (%.3f of the background, %.1f x the edge's own bumps, %.0f %% of it gone further in)" % (
        edge, ang, off, rel, prom / max(scat, 1e-12), 100.0 * gone / prom)


def glow_ray_guard(mask, lum):
    """-> (mask, px taken back, pieces taken back). lum: the frame, linear, (H, W); 0.0 = no-data."""
    H, W = mask.shape
    n, lab, st, _c = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    cands = []
    for i in range(1, n):
        x, y, w, h, a = [int(v) for v in st[i]]
        if max(w, h) < GL_MIN_LEN:
            continue
        if min(x, y, W - (x + w), H - (y + h)) > GL_REACH * max(W, H):
            continue                                                    # nowhere near an edge
        if a / float(max(w, h)) > 0.012 * max(w, h) + 22 + min(w, h):
            continue                                                    # a blob, not a line
        cands.append((i, x, y, w, h, a))
    if not cands:
        return mask, 0, 0
    sky = None
    out = mask
    took = cnt = 0
    prof = {}
    for i, x, y, w, h, a in cands:
        ys, xs = np.nonzero(lab[y:y + h, x:x + w] == i)
        pts = np.stack([xs + x, ys + y], 1).astype(np.float32)
        vx, vy, cx, cy = [float(v) for v in cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).ravel()]
        t = (pts[:, 0] - cx) * vx + (pts[:, 1] - cy) * vy
        if sky is None:                                                 # the sky: no-data and the marks (grown) left out
            grown = cv2.dilate(mask.astype(np.uint8), np.ones((2 * GL_GROW + 1, 2 * GL_GROW + 1), np.uint8)) > 0
            sky = np.where((lum > 0) & ~grown, lum, np.nan).astype(np.float32)
        ok, _why = _glow_is_ray(dict(cx=cx, cy=cy, vx=vx, vy=vy, t0=float(t.min()), t1=float(t.max()), area=a), sky, prof)
        if ok:
            if out is mask:
                out = mask.copy()
            out[y:y + h, x:x + w][lab[y:y + h, x:x + w] == i] = False
            took += a; cnt += 1
    return out, took, cnt


# ----------------------------------------------------------------------------- a frame
def _check(cancelled) -> None:
    if cancelled is not None and cancelled():
        from setiastro.saspro.cosmicclarity_engines._backend_guard import EngineCancelled
        raise EngineCancelled("Cancelled.")


def analyse(b, x, clip=True, thr=None, cancelled=None, tick=None):
    """x: float32 (H, W) mono or raw mosaic, or (H, W, 3) -> (mask (H, W) bool, the planes' results, info).
    clip: the mask for clip mode (grown over the trail's wings); off: the mask the fill is blended by."""
    def at(i):
        if tick is not None:
            tick(i)

    t0 = time.time()
    x3 = x if x.ndim == 3 else x[..., None]
    if not np.isfinite(x3).all():
        x3 = np.nan_to_num(x3, nan=0.0, posinf=0.0, neginf=0.0)
    C = x3.shape[2]
    res = []
    for c in range(C):
        _check(cancelled)
        at(5 + int(55.0 * c / C))
        res.append(run_plane(b, np.ascontiguousarray(x3[..., c])))
    at(60)
    prob = res[0]["prob"] if C == 1 else np.maximum.reduce([r["prob"] for r in res])
    lmax = res[0]["light"] if C == 1 else np.maximum.reduce([r["light"] for r in res])
    mask = mark(prob, lmax, thr=thr, grow=(GROW if clip else 0))
    zc = None
    if FAINT or (mask.any() and ((COMPLETE and C_IMG > 0) or EDGE_GUARD)):
        zc = res[0]["z"] if C == 1 else np.mean([r["z"] for r in res], axis=0)
    n_faint = 0
    if FAINT:
        _check(cancelled)
        mask, n_faint = faint_lines(mask, prob, zc, x3[..., 0] if C == 1 else x3.mean(axis=2))
    if COMPLETE and mask.any():
        _check(cancelled)
        mask = complete_lines(mask, prob, z=(zc if C_IMG > 0 else None))
    at(70)
    spike_px = stars = 0
    if SPIKE_GUARD and mask.any():
        _check(cancelled)
        mask, spike_px, stars = spike_guard(mask, x3[..., 0] if C == 1 else x3.mean(axis=2))
    at(90)
    edge_px = 0
    if EDGE_GUARD and mask.any():
        mask, edge_px = edge_ray_guard(mask, zc)
    glow_px = glow_n = 0
    if GLOW_GUARD and mask.any():
        mask, glow_px, glow_n = glow_ray_guard(mask, x3[..., 0] if C == 1 else x3.mean(axis=2))
    at(94)
    try:
        from setiastro.saspro.cosmicclarity_engines._backend_guard import mps_empty_cache
        mps_empty_cache(b["torch"], b["device"])
    except Exception:
        pass
    info = dict(seconds=time.time() - t0, net_seconds=float(sum(r["seconds"] for r in res)), g=[r["g"] for r in res],
                spike_px=int(spike_px), spiked_stars=int(stars), edge_px=int(edge_px), faint_lines=int(n_faint),
                glow_px=int(glow_px), glow_rays=int(glow_n))
    return mask, res, info


def clip_mask_for(b, x, cancelled=None, tick=None):
    """The clip mask of a frame: from the masks kept of the frames seen lately, else from the network.
    -> (mask (H, W) bool, info)"""
    key = _sat()._fingerprint(b, x)
    with _MASK_LOCK:
        hit = _MASK_CACHE.get(key)
        if hit is not None:
            _MASK_CACHE.move_to_end(key)
    if hit is not None:
        shape, packed, info = hit
        n = int(shape[0]) * int(shape[1])
        mask = np.unpackbits(np.frombuffer(zlib.decompress(packed), np.uint8))[:n].reshape(shape).astype(bool)
        return mask, dict(info, seconds=0.0, cached=True)
    mask, _res, info = analyse(b, x, clip=True, cancelled=cancelled, tick=tick)
    with _MASK_LOCK:
        _MASK_CACHE[key] = (mask.shape, zlib.compress(np.packbits(mask).tobytes(), 1), info)
        while len(_MASK_CACHE) > _MASK_MAX:
            _MASK_CACHE.popitem(last=False)
    return mask, info


def fill(x, mask, res):
    """Fill mode: the trail light the network reports, taken out of the original pixels under a soft copy of the mask.
    NOT judged on real frames. A no-data pixel stays no data and none is made."""
    x3 = x if x.ndim == 3 else x[..., None]
    out = x3.copy()
    soft = cv2.GaussianBlur(cv2.dilate(mask.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(np.float32), (0, 0), 2.0)
    for c, r in enumerate(res):
        lin = np.sinh(r["light"]) * A
        for dy in (0, 1):
            for dx in (0, 1):
                lin[dy::2, dx::2] *= r["S"][dy, dx]
        sub = lin * soft
        src = x3[..., c]
        o = src - sub
        o[(sub != 0) & (o == 0.0)] = 1e-7                         # never make a no-data pixel ...
        out[..., c] = np.where(src == 0.0, src, o)                 # ... and never fill one
    return out if x.ndim == 3 else out[..., 0]


def _summary(b, info, detected, frac, seconds):
    S = _sat()
    what = f"trails marked on {100.0 * frac:.3f} % of the frame" if detected else "no trail found"
    if info.get("spike_px"):
        what += f"; {int(info['spike_px'])} px along diffraction spikes left alone"
    if info.get("edge_px"):
        what += "; a sensor ray left alone"
    if info.get("glow_rays"):
        what += f"; {int(info['glow_rays'])} amp-glow ray piece(s) left alone"
    return f"AI5 satellite: {what} | {S.backend_label(b)}, {seconds:.1f} s"


def detect_tiles(image, models, *, chunk_size=None, stop_after=None, cancelled=None):
    """The scan: the cells of the chunk_size grid that hold marked trail -> [(y0, x0, h, w)] in image coordinates,
    empty for a clean frame. With this network a scan is the whole answer (the mask is kept: a removal of the same
    frame afterwards does not run the network again)."""
    S = _sat()
    x = S._as_scan_frame(image)                           # the scan only reads: no copy of a float32 frame
    mask, _info = clip_mask_for(models, x, cancelled)
    tiles = S.tiles_of(mask, int(chunk_size or S.TILE))
    return tiles[:max(1, int(stop_after))] if stop_after else tiles


def remove_image(image, models, *, clip_trail=True, return_mask=False, veto_mask=None, veto_frac=0.7,
                 detect_tiles=None, progress_cb=None, status_cb=None, cancelled=None):
    """ai5_satellite.remove_image for the full-size network: the same arguments, the same result.
    clip_trail on: the marked pixels are set to 0.0 (no data). Off: fill mode (see fill)."""
    S = _sat()

    def tick(i):
        S._tick(progress_cb, i, 100)             # a callback that returns False cancels (EngineCancelled)

    t0 = time.time()
    x, mono = S._as_frame(image)
    H, W = x.shape[:2]
    tick(0)
    res = None
    if clip_trail:
        mask, info = clip_mask_for(models, x, cancelled, tick)
    else:
        mask, res, info = analyse(models, x, clip=False, cancelled=cancelled, tick=tick)
    _check(cancelled)
    tick(95)
    detected = bool(mask.any())
    if detected:
        keep = None
        if detect_tiles:
            given = set((int(y0), int(x0)) for (y0, x0, _h, _w) in detect_tiles)
            chunk = max([S.TILE] + [int(v) for (_y, _x, h, w) in detect_tiles for v in (h, w)])
            thrown = [t for t in S.tiles_of(mask, chunk) if (t[0], t[1]) not in given]
            if thrown:
                keep = np.ones((H, W), bool)
                for (y0, x0, h, w) in thrown:
                    keep[y0:y0 + h, x0:x0 + w] = False
        elif veto_mask is not None and np.asarray(veto_mask).shape[:2] == (H, W):
            vm = np.asarray(veto_mask, bool)
            tl = S.tiles_of(mask, S.TILE)
            if tl and all(float(vm[y0:y0 + h, x0:x0 + w].mean()) >= float(veto_frac) for (y0, x0, h, w) in tl):
                keep = np.zeros((H, W), bool)             # every trail sits on fixed-pattern structure: a clean frame
        if keep is not None:
            mask = mask & keep
            detected = bool(mask.any())
    frac = float(mask.mean()) if detected else 0.0
    out = x                                               # _as_frame made a new array
    if detected:
        if clip_trail:
            out[mask] = 0.0
        else:
            out = fill(x, mask, res)
    out = np.ascontiguousarray(out, np.float32)
    if mono:
        out = out.reshape(H, W, 1)
    if status_cb is not None:
        try:
            status_cb(_summary(models, info, detected, frac, time.time() - t0))
        except Exception:
            pass
    tick(100)
    return (out, detected, mask) if return_mask else (out, detected)
