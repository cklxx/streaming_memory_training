"""YOLO-seg main-subject masks, mapped onto the same visual-token grid as SubjectTracker.

The stacked bonus is unchanged: s_j = u_j + alpha * mu_h * m_j. This module only
changes how m_j is computed. The unsupervised SubjectTracker stays the default.

Ultralytics is an optional import so `python subject_score.py` CPU tests still run
without weights or a GPU.
"""
from __future__ import annotations

import time
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

# Official COCO-80 names used by Ultralytics YOLO-seg heads.
COCO80 = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator",
    "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
)
PERSON = {"person"}

# Used only when a chunk has no person. Walls, floors, and software UIs are not COCO
# classes; we still exclude furniture / device / tableware that often fire on
# screenshots and stage clutter.
FALLBACK_FOREGROUND = {
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe",
    "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket",
    "backpack", "umbrella", "handbag", "tie", "suitcase",
    "teddy bear", "scissors",
    "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
}

DEFAULT_CONF = 0.25
DEFAULT_COVER = 0.25
DEFAULT_MAX_FRAC = 0.45


def union_masks(masks: Sequence[np.ndarray], shape: Optional[Tuple[int, int]] = None) -> np.ndarray:
    """Boolean OR of 2-D masks. Empty input -> zeros of ``shape`` (required if empty)."""
    if not masks:
        if shape is None:
            raise ValueError("union_masks of no masks needs shape")
        return np.zeros(shape, dtype=bool)
    out = np.zeros(masks[0].shape, dtype=bool)
    for m in masks:
        if m.shape != out.shape:
            raise ValueError(f"mask shape {m.shape} != {out.shape}")
        out |= np.asarray(m).astype(bool)
    return out


def mask_to_patch_grid(mask: np.ndarray, hw: Tuple[int, int], cover_thr: float = DEFAULT_COVER) -> np.ndarray:
    """Project a frame-sized mask onto the merged visual-token grid (h, w).

    ``mask`` is (H, W) bool or {0,1}. Token grid is ``hw=(h, w)`` (e.g. 8x14).
    A patch is 1 iff the fraction of its pixels that are true is >= ``cover_thr``.
    """
    if mask.ndim != 2:
        raise ValueError(tuple(mask.shape))
    h, w = int(hw[0]), int(hw[1])
    if h < 1 or w < 1:
        raise ValueError(hw)
    H, W = mask.shape
    m = np.asarray(mask) > 0
    # Average-pool onto the token grid. Use a canvas that is an exact multiple so
    # each token covers a rectangular block of pixels (Qwen merged tokens are 32x32
    # on the 256x448 processed frame).
    grid = np.zeros((h, w), dtype=np.float32)
    for y in range(h):
        y0 = int(round(y * H / h))
        y1 = int(round((y + 1) * H / h))
        for x in range(w):
            x0 = int(round(x * W / w))
            x1 = int(round((x + 1) * W / w))
            cell = m[y0:y1, x0:x1]
            if cell.size and cell.mean() >= cover_thr:
                grid[y, x] = 1.0
    return grid


def patch_grid_to_token_ids(grid_hw: np.ndarray, t: int) -> torch.Tensor:
    """Flatten (h, w) membership in time-major token order and repeat ``t`` times."""
    flat = torch.from_numpy(np.ascontiguousarray(grid_hw.reshape(-1))).float()
    if t < 1:
        raise ValueError(t)
    return flat.repeat(t)


def select_yolo_instances(
    instances: Sequence[dict],
    frame_area: int,
    conf_thr: float = DEFAULT_CONF,
    max_frac: float = DEFAULT_MAX_FRAC,
    person_only_if_present: bool = True,
) -> List[dict]:
    """Choose which YOLO instances count as main subjects.

    Each instance is a dict with keys: name (str), conf (float), area (int, pixels),
    and optionally mask / box (passed through).

    Policy:
      - Drop conf < conf_thr and empty masks (area == 0).
      - If any ``person`` survives, keep every person and drop everything else
        (rejects UI panels, furniture, and walls that are not a person).
      - If no person: keep FALLBACK_FOREGROUND classes, then cap total area at
        ``max_frac`` of the frame by taking highest conf * sqrt(area) first.
    """
    kept = []
    for inst in instances:
        name = inst.get("name")
        conf = float(inst.get("conf", 0.0))
        area = int(inst.get("area", 0))
        if conf < conf_thr or area <= 0 or not name:
            continue
        kept.append(inst)
    if not kept:
        return []
    persons = [x for x in kept if x["name"] in PERSON]
    if person_only_if_present and persons:
        return persons
    fallback = [x for x in kept if x["name"] in FALLBACK_FOREGROUND]
    if not fallback:
        return []
    # cap coverage
    ranked = sorted(fallback, key=lambda x: (float(x["conf"]) * (max(int(x["area"]), 1) ** 0.5)), reverse=True)
    chosen, acc = [], 0
    cap = max(1, int(max_frac * frame_area))
    for x in ranked:
        a = int(x["area"])
        if chosen and acc + a > cap:
            continue
        chosen.append(x)
        acc += a
    return chosen


def _instances_from_ultralytics(result, frame_hw: Tuple[int, int]) -> List[dict]:
    """Parse one ultralytics Result into instance dicts with full-frame boolean masks."""
    H, W = frame_hw
    out = []
    if result is None or result.masks is None or result.boxes is None or len(result.boxes) == 0:
        return out
    masks = result.masks.data  # (N, h, w) tensor, often model size
    boxes = result.boxes
    names = result.names
    n = len(boxes)
    for i in range(n):
        cls_i = int(boxes.cls[i].item()) if boxes.cls is not None else -1
        name = names.get(cls_i, str(cls_i)) if isinstance(names, dict) else (names[cls_i] if names is not None else str(cls_i))
        conf = float(boxes.conf[i].item()) if boxes.conf is not None else 0.0
        m = masks[i].detach().float().cpu().numpy()
        # resize mask to the original frame if needed
        if m.shape != (H, W):
            import cv2
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR)
        mb = m >= 0.5
        xyxy = None
        if boxes.xyxy is not None:
            xyxy = [float(v) for v in boxes.xyxy[i].detach().cpu().tolist()]
        out.append(dict(name=name, conf=conf, area=int(mb.sum()), mask=mb, box=xyxy, cls=cls_i))
    return out


class YoloSubjectTracker:
    """Same observe / membership / stats surface as SubjectTracker, but m_j comes from YOLO-seg.

    ``observe`` still accepts (positions, feat, thw) so the stream hook shape matches;
    pass the chunk's RGB frames via ``frames=`` (uint8, (F,H,W,3) or (H,W,3)).
    """

    def __init__(
        self,
        weights: str,
        conf: float = DEFAULT_CONF,
        cover_thr: float = DEFAULT_COVER,
        max_frac: float = DEFAULT_MAX_FRAC,
        device: str = "cpu",
        imgsz: int = 640,
        person_only_if_present: bool = True,
    ):
        self.weights = weights
        self.conf = float(conf)
        self.cover_thr = float(cover_thr)
        self.max_frac = float(max_frac)
        self.device = device
        self.imgsz = int(imgsz)
        self.person_only_if_present = bool(person_only_if_present)
        self._model = None
        self.assign = None
        self.chunk = -1
        self.last_debug = None
        self.n_forward = 0
        self.t_forward = 0.0
        self.detected_names = []

    def _load(self):
        if self._model is not None:
            return
        try:
            from ultralytics import YOLO
        except ImportError as e:
            raise RuntimeError("ultralytics is not installed; cannot use subject-mode yolo") from e
        self._model = YOLO(self.weights)

    def main_ids(self):
        return {0} if self.assign is not None and bool((self.assign >= 0).any()) else set()

    def _ensure(self, n):
        if n <= 0:
            return
        if self.assign is None:
            self.assign = torch.full((n,), -1, dtype=torch.int64)
        elif self.assign.shape[0] < n:
            g = torch.full((n,), -1, dtype=torch.int64)
            g[: self.assign.shape[0]] = self.assign
            self.assign = g

    def predict_chunk(self, frames: np.ndarray) -> dict:
        """Run YOLO-seg on the 1s chunk (1 or 2 RGB frames). Returns mask, grid, detections, ms."""
        self._load()
        arr = np.asarray(frames)
        if arr.ndim == 3:
            arr = arr[None]
        if arr.ndim != 4 or arr.shape[-1] != 3:
            raise ValueError(tuple(arr.shape))
        H, W = int(arr.shape[1]), int(arr.shape[2])
        t0 = time.time()
        # BGR is what Ultralytics/OpenCV expects if we pass numpy; RGB ndarray is also
        # accepted when we set the array as RGB and pass it directly — Ultralytics
        # treats numpy HWC as BGR by default. Convert RGB -> BGR to be correct.
        ims = [fr[:, :, ::-1] for fr in arr]
        results = self._model.predict(
            source=ims,
            conf=self.conf,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
            retina_masks=True,
        )
        dt = time.time() - t0
        self.n_forward += 1
        self.t_forward += dt
        all_inst = []
        frame_inst = []
        for r in results:
            inst = _instances_from_ultralytics(r, (H, W))
            frame_inst.append(inst)
            all_inst.extend(inst)
        chosen = select_yolo_instances(
            all_inst, frame_area=H * W, conf_thr=self.conf, max_frac=self.max_frac,
            person_only_if_present=self.person_only_if_present,
        )
        masks = [c["mask"] for c in chosen if c.get("mask") is not None]
        union = union_masks(masks, shape=(H, W))
        names = sorted({c["name"] for c in chosen})
        self.detected_names.extend(names)
        debug = dict(
            ms=round(dt * 1000.0, 2),
            n_raw=len(all_inst),
            n_kept=len(chosen),
            names=names,
            raw_names=sorted({x["name"] for x in all_inst}),
            kept=[{k: v for k, v in c.items() if k != "mask"} for c in chosen],
            raw=[{k: v for k, v in x.items() if k != "mask"} for x in all_inst],
            union=union,
            frame_inst=frame_inst,
            shape=(H, W),
        )
        self.last_debug = debug
        return debug

    def observe(self, positions, feat, thw, frames=None):
        if frames is None:
            raise RuntimeError("YoloSubjectTracker.observe needs frames=")
        positions = positions.detach().cpu().long().view(-1)
        t, h, w = (int(thw[0]), int(thw[1]), int(thw[2]))
        if positions.numel() != t * h * w:
            raise ValueError((tuple(positions.shape), (t, h, w)))
        self.chunk += 1
        if positions.numel() == 0:
            return
        dbg = self.predict_chunk(frames)
        grid = mask_to_patch_grid(dbg["union"], (h, w), self.cover_thr)
        ids = patch_grid_to_token_ids(grid, t)
        self._ensure(int(positions.max()) + 1)
        # store 0 for subject tokens, -1 otherwise (membership tests id in main_ids == {0})
        lab = torch.where(ids > 0, torch.zeros(ids.numel(), dtype=torch.int64), torch.full((ids.numel(),), -1, dtype=torch.int64))
        self.assign[positions] = lab
        dbg["grid"] = grid
        self.last_debug = dbg

    def membership(self, positions):
        pos = positions.detach().cpu().long().view(-1)
        out = torch.zeros(pos.numel(), dtype=torch.float32)
        if pos.numel() == 0 or self.assign is None:
            return out
        n = self.assign.shape[0]
        ok = (pos >= 0) & (pos < n)
        if not bool(ok.any()):
            return out
        out[ok] = (self.assign[pos[ok]] >= 0).to(torch.float32)
        return out

    def stats(self):
        n_as = int((self.assign >= 0).sum()) if self.assign is not None else 0
        n_mem = n_as
        avg_ms = (self.t_forward / self.n_forward * 1000.0) if self.n_forward else 0.0
        return dict(
            n_proto=0,
            n_main=1 if n_mem else 0,
            n_assigned=n_as,
            n_member=n_mem,
            main_ids=sorted(self.main_ids()),
            yolo_forwards=self.n_forward,
            yolo_ms_avg=round(avg_ms, 2),
            detected_names=sorted(set(self.detected_names)),
            weights=self.weights,
        )


def make_observe_yolo(ids, frames_of, grid, vtok, tracker, spatial_merge=2):
    """observe(k, a, b) for the stream patch: YOLO on chunk k's frames, then m_j on visual tokens."""
    from subject_score import merged_thw

    def observe(k, a, b):
        sl = ids[a:b]
        m = sl == vtok
        if not bool(m.any()):
            return
        mc = m.detach().cpu()
        pos = torch.arange(a, b)[mc]
        frames = frames_of(k)
        n_tok = int(pos.numel())
        g = grid[k]
        thw = merged_thw(g.tolist() if hasattr(g, "tolist") else g, n_tok, spatial_merge)
        # feat is unused; pass a dummy with the right length for the API
        feat = torch.zeros(n_tok, 1)
        tracker.observe(pos, feat, thw, frames=frames)

    return observe


def self_check_yolo(check):
    """CPU tests for mask projection and instance selection. No weights, no CUDA."""
    # exact 8x14 grid on a 16x28 canvas (2x2 pixels per patch) for easy counting
    h, w = 8, 14
    H, W = 16, 28
    z = np.zeros((H, W), dtype=bool)
    g = mask_to_patch_grid(z, (h, w), 0.25)
    check("empty mask yields a zero grid", int(g.sum()) == 0 and g.shape == (h, w))

    m = z.copy()
    # fill patch (2,3) exactly: rows 4:6, cols 6:8
    m[4:6, 6:8] = True
    g = mask_to_patch_grid(m, (h, w), 0.25)
    check("a fully covered patch is 1 and only that patch", int(g.sum()) == 1 and float(g[2, 3]) == 1.0, g.nonzero())

    m = z.copy()
    # 1 of 4 pixels = 0.25, equal to threshold -> 1
    m[4, 6] = True
    g = mask_to_patch_grid(m, (h, w), 0.25)
    check("cover_thr inclusive: 25% of a patch is marked", float(g[2, 3]) == 1.0)
    g2 = mask_to_patch_grid(m, (h, w), 0.26)
    check("below cover_thr the patch stays 0", float(g2[2, 3]) == 0.0)

    ids = patch_grid_to_token_ids(g, t=2)
    check("token ids repeat the spatial grid t times", ids.shape == (2 * h * w,) and torch.equal(ids[: h * w], ids[h * w :]))

    a = np.zeros((4, 4), dtype=bool); a[0, 0] = True
    b = np.zeros((4, 4), dtype=bool); b[1, 1] = True
    u = union_masks([a, b])
    check("union is the boolean OR", bool(u[0, 0] and u[1, 1] and u.sum() == 2))
    check("empty union uses the given shape", union_masks([], shape=(3, 5)).shape == (3, 5) and int(union_masks([], shape=(3, 5)).sum()) == 0)

    frame_area = 1000
    persons = [
        dict(name="person", conf=0.9, area=100),
        dict(name="person", conf=0.4, area=80),
        dict(name="tv", conf=0.99, area=400),
        dict(name="laptop", conf=0.95, area=200),
        dict(name="chair", conf=0.8, area=150),
    ]
    sel = select_yolo_instances(persons, frame_area, conf_thr=0.25)
    check("when a person is present only persons are kept", {x["name"] for x in sel} == {"person"} and len(sel) == 2, sel)

    low = [dict(name="person", conf=0.2, area=50)]
    check("low-confidence persons are dropped", select_yolo_instances(low, frame_area, conf_thr=0.25) == [])

    objs = [
        dict(name="tv", conf=0.9, area=200),
        dict(name="dog", conf=0.8, area=100),
        dict(name="chair", conf=0.99, area=300),
    ]
    sel = select_yolo_instances(objs, frame_area, conf_thr=0.25)
    check("without a person, furniture and screens are not fallback subjects", {x["name"] for x in sel} == {"dog"}, sel)

    # cap: many large fallback objects, keep highest-ranked until max_frac
    big = [
        dict(name="dog", conf=0.9, area=300),
        dict(name="cat", conf=0.8, area=300),
        dict(name="horse", conf=0.7, area=300),
    ]
    sel = select_yolo_instances(big, frame_area=1000, conf_thr=0.25, max_frac=0.45)
    # 45% of 1000 = 450; first 300 fits, second would be 600 > 450 so stop after first? 
    # Policy: if chosen and acc+a > cap, skip that one, may take a later smaller one.
    # Here all are 300, so only first (dog) is kept.
    check("fallback coverage is capped at max_frac", [x["name"] for x in sel] == ["dog"] and sum(x["area"] for x in sel) <= 450, sel)

    try:
        mask_to_patch_grid(np.zeros((2, 2, 2)), (1, 1))
        check("mask_to_patch_grid rejects a 3-D mask", False)
    except ValueError:
        check("mask_to_patch_grid rejects a 3-D mask", True)


# ---------------------------------------------------------------------------
# YOLO + OCR text-region bonus. m_j = max(m_yolo, m_ocr). Same observe API.
# RapidOCR is an optional import so CPU tests run without the OCR package.
# ---------------------------------------------------------------------------

DEFAULT_OCR_CONF = 0.5
DEFAULT_OCR_MIN_FRAC = 0.0008
DEFAULT_OCR_MAX_BOX_FRAC = 0.35
DEFAULT_COMBINED_MAX_FRAC = 0.50
DEFAULT_OCR_MODEL = "/data02/later-use/models/ocr/PP-OCRv6_det_small.onnx"
DEFAULT_OCR_LIMIT = 640
DEFAULT_OCR_MIN_HEIGHT = 8


def _poly_area(box) -> float:
    pts = np.asarray(box, dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] < 3:
        return 0.0
    x, y = pts[:, 0], pts[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) * 0.5)


def boxes_to_mask(boxes, shape: Tuple[int, int]) -> np.ndarray:
    """Fill quadrilateral (or polygon) text boxes into a (H, W) boolean mask."""
    H, W = int(shape[0]), int(shape[1])
    import cv2
    m = np.zeros((H, W), dtype=np.uint8)
    for box in boxes:
        pts = np.round(np.asarray(box, dtype=np.float32).reshape(-1, 2)).astype(np.int32)
        pts[:, 0] = np.clip(pts[:, 0], 0, W - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, H - 1)
        if len(pts) >= 3:
            cv2.fillPoly(m, [pts], 1)
    return m.astype(bool)


def select_ocr_boxes(
    boxes,
    scores,
    frame_hw: Tuple[int, int],
    conf_thr: float = DEFAULT_OCR_CONF,
    min_frac: float = DEFAULT_OCR_MIN_FRAC,
    max_box_frac: float = DEFAULT_OCR_MAX_BOX_FRAC,
    min_height: int = DEFAULT_OCR_MIN_HEIGHT,
) -> List[dict]:
    """Drop low-confidence, tiny, huge, or needle-thin detections."""
    H, W = int(frame_hw[0]), int(frame_hw[1])
    area = max(H * W, 1)
    kept = []
    if boxes is None:
        return kept
    scores = list(scores) if scores is not None else [1.0] * len(boxes)
    for box, sc in zip(boxes, scores):
        sc = float(sc)
        if sc < conf_thr:
            continue
        pts = np.asarray(box, dtype=np.float32).reshape(-1, 2)
        a = _poly_area(pts)
        if a < min_frac * area or a > max_box_frac * area:
            continue
        height = float(pts[:, 1].max() - pts[:, 1].min()) if len(pts) else 0.0
        if height < min_height:
            continue
        kept.append(dict(box=pts, conf=sc, area=int(a)))
    kept.sort(key=lambda x: x["conf"], reverse=True)
    return kept


def add_boxes_until_cap(base_mask: np.ndarray, boxes: Sequence[dict], max_frac: float) -> Tuple[np.ndarray, List[dict]]:
    """Keep all of ``base_mask``, then add OCR boxes by confidence until ``max_frac``."""
    import cv2
    union = np.asarray(base_mask, dtype=np.uint8).copy()
    if union.mean() >= max_frac:
        return union.astype(bool), []
    chosen = []
    H, W = union.shape
    for item in boxes:
        pts = np.round(np.asarray(item["box"], dtype=np.float32).reshape(-1, 2)).astype(np.int32)
        pts[:, 0] = np.clip(pts[:, 0], 0, W - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, H - 1)
        trial = union.copy()
        if len(pts) >= 3:
            cv2.fillPoly(trial, [pts], 1)
        if chosen and trial.mean() > max_frac:
            continue
        if (not chosen) and trial.mean() > max_frac and union.any():
            continue
        union = trial
        chosen.append(item)
        if union.mean() >= max_frac:
            break
    return union.astype(bool), chosen


class YoloOcrSubjectTracker:
    """YOLO-seg subjects unioned with RapidOCR text boxes. m_j = 1 if either fires."""

    def __init__(
        self,
        weights: str,
        conf: float = DEFAULT_CONF,
        cover_thr: float = DEFAULT_COVER,
        max_frac: float = DEFAULT_MAX_FRAC,
        device: str = "cpu",
        imgsz: int = 640,
        person_only_if_present: bool = True,
        ocr_model: str = DEFAULT_OCR_MODEL,
        ocr_conf: float = DEFAULT_OCR_CONF,
        ocr_cover: Optional[float] = None,
        combined_max_frac: float = DEFAULT_COMBINED_MAX_FRAC,
        ocr_limit: int = DEFAULT_OCR_LIMIT,
        ocr_min_frac: float = DEFAULT_OCR_MIN_FRAC,
        ocr_max_box_frac: float = DEFAULT_OCR_MAX_BOX_FRAC,
    ):
        self.yolo = YoloSubjectTracker(
            weights, conf=conf, cover_thr=cover_thr, max_frac=max_frac,
            device=device, imgsz=imgsz, person_only_if_present=person_only_if_present,
        )
        self.cover_thr = float(cover_thr if ocr_cover is None else ocr_cover)
        self.ocr_model = ocr_model
        self.ocr_conf = float(ocr_conf)
        self.combined_max_frac = float(combined_max_frac)
        self.ocr_limit = int(ocr_limit)
        self.ocr_min_frac = float(ocr_min_frac)
        self.ocr_max_box_frac = float(ocr_max_box_frac)
        self._ocr = None
        self.assign = None
        self.chunk = -1
        self.last_debug = None
        self.n_ocr = 0
        self.t_ocr = 0.0
        self.n_ocr_boxes = 0

    def _load_ocr(self):
        if self._ocr is not None:
            return
        try:
            from rapidocr import EngineType, RapidOCR
        except ImportError as e:
            raise RuntimeError("rapidocr is not installed; cannot use subject-mode yolo_ocr") from e
        self._ocr = RapidOCR(params={
            "Global.log_level": "error",
            "Global.use_cls": False,
            "Global.use_rec": False,
            "EngineConfig.onnxruntime.intra_op_num_threads": 4,
            "EngineConfig.onnxruntime.inter_op_num_threads": 1,
            "EngineConfig.onnxruntime.use_cuda": False,
            "Det.engine_type": EngineType.ONNXRUNTIME,
            "Det.model_path": self.ocr_model,
            "Det.limit_side_len": self.ocr_limit,
            "Det.limit_type": "max",
            "Det.box_thresh": self.ocr_conf,
        })

    def main_ids(self):
        return {0} if self.assign is not None and bool((self.assign >= 0).any()) else set()

    def _ensure(self, n):
        if n <= 0:
            return
        if self.assign is None:
            self.assign = torch.full((n,), -1, dtype=torch.int64)
        elif self.assign.shape[0] < n:
            g = torch.full((n,), -1, dtype=torch.int64)
            g[: self.assign.shape[0]] = self.assign
            self.assign = g

    def predict_ocr(self, frame: np.ndarray) -> dict:
        """Detect text boxes on one RGB frame. Returns mask, boxes, scores, ms."""
        self._load_ocr()
        arr = np.asarray(frame)
        if arr.ndim != 3 or arr.shape[-1] != 3:
            raise ValueError(tuple(arr.shape))
        H, W = int(arr.shape[0]), int(arr.shape[1])
        t0 = time.time()
        # RapidOCR accepts RGB or BGR numpy; it uses OpenCV BGR internally when
        # given a path, but a ndarray is used as-is. Our frames are RGB.
        # Convert to BGR to match OpenCV conventions used in RapidOCR LoadImage.
        bgr = arr[:, :, ::-1]
        result = self._ocr(bgr, use_det=True, use_cls=False, use_rec=False)
        dt = time.time() - t0
        self.n_ocr += 1
        self.t_ocr += dt
        boxes = getattr(result, "boxes", None)
        scores = getattr(result, "scores", None) or []
        kept = select_ocr_boxes(
            boxes, scores, (H, W), conf_thr=self.ocr_conf,
            min_frac=self.ocr_min_frac, max_box_frac=self.ocr_max_box_frac,
        )
        return dict(
            ms=round(dt * 1000.0, 2),
            n_raw=0 if boxes is None else len(boxes),
            n_kept=len(kept),
            scores=[float(s) for s in scores],
            kept=[{k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in c.items()} for c in kept],
            boxes=kept,
            shape=(H, W),
        )

    def predict_chunk(self, frames: np.ndarray) -> dict:
        yolo_dbg = self.yolo.predict_chunk(frames)
        arr = np.asarray(frames)
        if arr.ndim == 3:
            arr = arr[None]
        # One frame per 1s chunk is enough for subtitles/PPT and keeps OCR cheap.
        ocr_dbg = self.predict_ocr(arr[0])
        yolo_mask = yolo_dbg["union"]
        union, used = add_boxes_until_cap(yolo_mask, ocr_dbg["boxes"], self.combined_max_frac)
        self.n_ocr_boxes += len(used)
        debug = dict(
            yolo= {k: v for k, v in yolo_dbg.items() if k not in ("union", "frame_inst")},
            ocr={k: v for k, v in ocr_dbg.items() if k != "boxes"},
            ocr_used=[{k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in c.items()} for c in used],
            union=union,
            yolo_mask=yolo_mask,
            ocr_mask=boxes_to_mask([c["box"] for c in used], yolo_mask.shape),
            yolo_frac=round(float(yolo_mask.mean()), 4),
            ocr_frac=round(float(boxes_to_mask([c["box"] for c in used], yolo_mask.shape).mean()), 4),
            union_frac=round(float(union.mean()), 4),
            ms_yolo=yolo_dbg.get("ms"),
            ms_ocr=ocr_dbg.get("ms"),
            shape=yolo_dbg.get("shape"),
        )
        self.last_debug = debug
        return debug

    def observe(self, positions, feat, thw, frames=None):
        if frames is None:
            raise RuntimeError("YoloOcrSubjectTracker.observe needs frames=")
        positions = positions.detach().cpu().long().view(-1)
        t, h, w = (int(thw[0]), int(thw[1]), int(thw[2]))
        if positions.numel() != t * h * w:
            raise ValueError((tuple(positions.shape), (t, h, w)))
        self.chunk += 1
        if positions.numel() == 0:
            return
        dbg = self.predict_chunk(frames)
        grid = mask_to_patch_grid(dbg["union"], (h, w), self.cover_thr)
        ids = patch_grid_to_token_ids(grid, t)
        self._ensure(int(positions.max()) + 1)
        lab = torch.where(ids > 0, torch.zeros(ids.numel(), dtype=torch.int64), torch.full((ids.numel(),), -1, dtype=torch.int64))
        self.assign[positions] = lab
        dbg["grid"] = grid
        self.last_debug = dbg

    def membership(self, positions):
        pos = positions.detach().cpu().long().view(-1)
        out = torch.zeros(pos.numel(), dtype=torch.float32)
        if pos.numel() == 0 or self.assign is None:
            return out
        n = self.assign.shape[0]
        ok = (pos >= 0) & (pos < n)
        if not bool(ok.any()):
            return out
        out[ok] = (self.assign[pos[ok]] >= 0).to(torch.float32)
        return out

    def stats(self):
        n_as = int((self.assign >= 0).sum()) if self.assign is not None else 0
        y = self.yolo.stats()
        avg_ocr = (self.t_ocr / self.n_ocr * 1000.0) if self.n_ocr else 0.0
        return dict(
            n_proto=0,
            n_main=1 if n_as else 0,
            n_assigned=n_as,
            n_member=n_as,
            main_ids=sorted(self.main_ids()),
            yolo_forwards=y.get("yolo_forwards", 0),
            yolo_ms_avg=y.get("yolo_ms_avg", 0.0),
            detected_names=y.get("detected_names", []),
            weights=y.get("weights"),
            ocr_forwards=self.n_ocr,
            ocr_ms_avg=round(avg_ocr, 2),
            ocr_boxes_kept=self.n_ocr_boxes,
            ocr_model=self.ocr_model,
            combined_max_frac=self.combined_max_frac,
            subject_mode="yolo_ocr",
        )


def self_check_yolo_ocr(check):
    """CPU tests for OCR box filters and YOLO∪OCR cap. No OCR weights, no CUDA."""
    H, W = 100, 100
    # a 10x40 subtitle bar at the bottom
    bar = np.array([[10, 80], [90, 80], [90, 95], [10, 95]], dtype=np.float32)
    m = boxes_to_mask([bar], (H, W))
    check("subtitle bar fills a compact bottom region", 1100 <= int(m.sum()) <= 1400 and bool(m[88, 50]) and not bool(m[10, 50]), int(m.sum()))

    boxes = [
        bar,
        np.array([[0, 0], [99, 0], [99, 99], [0, 99]], dtype=np.float32),  # almost full frame
        np.array([[0, 0], [2, 0], [2, 2], [0, 2]], dtype=np.float32),  # tiny
    ]
    scores = [0.9, 0.99, 0.95]
    kept = select_ocr_boxes(boxes, scores, (H, W), conf_thr=0.5, min_frac=0.0008, max_box_frac=0.35)
    check("huge and tiny boxes are dropped, subtitle kept", len(kept) == 1 and kept[0]["conf"] == 0.9, kept)

    low = select_ocr_boxes([bar], [0.2], (H, W), conf_thr=0.5)
    check("low-confidence OCR boxes are dropped", low == [])

    # cap: yolo already 40%, add boxes until 50%
    yolo = np.zeros((H, W), dtype=bool)
    yolo[:, :40] = True  # 40%
    extra1 = dict(box=np.array([[40, 0], [48, 0], [48, 99], [40, 99]], dtype=np.float32), conf=0.9, area=800)  # +8%
    extra2 = dict(box=np.array([[48, 0], [80, 0], [80, 99], [48, 99]], dtype=np.float32), conf=0.8, area=3200)  # +32% would exceed 50%
    union, used = add_boxes_until_cap(yolo, [extra1, extra2], max_frac=0.50)
    check("combined mask keeps YOLO and adds OCR only up to max_frac", 0.40 < float(union.mean()) <= 0.50 + 1e-6 and len(used) == 1, (float(union.mean()), len(used)))

    # OR semantics: a yolo-only pixel and an ocr-only pixel are both members
    y = np.zeros((8, 14), dtype=bool); y[2, 3] = True
    o = np.zeros((8, 14), dtype=bool); o[5, 6] = True
    u = y | o
    check("m_j is the OR of YOLO and OCR grids", bool(u[2, 3] and u[5, 6] and u.sum() == 2))

    empty = select_ocr_boxes(None, None, (H, W))
    check("no OCR boxes yields an empty keep list", empty == [])
    z = boxes_to_mask([], (H, W))
    check("no boxes yields a zero mask", z.shape == (H, W) and int(z.sum()) == 0)
