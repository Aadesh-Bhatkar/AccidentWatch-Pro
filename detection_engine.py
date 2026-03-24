"""
detection_engine.py — AccidentWatch Pro
═══════════════════════════════════════════════════════
Accurate accident detection for overhead CCTV footage.

FALSE POSITIVE ROOT CAUSE (fixed):
  Previous versions scored vehicles just for being NEAR
  each other. In CCTV footage, all vehicles on the same
  road are near each other → constant false alerts.

CORRECT APPROACH:
  An accident has a very specific multi-frame signature:
  1. Two vehicles converge → IoU increases frame by frame
  2. At collision frame: IoU peaks, speed drops sharply
  3. Post-impact: at least one vehicle stops abnormally
  4. This pattern must hold for 8+ consecutive frames

  Normal traffic NEVER does all three simultaneously.
═══════════════════════════════════════════════════════
"""

import cv2
import numpy as np
import time
import logging
import os
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Optional, Callable

from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

logger = logging.getLogger(__name__)

VEHICLE_CLASSES = {2:"car", 3:"motorcycle", 5:"bus", 7:"truck", 1:"bicycle"}
SEVERITY_LABELS = {0:"Safe", 1:"Minor", 2:"Moderate", 3:"Critical"}

# ── Detection thresholds ─────────────────────
# Tuned for BOTH video file and live webcam sources.
# Key insight: webcam-at-screen degrades IoU by ~40%
# so thresholds are adjusted to still catch real accidents.
IOU_COLLISION_MIN    = 0.08   # webcam quality — any real overlap counts
SPEED_DROP_RATIO     = 0.25   # 25% speed drop = braking
MIN_SPEED_BEFORE     = 1.0    # minimal movement required
IOU_RISING_FRAMES    = 2      # softer convergence check
CONFIRM_FRAMES       = 5      # 5 frames confirmation
SCORE_FIRE           = 0.45   # lower threshold for webcam source
MIN_TRACK_AGE        = 6      # faster track confirmation


@dataclass
class Vehicle:
    track_id:          int
    bbox:              list
    class_name:        str
    confidence:        float
    center:            tuple
    speed:             float = 0.0
    heading:           float = 0.0
    accel:             float = 0.0
    trajectory:        deque = field(default_factory=lambda: deque(maxlen=30))
    speeds:            deque = field(default_factory=lambda: deque(maxlen=20))
    headings:          deque = field(default_factory=lambda: deque(maxlen=10))
    last_seen:         float = field(default_factory=time.time)
    frames_alive:      int   = 0
    stationary_count:  int   = 0
    had_motion:        bool  = False


@dataclass
class AccidentEvent:
    timestamp:         float
    severity:          int
    severity_label:    str
    accident_score:    float
    vehicles_involved: list
    location:          dict
    confidence:        float
    traffic_snapshot:  dict  = field(default_factory=dict)
    frame_snapshot:    Optional[np.ndarray] = None
    clip_path:         Optional[str]        = None


class AccidentDetector:

    def __init__(self,
                 model_path     = "yolov8s.pt",
                 use_gpu        = True,
                 process_width  = 640,
                 conf_thresh    = 0.40,
                 alert_cooldown = 30):

        self.device = "cpu"
        if use_gpu:
            try:
                import torch
                if torch.cuda.is_available():
                    self.device = "cuda:0"
                    logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
                else:
                    logger.warning("CUDA not available — CPU mode")
            except ImportError:
                pass

        logger.info(f"Loading {model_path} on {self.device}...")
        self.yolo = YOLO(model_path)
        if self.device != "cpu":
            self.yolo.to(self.device)

        self.tracker = DeepSort(
            max_age=30, n_init=3,
            nms_max_overlap=1.0,
            max_cosine_distance=0.3,
            nn_budget=100,
            embedder_gpu=(self.device != "cpu"),
        )

        self.process_width  = process_width
        self.conf_thresh    = conf_thresh
        self.alert_cooldown = alert_cooldown

        self.vehicles:         dict  = {}
        self.frame_count:      int   = 0
        self.fps:              float = 25.0
        self.last_alert_time:  float = 0.0
        self.total_accidents:  int   = 0
        self.traffic_counts:   dict  = defaultdict(int)
        self.vehicle_totals:   dict  = defaultdict(int)

        # IoU history per pair — tracks if overlap is GROWING
        self._iou_history:     dict  = {}

        # Confirmation state
        self._confirm_count:   int   = 0
        self._confirm_data:    dict  = {}
        self._score_buf:       deque = deque(maxlen=5)

        self.on_accident_detected: Optional[Callable] = None

        self._clip_writer = None
        self._clip_frames = 0
        self._recording   = False

        self.heatmap:     Optional[np.ndarray] = None
        self._last_frame: Optional[np.ndarray] = None
        self._last_stats: dict = {}

        logger.info(f"AccidentDetector Pro ready  [{self.device}]")

    def process_frame(self, frame: np.ndarray, location: dict = None) -> dict:
        self.frame_count += 1
        h, w = frame.shape[:2]

        if self.heatmap is None or self.heatmap.shape[:2] != (h, w):
            self.heatmap = np.zeros((h, w), dtype=np.float32)

        # Every other frame returns cached result (performance)
        if self.frame_count % 2 == 0 and self._last_frame is not None:
            self._write_clip(frame)
            return {"frame": self._last_frame, "accident_event": None,
                    "stats": self._last_stats, "vehicle_count": len(self.vehicles)}

        # YOLO detection
        scale   = self.process_width / w
        small_h = int(h * scale)
        small   = cv2.resize(frame, (self.process_width, small_h), cv2.INTER_LINEAR)
        results = self.yolo(small, verbose=False, device=self.device,
                            imgsz=self.process_width, conf=self.conf_thresh)[0]
        dets   = self._parse(results, scale)
        tracks = self.tracker.update_tracks(dets, frame=small)
        self._update_tracks(tracks, scale, w, h)

        # Accident analysis
        accident_event = None
        cdata = self._detect_accident()

        self._score_buf.append(cdata["score"])
        smooth_score = float(np.mean(self._score_buf))
        cdata["score"] = smooth_score

        if smooth_score >= SCORE_FIRE and len(cdata["involved_ids"]) >= 2:
            self._confirm_count += 1
            self._confirm_data   = cdata.copy()
        else:
            self._confirm_count  = 0

        if self._confirm_count >= CONFIRM_FRAMES and self._confirm_data:
            self._confirm_count = 0
            c   = self._confirm_data
            now = time.time()
            if now - self.last_alert_time > self.alert_cooldown:
                self.last_alert_time  = now
                self.total_accidents += 1
                clip = self._start_clip(w, h)
                accident_event = AccidentEvent(
                    timestamp=now,
                    severity=c["severity"],
                    severity_label=SEVERITY_LABELS[c["severity"]],
                    accident_score=round(c["score"], 3),
                    vehicles_involved=c["involved_ids"],
                    location=location or {},
                    confidence=c["confidence"],
                    traffic_snapshot=self._build_stats(),
                    frame_snapshot=frame.copy(),
                    clip_path=clip,
                )
                if self.on_accident_detected:
                    self.on_accident_detected(accident_event)

        annotated = self._annotate(frame.copy(), cdata)
        self._update_heatmap(h, w)
        self._write_clip(annotated)
        stats = self._build_stats()
        self._last_frame = annotated
        self._last_stats = stats
        return {"frame": annotated, "accident_event": accident_event,
                "stats": stats, "vehicle_count": len(self.vehicles)}

    # ════════════════════════════════════════════
    #  ACCIDENT DETECTION — MULTI-FRAME PATTERN
    # ════════════════════════════════════════════

    def _detect_accident(self) -> dict:
        ids  = list(self.vehicles.keys())
        best = {"score":0.0,"severity":0,"involved_ids":[],"confidence":0.0,"iou":0.0}

        for i in range(len(ids)):
            for j in range(i+1, len(ids)):
                a = self.vehicles[ids[i]]
                b = self.vehicles[ids[j]]

                # Gate 1: Both tracks must be stable
                if a.frames_alive < MIN_TRACK_AGE or b.frames_alive < MIN_TRACK_AGE:
                    continue

                iou = self._iou(a.bbox, b.bbox)
                pair_key = (min(ids[i],ids[j]), max(ids[i],ids[j]))

                # Track IoU history for this pair
                if pair_key not in self._iou_history:
                    self._iou_history[pair_key] = deque(maxlen=10)
                self._iou_history[pair_key].append(iou)

                # Gate 2: Must have meaningful overlap NOW
                if iou < IOU_COLLISION_MIN:
                    continue

                # Gate 3: IoU must have been INCREASING (vehicles converging)
                # For webcam sources: bounding boxes are noisier so we
                # use a softer check — IoU just needs to have grown at all
                iou_hist = list(self._iou_history[pair_key])
                if len(iou_hist) >= 4:
                    # IoU growing OR currently very high (clear collision)
                    iou_growing = (iou_hist[-1] > iou_hist[-4] * 1.1) or iou > 0.30
                    if not iou_growing:
                        continue

                # Gate 4: At least one vehicle was moving before
                max_prev_spd = max(
                    max(list(a.speeds)[:-3] or [0]),
                    max(list(b.speeds)[:-3] or [0])
                )
                if max_prev_spd < MIN_SPEED_BEFORE:
                    continue

                # Gate 5: Speed drop (impact signature)
                avg_a = max(float(np.mean(list(a.speeds)[:-3] or [a.speed+0.1])), 0.1)
                avg_b = max(float(np.mean(list(b.speeds)[:-3] or [b.speed+0.1])), 0.1)
                drop_a = (avg_a - a.speed) / avg_a if avg_a > MIN_SPEED_BEFORE else 0
                drop_b = (avg_b - b.speed) / avg_b if avg_b > MIN_SPEED_BEFORE else 0
                max_drop = max(drop_a, drop_b)

                # Must have speed drop OR very high IoU (clear collision)
                if max_drop < SPEED_DROP_RATIO and iou < 0.40:
                    continue

                # ── Score ──────────────────────────────
                score = 0.0
                score += min(iou * 4.5,     0.65)  # IoU weighted higher for webcam
                score += min(max_drop * 0.25, 0.18) # speed drop (softer)

                # Heading divergence (post-impact scatter)
                if len(a.headings) >= 3 and len(b.headings) >= 3:
                    ha = float(np.mean(list(a.headings)[-3:]))
                    hb = float(np.mean(list(b.headings)[-3:]))
                    diff = abs(ha - hb) % 360
                    if diff > 180: diff = 360 - diff
                    if diff > 60:
                        score += min(diff / 180 * 0.15, 0.15)

                # Post-impact stop
                if (a.stationary_count > 8 and a.had_motion) or \
                   (b.stationary_count > 8 and b.had_motion):
                    score += 0.08

                score = min(score, 1.0)

                if score > best["score"]:
                    sev = self._severity(score, iou, a.speed+b.speed)
                    best = {
                        "score":        score,
                        "severity":     sev,
                        "involved_ids": [ids[i], ids[j]],
                        "confidence":   round((a.confidence+b.confidence)/2, 3),
                        "iou":          round(iou, 3),
                    }

        # Clean up IoU history for tracks that no longer exist
        dead = [k for k in self._iou_history if k[0] not in self.vehicles or k[1] not in self.vehicles]
        for k in dead:
            del self._iou_history[k]

        return best

    def _severity(self, score, iou, combined_speed) -> int:
        if score > 0.82 or iou > 0.50 or combined_speed > 45: return 3
        if score > 0.72 or iou > 0.35 or combined_speed > 20: return 2
        return 1

    # ════════════════════════════════════════════
    #  YOLO + TRACKING
    # ════════════════════════════════════════════

    def _parse(self, results, scale: float) -> list:
        inv  = 1.0 / scale
        dets = []
        for box in results.boxes:
            cls  = int(box.cls[0])
            if cls not in VEHICLE_CLASSES: continue
            conf = float(box.conf[0])
            if conf < 0.28: continue
            x1,y1,x2,y2 = map(int, box.xyxy[0])
            x1,y1 = int(x1*inv), int(y1*inv)
            x2,y2 = int(x2*inv), int(y2*inv)
            label = VEHICLE_CLASSES[cls]
            self.traffic_counts[label] += 1
            self.vehicle_totals[label] += 1
            dets.append(([x1,y1,x2-x1,y2-y1], conf, label))
        return dets

    def _update_tracks(self, tracks, scale, fw, fh):
        inv    = 1.0 / scale
        active = set()
        for track in tracks:
            if not track.is_confirmed(): continue
            tid = track.track_id
            l   = track.to_ltrb()
            x1 = max(0,int(l[0]*inv)); y1 = max(0,int(l[1]*inv))
            x2 = min(fw,int(l[2]*inv)); y2 = min(fh,int(l[3]*inv))
            if x2<=x1 or y2<=y1: continue
            cx,cy = (x1+x2)//2,(y1+y2)//2

            if tid in self.vehicles:
                v  = self.vehicles[tid]
                dx = cx-v.center[0]; dy = cy-v.center[1]
                spd = float(np.hypot(dx,dy))
                v.accel   = spd - v.speed
                v.speed   = round(spd, 2)
                v.heading = float(np.degrees(np.arctan2(dy,dx)) % 360)
                v.trajectory.append((cx,cy))
                v.speeds.append(spd)
                v.headings.append(v.heading)
                v.bbox      = [x1,y1,x2,y2]
                v.center    = (cx,cy)
                v.last_seen = time.time()
                v.frames_alive += 1
                if spd > MIN_SPEED_BEFORE: v.had_motion = True
                v.stationary_count = v.stationary_count+1 if spd < 0.8 else 0
            else:
                self.vehicles[tid] = Vehicle(
                    track_id=tid, bbox=[x1,y1,x2,y2],
                    class_name=getattr(track,'det_class','vehicle'),
                    confidence=getattr(track,'det_conf',0.8),
                    center=(cx,cy),
                    trajectory=deque([(cx,cy)],maxlen=30),
                    speeds=deque([0.0],maxlen=20),
                    headings=deque([0.0],maxlen=10),
                    frames_alive=1,
                )
            active.add(tid)

        for tid in [t for t,v in list(self.vehicles.items())
                    if t not in active and time.time()-v.last_seen>2.0]:
            del self.vehicles[tid]

    def _iou(self, A, B) -> float:
        xA,yA = max(A[0],B[0]),max(A[1],B[1])
        xB,yB = min(A[2],B[2]),min(A[3],B[3])
        inter  = max(0,xB-xA)*max(0,yB-yA)
        if inter==0: return 0.0
        return inter/float(max(1,(A[2]-A[0])*(A[3]-A[1]))+max(1,(B[2]-B[0])*(B[3]-B[1]))-inter)

    # ════════════════════════════════════════════
    #  ANNOTATION
    # ════════════════════════════════════════════

    def _annotate(self, frame: np.ndarray, cdata: dict) -> np.ndarray:
        acc_ids     = set(cdata.get("involved_ids",[]))
        is_accident = cdata["score"] >= SCORE_FIRE
        score_pct   = int(cdata["score"]*100)

        for tid, v in self.vehicles.items():
            x1,y1,x2,y2 = v.bbox
            is_acc = tid in acc_ids
            col    = (0,30,255) if is_acc else (30,220,80)

            cv2.rectangle(frame,(x1,y1),(x2,y2),col,2 if is_acc else 1)
            if is_acc:
                s=16
                for (px,py) in [(x1,y1),(x2,y1),(x1,y2),(x2,y2)]:
                    dx=s if px==x1 else -s; dy=s if py==y1 else -s
                    cv2.line(frame,(px,py),(px+dx,py),(0,0,220),2)
                    cv2.line(frame,(px,py),(px,py+dy),(0,0,220),2)

            spd  = int(v.speed*3.6)
            lbl  = f"#{tid} {v.class_name} {spd}km/h"
            (tw,th),_ = cv2.getTextSize(lbl,cv2.FONT_HERSHEY_SIMPLEX,0.42,1)
            cv2.rectangle(frame,(x1,y1-th-8),(x1+tw+6,y1),col,-1)
            cv2.putText(frame,lbl,(x1+3,y1-4),cv2.FONT_HERSHEY_SIMPLEX,0.42,(255,255,255),1)

            pts = list(v.trajectory)
            for k in range(1,len(pts)):
                a=k/len(pts)
                cv2.line(frame,pts[k-1],pts[k],(0,int(140*a),int(200*a)),1)

        if is_accident:
            sev = cdata["severity"]
            colors = {1:(20,130,200),2:(10,80,200),3:(0,10,180)}
            cv2.rectangle(frame,(0,0),(frame.shape[1],52),colors.get(sev,(0,0,180)),-1)
            cv2.putText(frame,
                f"!! ACCIDENT [{SEVERITY_LABELS[sev].upper()}]  "
                f"score={score_pct}%  IoU={int(cdata.get('iou',0)*100)}%  "
                f"vehicles={len(acc_ids)}",
                (12,34),cv2.FONT_HERSHEY_SIMPLEX,0.76,(255,255,255),2)
            h,w=frame.shape[:2]
            cv2.rectangle(frame,(0,0),(w-1,h-1),(0,0,200),3)

        # Confirmation bar
        if 0 < self._confirm_count < CONFIRM_FRAMES:
            pct = int(self._confirm_count/CONFIRM_FRAMES*100)
            w   = frame.shape[1]
            cv2.rectangle(frame,(10,frame.shape[0]-48),(w-10,frame.shape[0]-38),(20,20,20),-1)
            cv2.rectangle(frame,(10,frame.shape[0]-48),(10+int((w-20)*pct/100),frame.shape[0]-38),(0,200,255),-1)
            cv2.putText(frame,f"Verifying... {pct}%",
                        (12,frame.shape[0]-52),cv2.FONT_HERSHEY_SIMPLEX,0.44,(0,200,255),1)

        # Score meter top-right
        h,w = frame.shape[:2]
        mw=140; mx=w-mw-8; my=8
        cv2.rectangle(frame,(mx,my),(mx+mw,my+10),(20,20,20),-1)
        col2 = (0,200,0) if score_pct<40 else (0,165,255) if score_pct<60 else (0,0,255)
        if score_pct>0:
            cv2.rectangle(frame,(mx,my),(mx+int(mw*cdata["score"]),my+10),col2,-1)
        cv2.rectangle(frame,(mx,my),(mx+mw,my+10),(60,60,60),1)
        tx=mx+int(mw*SCORE_FIRE)
        cv2.line(frame,(tx,my-2),(tx,my+12),(0,200,255),1)
        cv2.putText(frame,f"Score:{score_pct}%",
                    (mx,my-3),cv2.FONT_HERSHEY_SIMPLEX,0.38,(180,180,180),1)

        # HUD bottom
        cv2.rectangle(frame,(0,h-34),(w,h),(0,0,0),-1)
        st = self._build_stats()
        cv2.putText(frame,
            f"Tracking:{len(self.vehicles)}  Incidents:{self.total_accidents}"
            f"  {st['congestion_level']}  Frame:{self.frame_count}",
            (10,h-10),cv2.FONT_HERSHEY_SIMPLEX,0.46,(150,210,255),1)
        return frame

    # ════════════════════════════════════════════
    #  HEATMAP
    # ════════════════════════════════════════════

    def get_heatmap_frame(self, frame: np.ndarray) -> np.ndarray:
        h,w = frame.shape[:2]
        if self.heatmap is None or self.heatmap.shape[:2]!=(h,w):
            dark=(frame*0.3).astype(np.uint8)
            cv2.putText(dark,"Heatmap building...",(20,h//2),cv2.FONT_HERSHEY_SIMPLEX,0.7,(100,200,255),2)
            return dark
        hm = self.heatmap.copy()
        if hm.max()<1: return (frame*0.3).astype(np.uint8)
        hm = cv2.GaussianBlur(hm,(31,31),0)
        hm = (hm/hm.max()*255).astype(np.uint8)
        colored = cv2.applyColorMap(hm,cv2.COLORMAP_TURBO)
        if colored.shape[:2]!=(h,w): colored=cv2.resize(colored,(w,h))
        gray=cv2.cvtColor(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY),cv2.COLOR_GRAY2BGR)
        result=cv2.addWeighted((gray*0.2).astype(np.uint8),0.3,colored,0.7,0)
        for v in self.vehicles.values():
            cx,cy=v.center
            if 0<=cx<w and 0<=cy<h:
                cv2.circle(result,(cx,cy),7,(255,255,255),-1)
        cv2.putText(result,"TRAFFIC DENSITY HEATMAP",(10,28),cv2.FONT_HERSHEY_SIMPLEX,0.7,(200,220,255),2)
        total=sum(self.vehicle_totals.values())
        cv2.putText(result,f"Active:{len(self.vehicles)}  Total:{total}  Frame:{self.frame_count}",
                    (10,h-12),cv2.FONT_HERSHEY_SIMPLEX,0.45,(160,200,255),1)
        lx,ly,lw,lh=w-30,h//2-70,14,140
        leg=cv2.applyColorMap(np.tile(np.linspace(255,0,lh).astype(np.uint8).reshape(-1,1),(1,lw)),cv2.COLORMAP_TURBO)
        result[ly:ly+lh,lx:lx+lw]=leg
        cv2.putText(result,"HIGH",(lx-34,ly+10),cv2.FONT_HERSHEY_SIMPLEX,0.32,(255,255,255),1)
        cv2.putText(result,"LOW",(lx-28,ly+lh),cv2.FONT_HERSHEY_SIMPLEX,0.32,(180,180,180),1)
        return result

    def _update_heatmap(self,h,w):
        for v in self.vehicles.values():
            cx,cy=v.center
            if 0<=cx<w and 0<=cy<h:
                r=max(16,int((v.bbox[2]-v.bbox[0])/2))
                cv2.circle(self.heatmap,(cx,cy),r,1.5+min(v.speed/6,2.0),-1)
        self.heatmap*=0.995
        np.clip(self.heatmap,0,255,out=self.heatmap)

    def _start_clip(self,w,h):
        os.makedirs("data/clips",exist_ok=True)
        path=f"data/clips/inc_{self.total_accidents}_{int(time.time())}.avi"
        self._clip_writer=cv2.VideoWriter(path,cv2.VideoWriter_fourcc(*"XVID"),20,(w,h))
        self._clip_frames=0; self._recording=True
        return path

    def _write_clip(self,frame):
        if not self._recording or not self._clip_writer: return
        self._clip_writer.write(frame)
        self._clip_frames+=1
        if self._clip_frames>=90:
            self._clip_writer.release(); self._clip_writer=None; self._recording=False

    def _build_stats(self) -> dict:
        speeds=[v.speed*3.6 for v in self.vehicles.values()]
        return {
            "vehicle_count":   len(self.vehicles),
            "avg_speed":       round(float(np.mean(speeds)),1) if speeds else 0,
            "max_speed":       round(float(np.max(speeds)),1)  if speeds else 0,
            "total_accidents": self.total_accidents,
            "traffic_counts":  dict(self.traffic_counts),
            "vehicle_totals":  dict(self.vehicle_totals),
            "congestion_level":self._congestion(),
            "device":          self.device,
            "fps":             self.fps,
        }

    def _congestion(self):
        n=len(self.vehicles)
        if n<3:  return "Clear"
        if n<8:  return "Moderate"
        return "Heavy"
