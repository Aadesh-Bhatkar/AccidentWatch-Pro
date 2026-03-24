"""app.py — AccidentWatch Pro"""
import os, cv2, time, threading, logging, platform
from datetime import datetime
from pathlib import Path

from flask import Flask, render_template, Response, jsonify, request
from flask_socketio import SocketIO, emit
from dotenv import load_dotenv

from detection_engine import AccidentDetector
from alerts.alert_manager import AlertManager

load_dotenv()
logging.basicConfig(level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY","aw_pro")
app.config["MAX_CONTENT_LENGTH"] = 2*1024*1024*1024
socketio = SocketIO(app,cors_allowed_origins="*",async_mode="threading")

# Config
USE_GPU     = os.getenv("USE_GPU","True").lower()=="true"
YOLO_MODEL  = os.getenv("YOLO_MODEL","yolov8s.pt")
PROC_WIDTH  = int(os.getenv("PROCESS_WIDTH",640))
CONF_THRESH = float(os.getenv("CONFIDENCE_THRESHOLD",0.40))
COOLDOWN    = int(os.getenv("ALERT_COOLDOWN_SECONDS",30))

# Location from .env (reliable, user-set)
LOCATION = {
    "lat":    float(os.getenv("LOCATION_LAT",20.9320)),
    "lng":    float(os.getenv("LOCATION_LNG",77.7523)),
    "name":   os.getenv("LOCATION_NAME","Amravati, Maharashtra, India"),
    "cam_id": os.getenv("LOCATION_CAMERA_ID","CAM-01"),
}
logger.info(f"📍 Location: {LOCATION['name']} ({LOCATION['lat']}, {LOCATION['lng']})")

detector  = AccidentDetector(
    model_path=YOLO_MODEL, use_gpu=USE_GPU,
    process_width=PROC_WIDTH, conf_thresh=CONF_THRESH,
    alert_cooldown=COOLDOWN)
alert_mgr    = AlertManager()
incident_log = []

# Video state
_src_lock   = threading.Lock()
_src_event  = threading.Event()
_vsrc       = int(os.getenv("VIDEO_SOURCE","0")) if os.getenv("VIDEO_SOURCE","0").isdigit() else os.getenv("VIDEO_SOURCE","0")
_src_type   = "webcam" if isinstance(_vsrc,int) else "video"
_src_name   = "Live Camera" if isinstance(_vsrc,int) else Path(str(_vsrc)).name

_frame_lock = threading.Lock()
_live_frame = None
_hmap_frame = None
_fps_times  = []
_live_fps   = 0.0
TARGET_FPS  = 25


def _set_src(src, stype, sname):
    global _vsrc,_src_type,_src_name
    with _src_lock:
        _vsrc=src; _src_type=stype; _src_name=sname
    _src_event.set()


def _open_cap():
    with _src_lock: src=_vsrc
    if isinstance(src,int):
        cap = cv2.VideoCapture(src,cv2.CAP_DSHOW) if platform.system()=="Windows" else cv2.VideoCapture(src)
    else:
        cap = cv2.VideoCapture(str(src))
    if cap and cap.isOpened():
        if isinstance(src,int):
            cap.set(cv2.CAP_PROP_FOURCC,cv2.VideoWriter_fourcc('M','J','P','G'))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
            cap.set(cv2.CAP_PROP_FPS,30)
            cap.set(cv2.CAP_PROP_BUFFERSIZE,1)
            time.sleep(0.5)
        fps=cap.get(cv2.CAP_PROP_FPS) or 30
        detector.fps=min(float(fps),30.0)
        w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        logger.info(f"✅ Capture: {src}  {w}x{h}  {fps:.0f}fps")
    else:
        logger.error(f"❌ Cannot open: {src}")
    return cap


def on_accident(event):
    global incident_log
    snap_url=None
    if event.frame_snapshot is not None:
        snap_dir=Path("static/snapshots"); snap_dir.mkdir(parents=True,exist_ok=True)
        fname=f"inc_{len(incident_log)+1}_{int(event.timestamp)}.jpg"
        cv2.imwrite(str(snap_dir/fname),event.frame_snapshot)
        snap_url=f"/static/snapshots/{fname}"

    loc  = event.location
    lat  = loc.get("lat",LOCATION["lat"]); lng=loc.get("lng",LOCATION["lng"])
    name = loc.get("name",LOCATION["name"])
    maps = f"https://maps.google.com/?q={lat},{lng}"
    ta   = getattr(event,"traffic_snapshot",None) or detector._build_stats()

    inc={
        "id":len(incident_log)+1,
        "timestamp":datetime.fromtimestamp(event.timestamp).strftime("%H:%M:%S"),
        "date":datetime.fromtimestamp(event.timestamp).strftime("%d %b %Y"),
        "severity":event.severity,
        "severity_label":event.severity_label,
        "accident_score":round(getattr(event,"accident_score",0.75)*100,1),
        "confidence":round(event.confidence*100,1),
        "vehicles_involved":len(event.vehicles_involved),
        "location_name":name, "lat":lat, "lng":lng,
        "maps_url":maps, "snapshot_url":snap_url,
        "traffic":{
            "vehicle_count":ta.get("vehicle_count",0),
            "congestion_level":ta.get("congestion_level","?"),
            "avg_speed":ta.get("avg_speed",0),
            "max_speed":ta.get("max_speed",0),
            "traffic_counts":ta.get("traffic_counts",{}),
        },
    }
    incident_log.append(inc)
    if len(incident_log)>300: incident_log.pop(0)
    socketio.emit("accident_alert",inc)
    threading.Thread(target=alert_mgr.send_alert,args=(event,ta),daemon=True).start()
    if event.severity==3:
        threading.Thread(target=alert_mgr.send_voice_call,args=(event,),daemon=True).start()
    logger.info(f"INCIDENT #{inc['id']} | {event.severity_label} | {name} | {maps}")


detector.on_accident_detected=on_accident


def processing_loop():
    global _live_frame,_hmap_frame,_live_fps
    logger.info("Processing loop started")
    cap=_open_cap(); delay=1.0/TARGET_FPS
    while True:
        t0=time.perf_counter()
        if _src_event.is_set():
            _src_event.clear()
            if cap: cap.release()
            cap=_open_cap(); detector.heatmap=None; continue

        ret,frame = cap.read() if (cap and cap.isOpened()) else (False,None)
        if not ret or frame is None:
            with _src_lock: src=_vsrc
            if isinstance(src,str) and Path(src).exists():
                cap.set(cv2.CAP_PROP_POS_FRAMES,0); time.sleep(0.05)
            else:
                for _ in range(5): cap.grab()
                ret,frame=cap.read()
                if not ret or frame is None:
                    if cap: cap.release()
                    time.sleep(1.0); cap=_open_cap()
            continue

        try:
            result=detector.process_frame(frame,location=LOCATION)
        except Exception as e:
            logger.error(f"Detection: {e}"); time.sleep(0.05); continue

        with _frame_lock:
            _live_frame=result["frame"].copy()
            _hmap_frame=detector.get_heatmap_frame(frame.copy())

        now=time.perf_counter(); _fps_times.append(now)
        if len(_fps_times)>30: _fps_times.pop(0)
        if len(_fps_times)>=2:
            _live_fps=round(len(_fps_times)/(_fps_times[-1]-_fps_times[0]+1e-9),1)
            detector.fps=_live_fps

        if detector.frame_count%20==0:
            with _src_lock: st=_src_type; sn=_src_name
            s=result["stats"]; s.update({"live_fps":_live_fps,"source":st,"source_name":sn,"location":LOCATION})
            try: socketio.emit("stats_update",s)
            except: pass

        time.sleep(max(0,delay-(time.perf_counter()-t0)))


threading.Thread(target=processing_loop,daemon=True,name="Detection").start()


def _enc(f):
    _,buf=cv2.imencode(".jpg",f,[cv2.IMWRITE_JPEG_QUALITY,82])
    return b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"+buf.tobytes()+b"\r\n"

def _gen_live():
    while True:
        with _frame_lock: f=_live_frame
        if f is not None: yield _enc(f)
        time.sleep(1/TARGET_FPS)

def _gen_hmap():
    while True:
        with _frame_lock: f=_hmap_frame
        if f is not None: yield _enc(f)
        time.sleep(1/10)


@app.route("/")
def index():
    return render_template("dashboard.html",location=LOCATION,device=detector.device,model=YOLO_MODEL)

@app.route("/video_feed")
def video_feed():
    return Response(_gen_live(),mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/heatmap_feed")
def heatmap_feed():
    return Response(_gen_hmap(),mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/upload_video",methods=["POST"])
def upload_video():
    if "video" not in request.files: return jsonify({"error":"No file"}),400
    f=request.files["video"]
    if not f.filename: return jsonify({"error":"Empty"}),400
    Path("data/uploads").mkdir(parents=True,exist_ok=True)
    sp=Path("data/uploads")/f.filename; total=0
    try:
        with open(sp,"wb") as out:
            while True:
                chunk=f.stream.read(512*1024)
                if not chunk: break
                out.write(chunk); total+=len(chunk)
                socketio.emit("upload_progress",{"bytes":total,"mb":round(total/1024/1024,1),"filename":f.filename})
    except Exception as e:
        return jsonify({"error":str(e)}),500
    _set_src(str(sp),"video",f.filename)
    socketio.emit("source_changed",{"source":"video","filename":f.filename})
    return jsonify({"status":"ok","file":f.filename,"size_mb":round(total/1024/1024,1)})

@app.route("/api/use_local_path",methods=["POST"])
def use_local_path():
    data=request.get_json(silent=True) or {}
    path=data.get("path","").strip()
    if not path or not Path(path).exists(): return jsonify({"error":f"Not found: {path}"}),404
    _set_src(path,"video",Path(path).name)
    socketio.emit("source_changed",{"source":"video","filename":Path(path).name})
    return jsonify({"status":"ok","file":Path(path).name})

@app.route("/api/switch_webcam")
def switch_webcam():
    cam=int(request.args.get("cam",0))
    _set_src(cam,"webcam",f"Camera {cam}")
    socketio.emit("source_changed",{"source":"webcam","filename":f"Camera {cam}"})
    return jsonify({"status":"ok"})

@app.route("/api/stats")
def api_stats():
    with _src_lock: st=_src_type; sn=_src_name
    s=detector._build_stats(); s.update({"live_fps":_live_fps,"source":st,"source_name":sn,"location":LOCATION})
    return jsonify(s)

@app.route("/api/incidents")
def api_incidents():
    return jsonify({"incidents":incident_log[-50:][::-1],"total":len(incident_log)})

@app.route("/api/health")
def api_health():
    with _src_lock: st=_src_type
    return jsonify({"status":"ok","frame":detector.frame_count,"fps":_live_fps,
                    "device":detector.device,"source":st,"incidents":len(incident_log),"location":LOCATION})

@app.route("/api/test_alert")
def test_alert():
    from detection_engine import AccidentEvent
    ta=detector._build_stats()
    evt=AccidentEvent(timestamp=time.time(),severity=2,severity_label="Moderate",
        accident_score=0.84,vehicles_involved=[101,102],location=LOCATION,confidence=0.91,
        traffic_snapshot=ta)
    on_accident(evt)
    return jsonify({"status":"fired","location":LOCATION,
        "maps":f"https://maps.google.com/?q={LOCATION['lat']},{LOCATION['lng']}",
        "recipients":alert_mgr.recipients})

@app.route("/api/clear_incidents")
def clear_incidents():
    global incident_log
    incident_log=[]; detector.total_accidents=0
    socketio.emit("incidents_cleared",{})
    return jsonify({"status":"ok"})

@socketio.on("connect")
def on_connect():
    with _src_lock: st=_src_type; sn=_src_name
    s=detector._build_stats(); s.update({"live_fps":_live_fps,"source":st,"source_name":sn,"location":LOCATION})
    emit("stats_update",s)
    emit("incident_history",{"incidents":incident_log[-20:][::-1]})

if __name__=="__main__":
    logger.info("="*55)
    logger.info("  AccidentWatch Pro")
    logger.info(f"  GPU      : {detector.device}")
    logger.info(f"  Model    : {YOLO_MODEL}")
    logger.info(f"  Location : {LOCATION['name']}")
    logger.info(f"  Alerts   : {alert_mgr.recipients}")
    logger.info(f"  URL      : http://localhost:5000")
    logger.info("="*55)
    socketio.run(app,host="0.0.0.0",port=5000,debug=False,use_reloader=False,allow_unsafe_werkzeug=True)
