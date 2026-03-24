"""
alerts/alert_manager.py — AccidentWatch Pro
Sends SMS + email with full traffic analysis and location.
"""
import os, logging, smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)


class AlertManager:
    def __init__(self):
        self.fast2sms_key   = os.getenv("FAST2SMS_API_KEY","").strip()
        self.sid            = os.getenv("TWILIO_ACCOUNT_SID","").strip()
        self.token          = os.getenv("TWILIO_AUTH_TOKEN","").strip()
        self.from_num       = os.getenv("TWILIO_FROM_NUMBER","").strip()
        self.gmail_user     = os.getenv("GMAIL_USER","").strip()
        self.gmail_pass     = os.getenv("GMAIL_APP_PASSWORD","").strip()
        self.alert_email    = os.getenv("ALERT_EMAIL","").strip()
        self.client         = None

        raw = os.getenv("ALERT_PHONE_NUMBERS","+919209370688")
        self.recipients = [n.strip() for n in raw.split(",") if n.strip()]
        self.indian_nums = [
            n.replace("+91","").replace(" ","").strip()
            for n in self.recipients
            if "91" in n and len(n.replace("+91","").replace(" ","").strip())==10
        ]

        if self.sid and self.token and self.from_num:
            try:
                from twilio.rest import Client
                self.client = Client(self.sid, self.token)
                logger.info(f"✅ Twilio ready → {self.recipients}")
            except Exception as e:
                logger.warning(f"Twilio: {e}")

        logger.info(f"Alerts: Twilio={'✅' if self.client else '❌'}  "
                    f"Fast2SMS={'✅' if self.fast2sms_key else '❌'}  "
                    f"Gmail={'✅' if self.gmail_user else '❌'}")

    def send_alert(self, event, traffic: dict = None) -> list:
        ta   = traffic or {}
        full = self._full_msg(event, ta)
        sms  = self._short_msg(event, ta)
        self._log(event, full, ta)
        results = []; sent = False

        if self.gmail_user and self.gmail_pass and self.alert_email:
            r = self._gmail(event, full, ta)
            results.extend(r)
            if "OK" in str(r): sent = True

        if self.fast2sms_key and self.indian_nums:
            r = self._fast2sms(sms)
            results.extend(r)
            if "OK" in str(r): sent = True

        if self.client:
            for num in self.recipients:
                try:
                    m = self.client.messages.create(body=full,from_=self.from_num,to=num)
                    results.append(f"TWILIO:{m.sid}"); sent=True
                    logger.info(f"✅ Twilio → {num}")
                except Exception as e:
                    logger.error(f"❌ Twilio {num}: {e}")

        if not sent:
            logger.warning("⚠  No alert sent — configure Twilio/Fast2SMS/Gmail in .env")
        return results

    def send_voice_call(self, event) -> list:
        if not self.client or event.severity < 3: return []
        loc = event.location.get("name","the location")
        twiml = f"<Response><Say voice='alice' loop='2'>Emergency. Critical accident at {loc}. Respond immediately.</Say></Response>"
        results = []
        for num in self.recipients:
            try:
                c = self.client.calls.create(twiml=twiml,from_=self.from_num,to=num)
                results.append(c.sid); logger.info(f"✅ Call → {num}")
            except Exception as e:
                logger.error(f"❌ Call {num}: {e}")
        return results

    def _short_msg(self, event, ta):
        loc  = event.location
        lat  = loc.get("lat",20.9320); lng = loc.get("lng",77.7523)
        city = loc.get("name","?").split(",")[0]
        ts   = datetime.fromtimestamp(event.timestamp).strftime("%d-%b %H:%M")
        sev  = {1:"MINOR",2:"MODERATE",3:"CRITICAL"}.get(event.severity,"ALERT")
        sc   = round(getattr(event,"accident_score",0.75)*100)
        n    = len(event.vehicles_involved)
        cong = ta.get("congestion_level","?")
        tot  = ta.get("vehicle_count",0)
        spd  = ta.get("avg_speed",0)
        return (f"ACCIDENT [{sev}] {ts} | {city} | {n} vehicles | Score:{sc}% | "
                f"Traffic:{tot},{cong},{spd}km/h | maps.google.com/?q={lat},{lng}")

    def _full_msg(self, event, ta):
        ts   = datetime.fromtimestamp(event.timestamp).strftime("%d-%b-%Y %H:%M:%S")
        loc  = event.location
        lat  = loc.get("lat",20.9320); lng = loc.get("lng",77.7523)
        name = loc.get("name","Unknown")
        sc   = round(getattr(event,"accident_score",0.75)*100)
        conf = round(event.confidence*100)
        maps = f"https://maps.google.com/?q={lat},{lng}"
        e    = {1:"🟡",2:"🟠",3:"🔴"}.get(event.severity,"⚠️")
        tc   = ta.get("traffic_counts",{})
        return (
            f"{e} ROAD ACCIDENT ALERT\n{'━'*36}\n"
            f"Severity    : {event.severity_label.upper()}\n"
            f"Time        : {ts}\n"
            f"Location    : {name}\n"
            f"Coordinates : {lat}°N, {lng}°E\n"
            f"Vehicles    : {len(event.vehicles_involved)} involved\n"
            f"AI Score    : {sc}%  Confidence: {conf}%\n"
            f"{'━'*36}\n"
            f"TRAFFIC ANALYSIS\n"
            f"On road     : {ta.get('vehicle_count',0)} vehicles\n"
            f"Congestion  : {ta.get('congestion_level','?')}\n"
            f"Avg Speed   : {ta.get('avg_speed',0)} km/h\n"
            f"Max Speed   : {ta.get('max_speed',0)} km/h\n"
            f"Breakdown   : {tc.get('car',0)} cars, {tc.get('truck',0)} trucks, "
            f"{tc.get('motorcycle',0)} bikes, {tc.get('bus',0)} buses\n"
            f"{'━'*36}\n"
            f"📍 Maps: {maps}\n{'━'*36}\n"
            f"AccidentWatch Pro · AI Traffic System"
        )

    def _gmail(self, event, body, ta):
        try:
            loc  = event.location
            lat  = loc.get("lat",20.9320); lng=loc.get("lng",77.7523)
            maps = f"https://maps.google.com/?q={lat},{lng}"
            ts   = datetime.fromtimestamp(event.timestamp).strftime("%d-%b-%Y %H:%M:%S")
            sc   = round(getattr(event,"accident_score",0.75)*100)
            sev  = event.severity_label.upper()
            e    = {1:"🟡",2:"🟠",3:"🔴"}.get(event.severity,"🚨")
            sc2  = {1:"#ffd600",2:"#ffab00",3:"#ff2d2d"}.get(event.severity,"#ff2d2d")
            tc   = ta.get("traffic_counts",{})
            cong = ta.get("congestion_level","?")
            cc   = {"Heavy":"#ff2d2d","Moderate":"#ffab00","Clear":"#00e676"}.get(cong,"#888")

            msg = MIMEMultipart("alternative")
            msg["Subject"] = f"{e} ACCIDENT [{sev}] — {loc.get('name','').split(',')[0]} — {ts}"
            msg["From"]    = self.gmail_user
            msg["To"]      = self.alert_email
            msg.attach(MIMEText(body,"plain"))

            html = f"""<html><body style="font-family:Arial,sans-serif;background:#060810;color:#e2eaf4;padding:20px">
<div style="max-width:520px;margin:0 auto;background:#10161f;border-radius:12px;overflow:hidden;border:2px solid {sc2}">
  <div style="background:linear-gradient(135deg,#1a0808,#2d1010);padding:18px 20px">
    <h2 style="margin:0;color:#fff">{e} ROAD ACCIDENT DETECTED</h2>
    <p style="margin:4px 0 0;color:rgba(255,255,255,0.6);font-size:13px">{ts}</p>
  </div>
  <div style="padding:18px 20px">
    <table style="width:100%;font-size:14px;border-collapse:collapse">
      <tr><td style="color:#6b7a8d;padding:7px 0">Severity</td><td><span style="background:{sc2}22;color:{sc2};padding:3px 10px;border-radius:4px;font-weight:bold">{sev}</span></td></tr>
      <tr><td style="color:#6b7a8d;padding:7px 0">AI Score</td><td style="color:#fff;font-weight:bold">{sc}%</td></tr>
      <tr><td style="color:#6b7a8d;padding:7px 0">Vehicles</td><td style="color:#fff">{len(event.vehicles_involved)} involved</td></tr>
      <tr><td style="color:#6b7a8d;padding:7px 0">Location</td><td style="color:#00e5ff">{loc.get('name','?')}</td></tr>
      <tr><td style="color:#6b7a8d;padding:7px 0">Coordinates</td><td style="color:#fff">{lat}°N, {lng}°E</td></tr>
    </table>
    <div style="background:#161d28;border-radius:8px;padding:14px;margin:14px 0;border:1px solid rgba(255,255,255,0.08)">
      <p style="margin:0 0 10px;color:#a0b0c0;font-size:12px;text-transform:uppercase;letter-spacing:1px">📊 Traffic Analysis</p>
      <table style="width:100%;font-size:13px">
        <tr><td style="color:#6b7a8d;padding:4px 0">Vehicles on road</td><td style="color:#fff;text-align:right;font-weight:bold">{ta.get('vehicle_count',0)}</td></tr>
        <tr><td style="color:#6b7a8d;padding:4px 0">Congestion</td><td style="color:{cc};text-align:right;font-weight:bold">{cong}</td></tr>
        <tr><td style="color:#6b7a8d;padding:4px 0">Avg Speed</td><td style="color:#fff;text-align:right">{ta.get('avg_speed',0)} km/h</td></tr>
        <tr><td style="color:#6b7a8d;padding:4px 0">Max Speed</td><td style="color:#fff;text-align:right">{ta.get('max_speed',0)} km/h</td></tr>
        <tr><td style="color:#6b7a8d;padding:4px 0">Breakdown</td><td style="color:#fff;text-align:right">{tc.get('car',0)} cars · {tc.get('truck',0)} trucks · {tc.get('motorcycle',0)} bikes</td></tr>
      </table>
    </div>
    <a href="{maps}" style="display:block;background:#00e5ff;color:#000;text-align:center;padding:13px;border-radius:8px;text-decoration:none;font-weight:bold;font-size:15px">📍 Open in Google Maps</a>
  </div>
  <div style="padding:10px 20px;font-size:11px;color:#4e6070;border-top:1px solid rgba(255,255,255,0.06)">AccidentWatch Pro · AI Traffic Intelligence System</div>
</div></body></html>"""
            msg.attach(MIMEText(html,"html"))
            with smtplib.SMTP_SSL("smtp.gmail.com",465) as s:
                s.login(self.gmail_user,self.gmail_pass)
                s.sendmail(self.gmail_user,self.alert_email,msg.as_string())
            logger.info(f"✅ Gmail → {self.alert_email}")
            return [f"GMAIL_OK:{self.alert_email}"]
        except smtplib.SMTPAuthenticationError:
            logger.error("❌ Gmail auth failed — use App Password")
            return ["GMAIL_AUTH_ERROR"]
        except Exception as e:
            logger.error(f"❌ Gmail: {e}")
            return [f"GMAIL_ERROR:{e}"]

    def _fast2sms(self, msg):
        import requests
        nums = ",".join(self.indian_nums)
        try:
            r = requests.post("https://www.fast2sms.com/dev/bulkV2",
                headers={"authorization":self.fast2sms_key,"Content-Type":"application/x-www-form-urlencoded"},
                data={"route":"q","message":msg,"numbers":nums,"flash":"0"},timeout=15)
            d = r.json()
            if d.get("return"):
                logger.info(f"✅ Fast2SMS → {nums}"); return [f"FAST2SMS_OK"]
            logger.error(f"❌ Fast2SMS: {d.get('message',d)}"); return [f"FAST2SMS_ERR"]
        except Exception as e:
            logger.error(f"❌ Fast2SMS: {e}"); return [f"FAST2SMS_ERR"]

    def _log(self, event, msg, ta):
        border="═"*58
        logger.info(f"\n{border}\n  🚨 ACCIDENT ALERT → {self.recipients}\n"
                    f"  Location : {event.location.get('name','?')}\n"
                    f"  Traffic  : {ta.get('vehicle_count',0)} vehicles | "
                    f"{ta.get('congestion_level','?')} | {ta.get('avg_speed',0)}km/h\n"
                    f"{border}\n{msg}\n{border}")
