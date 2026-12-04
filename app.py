import io, os, re, sqlite3, hashlib
from datetime import datetime
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from scipy.signal import find_peaks

APP_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(APP_DIR, "telemetry_history.db")

st.set_page_config(page_title="AC Telemetry Coach", page_icon="🏁", layout="wide")
st.markdown("""
<style>
.stApp {background:#0b1018;color:#e8edf5}
[data-testid="stMetric"] {background:#151e2b;padding:14px;border-radius:12px;border:1px solid #263449}
.block-container {padding-top:1.4rem}
h1,h2,h3 {letter-spacing:-.03em}
</style>
""", unsafe_allow_html=True)

st.title("🏁 Assetto Corsa Telemetry Coach")
st.caption("CSV-based lap comparison, corner analysis and driver coaching. Analysis is based only on channels present in your file.")

def db():
    con=sqlite3.connect(DB_PATH)
    con.execute("""CREATE TABLE IF NOT EXISTS sessions
    (id INTEGER PRIMARY KEY, saved_at TEXT, track TEXT, driver TEXT, lap_name TEXT,
     lap_time REAL, summary TEXT, csv_hash TEXT)""")
    con.commit()
    return con

def norm(s):
    return re.sub(r'[^a-z0-9]+','',str(s).lower())

ALIASES = {
 "distance":["lapdistance","distance","dist","s","normalizeddistance","trackposition"],
 "time":["time","timestamp","sessiontime","currenttime"],
 "speed":["speed","velocity","vehicle_speed","carspeed","speedkmh","speedkph"],
 "throttle":["throttle","gas","accelerator","throttleinput"],
 "brake":["brake","brakeinput","brakes"],
 "steer":["steer","steering","steerangle","steeringangle"],
 "rpm":["rpm","engine_rpm","enginerpm","enginerevs"],
 "gear":["gear","currentgear"],
 "latg":["latg","lateralaccel","lateralacceleration","accellat","gforcelatitudinal"],
 "longg":["longg","longitudinalaccel","longitudinalacceleration","accellong","gforcelongitudinal"],
 "x":["worldpositionx","positionx","posx","x","xm","carx"],
 "y":["worldpositionz","positionz","posz","z","zm","worldpositiony","positiony","posy","y","ym","cary"],
 "lap":["lapnumber","lapid","lapint"],
 "driver":["driver","drivername","name"]
}
def guess_col(cols, key):
    lookup={norm(c):c for c in cols}
    for a in ALIASES.get(key,[]):
        if norm(a) in lookup: return lookup[norm(a)]
    for c in cols:
        nc=norm(c)
        if any(norm(a) in nc for a in ALIASES.get(key,[]) if len(norm(a))>3): return c
    return None

def num(s):
    return pd.to_numeric(s, errors="coerce")

def clean_csv(file):
    raw=file.getvalue()
    # Some Assetto Corsa exporters prepend session/setup metadata before
    # the actual telemetry table. Detect the channel-header row.
    text=raw.decode("utf-8-sig", errors="replace")
    lines=text.splitlines()
    header_idx=None
    for i,line in enumerate(lines[:100]):
        low=line.lower()
        if "lapdistance" in low and "speed" in low and ("throttle" in low or "brake" in low):
            header_idx=i
            break
    if header_idx is not None:
        df=pd.read_csv(io.BytesIO(raw), skiprows=header_idx)
    else:
        try: df=pd.read_csv(io.BytesIO(raw), sep=None, engine="python")
        except Exception: df=pd.read_csv(io.BytesIO(raw))
    df=df.dropna(axis=1,how="all").dropna(axis=0,how="all")
    df.columns=[str(c).strip() for c in df.columns]
    return df, hashlib.sha256(raw).hexdigest()

def split_laps(df, lap_col, dist_col, time_col):
    if lap_col:
        vals=df[lap_col].astype(str)
        groups=[g.copy() for _,g in df.groupby(vals, sort=False)]
        if len(groups)>1: return groups
    if dist_col:
        d=num(df[dist_col])
        resets=(d.diff() < -max(1, float(d.max(skipna=True) or 1)*0.15)).fillna(False)
        ids=resets.cumsum()
        groups=[g.copy() for _,g in df.groupby(ids, sort=False)]
        if len(groups)>1: return groups
    return [df.copy()]

def prepare_lap(g, cols):
    out=pd.DataFrame(index=g.index)
    for k,c in cols.items():
        if c and c in g: out[k]=num(g[c])
    out=out.replace([np.inf,-np.inf],np.nan)
    out=out.dropna(how="all").reset_index(drop=True)
    if "distance" not in out:
        if "time" in out:
            t=out["time"].to_numpy()
            out["distance"]=np.arange(len(out),dtype=float)
        else: out["distance"]=np.arange(len(out),dtype=float)
    out=out.dropna(subset=["distance"]).sort_values("distance").drop_duplicates("distance").reset_index(drop=True)
    if "speed" in out and out["speed"].quantile(.95)>150:
        # Assume km/h if plausible; keep source units, label inferred below.
        pass
    return out

def interp(a, x):
    a=a.dropna(subset=["distance"]).sort_values("distance")
    if len(a)<2: return np.full(len(x),np.nan)
    return np.interp(x,a["distance"],a)

def detect_corners(lap, sensitivity):
    if len(lap)<20: return []
    d=lap["distance"].to_numpy()
    score=np.zeros(len(lap))
    if "steer" in lap and lap["steer"].notna().sum()>10:
        s=lap["steer"].fillna(0).to_numpy()
        # Smooth absolute steering demand, normalized robustly
        sm=pd.Series(np.abs(s)).rolling(9,center=True,min_periods=1).mean().to_numpy()
        q=np.nanpercentile(sm,75)
        if q>0: score=np.maximum(score, sm/q)
    if "latg" in lap and lap["latg"].notna().sum()>10:
        a=np.abs(lap["latg"].fillna(0).to_numpy())
        sm=pd.Series(a).rolling(9,center=True,min_periods=1).mean().to_numpy()
        q=np.nanpercentile(sm,75)
        if q>0: score=np.maximum(score,sm/q)
    if "speed" in lap and lap["speed"].notna().sum()>10:
        v=lap["speed"].interpolate().bfill().ffill().to_numpy()
        # Local speed reduction is a supporting signal, not sufficient alone.
        base=pd.Series(v).rolling(41,center=True,min_periods=5).quantile(.8).bfill().ffill().to_numpy()
        drop=np.maximum(0,base-v)
        q=np.nanpercentile(drop,85)
        if q>0: score=np.maximum(score,drop/q*0.75)
    peaks,_=find_peaks(score,distance=max(8,int(len(lap)*0.012)),prominence=max(.18,1.1-sensitivity*.12))
    threshold=np.nanpercentile(score, max(55,85-sensitivity*4))
    peaks=[p for p in peaks if score[p]>=threshold and score[p]>.45]
    # Merge detections close together.
    merged=[]
    for p in peaks:
        if merged and d[p]-d[merged[-1]] < max(25,(d[-1]-d[0])*.025):
            if score[p]>score[merged[-1]]: merged[-1]=p
        else: merged.append(p)
    return [{"number":i+1,"idx":int(p),"distance":float(d[p]),"score":float(score[p])} for i,p in enumerate(merged)]

def lap_duration(lap):
    if "time" in lap and lap["time"].notna().sum()>1:
        t=lap["time"].dropna()
        val=float(t.iloc[-1]-t.iloc[0])
        if val>0: return val
    return None

def fmt_time(v):
    if v is None or not np.isfinite(v): return "—"
    return f"{v:.3f} s"

def corner_report(ref, cur, corners):
    rows=[]
    for c in corners:
        d=c["distance"]
        lo=d-35; hi=d+65
        r=ref[(ref.distance>=lo)&(ref.distance<=hi)]
        a=cur[(cur.distance>=lo)&(cur.distance<=hi)]
        if len(r)<3 or len(a)<3: continue
        item={"Corner":f"T{c['number']}","Distance":round(d,1)}
        notes=[]; gains=[]
        if "speed" in ref and "speed" in cur:
            rv=float(r.speed.min()); av=float(a.speed.min())
            item["Ref min speed"]=round(rv,1); item["Your min speed"]=round(av,1)
            if av < rv-2: notes.append(f"Minimum speed is {rv-av:.1f} units lower than the reference; review entry speed and mid-corner balance.")
            elif av > rv+2: notes.append("You carry more minimum speed here; check whether this is repeatable without compromising the exit.")
            else: notes.append("Minimum speed is close to the reference.")
        if "brake" in ref and "brake" in cur:
            rb=r.brake.fillna(0); ab=a.brake.fillna(0)
            rstart=float(r.loc[rb>0.08,"distance"].min()) if (rb>0.08).any() else np.nan
            astart=float(a.loc[ab>0.08,"distance"].min()) if (ab>0.08).any() else np.nan
            if np.isfinite(rstart) and np.isfinite(astart):
                item["Brake onset Δ"]=round(astart-rstart,1)
                if astart<rstart-3: notes.append("Braking starts earlier than the reference. Test a small, controlled adjustment later only if the car remains stable.")
                elif astart>rstart+3: notes.append("Braking starts later than the reference. Check whether this causes excess entry speed or a compromised line.")
                else: notes.append("Brake onset is close to the reference.")
        if "throttle" in ref and "throttle" in cur:
            rth=r[(r.distance>=d+10)&(r.distance<=d+65)].throttle
            ath=a[(a.distance>=d+10)&(a.distance<=d+65)].throttle
            if len(rth) and len(ath):
                item["Exit throttle avg"]=round(float(ath.mean()),2)
                if ath.mean()<rth.mean()-.08: notes.append("Throttle is lower through the exit window; look for a smoother release of steering and earlier progressive throttle.")
                elif ath.mean()>rth.mean()+.08: notes.append("Exit throttle is higher than the reference; verify that it is not creating extra steering correction.")
        if "steer" in cur and cur.steer.notna().sum()>3:
            item["Steering demand"]=round(float(np.nanmean(np.abs(a.steer))),3)
        item["Coaching"]=" ".join(notes) if notes else "Not enough matching channels for a confident diagnosis."
        rows.append(item)
    return pd.DataFrame(rows)

def make_trace(ref, cur, key, title, units=""):
    fig=go.Figure()
    if key in ref: fig.add_trace(go.Scatter(x=ref.distance,y=ref[key],name="Reference",line=dict(width=2)))
    if key in cur: fig.add_trace(go.Scatter(x=cur.distance,y=cur[key],name="Selected lap",line=dict(width=2)))
    fig.update_layout(title=title,template="plotly_dark",height=270,margin=dict(l=20,r=20,t=45,b=25),
                      xaxis_title="Lap distance (CSV units)",yaxis_title=units or title,legend=dict(orientation="h",y=1.12))
    return fig

def save_session(track,driver,lap_name,lap_time,summary,csv_hash):
    con=db()
    con.execute("INSERT INTO sessions(saved_at,track,driver,lap_name,lap_time,summary,csv_hash) VALUES(?,?,?,?,?,?,?)",
                (datetime.now().isoformat(timespec="seconds"),track,driver,lap_name,lap_time,summary,csv_hash))
    con.commit(); con.close()

with st.sidebar:
    st.header("Session setup")
    track=st.text_input("Track name", "Unknown track")
    driver=st.text_input("Driver name", "Driver")
    sensitivity=st.slider("Corner detection sensitivity",1,10,5)
    st.caption("History is stored locally in telemetry_history.db beside this app.")

uploaded=st.file_uploader("Upload Assetto Corsa telemetry CSV",type=["csv"])
if not uploaded:
    st.info("Upload a CSV to begin. The app will inspect its columns and let you map them if automatic detection is uncertain.")
    st.markdown("""
**Suggested CSV channels** (names can vary): distance or lap distance, speed, throttle, brake, steering, time, RPM, gear, lateral acceleration, and world position X/Z.

**Important:** This tool analyses exported telemetry; it does not connect live to Assetto Corsa. Corner markers and coaching are estimates from the available signals.
""")
    if os.path.exists(DB_PATH):
        con=db(); hist=pd.read_sql_query("SELECT saved_at,track,driver,lap_name,lap_time,summary FROM sessions ORDER BY id DESC LIMIT 30",con); con.close()
        if not hist.empty:
            st.subheader("Saved session history")
            st.dataframe(hist,use_container_width=True,hide_index=True)
    st.stop()

try:
    df,csv_hash=clean_csv(uploaded)
except Exception as e:
    st.error(f"Could not read CSV: {e}"); st.stop()

st.success(f"Loaded {len(df):,} rows and {len(df.columns)} columns.")
with st.expander("CSV preview and channel mapping",expanded=True):
    st.dataframe(df.head(8),use_container_width=True)
    cols=["(not available)"]+list(df.columns)
    mapped={}
    defaults={}
    for key in ALIASES:
        g=guess_col(df.columns,key)
        defaults[key]=cols.index(g) if g in cols else 0
    grid=st.columns(4)
    labels={"distance":"Distance","time":"Time","speed":"Speed","throttle":"Throttle","brake":"Brake","steer":"Steering","rpm":"RPM","gear":"Gear","latg":"Lateral G","longg":"Longitudinal G","x":"World X","y":"World Z / Y","lap":"Lap identifier"}
    for i,(key,label) in enumerate(labels.items()):
        with grid[i%4]:
            choice=st.selectbox(label,cols,index=defaults.get(key,0),key="map_"+key)
            mapped[key]=None if choice=="(not available)" else choice

cols={k:v for k,v in mapped.items() if v}
laps_raw=split_laps(df,mapped.get("lap"),mapped.get("distance"),mapped.get("time"))
laps=[prepare_lap(g,cols) for g in laps_raw]
laps=[l for l in laps if len(l)>5]
if not laps:
    st.error("No usable lap data found. Check your distance/time mapping."); st.stop()
lap_labels=[f"Lap {i+1} ({len(l):,} samples)" for i,l in enumerate(laps)]
c1,c2=st.columns(2)
with c1: ref_i=st.selectbox("Reference lap",range(len(laps)),format_func=lambda i:lap_labels[i],index=0)
with c2: cur_i=st.selectbox("Lap to analyse",range(len(laps)),format_func=lambda i:lap_labels[i],index=min(1,len(laps)-1))
ref=laps[ref_i]; cur=laps[cur_i]
ref_time=lap_duration(ref); cur_time=lap_duration(cur)
delta=(cur_time-ref_time) if ref_time is not None and cur_time is not None else None
m1,m2,m3,m4=st.columns(4)
m1.metric("Reference lap",fmt_time(ref_time))
m2.metric("Selected lap",fmt_time(cur_time))
m3.metric("Lap delta",fmt_time(delta),delta_color="inverse" if delta is not None else "off")
m4.metric("Detected laps",len(laps))
if delta is None: st.caption("Lap time unavailable: map a time column containing elapsed lap time, or export one with your telemetry.")

corners=detect_corners(cur,sensitivity)
st.subheader("Track map & corner detection")
if mapped.get("x") and mapped.get("y") and mapped["x"] in df and mapped["y"] in df:
    # Use selected raw lap's mapped coordinates
    raw_cur=laps_raw[cur_i]
    x=num(raw_cur[mapped["x"]]); y=num(raw_cur[mapped["y"]])
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=x,y=y,mode="lines",name="Track trace",line=dict(color="#7aa2f7",width=2)))
    for c in corners:
        idx=min(c["idx"],len(x)-1)
        fig.add_trace(go.Scatter(x=[x.iloc[idx]],y=[y.iloc[idx]],mode="markers+text",text=[f"T{c['number']}"],
                                 textposition="top center",name=f"T{c['number']}",marker=dict(size=10)))
    fig.update_layout(template="plotly_dark",height=480,yaxis_scaleanchor="x",margin=dict(l=10,r=10,t=25,b=10))
    st.plotly_chart(fig,use_container_width=True)
else:
    st.info("No usable X/Z (or X/Y) position columns were mapped. Track map will appear automatically when those channels are present.")
st.caption(f"Detected {len(corners)} candidate corners. Markers are inferred from steering, lateral G and/or speed variation; inspect them against the circuit layout.")

st.subheader("Telemetry overlays")
available=[(k,n) for k,n in [("speed","Speed"),("throttle","Throttle"),("brake","Brake"),("steer","Steering"),("rpm","RPM"),("latg","Lateral G"),("longg","Longitudinal G")] if k in ref.columns and k in cur.columns]
if available:
    tabs=st.tabs([n for _,n in available])
    for tab,(key,name) in zip(tabs,available):
        with tab: st.plotly_chart(make_trace(ref,cur,key,name),use_container_width=True)
else: st.warning("Map at least one matching channel (speed, throttle, brake or steering) for graph overlays.")

st.subheader("Corner-by-corner coaching")
if corners:
    report=corner_report(ref,cur,corners)
    if not report.empty:
        st.dataframe(report,use_container_width=True,hide_index=True)
        for _,row in report.iterrows():
            with st.expander(f"{row['Corner']} · {row['Distance']} distance units"):
                st.write(row["Coaching"])
    else: st.info("Not enough overlapping samples around the detected corners.")
else: st.info("No confident corners detected. Try increasing sensitivity or mapping steering/lateral G channels.")

st.subheader("Compare against another driver's telemetry")
other=st.file_uploader("Optional: upload another driver's CSV",type=["csv"],key="other")
if other:
    try:
        odf,_=clean_csv(other)
        ocols={}
        for k in ALIASES:
            chosen=guess_col(odf.columns,k)
            if chosen: ocols[k]=chosen
        olaps=split_laps(odf,ocols.get("lap"),ocols.get("distance"),ocols.get("time"))
        otherlap=prepare_lap(olaps[0],ocols)
        st.write(f"Loaded comparison file: {len(otherlap):,} samples. Automatically matched channels: {', '.join(ocols.keys())}")
        for key,name in [("speed","Speed"),("throttle","Throttle"),("brake","Brake"),("steer","Steering")]:
            if key in otherlap and key in cur:
                fig=go.Figure()
                fig.add_trace(go.Scatter(x=cur.distance,y=cur[key],name=driver))
                fig.add_trace(go.Scatter(x=otherlap.distance,y=otherlap[key],name="Other driver"))
                fig.update_layout(title=f"{name} comparison",template="plotly_dark",height=260,xaxis_title="Lap distance",margin=dict(l=20,r=20,t=45,b=20))
                st.plotly_chart(fig,use_container_width=True)
    except Exception as e: st.error(f"Could not compare the second file: {e}")

st.subheader("Save this analysis")
summary=f"Detected {len(corners)} corners; lap delta {fmt_time(delta)}"
if st.button("Save session to local history",type="primary"):
    save_session(track,driver,lap_labels[cur_i],cur_time,summary,csv_hash)
    st.success("Session saved to local history.")
con=db()
history=pd.read_sql_query("SELECT saved_at,track,driver,lap_name,lap_time,summary FROM sessions ORDER BY id DESC LIMIT 100",con)
con.close()
if not history.empty:
    st.subheader("Progress history")
    st.dataframe(history,use_container_width=True,hide_index=True)
    if history["lap_time"].notna().any():
        fig=go.Figure()
        for name,g in history.dropna(subset=["lap_time"]).groupby("track"):
            fig.add_trace(go.Scatter(x=g.saved_at,y=g.lap_time,mode="lines+markers",name=name))
        fig.update_layout(title="Saved lap-time progress",template="plotly_dark",height=300,xaxis_title="Saved at",yaxis_title="Lap time (s)")
        st.plotly_chart(fig,use_container_width=True)

st.caption("Coaching is a data-led aid, not a guaranteed setup or driving prescription. Compare laps from the same car, track configuration, conditions and telemetry scale for the fairest result.")
