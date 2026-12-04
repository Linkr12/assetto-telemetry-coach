# Assetto Corsa Telemetry Coach

A local-first CSV telemetry analysis app with a browser interface and a Windows desktop wrapper.

## Requirements
- Python 3.10 or newer
- Windows, macOS or Linux for browser mode
- Windows desktop wrapper is supported through pywebview (may require its WebView2 runtime)

## Install
Open a terminal in this folder and run:

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

## Run in a browser
```bash
streamlit run app.py
```
Then open the local URL printed in the terminal (normally http://localhost:8501).

## Run as a desktop window
```bash
python run_desktop.py
```

## CSV compatibility
The app attempts to recognize common channel names and lets you map columns manually. Useful channels include:
- lap distance / distance
- elapsed time
- speed
- throttle / accelerator
- brake
- steering angle / steering input
- RPM, gear
- lateral and longitudinal acceleration
- world position X and Z (for the track map)
- lap identifier (optional)

The app supports a single-lap file, multiple laps separated by a lap identifier, or distance resets between laps. For accurate lap deltas, elapsed time should be expressed in seconds and reset at the start of each lap.

## Important limitations
- Assetto Corsa CSV exports vary by telemetry tool. This app is designed to map common channels, not to guarantee compatibility with every exporter.
- Automatic corner detection is heuristic. It estimates corner zones from steering, lateral G and speed changes. It is not a certified corner/apex detector.
- Coaching is comparative: it works best with laps from the same car, track layout, conditions, assists and similar fuel/tyre state.
- Track maps need world-position X and Z/Y channels.
- Session history is stored in `telemetry_history.db` beside the app. Keep this file to preserve saved sessions.
- This is an offline local app; it does not upload telemetry to a server.

## Suggested next step
Export a representative Assetto Corsa lap as CSV and load it. If its channel names differ, use the mapping controls. The app can then be adapted to that exact exporter format.
