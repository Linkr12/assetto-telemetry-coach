import subprocess, sys, time, threading, socket
import webview

def wait_port(host="127.0.0.1",port=8501):
    for _ in range(80):
        try:
            with socket.create_connection((host,port),timeout=1): return True
        except OSError: time.sleep(.25)
    return False

if __name__ == "__main__":
    proc=subprocess.Popen([sys.executable,"-m","streamlit","run","app.py","--server.headless=true","--server.port=8501"],
                           stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    if wait_port():
        webview.create_window("Assetto Corsa Telemetry Coach","http://127.0.0.1:8501",width=1440,height=950)
        webview.start()
    else:
        proc.terminate()
        raise RuntimeError("The local telemetry app did not start. Run setup first.")
    proc.terminate()
