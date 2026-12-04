import subprocess, sys, time, threading, webbrowser
import streamlit.web.cli as stcli

def run():
    sys.argv = ["streamlit", "run", "app.py", "--server.headless=true", "--server.port=8501"]
    stcli.main()

if __name__ == "__main__":
    run()
