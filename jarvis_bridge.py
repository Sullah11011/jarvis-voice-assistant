"""
JARVIS Bridge for Windows
Say "Jarvis, <command>" (or type it). Claude decides which action to take and
this program carries it out on your machine.
No logging. Read-only actions run instantly. Destructive actions need a spoken
or typed "yes". The API key is read from ANTHROPIC_API_KEY.
"""
import os
import re
import subprocess
import sys
from pathlib import Path
import anthropic
import psutil
import pyttsx3
try:
    import speech_recognition as sr
except ImportError:
    sr = None
MODEL = "claude-sonnet-5-5"
READ_ONLY = {"dir", "ipconfig", "whoami", "tasklist", "systeminfo", "hostname",
             "ping", "type", "echo", "ver", "where", "netstat", "date", "time"}
YES = {"yes", "yeah", "yep", "confirm", "proceed", "go ahead", "do it", "affirmative"}
SYSTEM = ("You are JARVIS, a concise, professional assistant running on the user's "
          "Windows PC. Replies are spoken aloud, so keep them to one to three short "
          "sentences, with no markdown. Use the tools to act. Never claim an action "
          "succeeded unless the tool result says so. If a tool says the user declined, "
          "accept that and do not retry.")
client = anthropic.Anthropic()
engine = pyttsx3.init()
history = []
recognizer = sr.Recognizer() if sr else None
mic = None
if sr:
    try:
        mic = sr.Microphone()
        with mic as src:
            recognizer.adjust_for_ambient_noise(src, duration=0.7)
    except Exception:
        mic = None
def speak(text):
    print(f"JARVIS: {text}")
    engine.say(text)
    engine.runAndWait()
def listen(seconds=12):
    if not mic:
        return input("You: ").strip()
    try:
        with mic as src:
            audio = recognizer.listen(src, timeout=None, phrase_time_limit=seconds)
        return recognizer.recognize_google(audio).strip()
    except Exception:
        return ""
def confirm(question):
    speak(question + " Say yes to proceed.")
    answer = listen(8).lower()
    return any(w in answer for w in YES) or answer in {"y"}
def open_app(name):
    try:
        os.startfile(name)
    except Exception:
        subprocess.Popen(f'start "" "{name}"', shell=True)
    return f"Opened {name}."
def system_status():
    battery = psutil.sensors_battery()
    disk = psutil.disk_usage("C:\\")
    return (f"CPU {psutil.cpu_percent(interval=0.5)}%, memory "
            f"{psutil.virtual_memory().percent}%, disk C {disk.percent}% full, "
            f"battery {'n/a' if not battery else str(int(battery.percent)) + '%'}.")
def list_dir(path):
    return "\n".join(sorted(os.listdir(path))[:200])
def read_file(path):
    return Path(path).read_text(errors="replace")[:20000]
def write_file(path, content):
    if Path(path).exists() and not confirm(f"{path} already exists. Overwrite it?"):
        return "User declined to overwrite."
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(content)
    return f"Wrote {path}."
def delete_path(path):
    if not confirm(f"Delete {path}?"):
        return "User declined."
    p = Path(path)
    if p.is_dir():
        import shutil
        shutil.rmtree(p)
    else:
        p.unlink()
    return f"Deleted {path}."
def run_command(command):
    first = command.strip().split(" ")[0].lower()
    chained = re.search(r"[&|;<>`^]", command)
    if (first not in READ_ONLY or chained) and not confirm(f"Run this command: {command}?"):
        return "User declined."
    r = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=60)
    return (r.stdout + r.stderr)[:6000] or "Done, no output."
TOOLS_IMPL = {"open_app": open_app, "system_status": system_status,
              "list_dir": list_dir, "read_file": read_file,
              "write_file": write_file, "delete_path": delete_path,
              "run_command": run_command}
def schema(name, desc, props):
    return {"name": name, "description": desc,
            "input_schema": {"type": "object", "required": list(props),
                             "properties": {k: {"type": "string", "description": v}
                                            for k, v in props.items()}}}
TOOLS = [
    schema("open_app", "Open an application, file or URL.", {"name": "App name, path or URL"}),
    schema("system_status", "CPU, memory, disk and battery status.", {}),
    schema("list_dir", "List a folder.", {"path": "Folder path"}),
    schema("read_file", "Read a text file.", {"path": "File path"}),
    schema("write_file", "Create or overwrite a text file.",
           {"path": "File path", "content": "Full file content"}),
    schema("delete_path", "Delete a file or folder (asks the user first).", {"path": "Path"}),
    schema("run_command", "Run a Windows shell command (non read-only asks first).",
           {"command": "Command line"}),
]
def trim():
    starts = [i for i, m in enumerate(history)
              if m["role"] == "user" and isinstance(m["content"], str)]
    if len(starts) > 10:
        del history[:starts[-10]]
def ask(text):
    history.append({"role": "user", "content": text})
    while True:
        resp = client.messages.create(model=MODEL, max_tokens=1024, system=SYSTEM,
                                      tools=TOOLS, messages=history)
        history.append({"role": "assistant", "content": resp.content})
        if resp.stop_reason != "tool_use":
            trim()
            return "".join(b.text for b in resp.content if b.type == "text") or "Done."
        results = []
        for b in resp.content:
            if b.type == "tool_use":
                try:
                    out = str(TOOLS_IMPL[b.name](**b.input))
                except Exception as e:
                    out = f"Error: {e}"
                results.append({"type": "tool_result", "tool_use_id": b.id, "content": out})
        history.append({"role": "user", "content": results})
def main():
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("Set the ANTHROPIC_API_KEY environment variable first.")
    speak("JARVIS online. Say my name, then your command." if mic
          else "JARVIS online in typing mode.")
    while True:
        heard = listen()
        if not heard:
            continue
        if mic:
            if not heard.lower().startswith("jarvis"):
                continue
            heard = heard[6:].lstrip(" ,.")
        if heard.lower() in {"exit", "quit", "goodbye", "shut down"}:
            speak("Goodbye, sir.")
            break
        try:
            speak(ask(heard))
        except Exception as e:
            speak(f"I hit an error: {e}")
if __name__ == "__main__":
    main()
