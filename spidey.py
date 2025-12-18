import speech_recognition as sr
import pyttsx3
import webbrowser
import datetime
import os
import subprocess
import sys
import time
import re
import wikipedia
import psutil  # for closing apps safely

WAKE_WORD = "spidy"
LANGUAGE = "en-US"

tts_engine = pyttsx3.init()
tts_engine.setProperty('rate', 175)

def speak(text):
    print("Spidy:", text)
    tts_engine.say(text)
    tts_engine.runAndWait()

recognizer = sr.Recognizer()
mic = sr.Microphone()

with mic as source:
    recognizer.adjust_for_ambient_noise(source, duration=1)
    print("Spidy is listening...")

# --------------- APP CONTROL MAP -----------------
app_paths = {
    "notepad": "notepad.exe",
    "calculator": "calc.exe",
    "chrome": r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    "vscode": r"C:\Users\ADMIN\AppData\Local\Programs\Microsoft VS Code\Code.exe",
    "paint": "mspaint.exe"
}

def open_app(app_name):
    app_name = app_name.lower()
    if app_name in app_paths:
        path = app_paths[app_name]
        try:
            os.startfile(path)
            speak(f"Opening {app_name}.")
        except Exception as e:
            speak(f"Unable to open {app_name}. Check the path.")
            print("Error:", e)
    else:
        speak(f"I don't know how to open {app_name} yet.")

def close_app(app_name):
    app_name = app_name.lower()
    if app_name in app_paths:
        exe_name = os.path.basename(app_paths[app_name])
        closed = False
        for proc in psutil.process_iter(['name']):
            if proc.info['name'] and exe_name.lower() in proc.info['name'].lower():
                proc.terminate()
                closed = True
        if closed:
            speak(f"Closed {app_name}.")
        else:
            speak(f"{app_name} is not running.")
    else:
        speak(f"I don't know that app yet.")

# --------------- OTHER COMMANDS -----------------
def tell_time():
    now = datetime.datetime.now()
    speak("The current time is " + now.strftime("%I:%M %p"))

def tell_date():
    now = datetime.datetime.now()
    speak("Today is " + now.strftime("%A, %B %d, %Y"))

def web_search(query):
    url = "https://www.google.com/search?q=" + query.replace(" ", "+")
    webbrowser.open(url)
    speak(f"Searching for {query} on Google.")

def wikipedia_lookup(topic):
    try:
        summary = wikipedia.summary(topic, sentences=2)
        speak(summary)
    except Exception:
        speak("Sorry, I couldn't find that on Wikipedia.")

# --------------- COMMAND HANDLER -----------------
def handle_command(command_text):
    if not command_text:
        return

    print("Command:", command_text)

    if "stop" in command_text or "exit" in command_text or "goodbye" in command_text:
        speak("Goodbye, shutting down.")
        sys.exit()

    if command_text.startswith("open "):
        app = command_text.replace("open ", "")
        open_app(app)
        return

    if command_text.startswith("close "):
        app = command_text.replace("close ", "")
        close_app(app)
        return

    if "time" in command_text:
        tell_time()
        return

    if "date" in command_text:
        tell_date()
        return

    if "wikipedia" in command_text:
        topic = command_text.replace("wikipedia", "").strip()
        wikipedia_lookup(topic)
        return

    if "search" in command_text:
        query = command_text.replace("search", "").strip()
        web_search(query)
        return

    speak("I didn't understand that command.")

# --------------- LISTEN LOOP -----------------
def listen():
    with mic as source:
        print("Listening...")
        audio = recognizer.listen(source, phrase_time_limit=6)
        try:
            text = recognizer.recognize_google(audio, language=LANGUAGE).lower()
            print("You said:", text)
            return text
        except Exception:
            return None

def main_loop():
    speak("Spidy is online. Say 'Spidy' to wake me.")
    while True:
        text = listen()
        if text and WAKE_WORD in text:
            speak("Yes, I'm listening.")
            command = listen()
            handle_command(command)

if __name__ == "__main__":
    main_loop()
