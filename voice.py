import speech_recognition as sr
import sounddevice as sd
import numpy as np
from openai import OpenAI

client = OpenAI(api_key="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")  # put your key

def speak(text):
    response = client.audio.speech.create(
        model="gpt-4o-mini-tts",
        voice="alloy",
        input=text
    )

    audio = np.frombuffer(response.read(), dtype=np.int16)
    sd.play(audio, samplerate=24000)
    sd.wait()

def listen():
    r = sr.Recognizer()
    with sr.Microphone() as source:
        print("Listening...")
        r.adjust_for_ambient_noise(source)
        audio = r.listen(source)
        try:
            text = r.recognize_google(audio)
            print("You said:", text)
            return text.lower()
        except:
            speak("Sorry, I didn't catch that.")
            return ""

def run_jarvis():
    command = listen()

    if "hello" in command:
        speak("Hello sir! I am Jarvis, fully online and ready to assist you.")

    elif "time" in command:
        from datetime import datetime
        t = datetime.now().strftime("%I:%M %p")
        speak("The time is " + t)

    elif "stop" in command:
        speak("Goodbye sir. Shutting down.")
        exit()

    else:
        speak("I heard you sir, but that command is not programmed yet.")

speak("Jarvis activated. How can I help you?")
while True:
    run_jarvis()
