import argparse
import base64
import contextlib
import threading
import json
import os
import subprocess
import sys
from pathlib import Path
import threading
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from aiy.voice.tts import say
from aiy.vision.inference import CameraInference
from aiy.vision.models import image_classification
from picamera import PiCamera

from aiy.board import Board, Led
from aiy.leds import Leds, Color

from click import prompt

ENDPOINT = "http://dgx03.ai.calpoly.edu:9300/v1/responses"
MODEL = "qwen3.6-27b"
PROMPT = "Based on this camera view mounted to a person's head, describe 5 objects in a paragraph as if you were a machine that identifies objects to blind people. You are given a sequence of images, Be clearcut without words unrelated to the objects. You must notice if an object is moving in a clear pattern or a human is exhibiting a behavior in front of the person, describe the movement or activity in detail. If an object contains clear writing, try to read out the writing to the user. If an object is a human, try to identify who they are based on context or nearby name tags. If you still can't identify the human, try comparing them against Cal Poly SLO faculty or famous people only if its an exact match. Avoid false positives. If you still can't identify just continue. Describe humans by what they look like and are wearing. Any objects that can't be fully identified because of blur should be ignored. If there are more than 5 objects, you can group similar or a pile of objects together. If you have less than five, you can exclude them. The description of the location of objects should always be relative the to the blind person"
CAPTURE_DIR = Path("./captures")

def clear_captures():
    for image_path in CAPTURE_DIR.glob("*.jpg"):
        image_path.unlink()


def make_request(api_key):
    image_paths = sorted(CAPTURE_DIR.glob("*.jpg"))

    if not image_paths:
        raise ValueError("No images were captured.")

    content = [
        {"type": "input_text", "text": PROMPT},
    ]

    for image_path in image_paths:
        with image_path.open("rb") as image_file:
            encoded_image = base64.b64encode(image_file.read()).decode("ascii")

        content.append({
            "type": "input_image",
            "image_url": "data:image/jpeg;base64," + encoded_image,
            "detail": "high",
        })

    payload = {
        "model": MODEL,
        "input": [{
            "role": "user",
            "content": content,
        }],
    }

    request = Request(
        ENDPOINT,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + api_key,
        },
        method="POST",
    )

    with urlopen(request, timeout=120) as response:
        return json.loads(response.read().decode("utf-8"))
    
def response_text(response):
    """Extract output text from a Responses API result."""
    for output in response.get("output", []):
        if output.get("type") != "message":
            continue
        for content in output.get("content", []):
            if content.get("type") == "output_text":
                return content.get("text", "")
    return "No text was returned. Full response:\n" + json.dumps(response, indent=2)

def main():
    api_key = os.environ.get("AI_API_KEY")
    if not api_key:
        sys.exit("Set AI_API_KEY first; do not put your API key in this script.")

    pressed = threading.Event()

    with PiCamera() as camera, Board() as board, Leds() as leds:

        def on_button_released():
            pressed.clear()
            leds.update(Leds.rgb_on(Color.YELLOW))

        board.button.when_released = on_button_released
        board.led.state = Led.ON

        CAPTURE_DIR.mkdir(exist_ok=True)

        while True:
            leds.update(Leds.rgb_on(Color.GREEN))
            board.button.wait_for_press()
            pressed.set()
            leds.update(Leds.rgb_on(Color.RED))
            i = 0
            while pressed.is_set():
                camera.capture(
                    str(CAPTURE_DIR / "photo_{:04d}.jpg".format(i))
                )
                i += 1
            
            try:
                print("Sending image to Qwen...")
                response = make_request(api_key)
            except (OSError, HTTPError, URLError) as error:
                sys.exit("Error: " + str(error))
            finally:
                clear_captures()  # Runs whether the request succeeds or fails.
            message = response_text(response)
            print("Qwen says: " + message)
            say(message)

if __name__ == '__main__':
    main()