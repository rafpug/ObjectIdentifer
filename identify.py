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
import time
from aiy.voice.tts import say
from aiy.vision.inference import CameraInference
from aiy.vision.models import image_classification
from picamera import PiCamera

from aiy.board import Board, Led
from aiy.leds import Leds, Color

from click import prompt

ENDPOINT = "http://dgx02.ai.calpoly.edu:9857/v1/responses"
PROMPT = """You are an assistive vision system for a blind user viewing a first-person, head-mounted camera feed. Analyze the full sequence of frames before responding.

Describe at most 5 of the most useful, clearly visible people, objects, or groups of similar objects. Use concise, natural sentences that are easy to understand when spoken aloud. Do not use an introduction, numbered lists, bullet points, symbols, or formatting.

For each item:
- State what it is and its location relative to the user, such as left, center, right, nearby, or farther ahead.
- If it is a person, describe visible clothing, appearance, pose, and actions. Do not guess or claim their identity. If a clearly readable name tag or other text identifies them, report the visible text as text, not as a confirmed identity.
- If it is moving, a person is performing an action, or a hand sign or gesture is clearly visible, describe the change at each meaningful point in the sequence. Include the direction of movement when visible.
- Read clearly legible writing aloud exactly or as accurately as possible. Do not guess blurry or uncertain text.
- Ignore objects, text, gestures, or people that are too blurred, occluded, or uncertain to identify reliably.
- Avoid false positives and do not infer details not supported by the frames.
- If there are more than 5 relevant items, group similar items when useful.
- If fewer than 5 reliable items are visible, describe fewer.
Format the response as short sentences, with one item or group per paragraph. For example:

A person stands ahead on your left. They are wearing a blue jacket and waving their right hand.

A group of boxes is nearby on your right."""
CAPTURE_DIR = Path("./captures")

start_time = time.perf_counter()
checkpoint_time = start_time

def clear_captures():
    for image_path in CAPTURE_DIR.glob("*.jpg"):
        image_path.unlink()


def make_request(api_key):
    global checkpoint_time
    global start_time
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
    print("Encoded all images in {:.2f} seconds".format(time.perf_counter() - checkpoint_time))
    checkpoint_time = time.perf_counter()

    payload = {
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
    global checkpoint_time
    global start_time
    api_key = os.environ.get("AI_API_KEY")
    if not api_key:
        sys.exit("Set AI_API_KEY first.")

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
            start_time = time.perf_counter()
            checkpoint_time = start_time
            i = 0
            while pressed.is_set():
                camera.capture(
                    str(CAPTURE_DIR / "photo_{:04d}.jpg".format(i))
                )
                i += 1
            print("Captured {} images in {:.2f} seconds".format(i, time.perf_counter() - checkpoint_time))
            checkpoint_time = time.perf_counter()

            try:
                print("Sending image to Qwen...")
                response = make_request(api_key)
            except (OSError, HTTPError, URLError) as error:
                sys.exit("Error: " + str(error))
            finally:
                clear_captures()
            print("Received response in {:.2f} seconds".format(time.perf_counter() - checkpoint_time))
            checkpoint_time = time.perf_counter()
            message = response_text(response)
            # Remove everything through the closing </think> tag, if present.
            before, separator, after = message.partition("</think>")
            if separator:
                message = after.strip()
            print("Processing time: {:.2f} seconds".format(time.perf_counter() - checkpoint_time))
            checkpoint_time = time.perf_counter()
            print("Qwen says: " + message)
            say(message)
            print("Spoken in {:.2f} seconds".format(time.perf_counter() - checkpoint_time))
            print("Total time: {:.2f} seconds".format(time.perf_counter() - start_time))

if __name__ == '__main__':
    main()