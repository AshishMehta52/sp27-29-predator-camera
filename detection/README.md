# Detection

Python code for the coyote-detection model and the script that runs it.

Planned:
- `train/`: dataset prep and model training
- `detect.py`: reads camera or video, runs the model, confirms detections over
  several frames, and sends events to the backend (see `docs/event-format.md`)

For now, `send_test_event.py` sends a fake event so the backend can be tested.
