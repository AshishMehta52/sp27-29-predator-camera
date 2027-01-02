# AI Predator-Detection Camera for Livestock Protection

Rutgers ECE Capstone, Team SP27-29
Ashish Mehta, Danish Khalid (software) | Floyd Gechuki, Dylan Chiu (hardware)
Advisor: Prof. Zhao Zhang

An outdoor camera that detects coyotes near livestock with an on-device computer
vision model, sets off a sound and strobe-light deterrent, and sends the farmer a
phone alert with a short description of what happened.

## Repository layout

| Folder | What goes here | Owner |
|---|---|---|
| `detection/` | Python: model training and the detection script (laptop now, Raspberry Pi later) | Software |
| `backend/` | Java Spring Boot server: receives detection events, stores them, sends alerts | Software |
| `app/` | Notes on the web dashboard (served by the backend at http://localhost:8080/; no native app) | Software |
| `hardware/` | KiCad PCB files, wiring notes, datasheets | Hardware |
| `docs/` | Reports, diagrams, parts list, the event format | Everyone |

## How the pieces talk

The detection script (on the Pi) sends each confirmed detection to the backend as
JSON. The format is defined in [`docs/event-format.md`](docs/event-format.md);
change it there first, then update both sides.

## Quick start: backend

Requires Java 17 or newer.

- **IntelliJ IDEA (easiest):** File > Open > select the `backend` folder, wait for
  Maven to load, then run `BackendApplication`.
- **Command line (needs Maven installed):** `cd backend` then `mvn spring-boot:run`

Then, in another terminal, send a fake detection from the repo root:

```
python detection/send_test_event.py
```

and open http://localhost:8080/ in a browser to see it on the dashboard (the raw
JSON is at http://localhost:8080/api/events). See [`app/README.md`](app/README.md)
to open the dashboard on a phone and to turn on phone alerts.

Run the backend tests with `mvn test` (or the test runner in IntelliJ).

## Quick start: detection

See [`detection/README.md`](detection/README.md) to set up Python and run
`detection/detect.py` on a webcam, video or photo. Confirmed detections show up
on the dashboard.
