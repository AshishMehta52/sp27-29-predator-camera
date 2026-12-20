# App: web dashboard

We use a web dashboard served by the backend instead of a native Android app.
It is plain HTML, CSS and JavaScript with no build step, in
[`backend/src/main/resources/static/`](../backend/src/main/resources/static/index.html).

Start the backend, then open http://localhost:8080/. The dashboard checks
`GET /api/events` every 5 seconds and lists detections newest first. Each one shows its
description, time, camera and confidence, plus the snapshot if the camera sent one.
Coyotes are marked in red and other animals in green. A banner appears if the
backend can't be reached.

## Add it to a phone's home screen

1. Put the phone on the same Wi-Fi as the computer running the backend.
2. Find the computer's IP address (`ipconfig` on Windows, look for "IPv4 Address").
3. On the phone, open `http://<that-ip>:8080/`. If it doesn't load, allow Java through
   the computer's firewall on private networks.
4. Add it to the home screen:
   - **iPhone (Safari):** tap Share, then **Add to Home Screen**.
   - **Android (Chrome):** tap the ⋮ menu, then **Add to Home screen** (or **Install app**).

It then opens full screen from its icon like an app. It shows events only while it
is open; push alerts when the app is closed are not built yet.
