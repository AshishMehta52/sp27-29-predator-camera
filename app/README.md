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
is open. For alerts when it is closed, set up phone alerts:

## Phone alerts

The backend sends the text of every event to the phone through [ntfy](https://ntfy.sh), a free
notification app that needs no account. The code is in
[`PhoneAlerts.java`](../backend/src/main/java/edu/rutgers/sp2729/backend/PhoneAlerts.java).

1. Make up a long, random channel name ("topic"). Anyone who knows it can read the alerts, so treat
   it like a password and never commit it.
2. Create the file `backend/local.properties` (git ignores it) with one line:
   `alerts.ntfy.topic=<your topic>`
3. On the phone, install **ntfy** (App Store or Google Play), allow notifications, tap **+** and
   subscribe to the same topic.
4. Restart the backend from the `backend` folder. It should log "Phone alerts are on". Then run
   `python detection/send_test_event.py` to get a test alert.

Good to know:

- Only the text leaves the computer, such as "Coyote detected by camera-01 at 2:14 AM". The photo is
  never sent. The text passes through ntfy's public server.
- The phone can be anywhere, but the backend needs internet. If sending fails, it tries 3 more times
  over about a minute and a half, then gives up. The event is still on the dashboard.
- ntfy.sh allows 250 messages a day for free.
