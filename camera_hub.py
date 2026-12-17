"""
camera_hub.py
--------------
Solves the "only one process can own the webcam" problem.

A physical camera device can normally only be opened by ONE process at a
time (that's an OS/driver limitation, not a networking one). Since this
whole assignment runs client A and client B as two *separate* processes
on the same laptop, they cannot each call cv2.VideoCapture(0) themselves.

The fix used here (matching the "capture the camera once, reuse the
captured frames" design):

                     YOUR LAPTOP
                          |
                 camera_hub.py (opens the
                  webcam ONCE, port 6005)
                          |
              +-----------+-----------+
              |                       |
        client.py Asha          client.py Rahul
        (pulls frames               (pulls frames
         over localhost               over localhost
         TCP:6005)                    TCP:6005)

camera_hub.py is a tiny local frame broker:
  1. Opens the webcam exactly once with OpenCV.
  2. Continuously grabs frames, JPEG-encodes them, and keeps the latest
     one in memory (protected by a lock/condvar).
  3. Listens on TCP port (default 6005) and can accept clients from the local network. Any client that
     connects is pushed each new frame as it becomes available, as a
     4-byte length prefix + JPEG bytes - a minimal video "signalling +
     transport" of its own, entirely separate from the conferencing
     server's TCP/UDP channels.

Clients connect to this hub and use whatever frame it
last sent them as "their own" outgoing video - which is exactly what the
assignment's diagram shows: one webcam feeding both Client A and Client B.

Run this BEFORE starting the clients if you want real video:
    python3 camera_hub.py
(leave it running in its own terminal). If you skip it, client.py will
notice the hub isn't reachable and fall back to a generated placeholder
frame instead of crashing.
"""

import argparse
import socket
import struct
import threading
import time

import cv2

HOST = "0.0.0.0"


class FrameBroadcaster:
    def __init__(self, device, width, height, fps, quality):
        self.cap = cv2.VideoCapture(device)
        if width:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height:
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if not self.cap.isOpened():
            raise RuntimeError(
                f"Could not open camera device {device}. Check the device "
                f"index / that no other app is using it / camera permissions."
            )
        self.fps = fps
        self.quality = quality
        self.cond = threading.Condition()
        self.latest_jpeg = None
        self.frame_no = 0
        self._stop = False

    def capture_loop(self):
        interval = 1.0 / self.fps
        encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), self.quality]
        while not self._stop:
            t0 = time.time()
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.1)
                continue
            cv2.putText(frame, time.strftime("%H:%M:%S"), (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            ok, buf = cv2.imencode(".jpg", frame, encode_params)
            if not ok:
                continue
            with self.cond:
                self.latest_jpeg = buf.tobytes()
                self.frame_no += 1
                self.cond.notify_all()
            dt = time.time() - t0
            if dt < interval:
                time.sleep(interval - dt)

    def wait_for_frame(self, last_seen):
        with self.cond:
            while self.frame_no == last_seen and not self._stop:
                self.cond.wait(timeout=1.0)
            return self.frame_no, self.latest_jpeg

    def stop(self):
        self._stop = True
        with self.cond:
            self.cond.notify_all()
        self.cap.release()


def client_handler(conn, addr, broadcaster: FrameBroadcaster):
    print(f"[camera_hub] viewer connected from {addr}")
    last_seen = -1
    try:
        while True:
            frame_no, jpeg = broadcaster.wait_for_frame(last_seen)
            if jpeg is None:
                continue
            last_seen = frame_no
            conn.sendall(struct.pack("!I", len(jpeg)) + jpeg)
    except (ConnectionError, OSError):
        pass
    finally:
        conn.close()
        print(f"[camera_hub] viewer {addr} disconnected")


def main():
    ap = argparse.ArgumentParser(description="Shared local webcam broker")
    ap.add_argument("--port", type=int, default=6005)
    ap.add_argument("--device", type=int, default=0, help="camera index, usually 0")
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--height", type=int, default=240)
    ap.add_argument("--fps", type=float, default=15)
    ap.add_argument("--quality", type=int, default=60, help="JPEG quality 1-100")
    args = ap.parse_args()

    broadcaster = FrameBroadcaster(args.device, args.width, args.height, args.fps, args.quality)
    threading.Thread(target=broadcaster.capture_loop, daemon=True).start()

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((HOST, args.port))
    srv.listen(8)
    srv.settimeout(0.1)
    print(f"[camera_hub] webcam opened (device {args.device}). "
          f"Serving frames on 0.0.0.0:{args.port}")
    print("[camera_hub] Local preview: press 'q' in the preview window to stop.")

    try:
        while True:
            # Accept remote viewers without blocking the local OpenCV preview.
            try:
                conn, addr = srv.accept()
                threading.Thread(
                    target=client_handler,
                    args=(conn, addr, broadcaster),
                    daemon=True
                ).start()
            except socket.timeout:
                pass

            # Show the same latest frame locally on Mac 1.
            with broadcaster.cond:
                jpeg = broadcaster.latest_jpeg

            if jpeg is not None:
                arr = cv2.imdecode(
                    __import__("numpy").frombuffer(jpeg, dtype=__import__("numpy").uint8),
                    cv2.IMREAD_COLOR
                )
                if arr is not None:
                    cv2.imshow("Camera Preview - Mac 1", arr)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

    except KeyboardInterrupt:
        pass
    finally:
        broadcaster.stop()
        srv.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
