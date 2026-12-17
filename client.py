"""
client.py
---------
A conferencing participant - now with REAL video.

Run camera_hub.py once (it opens the physical webcam), then run one
client.py per participant, each in its own terminal:

    python3 camera_hub.py
    python3 client.py --username Asha
    python3 client.py --username Rahul

Both clients pull frames from the SAME camera_hub over a local TCP
connection (127.0.0.1:6005 by default) instead of each trying to open
the webcam themselves - see camera_hub.py's docstring for why. Each
client then sends those frames as ITS OWN outgoing video over the
conferencing UDP channel, so you get real, live, two-way video windows,
sourced from one physical camera. If camera_hub.py isn't running, a
client falls back to a generated placeholder frame instead of crashing.

Full per-participant pipeline:
  1. DNS resolve --host (resolve_host).
  2. TCP connect -> HELLO/WELCOME -> control channel for roster/chat
     (reliable, ordered).
  3. UDP socket -> REGISTER, then continuously:
       - send audio (synthetic, as before) and video (real JPEG frames,
         split into MTU-sized fragments - see common.make_video_fragments)
       - receive whatever the server relays from other participants,
         reassemble video fragments into full frames, and display them
         live in an OpenCV window per peer.
  4. Because one lost UDP fragment ruins the whole frame it belongs to,
     the receiver also tracks *frame*-level completion rate, not just
     raw packet loss - a very direct demonstration of how UDP packet
     loss degrades real-time video quality.
"""

import argparse
import os
import socket
import struct
import sys
import threading
import time
from collections import defaultdict

import cv2
import numpy as np

from common import (
    AUDIO,
    VIDEO,
    REGISTER,
    STREAM_NAME,
    make_video_fragments,
    pack_media,
    recv_control,
    resolve_host,
    send_control,
    unpack_media,
    unpack_video_fragment,
)

AUDIO_FRAME_MS = 20
AUDIO_PAYLOAD_BYTES = 160
VIDEO_FPS = 15
FRAME_STALE_SEC = 1.0  # drop an incomplete reassembling frame after this long

running = threading.Event()
running.set()

peers = {}
peers_lock = threading.Lock()

def _display_available() -> bool:
    """cv2.imshow() doesn't raise a catchable Python exception when there's
    no display/Qt backend available (e.g. an SSH session, a CI box, this
    sandbox) - the underlying Qt library hard-aborts the whole process
    instead. So we must detect "no display" BEFORE ever calling imshow,
    rather than relying on try/except around it."""
    if os.environ.get("VC_SIM_FORCE_NO_DISPLAY") == "1":
        return False
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        return False
    return True


gui_ok = _display_available()  # if False, we never call cv2.imshow at all


# ============================================================ camera in ==
class LocalCamera:
    """Pulls frames from camera_hub.py over localhost TCP. If the hub is
    unreachable, serves a generated placeholder frame instead so the rest
    of the pipeline (and the demo) still works without a webcam."""

    def __init__(self, host, port, username):
        self.host, self.port, self.username = host, port, username
        self.lock = threading.Lock()
        self.latest_jpeg = self._placeholder_jpeg("no camera_hub connected")
        self.connected = False

    def _placeholder_jpeg(self, text):
        img = np.zeros((240, 320, 3), dtype=np.uint8)
        img[:] = (40, 40, 40)
        cv2.putText(img, self.username, (10, 110), cv2.FONT_HERSHEY_SIMPLEX,
                     0.9, (255, 255, 255), 2)
        cv2.putText(img, text, (10, 140), cv2.FONT_HERSHEY_SIMPLEX,
                     0.45, (180, 180, 180), 1)
        ok, buf = cv2.imencode(".jpg", img)
        return buf.tobytes()

    def get_jpeg(self):
        with self.lock:
            return self.latest_jpeg

    def run(self):
        while running.is_set():
            try:
                sock = socket.create_connection((self.host, self.port), timeout=2)
            except OSError:
                self.connected = False
                time.sleep(2.0)
                continue
            self.connected = True
            print(f"[camera] connected to camera_hub at {self.host}:{self.port}")
            try:
                while running.is_set():
                    hdr = self._recv_exact(sock, 4)
                    (length,) = struct.unpack("!I", hdr)
                    data = self._recv_exact(sock, length)
                    with self.lock:
                        self.latest_jpeg = data
            except (ConnectionError, OSError):
                pass
            finally:
                sock.close()
            self.connected = False
            with self.lock:
                self.latest_jpeg = self._placeholder_jpeg("camera_hub disconnected")
            if running.is_set():
                time.sleep(1.0)

    @staticmethod
    def _recv_exact(sock, n):
        buf = b""
        while len(buf) < n:
            chunk = sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("camera_hub closed connection")
            buf += chunk
        return buf


# ============================================================= control ===
def control_listener(sock):
    while running.is_set():
        try:
            msg = recv_control(sock)
        except (ConnectionError, OSError):
            print("[control] server connection closed")
            running.clear()
            break
        mtype = msg.get("type")
        if mtype == "PEER_JOIN":
            with peers_lock:
                peers[msg["id"]] = msg["username"]
            print(f"\n*** {msg['username']} joined ***")
        elif mtype == "PEER_LEAVE":
            with peers_lock:
                peers.pop(msg["id"], None)
            print(f"\n*** {msg['username']} left ***")
        elif mtype == "CHAT":
            print(f"\n[{msg['username']}] {msg['text']}")


def stdin_loop(tcp_sock):
    print("Type text + Enter to chat, or /quit to leave. "
          "(With video windows open, press 'q' in a video window to quit instead.)")
    for line in sys.stdin:
        line = line.rstrip("\n")
        if not running.is_set():
            break
        if line == "/quit":
            try:
                send_control(tcp_sock, {"type": "BYE"})
            except OSError:
                pass
            running.clear()
            break
        elif line:
            try:
                send_control(tcp_sock, {"type": "CHAT", "text": line})
            except OSError:
                running.clear()
                break
    # stdin closed (Ctrl+D / EOF) without an explicit /quit - treat it the
    # same as /quit rather than leaving the client running with no way to
    # stop it from the terminal.
    if running.is_set():
        try:
            send_control(tcp_sock, {"type": "BYE"})
        except OSError:
            pass
        running.clear()


# =============================================================== media ===
def audio_sender(udp_sock, server_udp_addr, client_id):
    seq = 0
    interval = AUDIO_FRAME_MS / 1000.0
    while running.is_set():
        payload = (f"A{client_id}-{seq}".encode() + b"\0" * AUDIO_PAYLOAD_BYTES)[:AUDIO_PAYLOAD_BYTES]
        try:
            udp_sock.sendto(pack_media(seq, AUDIO, client_id, payload), server_udp_addr)
        except OSError:
            pass
        seq += 1
        time.sleep(interval)


def video_sender(udp_sock, server_udp_addr, client_id, camera: "LocalCamera"):
    seq = 0        # per-fragment sequence number (used for loss stats)
    frame_id = 0   # per-frame id (used for reassembly)
    interval = 1.0 / VIDEO_FPS
    while running.is_set():
        jpeg = camera.get_jpeg()
        for frag_payload in make_video_fragments(frame_id, jpeg):
            try:
                udp_sock.sendto(pack_media(seq, VIDEO, client_id, frag_payload), server_udp_addr)
            except OSError:
                pass
            seq += 1
        frame_id = (frame_id + 1) & 0xFFFFFFFF
        time.sleep(interval)


class PeerVideo:
    """Reassembly state + decoded frame for ONE remote participant."""
    def __init__(self):
        self.pending = {}          # frame_id -> {frag_cnt, chunks: {idx: bytes}, t0}
        self.latest_frame_bgr = None
        self.frames_started = 0
        self.frames_completed = 0


peer_video = defaultdict(PeerVideo)
peer_video_lock = threading.Lock()


class StreamStats:
    __slots__ = ("received", "max_seq", "delays")

    def __init__(self):
        self.received = 0
        self.max_seq = -1
        self.delays = []


rx_stats = defaultdict(StreamStats)
rx_lock = threading.Lock()


def _handle_video_fragment(cid, payload):
    frag = unpack_video_fragment(payload)
    if frag is None:
        return
    now = time.time()
    with peer_video_lock:
        pv = peer_video[cid]
        entry = pv.pending.get(frag["frame_id"])
        if entry is None:
            entry = {"frag_cnt": frag["frag_cnt"], "chunks": {}, "t0": now}
            pv.pending[frag["frame_id"]] = entry
            pv.frames_started += 1
        entry["chunks"][frag["frag_idx"]] = frag["chunk"]

        # drop stale/incomplete frames so a lost fragment doesn't leak memory
        stale = [fid for fid, e in pv.pending.items() if now - e["t0"] > FRAME_STALE_SEC]
        for fid in stale:
            del pv.pending[fid]

        if len(entry["chunks"]) == entry["frag_cnt"]:
            jpeg = b"".join(entry["chunks"][i] for i in range(entry["frag_cnt"]))
            del pv.pending[frag["frame_id"]]
            arr = np.frombuffer(jpeg, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is not None:
                pv.latest_frame_bgr = img
                pv.frames_completed += 1


def media_receiver(udp_sock):
    udp_sock.settimeout(1.0)
    while running.is_set():
        try:
            raw, _ = udp_sock.recvfrom(65536)
        except socket.timeout:
            continue
        except OSError:
            break
        pkt = unpack_media(raw)
        if pkt is None or pkt["type"] not in (AUDIO, VIDEO):
            continue
        now = time.time()
        delay_ms = max(0.0, (now - pkt["send_ts"]) * 1000.0)
        key = (pkt["client_id"], pkt["type"])
        with rx_lock:
            st = rx_stats[key]
            st.received += 1
            st.max_seq = max(st.max_seq, pkt["seq"])
            st.delays.append(delay_ms)
            if len(st.delays) > 200:
                st.delays.pop(0)

        if pkt["type"] == VIDEO:
            _handle_video_fragment(pkt["client_id"], pkt["payload"])


def stats_printer():
    while running.is_set():
        time.sleep(4.0)
        with rx_lock, peers_lock, peer_video_lock:
            if not rx_stats:
                continue
            print("\n--- live receive stats (per remote participant/stream) ---")
            for (cid, stype), st in sorted(rx_stats.items()):
                uname = peers.get(cid, f"id{cid}")
                expected = st.max_seq + 1 if st.max_seq >= 0 else 0
                loss_pct = max(0.0, 100.0 * (expected - st.received) / expected) if expected else 0.0
                avg_delay = sum(st.delays) / len(st.delays) if st.delays else 0.0
                jitter = (max(st.delays) - min(st.delays)) if len(st.delays) > 1 else 0.0
                extra = ""
                if stype == VIDEO:
                    pv = peer_video.get(cid)
                    if pv and pv.frames_started:
                        frame_ok_pct = 100.0 * pv.frames_completed / pv.frames_started
                        extra = f"  frames_complete={frame_ok_pct:5.1f}%"
                print(f"  {uname:<10} {STREAM_NAME[stype]:<6} "
                      f"recv={st.received:<5} pkt_loss={loss_pct:5.1f}%  "
                      f"avg_delay={avg_delay:6.1f}ms  jitter={jitter:6.1f}ms{extra}")
            print("-----------------------------------------------------------")


# ============================================================= render ====
def render_loop(camera: "LocalCamera", tcp_sock):
    """Runs on the MAIN thread (required by OpenCV's GUI on most
    platforms). Shows the local camera preview + one window per peer with
    video. Falls back to headless (no windows) automatically if this
    machine has no display."""
    while running.is_set():
        self_jpeg = camera.get_jpeg()
        arr = np.frombuffer(self_jpeg, dtype=np.uint8)
        self_img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if self_img is not None:
            cv2.imshow("You (local camera)", self_img)

        with peer_video_lock, peers_lock:
            items = list(peer_video.items())
        for cid, pv in items:
            if pv.latest_frame_bgr is not None:
                uname = peers.get(cid, f"id{cid}")
                cv2.imshow(f"{uname} (remote video)", pv.latest_frame_bgr)

        key = cv2.waitKey(30) & 0xFF
        if key == ord("q"):
            try:
                send_control(tcp_sock, {"type": "BYE"})
            except OSError:
                pass
            running.clear()
            break
    cv2.destroyAllWindows()


def headless_wait_loop():
    """Used instead of render_loop() when no display is available. Keeps
    the main thread alive (stats/media/chat all run on background
    threads regardless) until /quit, 'BYE', or Ctrl+C."""
    print("[video] no display detected - running in text-only mode "
          "(video is still being sent/received/measured, just not shown). "
          "Set the DISPLAY environment variable / run on a desktop session "
          "to see the video windows.")
    while running.is_set():
        time.sleep(0.5)


# ================================================================= main ==
def main():
    ap = argparse.ArgumentParser(description="Video-conference simulation client")
    ap.add_argument("--username", required=True)
    ap.add_argument("--host", default="localhost", help="conferencing server hostname")
    ap.add_argument("--tcp-port", type=int, default=6000)
    ap.add_argument("--udp-port", type=int, default=6001)
    ap.add_argument("--camera-host", default=None, help="camera_hub.py host (defaults to --host)")
    ap.add_argument("--camera-port", type=int, default=6005)
    ap.add_argument("--no-display", action="store_true",
                     help="never open video windows (text stats only)")
    args = ap.parse_args()
    # In the two-Mac setup, the camera hub is normally on the same Mac
    # as the conferencing server. If --camera-host is not supplied,
    # use the same host supplied with --host.
    if args.camera_host is None:
        args.camera_host = args.host

    global gui_ok
    if args.no_display:
        gui_ok = False

    try:
        ip, dns_ms = resolve_host(args.host)
    except socket.gaierror as e:
        print(f"[DNS] could not resolve {args.host!r}: {e}")
        print("      Check the hostname/IP is correct and both machines "
              "are on the same network.")
        sys.exit(1)
    print(f"[DNS] {args.host!r} -> {ip}  (resolved in {dns_ms:.2f} ms)")

    tcp_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    tcp_sock.settimeout(5.0)
    t0 = time.perf_counter()
    try:
        tcp_sock.connect((ip, args.tcp_port))
    except (OSError, socket.timeout) as e:
        print(f"[TCP] could not connect to {ip}:{args.tcp_port}: {e}")
        print("      Check that server.py is running there, that both "
              "machines are on the same network, and that the server's "
              "firewall allows incoming connections on this port.")
        sys.exit(1)
    tcp_sock.settimeout(None)
    print(f"[TCP] connected to {ip}:{args.tcp_port} in {(time.perf_counter()-t0)*1000:.2f} ms")
    send_control(tcp_sock, {"type": "HELLO", "username": args.username})
    welcome = recv_control(tcp_sock)
    my_id = welcome["client_id"]
    with peers_lock:
        for p in welcome["peers"]:
            peers[p["id"]] = p["username"]
    print(f"[TCP] joined as client_id={my_id}. Current peers: "
          f"{[p['username'] for p in welcome['peers']] or 'none yet'}")

    udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    udp_sock.bind(("0.0.0.0", 0))
    server_udp_addr = (ip, args.udp_port)
    udp_sock.sendto(pack_media(0, REGISTER, my_id, b""), server_udp_addr)
    print(f"[UDP] registered with server media relay at {server_udp_addr}")

    camera = LocalCamera(args.camera_host, args.camera_port, args.username)

    threads = [
        threading.Thread(target=camera.run, daemon=True),
        threading.Thread(target=control_listener, args=(tcp_sock,), daemon=True),
        threading.Thread(target=audio_sender, args=(udp_sock, server_udp_addr, my_id), daemon=True),
        threading.Thread(target=video_sender, args=(udp_sock, server_udp_addr, my_id, camera), daemon=True),
        threading.Thread(target=media_receiver, args=(udp_sock,), daemon=True),
        threading.Thread(target=stats_printer, daemon=True),
        threading.Thread(target=stdin_loop, args=(tcp_sock,), daemon=True),
    ]
    for t in threads:
        t.start()

    try:
        if gui_ok:
            render_loop(camera, tcp_sock)   # blocks on the main thread until quit
        else:
            headless_wait_loop()
    except KeyboardInterrupt:
        try:
            send_control(tcp_sock, {"type": "BYE"})
        except OSError:
            pass

    running.clear()
    time.sleep(0.3)
    tcp_sock.close()
    udp_sock.close()
    print("disconnected.")


if __name__ == "__main__":
    main()
