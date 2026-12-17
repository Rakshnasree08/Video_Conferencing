"""
common.py
---------
Shared protocol definitions and helpers for the mini video-conferencing
simulation (server.py + client.py).

Two logical channels are used, mirroring a real conferencing app:

  * TCP "control channel"  -> reliable, ordered. Used for signalling:
        joining, leaving, the participant roster, and text chat.
        (Analogous to SIP/WebSocket signalling in a real system.)

  * UDP "media channel"    -> best-effort, low-latency. Used for the
        continuous audio/video stream. Loss is tolerated, ordering is
        NOT guaranteed, and the receiver must cope with missing /
        out-of-order packets. (Analogous to RTP.)

Both clients run on the same laptop and talk to the server through
127.0.0.1 (loopback). The *code path* is identical to what would run
across a real WAN (DNS lookup -> socket() -> connect()/sendto()) -
only the physical wire and real propagation delay are missing.
server.py adds a configurable impairment layer (packet loss %, extra
delay) on the media relay so that congestion / quality-degradation
effects can still be observed and measured on a single machine.
"""

import json
import socket
import struct
import time

# ---------------------------------------------------------------- DNS ----
def resolve_host(hostname: str):
    """
    Demonstrates the DNS-resolution step every client performs before it
    can open a socket to a named server. On 'localhost' this resolves
    instantly from the OS hosts table/cache; against a real domain it
    would cost one or more round trips to a DNS resolver, which is why
    slow/failed DNS is one of the first places a real conferencing app
    can add latency before any media even starts flowing.
    """
    t0 = time.perf_counter()
    ip = socket.gethostbyname(hostname)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return ip, dt_ms


# ------------------------------------------------- TCP control channel ---
TCP_HEADER_LEN = 4  # 4-byte big-endian length prefix before each JSON msg


def send_control(sock: socket.socket, obj: dict):
    data = json.dumps(obj).encode("utf-8")
    sock.sendall(struct.pack("!I", len(data)) + data)


def recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = b""
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("peer closed connection")
        buf += chunk
    return buf


def recv_control(sock: socket.socket) -> dict:
    hdr = recv_exact(sock, TCP_HEADER_LEN)
    (length,) = struct.unpack("!I", hdr)
    data = recv_exact(sock, length)
    return json.loads(data.decode("utf-8"))


# --------------------------------------------------- UDP media channel ---
MEDIA_MAGIC = 0xC0FFEE
# magic(4) seq(4) type(1) client_id(4) send_ts(8,double) payload_len(4)
MEDIA_HEADER_FMT = "!IIBIdI"
MEDIA_HEADER_LEN = struct.calcsize(MEDIA_HEADER_FMT)

AUDIO = 0
VIDEO = 1
REGISTER = 2  # empty-payload packet a client sends so the server learns
              # which (ip, udp_port) belongs to which client_id


def pack_media(seq: int, mtype: int, client_id: int, payload: bytes) -> bytes:
    header = struct.pack(
        MEDIA_HEADER_FMT, MEDIA_MAGIC, seq, mtype, client_id, time.time(), len(payload)
    )
    return header + payload


def unpack_media(packet: bytes):
    if len(packet) < MEDIA_HEADER_LEN:
        return None
    magic, seq, mtype, client_id, send_ts, plen = struct.unpack(
        MEDIA_HEADER_FMT, packet[:MEDIA_HEADER_LEN]
    )
    if magic != MEDIA_MAGIC:
        return None
    payload = packet[MEDIA_HEADER_LEN : MEDIA_HEADER_LEN + plen]
    return {
        "seq": seq,
        "type": mtype,
        "client_id": client_id,
        "send_ts": send_ts,
        "payload": payload,
    }


STREAM_NAME = {AUDIO: "audio", VIDEO: "video"}


# ------------------------------------------- video frame fragmentation ---
# A JPEG-encoded webcam frame is usually bigger than one "safe" network
# packet, so - exactly like a real video codec feeding RTP - each frame is
# split into small fragments before being handed to pack_media()/sendto().
# The receiver must reassemble all fragments of a frame before it can
# decode/display it, which is *why* losing a single UDP packet can ruin an
# entire video frame even though only one fragment out of many was dropped.
VIDEO_CHUNK_SIZE = 1200  # bytes of JPEG data per fragment (MTU-safe size)
FRAG_HEADER_FMT = "!IHH"  # frame_id(4) frag_index(2) frag_count(2)
FRAG_HEADER_LEN = struct.calcsize(FRAG_HEADER_FMT)


def make_video_fragments(frame_id: int, jpeg_bytes: bytes):
    """Split one JPEG frame into a list of payloads, each ready to be
    passed straight into pack_media(..., VIDEO, ...)."""
    chunks = [jpeg_bytes[i : i + VIDEO_CHUNK_SIZE] for i in range(0, len(jpeg_bytes), VIDEO_CHUNK_SIZE)] or [b""]
    frag_count = len(chunks)
    fragments = []
    for idx, chunk in enumerate(chunks):
        header = struct.pack(FRAG_HEADER_FMT, frame_id, idx, frag_count)
        fragments.append(header + chunk)
    return fragments


def unpack_video_fragment(payload: bytes):
    if len(payload) < FRAG_HEADER_LEN:
        return None
    frame_id, frag_idx, frag_cnt = struct.unpack(FRAG_HEADER_FMT, payload[:FRAG_HEADER_LEN])
    chunk = payload[FRAG_HEADER_LEN:]
    return {"frame_id": frame_id, "frag_idx": frag_idx, "frag_cnt": frag_cnt, "chunk": chunk}
