"""
server.py
---------
Central server for the single-laptop video-conferencing simulation.

Owns two sockets:
  * ONE TCP listening socket  -> control channel (signalling/chat).
  * ONE UDP socket             -> media relay (audio + video).

Design notes that map straight onto the assignment's questions:

  DNS
      The server itself doesn't need to resolve anything (clients resolve
      the server's name); see common.resolve_host(), called from
      client.py.

  Sockets
      One TCP listening socket accepts a new connected TCP socket per
      client (handle_client thread). One UDP socket is shared by all
      clients - UDP is connectionless, so the server tells clients
      apart by the (ip, port) each packet arrives from, after clients
      "register" that address with a REGISTER packet.

  TCP vs UDP characteristics
      The TCP control channel guarantees delivery/order: a chat message
      or a "user left" notification will always arrive, but a lost
      control packet is retransmitted internally by the OS, which shows
      up to the app as extra *delay*, never as *loss* or *corruption*.
      The UDP media channel is the opposite: send_media_udp() below can
      silently drop packets (packet_loss_prob) and/or add congestion-
      style delay (queueing before relay) - the app sees *loss* and
      *jitter*, never automatic retransmission, exactly like a real
      RTP stream on a congested link.

  Packet loss / congestion simulation
      loss_prob        - probability an inbound media packet is dropped
                          before being relayed (models a lossy/congested
                          network path).
      delay_range_ms    - extra one-way delay (min,max ms) added before
                          relaying, to simulate queueing delay under
                          congestion. Implemented with threading.Timer so
                          it does not block the receive loop.

Both parameters can be changed live from the server's console while
clients are connected, so you can literally watch call quality degrade
and recover - this is the "network congestion occurs" scenario in the
assignment, reproduced on one machine.
"""

import argparse
import random
import socket
import threading
import time

from common import (
    AUDIO,
    VIDEO,
    REGISTER,
    STREAM_NAME,
    pack_media,
    recv_control,
    send_control,
    unpack_media,
)

# ---------------------------------------------------------------- state --
clients = {}          # client_id -> dict(username, tcp_sock, udp_addr)
clients_lock = threading.Lock()
next_id_lock = threading.Lock()
_next_id = 1

# congestion/impairment knobs, mutated by the console thread
net = {
    "loss_prob": 0.0,       # 0.0..1.0  fraction of media packets dropped
    "delay_min_ms": 0.0,    # extra relay delay range (simulated queueing)
    "delay_max_ms": 0.0,
}

stats = {
    "relayed": 0,
    "dropped": 0,
    "by_stream": {AUDIO: [0, 0], VIDEO: [0, 0]},  # [relayed, dropped]
}
stats_lock = threading.Lock()


def new_client_id():
    global _next_id
    with next_id_lock:
        cid = _next_id
        _next_id += 1
        return cid


# --------------------------------------------------------- TCP control ---
def broadcast(obj, exclude_id=None):
    with clients_lock:
        targets = [(cid, c) for cid, c in clients.items() if cid != exclude_id]
    for cid, c in targets:
        try:
            send_control(c["tcp_sock"], obj)
        except OSError:
            pass  # client will be cleaned up by its own handler thread


def handle_client(conn: socket.socket, addr):
    conn.settimeout(None)
    try:
        hello = recv_control(conn)
        assert hello.get("type") == "HELLO"
        username = hello.get("username", f"user{addr[1]}")
    except Exception:
        conn.close()
        return

    cid = new_client_id()
    with clients_lock:
        clients[cid] = {"username": username, "tcp_sock": conn, "udp_addr": None}
        roster = [{"id": i, "username": c["username"]} for i, c in clients.items() if i != cid]

    print(f"[TCP] {username!r} connected from {addr} -> client_id={cid}")
    send_control(conn, {"type": "WELCOME", "client_id": cid, "peers": roster})
    broadcast({"type": "PEER_JOIN", "id": cid, "username": username}, exclude_id=cid)

    try:
        while True:
            msg = recv_control(conn)
            mtype = msg.get("type")
            if mtype == "CHAT":
                print(f"[CHAT] {username}: {msg.get('text')}")
                broadcast({"type": "CHAT", "id": cid, "username": username,
                           "text": msg.get("text")}, exclude_id=cid)
            elif mtype == "BYE":
                break
    except (ConnectionError, OSError):
        pass
    finally:
        with clients_lock:
            clients.pop(cid, None)
        try:
            conn.close()
        except OSError:
            pass
        print(f"[TCP] {username!r} (id={cid}) disconnected")
        broadcast({"type": "PEER_LEAVE", "id": cid, "username": username})


def tcp_server_loop(host, port):
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((host, port))
    srv.listen(8)
    print(f"[TCP] control channel listening on {host}:{port}")
    while True:
        conn, addr = srv.accept()
        threading.Thread(target=handle_client, args=(conn, addr), daemon=True).start()


# ------------------------------------------------------------ UDP media --
def relay_packet(udp_sock, raw: bytes, sender_id: int, mtype: int):
    """Fan the packet out to every OTHER registered client. Runs either
    immediately or after an artificial delay (see udp_server_loop)."""
    with clients_lock:
        targets = [c["udp_addr"] for i, c in clients.items()
                   if i != sender_id and c["udp_addr"] is not None]
    for addr in targets:
        try:
            udp_sock.sendto(raw, addr)
        except OSError:
            pass
    with stats_lock:
        stats["relayed"] += 1
        stats["by_stream"][mtype][0] += 1


def udp_server_loop(host, port):
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    udp.bind((host, port))
    print(f"[UDP] media channel listening on {host}:{port}")

    while True:
        raw, addr = udp.recvfrom(65536)
        pkt = unpack_media(raw)
        if pkt is None:
            continue

        if pkt["type"] == REGISTER:
            with clients_lock:
                c = clients.get(pkt["client_id"])
                if c is not None:
                    c["udp_addr"] = addr
                    print(f"[UDP] registered client_id={pkt['client_id']} at {addr}")
            continue

        # --- simulate a lossy / congested network path ---
        if random.random() < net["loss_prob"]:
            with stats_lock:
                stats["dropped"] += 1
                stats["by_stream"][pkt["type"]][1] += 1
            continue  # packet is silently lost, exactly like real UDP loss

        delay_ms = random.uniform(net["delay_min_ms"], net["delay_max_ms"])
        if delay_ms <= 0:
            relay_packet(udp, raw, pkt["client_id"], pkt["type"])
        else:
            threading.Timer(delay_ms / 1000.0, relay_packet,
                             args=(udp, raw, pkt["client_id"], pkt["type"])).start()


# --------------------------------------------------------------- console -
HELP = """
Server console commands:
  status                 show connected clients + relay/drop counters
  loss <0..1>             set UDP media packet-loss probability, e.g. 'loss 0.15'
  delay <min_ms> <max_ms> set extra relay delay range, e.g. 'delay 20 120'
  reset                   clear counters
  help                    show this message
  quit                    stop the server
"""


def console_loop():
    print(HELP)
    while True:
        try:
            line = input("server> ").strip()
        except EOFError:
            # stdin isn't an interactive terminal (e.g. launched in the
            # background / via nohup). Keep the server alive instead of
            # exiting - just idle instead of accepting console commands.
            time.sleep(3600)
            continue
        if not line:
            continue
        parts = line.split()
        cmd = parts[0].lower()
        if cmd == "status":
            with clients_lock:
                print(f"-- {len(clients)} client(s) --")
                for cid, c in clients.items():
                    print(f"  id={cid} user={c['username']!r} udp_registered={c['udp_addr'] is not None}")
            with stats_lock:
                print(f"  relayed={stats['relayed']} dropped={stats['dropped']} "
                      f"(loss_prob={net['loss_prob']}, delay={net['delay_min_ms']}-{net['delay_max_ms']}ms)")
                for t, (ok, drop) in stats["by_stream"].items():
                    total = ok + drop
                    pct = (100.0 * drop / total) if total else 0.0
                    print(f"    {STREAM_NAME[t]}: relayed={ok} dropped={drop} ({pct:.1f}% loss)")
        elif cmd == "loss" and len(parts) == 2:
            net["loss_prob"] = max(0.0, min(1.0, float(parts[1])))
            print(f"loss_prob -> {net['loss_prob']}")
        elif cmd == "delay" and len(parts) == 3:
            net["delay_min_ms"] = float(parts[1])
            net["delay_max_ms"] = float(parts[2])
            print(f"delay range -> {net['delay_min_ms']}-{net['delay_max_ms']} ms")
        elif cmd == "reset":
            with stats_lock:
                stats["relayed"] = 0
                stats["dropped"] = 0
                stats["by_stream"] = {AUDIO: [0, 0], VIDEO: [0, 0]}
            print("counters reset")
        elif cmd == "help":
            print(HELP)
        elif cmd == "quit":
            print("shutting down")
            import os
            os._exit(0)
        else:
            print("unrecognised command, type 'help'")


def main():
    ap = argparse.ArgumentParser(description="Video-conference simulation server")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--tcp-port", type=int, default=6000)
    ap.add_argument("--udp-port", type=int, default=6001)
    ap.add_argument("--loss", type=float, default=0.0, help="initial UDP loss probability")
    ap.add_argument("--delay-min", type=float, default=0.0, help="initial min relay delay (ms)")
    ap.add_argument("--delay-max", type=float, default=0.0, help="initial max relay delay (ms)")
    args = ap.parse_args()

    net["loss_prob"] = args.loss
    net["delay_min_ms"] = args.delay_min
    net["delay_max_ms"] = args.delay_max

    threading.Thread(target=tcp_server_loop, args=(args.host, args.tcp_port), daemon=True).start()
    threading.Thread(target=udp_server_loop, args=(args.host, args.udp_port), daemon=True).start()
    time.sleep(0.2)
    console_loop()


if __name__ == "__main__":
    main()
