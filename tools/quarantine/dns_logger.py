"""The DNS stand-in for sealed_run.sh: listens on 127.0.0.53:53 (UDP), writes each name asked
(one per line, with its query type) to the file given, and answers NXDOMAIN, so nothing resolves.
  usage: python3 -I dns_logger.py <names file>
"""
import socket
import struct
import sys

TYPES = {1: "A", 28: "AAAA", 5: "CNAME", 12: "PTR", 15: "MX", 16: "TXT", 33: "SRV", 65: "HTTPS"}


def qname(msg, at=12):
    labels = []
    while msg[at]:
        n = msg[at]
        labels.append(msg[at + 1: at + 1 + n].decode("ascii", "replace"))
        at += 1 + n
    return ".".join(labels), at + 1


def main(path):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.53", 53))
    with open(path, "a", buffering=1) as log:
        while True:
            msg, peer = s.recvfrom(4096)
            if len(msg) < 17:
                continue
            try:
                name, end = qname(msg)
                qtype = struct.unpack_from(">H", msg, end)[0]
            except (IndexError, struct.error):
                continue
            log.write(f"{name}\t{TYPES.get(qtype, qtype)}\n")
            flags = 0x8183                  # response, recursion desired and available, NXDOMAIN
            s.sendto(msg[:2] + struct.pack(">HHHHH", flags, 1, 0, 0, 0) + msg[12:end + 4], peer)


if __name__ == "__main__":
    main(sys.argv[1])
