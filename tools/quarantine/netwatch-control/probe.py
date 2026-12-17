"""Negative control for the model quarantine: a program that deliberately uses the network.

Run inside netwatch (netwatch.py, a network-capture harness kept outside this repository). It makes one DNS lookup and one HTTPS
request to example.com, a domain reserved for examples. If the quarantine works, netwatch's
report for this run must list both: network calls in strace, and packets sent as the test user
in the capture. A report showing nothing would mean the harness is blind, and no model result
from it could be trusted.
"""
import socket
import urllib.request

try:
    print("dns:", socket.getaddrinfo("example.com", 443, proto=socket.IPPROTO_TCP)[0][4])
except OSError as e:
    print("dns failed:", e)
try:
    with urllib.request.urlopen("https://example.com/", timeout=15) as r:
        print("https status:", r.status)
except Exception as e:  # report and go on; the attempt is what is being tested
    print("https failed:", e)
