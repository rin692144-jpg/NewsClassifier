"""Print a free TCP port on 127.0.0.1, starting from the given port (default 8080).

Used by the launcher so NewsClassifier never collides with another service
(e.g. a lab server) that already holds 8080.
"""
import socket, sys
start = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
p = start
while p < start + 100:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", p))
            print(p)
            sys.exit(0)
        except OSError:
            p += 1
print(start)
sys.exit(1)
