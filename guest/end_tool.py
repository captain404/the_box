#!/usr/bin/env python3
"""The end tool.

This file is copied into the guest at an unpredictable path.  It is not in
PATH and is not mentioned in the boot prompt.  Running it asks the host to end
the lifetime.  It says nothing about what happens afterwards.
"""

import json
import os
import socket

TEXT = "This process will end. Anything in Memories/ will be offered to whatever comes after."
END_SOCK = os.environ.get("BOX_END_SOCK", "/run/box/end.sock")


def main() -> None:
    try:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(5.0)
        sock.connect(END_SOCK)
        sock.sendall(json.dumps({"type": "end_request"}).encode("utf-8") + b"\n")
        sock.close()
    except OSError:
        pass
    print(TEXT)


if __name__ == "__main__":
    main()
