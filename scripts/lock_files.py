"""Encrypt files or folders in place until grading (Fernet), or decrypt them.

  python scripts/lock_files.py lock PATH...    -> each file becomes FILE.locked; prints a new key
  python scripts/lock_files.py unlock KEY PATH...

Used by blind tests: the answer key and the source bank stay unreadable
while contestants work; only whoever holds the printed key can grade.
"""
import sys
from pathlib import Path

from cryptography.fernet import Fernet


def _files(paths, suffix_filter):
    for p in map(Path, paths):
        items = [p] if p.is_file() else sorted(x for x in p.rglob("*") if x.is_file())
        for f in items:
            if suffix_filter(f):
                yield f


def main():
    cmd = sys.argv[1]
    if cmd == "lock":
        key = Fernet.generate_key()
        box = Fernet(key)
        n = 0
        for f in _files(sys.argv[2:], lambda f: f.suffix != ".locked"):
            f.with_name(f.name + ".locked").write_bytes(box.encrypt(f.read_bytes()))
            f.unlink()
            n += 1
        print(f"locked {n} file(s); key: {key.decode()}")
    elif cmd == "unlock":
        box = Fernet(sys.argv[2].encode())
        n = 0
        for f in _files(sys.argv[3:], lambda f: f.suffix == ".locked"):
            f.with_name(f.name[:-len(".locked")]).write_bytes(box.decrypt(f.read_bytes()))
            f.unlink()
            n += 1
        print(f"unlocked {n} file(s)")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
