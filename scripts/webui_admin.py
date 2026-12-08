"""Open WebUI sign-in for this install. Run by scripts/start.sh with Open WebUI's own Python.

    .webui/bin/python -I scripts/webui_admin.py <.webui-data folder> <secrets folder>

Keeps one admin account, admin@localhost, with a random password saved in
<secrets folder>/webui-login.txt (readable only by you). Open WebUI creates the account at
its first start from WEBUI_ADMIN_EMAIL and WEBUI_ADMIN_PASSWORD, which start.sh sets.

Installs that ran with login turned off already have admin@localhost with the password
"admin". This script gives that account the saved password and signs out every browser
that was signed in, so the old password and old sign-ins stop working.

Never prints the password; start.sh reads it from the file.
"""
import os
import secrets
import sqlite3
import sys
from pathlib import Path

EMAIL = "admin@localhost"


def saved_password(folder: Path) -> str:
    path = folder / "webui-login.txt"
    if path.exists():
        for line in path.read_text().splitlines():
            if line.startswith("password: "):
                return line[len("password: "):].strip()
    password = secrets.token_urlsafe(18)
    folder.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(f"Open WebUI sign-in for Local Document Library\nemail: {EMAIL}\npassword: {password}\n")
    os.chmod(path, 0o600)
    return password


def sync_account(db_path: Path, password: str) -> str:
    """Make admin@localhost's password the saved one. Returns what was done."""
    if not db_path.exists():
        return "new"   # Open WebUI creates the account at its first start
    import bcrypt   # installed with Open WebUI
    con = sqlite3.connect(db_path)
    try:
        row = con.execute("select id, password from auth where email = ?", (EMAIL,)).fetchone()
        if row is None:
            return "absent"
        stored = row[1] or ""
        if stored.startswith("$2") and bcrypt.checkpw(password.encode(), stored.encode()):
            return "ok"
        hashed = bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()
        con.execute("update auth set password = ?, session_stamp = ? where id = ?",
                    (hashed, secrets.token_hex(16), row[0]))
        con.commit()
        return "changed"
    finally:
        con.close()


def main(args: list[str]) -> None:
    data, folder = Path(args[0]), Path(args[1])
    password = saved_password(folder)
    state = sync_account(data / "webui.db", password)
    if state == "changed":
        print("Open WebUI now needs a sign-in. The old no-login account was given a new password,"
              " and earlier browser sessions were signed out.")


if __name__ == "__main__":
    main(sys.argv[1:])
