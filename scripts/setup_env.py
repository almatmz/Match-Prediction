"""Create local secrets once; safe on Windows, macOS and Linux, without dependencies."""

import secrets
from pathlib import Path


def main() -> None:
    """Leave existing configuration intact; print no generated secret."""
    root = Path(__file__).resolve().parents[1]
    path = root / ".env"
    if path.exists():
        print(".env already exists; no changes")
        return
    password, token = secrets.token_hex(24), secrets.token_hex(32)
    template = (root / ".env.example").read_text(encoding="utf-8")
    template = template.replace("replace-with-a-long-local-password", password)
    template = template.replace("replace-with-at-least-32-random-characters", token)
    path.write_text(template, encoding="utf-8")
    print("Created .env with random local PostgreSQL password and ADMIN_TOKEN")


if __name__ == "__main__":
    main()
