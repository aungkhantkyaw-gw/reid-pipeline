"""Start only the optional workstation database services. No remote configuration."""
from pathlib import Path
import secrets
import subprocess


ROOT = Path(__file__).resolve().parents[1]


def main():
    directory = ROOT / "data" / "local-db"
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    for name in ("postgres", "reid", "pgadmin"):
        path = directory / f"{name}.password"
        if not path.exists():
            with path.open("x", encoding="ascii") as out:
                out.write(secrets.token_hex(24))
        if not path.read_text(encoding="ascii").strip():
            raise SystemExit(f"Missing password in {path}. Restore the original before starting.")
    subprocess.run(
        ["docker", "compose", "-f", "compose.local.yaml", "up", "-d", "--wait", "--wait-timeout", "180"],
        cwd=ROOT, check=True,
    )
    print("PostgreSQL  127.0.0.1:55432  reid_app  reid_pipeline / reid_test")
    print("pgAdmin     http://127.0.0.1:55050  admin@reid.example.com")
    print(f"Local passwords are stored in {directory}")


if __name__ == "__main__":
    main()
