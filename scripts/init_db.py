"""Initialize PostgreSQL: run schema and optionally seed reference data."""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from database.db import get_connection


def _statements_from_schema(sql: str):
    """Extract runnable SQL statements; strip comment-only lines so first segment is not dropped."""
    lines = []
    for line in sql.splitlines():
        s = line.strip()
        if s and not s.startswith("--"):
            lines.append(line)
        elif not s:
            lines.append(line)  # keep blank lines so we don't glue tokens
    cleaned = "\n".join(lines)
    return [s.strip() for s in cleaned.split(";") if s.strip()]


def main():
    schema_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "database", "schema.sql")
    with open(schema_path) as f:
        sql = f.read()
    statements = _statements_from_schema(sql)
    for i in range(10):
        try:
            with get_connection() as conn:
                with conn.cursor() as cur:
                    for stmt in statements:
                        cur.execute(stmt + ";")
            print("Schema applied.")
            break
        except Exception as e:
            print(f"Attempt {i+1}: {e}")
            time.sleep(2)
    else:
        sys.exit(1)

    # Seed reference data
    from scripts.seed_reference_data import main as seed_main
    seed_main()


if __name__ == "__main__":
    main()
