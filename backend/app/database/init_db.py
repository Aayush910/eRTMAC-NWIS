"""Create the tables and optionally load synthetic data.

Usage (from the backend folder):
    python -m app.database.init_db              # create tables only
    python -m app.database.init_db --seed       # create tables + synthetic data
    python -m app.database.init_db --reset-synthetic --seed   # wipe synthetic data, reseed
"""
import argparse

from sqlalchemy import inspect

from app.database.connection import SessionLocal, engine
from app.database.models import Base
from app.database.seed import remove_synthetic_data, seed_synthetic_data


def init_db() -> None:
    Base.metadata.create_all(bind=engine)


def main() -> None:
    parser = argparse.ArgumentParser(description="Initialise the NWIS database.")
    parser.add_argument("--seed", action="store_true", help="insert synthetic sample data")
    parser.add_argument("--reset-synthetic", action="store_true",
                        help="delete all synthetic records first")
    args = parser.parse_args()

    init_db()
    print("Tables:", ", ".join(sorted(inspect(engine).get_table_names())))

    with SessionLocal() as db:
        if args.reset_synthetic:
            print(f"Removed {remove_synthetic_data(db)} synthetic wells (and their children).")
        if args.seed:
            print("Seed result:", seed_synthetic_data(db))


if __name__ == "__main__":
    main()