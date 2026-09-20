import os
from sqlalchemy import create_engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker

# Retrieve database URL from environment variables
# For docker: postgresql://user:password@db:5432/bizchain
# For local run outside docker: postgresql://user:password@localhost:5435/bizchain
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://user:password@localhost:5435/bizchain")

engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
