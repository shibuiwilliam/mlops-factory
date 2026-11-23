-- W04: a lease so that only one dispatcher acts on the ledger at a time.
CREATE TABLE leases (
  name TEXT PRIMARY KEY,
  owner TEXT NOT NULL,
  pid INTEGER NOT NULL,
  pid_create_time REAL NOT NULL,
  expires_at REAL NOT NULL,
  updated_at TEXT NOT NULL
);
