"""Deterministic generator for infra/seed.sql.

All data is invented. The output is plain SQL that loads unchanged into both
Postgres 16 and SQLite, so the Docker path and the zero-Docker path share one seed.

Usage:  python infra/generate_seed.py          (rewrites infra/seed.sql)
        python infra/generate_seed.py --check  (exit 1 if seed.sql is stale)
"""

from __future__ import annotations

import random
import sys
from datetime import date, timedelta
from pathlib import Path

SEED = 20260630
AS_OF = date(2026, 6, 30)  # last day covered by the warehouse
START = date(2025, 1, 6)
OUT = Path(__file__).with_name("seed.sql")

REGIONS = ["North", "South", "East", "West"]
CITIES = {
    "North": ["Alderbrook", "Fenwick", "Harrowgate"],
    "South": ["Marlow Bay", "Pinecrest", "Saltford"],
    "East": ["Eastmere", "Kingsbridge", "Thornbury"],
    "West": ["Westhaven", "Redcliff", "Dunmore"],
}
TRADES = ["Electrical", "Civil", "Mechanical", "Fibre", "Inspection"]
CREW_NAMES = [
    "Alpha", "Bravo", "Charlie", "Delta", "Echo",
    "Foxtrot", "Golf", "Hotel", "India", "Juliet",
]  # fmt: skip
FIRST = [
    "Ana", "Ben", "Carla", "Dario", "Elena", "Felix", "Gina", "Hugo", "Iris", "Jonas",
    "Kara", "Liam", "Mina", "Noel", "Olga", "Pavel", "Rosa", "Sven", "Tess", "Umar",
]  # fmt: skip
LAST = [
    "Abbot", "Brandt", "Castell", "Drummond", "Ekstrom", "Fontaine", "Garber", "Holt",
    "Ivers", "Jarvis", "Kessler", "Lindqvist", "Moreau", "Novak", "Okafor",
]  # fmt: skip
CLIENTS = [
    "Northwind Utilities", "Halcyon Rail", "Brightline Telecom", "Meridian Water",
    "Summit Logistics", "Orchard Housing Trust", "Pelican Ports", "Vantage Energy",
]  # fmt: skip
PROJECT_KINDS = [
    "Substation Upgrade", "Fibre Rollout", "Depot Refit", "Pump Station",
    "Platform Extension", "Warehouse Fit-out", "Street Lighting", "Solar Array",
]  # fmt: skip
TASK_TYPES = ["Survey", "Excavation", "Cabling", "Installation", "Testing",
              "Inspection", "Commissioning", "Remediation"]  # fmt: skip
LINE_ITEMS = ["Labour", "Materials", "Plant hire", "Traffic management",
              "Design services", "Testing and commissioning", "Waste disposal"]  # fmt: skip

DDL = """
DROP VIEW IF EXISTS v_crew_productivity;
DROP VIEW IF EXISTS v_project_financials;
DROP TABLE IF EXISTS invoice_lines;
DROP TABLE IF EXISTS invoices;
DROP TABLE IF EXISTS timesheets;
DROP TABLE IF EXISTS tasks;
DROP TABLE IF EXISTS projects;
DROP TABLE IF EXISTS employees;
DROP TABLE IF EXISTS crews;
DROP TABLE IF EXISTS sites;

CREATE TABLE sites (
    site_id      INTEGER PRIMARY KEY,
    site_name    TEXT NOT NULL,
    region       TEXT NOT NULL,
    city         TEXT NOT NULL
);

CREATE TABLE crews (
    crew_id      INTEGER PRIMARY KEY,
    crew_name    TEXT NOT NULL,
    trade        TEXT NOT NULL,
    home_region  TEXT NOT NULL
);

-- Person-level data. Deliberately NOT on the agent's table allowlist and NOT
-- granted to the read-only role: per-person pay questions must escalate.
CREATE TABLE employees (
    employee_id  INTEGER PRIMARY KEY,
    full_name    TEXT NOT NULL,
    crew_id      INTEGER NOT NULL REFERENCES crews (crew_id),
    job_title    TEXT NOT NULL,
    hourly_rate  NUMERIC(8, 2) NOT NULL,
    hired_on     DATE NOT NULL
);

CREATE TABLE projects (
    project_id     INTEGER PRIMARY KEY,
    project_name   TEXT NOT NULL,
    site_id        INTEGER NOT NULL REFERENCES sites (site_id),
    client_name    TEXT NOT NULL,
    status         TEXT NOT NULL,
    start_date     DATE NOT NULL,
    end_date       DATE,
    budget_amount  NUMERIC(12, 2) NOT NULL
);

CREATE TABLE tasks (
    task_id          INTEGER PRIMARY KEY,
    project_id       INTEGER NOT NULL REFERENCES projects (project_id),
    crew_id          INTEGER NOT NULL REFERENCES crews (crew_id),
    task_type        TEXT NOT NULL,
    status           TEXT NOT NULL,
    planned_date     DATE NOT NULL,
    completed_on     DATE,
    estimated_hours  NUMERIC(6, 1) NOT NULL
);

CREATE TABLE timesheets (
    timesheet_id  INTEGER PRIMARY KEY,
    employee_id   INTEGER NOT NULL REFERENCES employees (employee_id),
    crew_id       INTEGER NOT NULL REFERENCES crews (crew_id),
    task_id       INTEGER NOT NULL REFERENCES tasks (task_id),
    work_date     DATE NOT NULL,
    hours         NUMERIC(4, 1) NOT NULL
);

CREATE TABLE invoices (
    invoice_id  INTEGER PRIMARY KEY,
    project_id  INTEGER NOT NULL REFERENCES projects (project_id),
    issued_on   DATE NOT NULL,
    due_on      DATE NOT NULL,
    status      TEXT NOT NULL,
    paid_on     DATE
);

CREATE TABLE invoice_lines (
    line_id      INTEGER PRIMARY KEY,
    invoice_id   INTEGER NOT NULL REFERENCES invoices (invoice_id),
    description  TEXT NOT NULL,
    quantity     NUMERIC(8, 2) NOT NULL,
    unit_price   NUMERIC(10, 2) NOT NULL,
    amount       NUMERIC(12, 2) NOT NULL
);
"""

VIEWS = """
CREATE VIEW v_crew_productivity AS
SELECT c.crew_id,
       c.crew_name,
       c.trade,
       (SELECT COUNT(*) FROM tasks t WHERE t.crew_id = c.crew_id) AS tasks_total,
       (SELECT COUNT(*) FROM tasks t
         WHERE t.crew_id = c.crew_id AND t.status = 'completed') AS tasks_completed,
       (SELECT COALESCE(SUM(ts.hours), 0) FROM timesheets ts
         WHERE ts.crew_id = c.crew_id) AS hours_logged
FROM crews c;

CREATE VIEW v_project_financials AS
SELECT p.project_id,
       p.project_name,
       p.client_name,
       p.status,
       p.budget_amount,
       COALESCE(SUM(il.amount), 0) AS invoiced_amount,
       COALESCE(SUM(CASE WHEN i.status = 'paid' THEN il.amount ELSE 0 END), 0) AS paid_amount,
       COALESCE(SUM(CASE WHEN i.status <> 'paid' THEN il.amount ELSE 0 END), 0)
           AS outstanding_amount
FROM projects p
LEFT JOIN invoices i ON i.project_id = p.project_id
LEFT JOIN invoice_lines il ON il.invoice_id = i.invoice_id
GROUP BY p.project_id, p.project_name, p.client_name, p.status, p.budget_amount;
"""


def _lit(value: object) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, date):
        return f"'{value.isoformat()}'"
    return "'" + str(value).replace("'", "''") + "'"


def _insert(table: str, columns: list[str], rows: list[tuple[object, ...]]) -> str:
    out: list[str] = []
    for start in range(0, len(rows), 200):
        chunk = rows[start : start + 200]
        values = ",\n".join("(" + ", ".join(_lit(v) for v in row) + ")" for row in chunk)
        out.append(f"INSERT INTO {table} ({', '.join(columns)}) VALUES\n{values};\n")
    return "\n".join(out)


def build() -> str:
    rng = random.Random(SEED)
    span = (AS_OF - START).days

    sites = []
    for i in range(1, 13):
        region = REGIONS[(i - 1) % 4]
        city = CITIES[region][(i - 1) // 4 % 3]
        sites.append((i, f"{city} Yard {i:02d}", region, city))

    crews = [
        (i, f"Crew {CREW_NAMES[i - 1]}", TRADES[(i - 1) % len(TRADES)], REGIONS[(i - 1) % 4])
        for i in range(1, 11)
    ]

    employees = []
    for i in range(1, 61):
        crew_id = (i - 1) % 10 + 1
        title = "Crew Lead" if i <= 10 else rng.choice(["Technician", "Operative", "Apprentice"])
        rate = round(rng.uniform(18, 32) + (14 if title == "Crew Lead" else 0), 2)
        hired = date(2019, 1, 1) + timedelta(days=rng.randrange(0, 2000))
        name = f"{FIRST[(i * 7) % len(FIRST)]} {LAST[(i * 11) % len(LAST)]}"
        employees.append((i, name, crew_id, title, rate, hired))

    projects = []
    for i in range(1, 41):
        start = START + timedelta(days=rng.randrange(0, span - 90))
        status = rng.choices(["active", "completed", "on_hold"], weights=[6, 3, 1])[0]
        end = start + timedelta(days=rng.randrange(60, 300)) if status == "completed" else None
        if end is not None and end > AS_OF:
            end = AS_OF
        site = sites[rng.randrange(len(sites))]
        name = f"{site[3]} {rng.choice(PROJECT_KINDS)} {i:02d}"
        budget = float(rng.randrange(80, 900) * 1000)
        projects.append((i, name, site[0], rng.choice(CLIENTS), status, start, end, budget))

    tasks = []
    for i in range(1, 1501):
        project = projects[rng.randrange(len(projects))]
        planned = project[5] + timedelta(days=rng.randrange(0, 240))
        crew_id = rng.randrange(1, 11)
        est = float(rng.randrange(4, 80))
        completed: date | None = None
        if planned <= AS_OF:
            status = rng.choices(["completed", "in_progress", "cancelled"], weights=[80, 12, 8])[0]
            if status == "completed":
                completed = min(planned + timedelta(days=rng.randrange(0, 15)), AS_OF)
        else:
            status = "planned"
        tasks.append(
            (i, project[0], crew_id, rng.choice(TASK_TYPES), status, planned, completed, est)
        )

    by_crew: dict[int, list[int]] = {}
    for emp in employees:
        by_crew.setdefault(int(emp[2]), []).append(int(emp[0]))
    worked = [t for t in tasks if t[4] in ("completed", "in_progress")]
    timesheets = []
    for i in range(1, 3001):
        task = worked[rng.randrange(len(worked))]
        anchor = task[6] or task[5]
        assert isinstance(anchor, date)
        work_date = max(START, anchor - timedelta(days=rng.randrange(0, 10)))
        crew_id = int(task[2])
        hours = float(rng.choice([4, 6, 7.5, 8, 8, 8, 9.5, 10]))
        timesheets.append((i, rng.choice(by_crew[crew_id]), crew_id, task[0], work_date, hours))

    invoices = []
    for i in range(1, 301):
        project = projects[rng.randrange(len(projects))]
        latest = max(1, (AS_OF - project[5]).days)
        issued = project[5] + timedelta(days=rng.randrange(0, latest))
        due = issued + timedelta(days=30)
        paid_on: date | None = None
        if rng.random() < 0.7:
            status = "paid"
            paid_on = min(issued + timedelta(days=rng.randrange(5, 50)), AS_OF)
        else:
            status = "overdue" if due < AS_OF else "issued"
        invoices.append((i, project[0], issued, due, status, paid_on))

    lines = []
    for i in range(1, 901):
        invoice_id = (i - 1) % 300 + 1
        qty = float(rng.randrange(1, 40))
        price = round(rng.uniform(40, 950), 2)
        lines.append((i, invoice_id, rng.choice(LINE_ITEMS), qty, price, round(qty * price, 2)))

    parts = [
        "-- GENERATED by infra/generate_seed.py -- do not edit by hand.",
        f"-- Invented data. Random seed {SEED}. Warehouse as-of date {AS_OF.isoformat()}.",
        "-- Portable SQL: loads into Postgres 16 and SQLite unchanged.",
        DDL,
        _insert("sites", ["site_id", "site_name", "region", "city"], sites),
        _insert("crews", ["crew_id", "crew_name", "trade", "home_region"], crews),
        _insert(
            "employees",
            ["employee_id", "full_name", "crew_id", "job_title", "hourly_rate", "hired_on"],
            employees,
        ),
        _insert(
            "projects",
            [
                "project_id",
                "project_name",
                "site_id",
                "client_name",
                "status",
                "start_date",
                "end_date",
                "budget_amount",
            ],
            projects,
        ),
        _insert(
            "tasks",
            [
                "task_id",
                "project_id",
                "crew_id",
                "task_type",
                "status",
                "planned_date",
                "completed_on",
                "estimated_hours",
            ],
            tasks,
        ),
        _insert(
            "timesheets",
            ["timesheet_id", "employee_id", "crew_id", "task_id", "work_date", "hours"],
            timesheets,
        ),
        _insert(
            "invoices",
            ["invoice_id", "project_id", "issued_on", "due_on", "status", "paid_on"],
            invoices,
        ),
        _insert(
            "invoice_lines",
            ["line_id", "invoice_id", "description", "quantity", "unit_price", "amount"],
            lines,
        ),
        VIEWS,
    ]
    return "\n".join(parts)


def main(argv: list[str]) -> int:
    sql = build()
    if "--check" in argv:
        current = OUT.read_text(encoding="utf-8") if OUT.exists() else ""
        if current != sql:
            print("infra/seed.sql is stale; run: python infra/generate_seed.py")
            return 1
        print("infra/seed.sql is up to date")
        return 0
    OUT.write_text(sql, encoding="utf-8", newline="\n")
    print(f"wrote {OUT} ({len(sql) // 1024} KiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
