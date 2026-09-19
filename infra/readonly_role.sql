-- Read-only role used by the agent (Postgres only; runs after seed.sql).
-- SELECT is granted table by table and matches ALLOWED_TABLES in src/config/models.py.
-- `employees` is deliberately not granted, so even a guard bypass cannot read pay data.
CREATE ROLE dara_readonly LOGIN PASSWORD 'dara_readonly'
    NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT;

REVOKE ALL ON SCHEMA public FROM PUBLIC;
REVOKE ALL ON ALL TABLES IN SCHEMA public FROM PUBLIC;
GRANT CONNECT ON DATABASE warehouse TO dara_readonly;
GRANT USAGE ON SCHEMA public TO dara_readonly;

GRANT SELECT ON
    sites, crews, projects, tasks, timesheets, invoices, invoice_lines,
    v_crew_productivity, v_project_financials
TO dara_readonly;

ALTER ROLE dara_readonly SET default_transaction_read_only = on;
ALTER ROLE dara_readonly SET statement_timeout = '5s';
