#!/bin/sh
# Creates the least-privilege role the MCP server connects with.
# Runs once, on first init of the Postgres data volume (after 01_schema.sql).
# Note: the postgres entrypoint may *source* this file (when it is not executable),
# so avoid changing shell options or calling exit here. psql ON_ERROR_STOP plus the
# entrypoint's own `set -e` make any failure abort initialisation.

: "${MCP_DB_USER:?MCP_DB_USER must be set}"
: "${MCP_DB_PASSWORD:?MCP_DB_PASSWORD must be set}"

psql -v ON_ERROR_STOP=1 \
     --username "$POSTGRES_USER" \
     --dbname "$POSTGRES_DB" \
     -v mcp_user="$MCP_DB_USER" \
     -v mcp_password="$MCP_DB_PASSWORD" \
     -v db_name="$POSTGRES_DB" <<'EOSQL'
CREATE ROLE :"mcp_user" WITH LOGIN PASSWORD :'mcp_password'
    NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION;

-- Nobody but the owner may create objects in public.
REVOKE CREATE ON SCHEMA public FROM PUBLIC;
REVOKE ALL ON DATABASE :"db_name" FROM PUBLIC;

GRANT CONNECT ON DATABASE :"db_name" TO :"mcp_user";
GRANT USAGE ON SCHEMA public TO :"mcp_user";

-- Read-only on reference data; tickets may be read and inserted, never changed or removed.
-- employees: column-level grant, so salary / home_address / national_id are unreadable
-- by this role even if a query tried to select them.
GRANT SELECT (employee_id, full_name, work_email, phone, department, title,
              manager_id, location, employment_type, start_date)
    ON employees TO :"mcp_user";
GRANT SELECT ON leave_balances, assets, tickets TO :"mcp_user";
GRANT INSERT ON tickets TO :"mcp_user";
GRANT USAGE, SELECT ON SEQUENCE tickets_id_seq TO :"mcp_user";
EOSQL

echo "Created least-privilege role '$MCP_DB_USER'."
