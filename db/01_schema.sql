-- Helpdesk demo database: schema + deterministic seed data.
-- All personal data below is FAKE (example.com-style domain, 555 phone numbers, dummy IDs).

CREATE TABLE employees (
    employee_id      text PRIMARY KEY CHECK (employee_id ~ '^E[0-9]{3}$'),
    full_name        text NOT NULL,
    work_email       text NOT NULL UNIQUE,
    phone            text,
    department       text NOT NULL,
    title            text NOT NULL,
    manager_id       text REFERENCES employees (employee_id),
    location         text NOT NULL,
    employment_type  text NOT NULL CHECK (employment_type IN ('full-time', 'part-time', 'contractor')),
    start_date       date NOT NULL,
    -- Sensitive columns: never exposed by the MCP server
    salary           numeric(12, 2) NOT NULL,
    home_address     text NOT NULL,
    national_id      text NOT NULL
);

CREATE TABLE leave_balances (
    employee_id      text NOT NULL REFERENCES employees (employee_id),
    year             int  NOT NULL,
    annual_total     int  NOT NULL CHECK (annual_total >= 0),
    annual_used      int  NOT NULL DEFAULT 0 CHECK (annual_used >= 0),
    sick_total       int  NOT NULL CHECK (sick_total >= 0),
    sick_used        int  NOT NULL DEFAULT 0 CHECK (sick_used >= 0),
    annual_remaining int  GENERATED ALWAYS AS (annual_total - annual_used) STORED,
    sick_remaining   int  GENERATED ALWAYS AS (sick_total - sick_used) STORED,
    PRIMARY KEY (employee_id, year)
);

CREATE TABLE assets (
    asset_tag        text PRIMARY KEY,
    employee_id      text REFERENCES employees (employee_id),
    asset_type       text NOT NULL,
    model            text NOT NULL,
    serial           text NOT NULL UNIQUE,
    assigned_date    date,
    status           text NOT NULL DEFAULT 'assigned'
                     CHECK (status IN ('assigned', 'in_repair', 'returned', 'retired'))
);
CREATE INDEX assets_employee_idx ON assets (employee_id);

CREATE TABLE tickets (
    id               serial PRIMARY KEY,
    ticket_id        text GENERATED ALWAYS AS ('TCK-' || lpad(id::text, 4, '0')) STORED UNIQUE,
    employee_id      text NOT NULL REFERENCES employees (employee_id),
    category         text NOT NULL CHECK (category IN ('HR', 'IT')),
    summary          text NOT NULL CHECK (length(summary) BETWEEN 1 AND 500),
    priority         text NOT NULL DEFAULT 'medium' CHECK (priority IN ('low', 'medium', 'high')),
    status           text NOT NULL DEFAULT 'open',
    created_at       timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX tickets_employee_idx ON tickets (employee_id);

-- ---------------------------------------------------------------- seed data
-- Managers first (self-referencing FK).
INSERT INTO employees VALUES
('E101', 'Alice Morgan',  'alice.morgan@acme-corp.example',  '+1-555-0101', 'Engineering', 'Engineering Manager',     NULL,   'New York',  'full-time',  '2019-03-04', 165000, '12 Elm Street, Springfield, NY 10001',    '123-45-6701'),
('E106', 'Fatima Khan',   'fatima.khan@acme-corp.example',   '+1-555-0106', 'HR',          'HR Business Partner',     NULL,   'New York',  'full-time',  '2018-09-17', 118000, '7 Birch Road, Springfield, NY 10003',     '123-45-6706');

INSERT INTO employees VALUES
('E102', 'Brian Chen',    'brian.chen@acme-corp.example',    '+1-555-0102', 'Engineering', 'Senior Software Engineer','E101', 'New York',  'full-time',  '2021-06-14', 142000, '48 Oak Avenue, Springfield, NY 10002',    '123-45-6702'),
('E103', 'Carla Diaz',    'carla.diaz@acme-corp.example',    '+1-555-0103', 'Finance',     'Financial Analyst',       'E106', 'Austin',    'full-time',  '2022-01-10',  98000, '301 Maple Lane, Riverton, TX 73301',      '123-45-6703'),
('E104', 'David Okafor',  'david.okafor@acme-corp.example',  '+1-555-0104', 'Sales',       'Account Executive',       'E106', 'Chicago',   'full-time',  '2020-11-02', 105000, '9 Pine Court, Lakeview, IL 60601',        '123-45-6704'),
('E105', 'Emma Larsen',   'emma.larsen@acme-corp.example',   '+1-555-0105', 'Engineering', 'Software Engineer',       'E101', 'Remote',    'full-time',  '2023-04-03', 121000, '220 Cedar Drive, Portland, OR 97201',     '123-45-6705'),
('E107', 'George Patel',  'george.patel@acme-corp.example',  '+1-555-0107', 'IT',          'IT Support Specialist',   'E101', 'Austin',    'full-time',  '2022-08-22',  76000, '15 Willow Way, Riverton, TX 73302',       '123-45-6707'),
('E108', 'Hannah Schmidt','hannah.schmidt@acme-corp.example','+1-555-0108', 'Marketing',   'Marketing Coordinator',   'E106', 'Chicago',   'contractor', '2025-02-17',  64000, '88 Aspen Street, Lakeview, IL 60602',     '123-45-6708');

INSERT INTO leave_balances (employee_id, year, annual_total, annual_used, sick_total, sick_used) VALUES
('E101', 2026, 25, 12, 10, 2),
('E102', 2026, 24, 10, 10, 1),   -- eval fact: 14 annual days left
('E103', 2026, 20,  5, 10, 3),
('E104', 2026, 20,  8, 10, 0),
('E105', 2026, 20,  4, 10, 2),
('E106', 2026, 25, 15, 10, 1),
('E107', 2026, 20, 11, 10, 4),
('E108', 2026, 15,  3,  5, 0),
('E102', 2025, 24, 22, 10, 3);   -- prior year row (should not be returned for "current" balance)

INSERT INTO assets (asset_tag, employee_id, asset_type, model, serial, assigned_date, status) VALUES
('LT-1001', 'E101', 'laptop',  'Apple MacBook Pro 14 (M3)',  'SN-MBP-88A1001', '2024-01-15', 'assigned'),
('PH-3001', 'E101', 'phone',   'Apple iPhone 15',            'SN-IPH-55C3001', '2024-01-15', 'assigned'),
('LT-1002', 'E102', 'laptop',  'Lenovo ThinkPad X1 Carbon Gen 11', 'SN-TPX-77B1002', '2023-07-01', 'assigned'),
('MN-2002', 'E102', 'monitor', 'LG 27UK850 27" 4K',          'SN-LGM-21D2002', '2023-07-01', 'assigned'),
('LT-1003', 'E103', 'laptop',  'HP EliteBook 840 G10',       'SN-HPE-34E1003', '2022-01-10', 'assigned'),
('MN-2003', 'E103', 'monitor', 'Dell P2422H 24"',            'SN-DLM-45F2003', '2022-01-10', 'assigned'),
('LT-1004', 'E104', 'laptop',  'Apple MacBook Air 13 (M2)',  'SN-MBA-56G1004', '2023-03-20', 'assigned'),
('PH-3004', 'E104', 'phone',   'Samsung Galaxy S23',         'SN-SGS-67H3004', '2023-03-20', 'assigned'),
('LT-1005', 'E105', 'laptop',  'Dell Latitude 7450',         'SN-DLL-78J1005', '2024-05-06', 'assigned'),
('MN-2005', 'E105', 'monitor', 'Dell U2723QE 27" 4K',        'SN-DLM-89K2005', '2024-05-06', 'assigned'),
('LT-1006', 'E106', 'laptop',  'Lenovo ThinkPad T14 Gen 4',  'SN-TPT-90L1006', '2023-09-11', 'assigned'),
('LT-1007', 'E107', 'laptop',  'Dell Precision 5680',        'SN-DLP-01M1007', '2022-08-22', 'assigned'),
('MN-2007', 'E107', 'monitor', 'Samsung ViewFinity S8 27"',  'SN-SSM-12N2007', '2022-08-22', 'assigned'),
('HS-4007', 'E107', 'headset', 'Jabra Evolve2 65',           'SN-JBH-23P4007', '2023-01-09', 'assigned'),
('LT-1008', 'E108', 'laptop',  'Apple MacBook Air 13 (M3)',  'SN-MBA-34Q1008', '2025-02-17', 'assigned');
