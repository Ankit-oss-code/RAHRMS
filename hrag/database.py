import sqlite3
from pathlib import Path
from typing import Any

from hrag.config import DB_PATH, SNAPSHOT_DATE

FIRST_NAMES = [
    "Aarav", "Priya", "Rohan", "Ananya", "Vikram", "Neha", "Karthik", "Meera",
    "Siddharth", "Divya", "Arjun", "Kavya", "Nikhil", "Pooja", "Rahul", "Sneha",
    "Aditya", "Riya", "Varun", "Isha", "Manish", "Shreya", "Deepak", "Nandini",
    "Gaurav", "Tanvi", "Suresh", "Lakshmi", "Pranav", "Aditi", "Kiran", "Swati",
    "Harish", "Bhavna", "Rajesh", "Pallavi", "Abhishek", "Komal", "Vivek", "Ritika",
]

LAST_NAMES = [
    "Sharma", "Patel", "Verma", "Nair", "Iyer", "Gupta", "Reddy", "Kulkarni",
    "Mehta", "Joshi", "Rao", "Singh", "Desai", "Bhat", "Kapoor", "Menon",
    "Chauhan", "Pillai", "Agarwal", "Das",
]

DEPARTMENTS = ["Sales", "Finance", "Engineering", "Operations"]
GRADES = ["G1", "G2", "G3", "G4", "G5"]


def get_connection(db_path: Path | str = DB_PATH) -> sqlite3.Connection:
    if str(db_path) != ":memory:":
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_database(db_path: Path | str = DB_PATH, reset: bool = False) -> sqlite3.Connection:
    conn = get_connection(db_path)
    if reset:
        conn.executescript(
            """
            DROP TABLE IF EXISTS appraisals;
            DROP TABLE IF EXISTS attendance_logs;
            DROP TABLE IF EXISTS leave_requests;
            DROP TABLE IF EXISTS employees;
            """
        )

    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS employees (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            department TEXT NOT NULL,
            role TEXT NOT NULL CHECK(role IN ('employee', 'hr', 'admin')),
            job_title TEXT NOT NULL,
            grade TEXT NOT NULL,
            joining_date TEXT NOT NULL,
            confirmed_on TEXT,
            leave_balance INTEGER,
            wfh_days_this_week INTEGER NOT NULL DEFAULT 0,
            annual_training_used_inr INTEGER NOT NULL DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS leave_requests (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            employee_id TEXT NOT NULL,
            leave_type TEXT NOT NULL,
            days INTEGER NOT NULL,
            start_date TEXT NOT NULL,
            status TEXT NOT NULL,
            FOREIGN KEY (employee_id) REFERENCES employees(id)
        );

        CREATE TABLE IF NOT EXISTS attendance_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            employee_id TEXT NOT NULL,
            work_date TEXT NOT NULL,
            status TEXT NOT NULL,
            missed_punch INTEGER NOT NULL DEFAULT 0,
            reported_within_2_days INTEGER NOT NULL DEFAULT 1,
            FOREIGN KEY (employee_id) REFERENCES employees(id)
        );

        CREATE TABLE IF NOT EXISTS appraisals (
            employee_id TEXT PRIMARY KEY,
            cycle_year INTEGER NOT NULL,
            self_assessment_submitted INTEGER NOT NULL,
            self_assessment_date TEXT,
            manager_review_completed INTEGER NOT NULL,
            rating TEXT,
            promotion_nominated INTEGER NOT NULL DEFAULT 0,
            FOREIGN KEY (employee_id) REFERENCES employees(id)
        );
        """
    )

    existing = conn.execute("SELECT COUNT(*) FROM employees").fetchone()[0]
    if existing == 0:
        _seed_data(conn)
    return conn


def _seed_data(conn: sqlite3.Connection) -> None:
    employees = []
    appraisals = []
    leave_requests = []
    attendance_logs = []

    for i in range(1, 41):
        emp_id = f"E{i:03}"
        name = f"{FIRST_NAMES[i - 1]} {LAST_NAMES[(i * 3) % len(LAST_NAMES)]}"
        dept = DEPARTMENTS[i % 4]
        role = "employee"
        job_title = f"{dept} Specialist"
        if i == 39:
            dept = "Human Resources"
            role = "hr"
            job_title = "HR Business Partner"
        elif i == 40:
            dept = "Human Resources"
            role = "admin"
            job_title = "HR Systems Administrator"

        grade = GRADES[i % len(GRADES)]
        # Employees divisible by 4 are still on probation past 2026-12-31
        if i % 4 == 0:
            joining_date = "2026-08-01"
            confirmed_on = "2027-02-01"
        elif i % 3 == 0:
            joining_date = "2024-03-15"
            confirmed_on = "2024-09-15"
        else:
            joining_date = "2025-12-01"
            confirmed_on = "2026-06-01"

        # E010, E020, E030, E040 have None leave balance (missing data test cases)
        leave_balance = None if i % 10 == 0 else i % 9
        wfh_days = i % 3
        training_used = (i % 5) * 1500

        employees.append((
            emp_id, name, dept, role, job_title, grade,
            joining_date, confirmed_on, leave_balance, wfh_days, training_used,
        ))

        self_sub = 1 if i % 5 != 0 else 0
        self_date = "2026-03-10" if self_sub else None
        mgr_done = 1 if (self_sub and i % 7 != 0) else 0
        rating = ["Exceeds Expectations", "Meets Expectations", "Developing"][i % 3] if mgr_done else None
        nominated = 1 if (rating == "Exceeds Expectations" and joining_date <= "2025-12-31") else 0
        appraisals.append((emp_id, 2026, self_sub, self_date, mgr_done, rating, nominated))

        leave_requests.append((
            emp_id,
            "Annual Leave" if i % 2 == 0 else "Sick Leave",
            (i % 3) + 1,
            f"2026-{(i % 9) + 1:02}-12",
            "Approved" if i % 6 != 0 else "Pending",
        ))

        missed = 1 if i % 6 == 0 else 0
        attendance_logs.append((
            emp_id,
            "2026-12-09",
            "Missed Punch" if missed else ("WFH" if wfh_days > 0 and i % 2 == 0 else "Present"),
            missed,
            1 if i % 12 != 0 else 0,
        ))

    conn.executemany(
        "INSERT INTO employees VALUES (?,?,?,?,?,?,?,?,?,?,?)", employees
    )
    conn.executemany(
        "INSERT INTO appraisals VALUES (?,?,?,?,?,?,?)", appraisals
    )
    conn.executemany(
        "INSERT INTO leave_requests (employee_id, leave_type, days, start_date, status) VALUES (?,?,?,?,?)",
        leave_requests,
    )
    conn.executemany(
        "INSERT INTO attendance_logs (employee_id, work_date, status, missed_punch, reported_within_2_days) VALUES (?,?,?,?,?)",
        attendance_logs,
    )
    conn.commit()


def get_employee(conn: sqlite3.Connection, emp_id: str) -> dict[str, Any] | None:
    row = conn.execute("SELECT * FROM employees WHERE id = ?", (emp_id,)).fetchone()
    return dict(row) if row else None


def list_employees(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    rows = conn.execute("SELECT * FROM employees ORDER BY id").fetchall()
    return [dict(r) for r in rows]


def can_access_employee(actor: dict[str, Any] | None, target_id: str) -> bool:
    """Enforce RBAC: employees can only view their own records; HR/Admin can view all."""
    if not actor:
        return False
    if actor["role"] in ("hr", "admin"):
        return True
    return actor["id"] == target_id


def get_authorized_employee_context(
    conn: sqlite3.Connection,
    actor_id: str,
    target_id: str | None = None,
) -> tuple[bool, dict[str, Any] | str]:
    """Return authorized employee + appraisal summary, or access-denied message."""
    actor = get_employee(conn, actor_id)
    if not actor:
        return False, "Authentication required: unknown employee identity."

    effective_target = target_id or actor_id
    if not can_access_employee(actor, effective_target):
        return (
            False,
            f"Access denied: {actor['id']} ({actor['role']}) is not authorized to access {effective_target}'s private HR records.",
        )

    target = get_employee(conn, effective_target)
    if not target:
        return False, f"Employee record {effective_target} not found."

    appraisal = conn.execute(
        "SELECT * FROM appraisals WHERE employee_id = ?", (effective_target,)
    ).fetchone()
    leaves = conn.execute(
        "SELECT leave_type, days, start_date, status FROM leave_requests WHERE employee_id = ? ORDER BY start_date DESC LIMIT 5",
        (effective_target,),
    ).fetchall()
    attendance = conn.execute(
        "SELECT work_date, status, missed_punch, reported_within_2_days FROM attendance_logs WHERE employee_id = ? ORDER BY work_date DESC LIMIT 5",
        (effective_target,),
    ).fetchall()

    is_confirmed = bool(target["confirmed_on"] and target["confirmed_on"] <= SNAPSHOT_DATE)
    balance = target["leave_balance"]
    carry_forward_days = (
        None
        if (not is_confirmed and target["confirmed_on"] is None)
        else (0 if not is_confirmed else (None if balance is None else min(balance, 4)))
    )

    return True, {
        **target,
        "is_confirmed": is_confirmed,
        "snapshot_date": SNAPSHOT_DATE,
        "carry_forward_eligible_days": carry_forward_days,
        "notice_period_days": 60 if is_confirmed else 15,
        "remaining_training_budget_inr": max(0, 8000 - target["annual_training_used_inr"]),
        "appraisal": dict(appraisal) if appraisal else None,
        "recent_leaves": [dict(r) for r in leaves],
        "recent_attendance": [dict(r) for r in attendance],
    }


def calculate_carry_forward_summary(conn: sqlite3.Connection, actor_id: str, target_id: str) -> str:
    """Deterministic carry-forward calculation with RBAC enforcement."""
    ok, ctx = get_authorized_employee_context(conn, actor_id, target_id)
    if not ok:
        return str(ctx)
    assert isinstance(ctx, dict)
    if not ctx["confirmed_on"]:
        return "Eligibility unknown. Contact HR."
    if not ctx["is_confirmed"]:
        return f"0 days. Probation continues past {SNAPSHOT_DATE} (confirmation date: {ctx['confirmed_on']})."
    if ctx["leave_balance"] is None:
        return "Balance missing. Contact HR to reconcile your leave account."
    bal = ctx["leave_balance"]
    return f"{min(bal, 4)} days. Your unused balance is {bal} days and the active policy carry-forward limit is 4 days."
