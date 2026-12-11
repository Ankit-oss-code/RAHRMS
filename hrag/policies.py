import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

from hrag.config import POLICIES_DIR


@dataclass
class PolicyDocument:
    doc_id: str
    policy_name: str
    category: str
    version: str
    effective_date: str
    is_active: bool
    sections: list[dict[str, str]]  # [{"section": ..., "text": ...}]


DEFAULT_POLICIES: list[PolicyDocument] = [
    PolicyDocument(
        doc_id="LV-v1",
        policy_name="Annual Leave & Time-Off Policy",
        category="Leave",
        version="v1",
        effective_date="2025-01-01",
        is_active=False,
        sections=[
            {
                "section": "Carry-Forward (Superseded)",
                "text": (
                    "Under the 2025 policy (v1), confirmed employees could carry forward up to 3 unused annual "
                    "leave days into the next calendar year. This version has been superseded by v2 effective 2026-01-01."
                ),
            }
        ],
    ),
    PolicyDocument(
        doc_id="LV",
        policy_name="Annual Leave & Time-Off Policy",
        category="Leave",
        version="v2",
        effective_date="2026-01-01",
        is_active=True,
        sections=[
            {
                "section": "Annual Entitlement",
                "text": (
                    "Full-time employees accrue 20 days of paid annual leave per calendar year, credited monthly "
                    "on a pro-rata basis. Probationary employees accrue leave from their joining date but may only "
                    "avail accrued annual leave after completing 90 days of service unless approved by HR."
                ),
            },
            {
                "section": "Carry-Forward",
                "text": (
                    "After completing probation, up to 4 unused annual leave days may roll over (carry forward) "
                    "at year-end into the next calendar year. Employees still on probation at year-end (31 December) "
                    "cannot carry forward any unused annual leave. Unused days exceeding the 4-day cap lapse on 31 December."
                ),
            },
            {
                "section": "Maternity & Paternity Leave",
                "text": (
                    "Eligible female employees are entitled to 26 weeks of paid maternity leave, with up to 8 weeks "
                    "available prior to the expected delivery date. Eligible male employees are entitled to 10 working "
                    "days of paid paternity leave within 3 months of childbirth."
                ),
            },
            {
                "section": "Leave During Notice Period",
                "text": (
                    "Annual leave may not normally be taken during an employee's resignation notice period. "
                    "If emergency leave is approved by the reporting manager and HR during the notice period, "
                    "the notice end date is extended by the number of leave days taken."
                ),
            },
        ],
    ),
    PolicyDocument(
        doc_id="AT",
        policy_name="Attendance & Timekeeping Policy",
        category="Attendance",
        version="v1",
        effective_date="2026-01-01",
        is_active=True,
        sections=[
            {
                "section": "Core Hours & Recording",
                "text": (
                    "Standard working hours are 9:30 AM to 6:00 PM, Monday through Friday, with core collaboration "
                    "hours between 10:30 AM and 4:00 PM. All employees must record daily clock-in and clock-out times "
                    "via the HRMS attendance portal or badge system."
                ),
            },
            {
                "section": "Missed Punches",
                "text": (
                    "If an employee forgets to clock in or clock out, they must report the missing time entry to their "
                    "reporting manager within 2 working days. The request must include the actual clock-in and clock-out "
                    "times. Unreported missed punches beyond 2 working days may be marked as half-day unpaid absence."
                ),
            },
        ],
    ),
    PolicyDocument(
        doc_id="WF",
        policy_name="Remote Work & Hybrid Policy",
        category="Work Arrangement",
        version="v1",
        effective_date="2026-01-01",
        is_active=True,
        sections=[
            {
                "section": "Work From Home Eligibility",
                "text": (
                    "Confirmed employees in eligible roles may work from home (WFH) up to 2 days per week with prior "
                    "written approval from their reporting manager. Unused WFH days do not accumulate across weeks."
                ),
            },
            {
                "section": "Exclusions",
                "text": (
                    "On-site operational shifts, laboratory duties, and client-site assignments are excluded from "
                    "remote work eligibility. Employees must remain reachable on company messaging channels during "
                    "standard working hours while working remotely."
                ),
            },
        ],
    ),
    PolicyDocument(
        doc_id="CO",
        policy_name="Employee Code of Conduct",
        category="Governance",
        version="v1",
        effective_date="2026-01-01",
        is_active=True,
        sections=[
            {
                "section": "Conflicts of Interest",
                "text": (
                    "Employees must disclose any potential conflict of interest to HR in writing before accepting "
                    "outside employment, board positions, or consulting engagements. Outside work must not interfere "
                    "with primary duties or use company intellectual property."
                ),
            },
            {
                "section": "Gifts & Hospitality",
                "text": (
                    "Employees must not accept cash, gift cards, or material gifts from suppliers, vendors, or clients. "
                    "Any unsolicited gift offered by a vendor must be politely declined and reported to the Compliance "
                    "and HR desk within 5 working days."
                ),
            },
        ],
    ),
    PolicyDocument(
        doc_id="TR",
        policy_name="Business Travel Policy",
        category="Travel",
        version="v1",
        effective_date="2026-01-01",
        is_active=True,
        sections=[
            {
                "section": "Approval & Booking",
                "text": (
                    "Employees must obtain written manager approval before booking any business travel. "
                    "Flights and hotels should be booked at least 7 calendar days in advance through the approved "
                    "corporate travel desk whenever possible."
                ),
            },
            {
                "section": "Cabin Class & Accommodation",
                "text": (
                    "Use economy class for all domestic flights. Business class is permitted only for international "
                    "flights exceeding 8 hours of continuous flight time with VP-level approval. Hotel stays are capped "
                    "at INR 6,500 per night in metro cities unless pre-approved."
                ),
            },
        ],
    ),
    PolicyDocument(
        doc_id="EX",
        policy_name="Expense Reimbursement Policy",
        category="Finance",
        version="v1",
        effective_date="2026-01-01",
        is_active=True,
        sections=[
            {
                "section": "Claim Submission",
                "text": (
                    "Submit business expense claims with itemised GST/tax receipts within 30 calendar days of purchase. "
                    "Credit card summary slips without itemised bills are not accepted."
                ),
            },
            {
                "section": "Excluded Expenses",
                "text": (
                    "Personal expenses, alcohol, family travel, and traffic fines are strictly excluded from "
                    "reimbursement. Late claims submitted after 30 calendar days require Finance Director exception approval."
                ),
            },
        ],
    ),
    PolicyDocument(
        doc_id="PA",
        policy_name="Performance Appraisal Policy",
        category="Performance",
        version="v1",
        effective_date="2026-01-01",
        is_active=True,
        sections=[
            {
                "section": "Annual Review Cycle",
                "text": (
                    "The annual performance appraisal cycle covers January through December. Employees must submit "
                    "their self-assessment in the HRMS portal by 15 March."
                ),
            },
            {
                "section": "Manager Evaluation & Ratings",
                "text": (
                    "Reporting managers complete the annual performance review and calibration by 31 March. "
                    "Performance ratings use a three-tier scale: Exceeds Expectations, Meets Expectations, and Developing."
                ),
            },
        ],
    ),
    PolicyDocument(
        doc_id="PR",
        policy_name="Promotion & Career Progression Policy",
        category="Career",
        version="v1",
        effective_date="2026-01-01",
        is_active=True,
        sections=[
            {
                "section": "Eligibility Criteria",
                "text": (
                    "Promotion review requires at least 12 months of service in the current grade, a confirmed "
                    "employment status, and a formal nomination from the reporting manager. Employees with a "
                    "'Developing' rating in the latest cycle are not eligible."
                ),
            },
            {
                "section": "Review Board",
                "text": (
                    "Meeting minimum tenure and receiving a nomination establishes eligibility for review but does "
                    "not guarantee promotion. Final promotion decisions are approved by the Department Head and HR "
                    "during the April calibration board."
                ),
            },
        ],
    ),
    PolicyDocument(
        doc_id="NP",
        policy_name="Resignation & Notice Period Policy",
        category="Separation",
        version="v1",
        effective_date="2026-01-01",
        is_active=True,
        sections=[
            {
                "section": "Notice Period Duration",
                "text": (
                    "Confirmed employees must give 60 calendar days of written notice when resigning. "
                    "During probation, the required notice period is 15 calendar days of written notice."
                ),
            },
            {
                "section": "Notice Buyout & Handover",
                "text": (
                    "Written resignation must be submitted in the HRMS portal and copied to the reporting manager. "
                    "Shortfall in notice period may be adjusted against available annual leave or salary buyout only "
                    "with written approval from the Department Head and HR."
                ),
            },
        ],
    ),
    PolicyDocument(
        doc_id="BE",
        policy_name="Employee Benefits & Health Insurance Policy",
        category="Benefits",
        version="v1",
        effective_date="2026-01-01",
        is_active=True,
        sections=[
            {
                "section": "Health Insurance Enrolment",
                "text": (
                    "All full-time employees are covered under the group medical insurance plan from their date of joining. "
                    "Employees may enrol eligible dependants (spouse and up to two children) within 30 calendar days "
                    "of joining through the online benefits portal."
                ),
            },
            {
                "section": "Mid-Year Additions",
                "text": (
                    "Outside the 30-day onboarding window, dependants can only be added within 30 days of a qualifying "
                    "life event such as marriage or childbirth, or during the annual open enrolment window in January."
                ),
            },
        ],
    ),
    PolicyDocument(
        doc_id="LD",
        policy_name="Learning & Development Policy",
        category="Learning",
        version="v1",
        effective_date="2026-01-01",
        is_active=True,
        sections=[
            {
                "section": "Training Budget",
                "text": (
                    "The annual learning and development training budget is INR 8,000 per confirmed employee per "
                    "calendar year. Eligible items include technical certifications, workshops, and job-relevant courses."
                ),
            },
            {
                "section": "Approval Process",
                "text": (
                    "Obtain written department head approval before enrolling in a paid course or certification exam. "
                    "Reimbursement is processed upon submitting the payment receipt and completion certificate."
                ),
            },
        ],
    ),
    PolicyDocument(
        doc_id="IT",
        policy_name="IT Security & Asset Management Policy",
        category="IT Security",
        version="v1",
        effective_date="2026-01-01",
        is_active=True,
        sections=[
            {
                "section": "Lost or Stolen Equipment",
                "text": (
                    "Report a lost or stolen company laptop, mobile device, or access badge to IT support immediately "
                    "(within 4 hours of discovery). Include the company asset number and the last known location "
                    "so IT can remotely lock and wipe the device."
                ),
            },
            {
                "section": "Acceptable Use",
                "text": (
                    "Company devices must have full-disk encryption enabled and must not be shared with family members "
                    "or third parties. Unauthorised software installation is prohibited."
                ),
            },
        ],
    ),
]


def _store_path() -> Path:
    POLICIES_DIR.mkdir(parents=True, exist_ok=True)
    return POLICIES_DIR / "policies_store.json"


def load_policies() -> list[PolicyDocument]:
    store = _store_path()
    if not store.exists():
        save_policies(DEFAULT_POLICIES)
        return list(DEFAULT_POLICIES)
    raw = json.loads(store.read_text(encoding="utf-8"))
    return [PolicyDocument(**item) for item in raw]


def save_policies(policies: list[PolicyDocument]) -> None:
    store = _store_path()
    store.write_text(
        json.dumps([asdict(p) for p in policies], indent=2),
        encoding="utf-8",
    )


def publish_policy_version(
    doc_id: str,
    policy_name: str,
    category: str,
    version: str,
    effective_date: str,
    sections: list[dict[str, str]],
) -> list[PolicyDocument]:
    """Add a new active policy version and archive any previous active version with the same base doc_id."""
    policies = load_policies()
    base_id = doc_id.split("-")[0]
    for p in policies:
        if p.doc_id.split("-")[0] == base_id and p.is_active:
            p.is_active = False
            if "-" not in p.doc_id:
                p.doc_id = f"{base_id}-{p.version}"

    policies.append(
        PolicyDocument(
            doc_id=base_id,
            policy_name=policy_name,
            category=category,
            version=version,
            effective_date=effective_date,
            is_active=True,
            sections=sections,
        )
    )
    save_policies(policies)
    return policies


def extract_text_from_uploaded_file(filename: str, data: bytes) -> str:
    """Extract normalized text from TXT, MD, or PDF bytes."""
    lower = filename.lower()
    if lower.endswith(".pdf"):
        try:
            from pypdf import PdfReader  # type: ignore
            import io

            reader = PdfReader(io.BytesIO(data))
            pages = [page.extract_text() or "" for page in reader.pages]
            text = "\n\n".join(pages)
        except ImportError:
            raise RuntimeError("PDF parsing requires `pypdf`. Please upload a .txt or .md file, or install pypdf.")
    else:
        text = data.decode("utf-8", errors="replace")

    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
