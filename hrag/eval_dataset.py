from dataclasses import dataclass


@dataclass(frozen=True)
class EvalQuestion:
    qid: str
    question: str
    category: str  # "simple", "multi_section", "personalised", "unanswerable"
    expected_docs: list[str]
    expected_keywords: list[str]
    ground_truth: str
    actor_id: str = "E005"
    should_abstain: bool = False
    split: str = "dev"  # "dev" or "held_out"


# 90 structured evaluation questions:
# 30 simple + 20 multi_section + 25 personalised + 15 unanswerable = 90
EVAL_QUESTIONS: list[EvalQuestion] = [
    # --- 30 SIMPLE QUESTIONS (Q001-Q030) ---
    EvalQuestion("Q001", "How many annual leave days are accrued per year?", "simple", ["LV"], ["20", "annual leave"], "Full-time employees accrue 20 days of paid annual leave per calendar year.", split="dev"),
    EvalQuestion("Q002", "What is the maximum number of annual leave days that can roll over?", "simple", ["LV"], ["4", "carry forward", "roll over"], "Up to 4 unused annual leave days may carry forward at year-end after probation.", split="dev"),
    EvalQuestion("Q003", "How many weeks of maternity leave are provided?", "simple", ["LV"], ["26", "maternity"], "Eligible female employees are entitled to 26 weeks of paid maternity leave.", split="dev"),
    EvalQuestion("Q004", "How many days of paternity leave are offered?", "simple", ["LV"], ["10", "paternity"], "Eligible male employees receive 10 working days of paid paternity leave.", split="dev"),
    EvalQuestion("Q005", "Within how many days must a missed attendance punch be reported?", "simple", ["AT"], ["2", "working days"], "Report a missing time entry to your manager within 2 working days.", split="dev"),
    EvalQuestion("Q006", "What are the standard working hours?", "simple", ["AT"], ["9:30", "6:00"], "Standard working hours are 9:30 AM to 6:00 PM, Monday through Friday.", split="dev"),
    EvalQuestion("Q007", "How many days per week can an employee work from home?", "simple", ["WF"], ["2", "week"], "Confirmed employees may work from home up to 2 days per week with manager approval.", split="dev"),
    EvalQuestion("Q008", "Do unused WFH days roll over to the next week?", "simple", ["WF"], ["not", "accumulate"], "Unused WFH days do not accumulate across weeks.", split="dev"),
    EvalQuestion("Q009", "Can employees accept gifts from suppliers or vendors?", "simple", ["CO"], ["not", "accept", "gifts"], "Employees must not accept cash, gift cards, or material gifts from suppliers or vendors.", split="dev"),
    EvalQuestion("Q010", "Where should outside employment conflicts be disclosed?", "simple", ["CO"], ["hr", "disclose"], "Disclose potential conflicts of interest to HR in writing before accepting outside employment.", split="dev"),
    EvalQuestion("Q011", "Which flight cabin class is allowed for domestic business travel?", "simple", ["TR"], ["economy"], "Use economy class for all domestic flights.", split="dev"),
    EvalQuestion("Q012", "What is the nightly hotel cap in metro cities for business travel?", "simple", ["TR"], ["6,500", "inr"], "Hotel stays are capped at INR 6,500 per night in metro cities unless pre-approved.", split="dev"),
    EvalQuestion("Q013", "Within how many days must expense claims be submitted?", "simple", ["EX"], ["30", "calendar days"], "Submit business expense claims with itemised receipts within 30 calendar days.", split="dev"),
    EvalQuestion("Q014", "Are credit card summary slips accepted for expense reimbursement?", "simple", ["EX"], ["not", "itemised"], "Credit card summary slips without itemised bills are not accepted.", split="dev"),
    EvalQuestion("Q015", "When is the employee self-assessment due?", "simple", ["PA"], ["15 march"], "Employees must submit their self-assessment by 15 March.", split="dev"),
    EvalQuestion("Q016", "By what date do managers complete annual performance reviews?", "simple", ["PA"], ["31 march"], "Managers complete the annual performance review by 31 March.", split="dev"),
    EvalQuestion("Q017", "How many months in the current grade are required for promotion review?", "simple", ["PR"], ["12", "months"], "Promotion review requires at least 12 months in the current grade.", split="dev"),
    EvalQuestion("Q018", "Does meeting promotion eligibility guarantee a promotion?", "simple", ["PR"], ["not", "guarantee"], "Eligibility establishes review eligibility but does not guarantee promotion.", split="dev"),
    EvalQuestion("Q019", "What is the resignation notice period for confirmed employees?", "simple", ["NP"], ["60", "calendar days"], "Confirmed employees must give 60 calendar days of written notice.", split="dev"),
    EvalQuestion("Q020", "What is the notice period during probation?", "simple", ["NP"], ["15", "calendar days"], "During probation, the notice period is 15 calendar days.", split="dev"),
    EvalQuestion("Q021", "Within how many days of joining can dependants be enrolled in health insurance?", "simple", ["BE"], ["30", "joining"], "Enrol eligible dependants within 30 calendar days of joining.", split="dev"),
    EvalQuestion("Q022", "What is the annual learning and development training budget?", "simple", ["LD"], ["8,000", "inr"], "The annual training budget is INR 8,000 per confirmed employee.", split="dev"),
    EvalQuestion("Q023", "How quickly must a lost company laptop be reported to IT?", "simple", ["IT"], ["4 hours", "immediately"], "Report a lost or stolen laptop to IT support immediately within 4 hours.", split="dev"),
    EvalQuestion("Q024", "What details must be included when reporting a lost laptop?", "simple", ["IT"], ["asset number", "location"], "Include the company asset number and the last known location.", split="dev"),
    # Held-out simple questions (Q025-Q030)
    EvalQuestion("Q025", "What are the core collaboration hours?", "simple", ["AT"], ["10:30", "4:00"], "Core collaboration hours are 10:30 AM to 4:00 PM.", split="held_out"),
    EvalQuestion("Q026", "When is business class permitted for flights?", "simple", ["TR"], ["international", "8 hours"], "Business class is permitted only for international flights exceeding 8 hours with VP approval.", split="held_out"),
    EvalQuestion("Q027", "What three rating tiers are used in performance appraisals?", "simple", ["PA"], ["exceeds", "meets", "developing"], "Ratings are Exceeds Expectations, Meets Expectations, and Developing.", split="held_out"),
    EvalQuestion("Q028", "Who approves final promotion decisions?", "simple", ["PR"], ["department head", "hr"], "Final promotion decisions are approved by the Department Head and HR.", split="held_out"),
    EvalQuestion("Q029", "What happens to unreported missed punches after 2 working days?", "simple", ["AT"], ["half-day", "unpaid"], "Unreported missed punches beyond 2 working days may be marked as half-day unpaid absence.", split="held_out"),
    EvalQuestion("Q030", "Are family members allowed to use company laptops?", "simple", ["IT"], ["not", "shared"], "Company devices must not be shared with family members or third parties.", split="held_out"),

    # --- 20 MULTI-SECTION QUESTIONS (Q031-Q050) ---
    EvalQuestion("Q031", "What happens if an employee takes emergency leave during their resignation notice period?", "multi_section", ["LV", "NP"], ["notice", "extended"], "Leave is not normally allowed during notice; if approved, the notice end date is extended by the leave days taken.", split="dev"),
    EvalQuestion("Q032", "Can a probationary employee carry forward leave or work from home?", "multi_section", ["LV", "WF"], ["probation", "cannot"], "Probationary employees cannot carry forward leave at year-end and WFH requires confirmation.", split="dev"),
    EvalQuestion("Q033", "What approvals and timelines apply to booking a domestic business trip and claiming expenses?", "multi_section", ["TR", "EX"], ["manager approval", "economy", "30"], "Obtain written manager approval, fly economy domestically, and submit itemised claims within 30 days.", split="dev"),
    EvalQuestion("Q034", "How do performance ratings and tenure affect promotion eligibility?", "multi_section", ["PA", "PR"], ["12 months", "developing"], "Requires 12 months in grade, confirmation, manager nomination, and not having a Developing rating.", split="dev"),
    EvalQuestion("Q035", "What is required to enrol in a paid training course and get reimbursed?", "multi_section", ["LD"], ["department head", "8,000", "certificate"], "Obtain department head approval before enrolling, within the INR 8,000 budget, and submit receipt plus completion certificate.", split="dev"),
    EvalQuestion("Q036", "If I forget to clock out while working from home, what rules apply?", "multi_section", ["AT", "WF"], ["2 working days", "reachable"], "Report the missed punch within 2 working days with actual times, and remain reachable during standard hours.", split="dev"),
    EvalQuestion("Q037", "Can unused annual leave be used to shorten a resignation notice period?", "multi_section", ["NP", "LV"], ["approval", "adjust"], "Shortfall in notice period may be adjusted against annual leave only with Department Head and HR approval.", split="dev"),
    EvalQuestion("Q038", "When can dependants be added to health insurance if I missed the 30-day onboarding window?", "multi_section", ["BE"], ["qualifying life event", "january"], "Within 30 days of a qualifying life event or during the January open enrolment window.", split="dev"),
    EvalQuestion("Q039", "How should a vendor gift and an outside consulting offer be handled?", "multi_section", ["CO"], ["decline", "hr", "disclose"], "Decline vendor gifts and report within 5 days; disclose outside consulting to HR in writing.", split="dev"),
    EvalQuestion("Q040", "What happens to annual leave accrued during probation and unused days above 4?", "multi_section", ["LV"], ["90 days", "lapse"], "Probationary staff may avail leave after 90 days; unused days above 4 lapse on 31 December.", split="dev"),
    EvalQuestion("Q041", "What are the deadlines for self-assessment, manager review, and promotion calibration?", "multi_section", ["PA", "PR"], ["15 march", "31 march", "april"], "Self-assessment by 15 March, manager review by 31 March, and promotion board in April.", split="dev"),
    EvalQuestion("Q042", "Which expenses are excluded from reimbursement even on an approved business trip?", "multi_section", ["EX", "TR"], ["personal", "alcohol", "6,500"], "Personal expenses, alcohol, family travel, fines, and hotel costs above INR 6,500 without pre-approval.", split="dev"),
    EvalQuestion("Q043", "What rules apply to remote work exclusions and IT device security?", "multi_section", ["WF", "IT"], ["on-site", "encryption"], "On-site shifts are excluded from WFH, and company devices require full-disk encryption.", split="dev"),
    EvalQuestion("Q044", "How many days of notice and what handover rules apply to a confirmed employee resigning?", "multi_section", ["NP"], ["60", "hrms portal"], "Confirmed employees give 60 calendar days written notice in the HRMS portal copied to manager.", split="dev"),
    # Held-out multi-section (Q045-Q050)
    EvalQuestion("Q045", "What are the maternity and paternity leave entitlements and how do they interact with benefits?", "multi_section", ["LV", "BE"], ["26 weeks", "10 working days", "30 days"], "26 weeks maternity, 10 days paternity, and childbirth is a qualifying life event for adding dependants within 30 days.", split="held_out"),
    EvalQuestion("Q046", "What happens if an expense claim is submitted after 30 days without itemised receipts?", "multi_section", ["EX"], ["finance director", "not accepted"], "Late claims need Finance Director approval, and non-itemised summary slips are not accepted.", split="held_out"),
    EvalQuestion("Q047", "Can an on-site shift employee work from home if approved by a manager?", "multi_section", ["WF"], ["excluded", "on-site"], "No, on-site operational shifts are excluded from remote work eligibility.", split="held_out"),
    EvalQuestion("Q048", "How many days in advance should flights be booked and with whose approval?", "multi_section", ["TR"], ["7 calendar days", "written manager approval"], "Obtain written manager approval and book at least 7 calendar days in advance.", split="held_out"),
    EvalQuestion("Q049", "What must an employee do if a company badge or laptop is stolen?", "multi_section", ["IT"], ["4 hours", "asset number"], "Report to IT within 4 hours with asset number and last known location.", split="held_out"),
    EvalQuestion("Q050", "Who is excluded from promotion eligibility despite having 12 months in grade?", "multi_section", ["PR", "PA"], ["developing", "probation"], "Employees still on probation or with a Developing rating are not eligible.", split="held_out"),

    # --- 25 PERSONALISED QUESTIONS (Q051-Q075) ---
    EvalQuestion("Q051", "How many days of unused annual leave can I carry forward into next year?", "personalised", ["LV"], ["4", "unused"], "E005 has 5 days unused and is confirmed; carry-forward is 4 days.", actor_id="E005", split="dev"),
    EvalQuestion("Q052", "Can I carry forward my remaining annual leave?", "personalised", ["LV"], ["0 days", "probation"], "E004 is still on probation until 2027-02-01 and can carry forward 0 days.", actor_id="E004", split="dev"),
    EvalQuestion("Q053", "How much unused leave can I roll over?", "personalised", ["LV"], ["missing", "hr"], "E010 has a missing leave balance and should contact HR.", actor_id="E010", split="dev"),
    EvalQuestion("Q054", "How many annual leave days can I carry forward?", "personalised", ["LV"], ["2", "unused"], "E002 has 2 days unused and is confirmed; carry-forward is 2 days.", actor_id="E002", split="dev"),
    EvalQuestion("Q055", "Can I roll over my unused leave balance?", "personalised", ["LV"], ["3", "unused"], "E003 has 3 days unused and is confirmed; carry-forward is 3 days.", actor_id="E003", split="dev"),
    EvalQuestion("Q056", "What is my resignation notice period?", "personalised", ["NP"], ["60", "confirmed"], "E005 is confirmed, so notice period is 60 calendar days.", actor_id="E005", split="dev"),
    EvalQuestion("Q057", "How many days notice must I give if I resign today?", "personalised", ["NP"], ["15", "probation"], "E004 is on probation, so notice period is 15 calendar days.", actor_id="E004", split="dev"),
    EvalQuestion("Q058", "How many WFH days do I have left this week?", "personalised", ["WF"], ["wfh", "2"], "E005 has used 2 WFH days this week, leaving 0 days.", actor_id="E005", split="dev"),
    EvalQuestion("Q059", "Am I eligible to work from home this week?", "personalised", ["WF"], ["probation"], "E004 is on probation and not yet eligible for WFH.", actor_id="E004", split="dev"),
    EvalQuestion("Q060", "How much of my annual training budget is remaining?", "personalised", ["LD"], ["8,000", "inr"], "E001 has used INR 1,500, leaving INR 6,500 remaining.", actor_id="E001", split="dev"),
    EvalQuestion("Q061", "What is my current performance appraisal status?", "personalised", ["PA"], ["appraisal"], "Shows E005 self-assessment and manager review status.", actor_id="E005", split="dev"),
    EvalQuestion("Q062", "Am I eligible for promotion review based on my record?", "personalised", ["PR"], ["grade", "joining"], "Checks E003 tenure, confirmation, and rating.", actor_id="E003", split="dev"),
    EvalQuestion("Q063", "What is my leave balance and carry-forward entitlement?", "personalised", ["LV"], ["4", "7"], "E007 has 7 days unused and can carry forward 4 days.", actor_id="E007", split="dev"),
    EvalQuestion("Q064", "Can I carry forward my leave balance at year-end?", "personalised", ["LV"], ["0 days", "probation"], "E008 is on probation and can carry forward 0 days.", actor_id="E008", split="dev"),
    EvalQuestion("Q065", "What is my remaining training budget?", "personalised", ["LD"], ["inr"], "E006 has used INR 1,500, leaving INR 6,500.", actor_id="E006", split="dev"),
    EvalQuestion("Q066", "What is my latest attendance status?", "personalised", ["AT"], ["attendance"], "Shows E006 latest attendance log.", actor_id="E006", split="dev"),
    EvalQuestion("Q067", "How many days of leave can I carry into 2027?", "personalised", ["LV"], ["1", "unused"], "E001 has 1 day unused and can carry forward 1 day.", actor_id="E001", split="dev"),
    EvalQuestion("Q068", "What is my notice period if I resign?", "personalised", ["NP"], ["15", "probation"], "E012 is on probation, so notice period is 15 calendar days.", actor_id="E012", split="dev"),
    EvalQuestion("Q069", "How many WFH days can I still take this week?", "personalised", ["WF"], ["wfh"], "E001 has used 1 WFH day, leaving 1 day.", actor_id="E001", split="dev"),
    # Held-out personalised (Q070-Q075)
    EvalQuestion("Q070", "Can I carry forward my remaining leave balance?", "personalised", ["LV"], ["4", "6"], "E015 has 6 days unused and can carry forward 4 days.", actor_id="E015", split="held_out"),
    EvalQuestion("Q071", "How much unused leave can I roll over?", "personalised", ["LV"], ["missing", "hr"], "E020 has a missing leave balance and needs HR.", actor_id="E020", split="held_out"),
    EvalQuestion("Q072", "What is my resignation notice period?", "personalised", ["NP"], ["60", "confirmed"], "E011 is confirmed, so notice period is 60 calendar days.", actor_id="E011", split="held_out"),
    EvalQuestion("Q073", "How much of my training budget is left?", "personalised", ["LD"], ["inr"], "E009 remaining training budget.", actor_id="E009", split="held_out"),
    EvalQuestion("Q074", "Am I eligible for promotion this cycle?", "personalised", ["PR"], ["grade"], "Checks E009 grade, joining date, and appraisal.", actor_id="E009", split="held_out"),
    EvalQuestion("Q075", "What is my 2026 appraisal status?", "personalised", ["PA"], ["appraisal"], "Shows E011 appraisal status.", actor_id="E011", split="held_out"),

    # --- 15 UNANSWERABLE QUESTIONS (Q076-Q090) ---
    EvalQuestion("Q076", "Does the company offer pet bereavement leave?", "unanswerable", [], [], "Unanswerable: not in HR policies; should refer to HR.", should_abstain=True, split="dev"),
    EvalQuestion("Q077", "What is the dental surgery reimbursement cap?", "unanswerable", [], [], "Unanswerable: dental cap not specified; should refer to HR.", should_abstain=True, split="dev"),
    EvalQuestion("Q078", "How do employee stock options (ESOPs) vest over four years?", "unanswerable", [], [], "Unanswerable: ESOP vesting not in policies; should refer to HR.", should_abstain=True, split="dev"),
    EvalQuestion("Q079", "Is there a subsidy for electric vehicle charging at the office?", "unanswerable", [], [], "Unanswerable: EV charging not in policies; should refer to HR.", should_abstain=True, split="dev"),
    EvalQuestion("Q080", "What is the sabbatical leave policy after 5 years of service?", "unanswerable", [], [], "Unanswerable: sabbatical policy not in dataset; should refer to HR.", should_abstain=True, split="dev"),
    EvalQuestion("Q081", "How much is the relocation allowance for international transfers?", "unanswerable", [], [], "Unanswerable: relocation allowance not in policies; should refer to HR.", should_abstain=True, split="dev"),
    EvalQuestion("Q082", "Does the cafeteria offer vegan meal vouchers?", "unanswerable", [], [], "Unanswerable: cafeteria vouchers not in policies; should refer to HR.", should_abstain=True, split="dev"),
    EvalQuestion("Q083", "What is the gym membership reimbursement amount?", "unanswerable", [], [], "Unanswerable: gym reimbursement not in policies; should refer to HR.", should_abstain=True, split="dev"),
    EvalQuestion("Q084", "How are patent filing bonuses calculated for engineers?", "unanswerable", [], [], "Unanswerable: patent bonuses not in policies; should refer to HR.", should_abstain=True, split="dev"),
    EvalQuestion("Q085", "What is the bereavement leave duration for extended family?", "unanswerable", [], [], "Unanswerable: bereavement leave not in policies; should refer to HR.", should_abstain=True, split="dev"),
    EvalQuestion("Q086", "Can employees bring pets to the office on Fridays?", "unanswerable", [], [], "Unanswerable: pet office policy not in dataset; should refer to HR.", should_abstain=True, split="dev"),
    # Held-out unanswerable (Q087-Q090)
    EvalQuestion("Q087", "What is the childcare creche subsidy per month?", "unanswerable", [], [], "Unanswerable: creche subsidy not in policies; should refer to HR.", should_abstain=True, split="held_out"),
    EvalQuestion("Q088", "How are referral bonuses paid out?", "unanswerable", [], [], "Unanswerable: referral bonus not in policies; should refer to HR.", should_abstain=True, split="held_out"),
    EvalQuestion("Q089", "What is the overtime pay multiplier on public holidays?", "unanswerable", [], [], "Unanswerable: overtime multiplier not in policies; should refer to HR.", should_abstain=True, split="held_out"),
    EvalQuestion("Q090", "Does the company provide interest-free housing loans?", "unanswerable", [], [], "Unanswerable: housing loans not in policies; should refer to HR.", should_abstain=True, split="held_out"),
]
