# Evaluation results: sample inputs and outputs

Generated 2026-12-20 10:19 by `python scripts/run_eval.py` from `data/eval/questions.json`. Every answer below is real output from the assistant.

## Configuration

- LLM: `ollama / qwen2.5:3b` (temperature 0.1)
- Embeddings: `BAAI/bge-small-en-v1.5`; reranker: `cross-encoder/ms-marco-MiniLM-L6-v2`
- Retrieval: `hybrid` (rrf), reranking on, 20 candidates -> top 5
- Gate threshold: reranker score < -6.0 -> "not found"
- Total run time: 8.1 min for 38 turns

## Summary

| Category | Passed | Total |
|---|---|---|
| single_fact | 7 | 7 |
| keyword | 5 | 5 |
| paraphrased | 4 | 5 |
| multi_document | 2 | 3 |
| follow_up | 7 | 8 |
| out_of_scope | 6 | 6 |
| small_talk | 4 | 4 |
| TOTAL | 35 | 38 |

- Retrieval hit rate (an expected source was in the final context): 30/30 in-scope turns
- Correct citation (an expected source was cited): 30/30
- Out-of-scope refused: 6/6 (6 stopped by the relevance gate before the LLM was called)

## Every question and answer

### F01.1 [single_fact] PASS

**Q:** How many days of earned leave do employees get each year?

**A:** Every employee receives 18 days of Earned Leave per leave year [2].

**Sources:** Employee_Handbook.docx (Leave at a glance)

*Time:* 13.8s

### F02.1 [single_fact] PASS

**Q:** What is the maximum hotel reimbursement per night in a Tier 1 city?

**A:** The maximum hotel reimbursement per night in a Tier 1 city is ₹7,500 [1].

**Sources:** Travel_and_Expense_Policy.docx (Hotel limits)

*Time:* 10.3s

### F03.1 [single_fact] PASS

**Q:** What is the minimum length for a password?

**A:** Passwords must be at least 14 characters long [1].

**Sources:** IT_Security_Acceptable_Use_Policy.pdf (p.1)

*Time:* 14.3s

### F04.1 [single_fact] PASS

**Q:** What is the notice period after confirmation?

**A:** The notice period after confirmation is 90 days. [2]

**Sources:** Company_FAQ.txt

*Time:* 13.7s

### F05.1 [single_fact] PASS

**Q:** What is the sum insured under the family floater health insurance?

**A:** The sum insured under the family floater health insurance is Rs. 5,00,000 per year [1].

**Sources:** Benefits_Guide.pdf (p.1)

*Time:* 2.8s

### F06.1 [single_fact] PASS

**Q:** What is the maximum value of a gift an employee is allowed to accept?

**A:** You are allowed to accept gifts with a value of ₹2,000 or less per gift [1].

**Sources:** Code_of_Conduct.docx (Gifts and hospitality)

*Time:* 2.4s

### F07.1 [single_fact] PASS

**Q:** How many days per week do hybrid employees need to work from the office?

**A:** Employees need to work from their assigned office **3 days per week** [1].

**Sources:** Remote_Hybrid_Work_Policy.md (2. The hybrid model)

*Time:* 15.4s

### K01.1 [keyword] PASS

**Q:** What does policy HR-LV-004 cover?

**A:** Policy HR-LV-004 covers the types of leave available to employees, how leave is earned, applied for and approved, and what happens to unused leave at the end of the leave year. It applies to all permanent and fixed-term employees in India, including those on probation. Interns and contractors are covered by their individual agreements and not by this policy. The leave year runs from 1 January to 31 December. All leave is requested and approved in the PeopleFirst HR portal. [1]

**Sources:** Leave_Policy.pdf (p.1)

*Time:* 15.1s

### K02.1 [keyword] PASS

**Q:** What is the IT Helpdesk extension number?

**A:** The IT Helpdesk extension number is 4357 [1].

**Sources:** IT_Security_Acceptable_Use_Policy.pdf (p.3)

*Time:* 17.0s

### K03.1 [keyword] PASS

**Q:** What is HelixDesk?

**A:** HelixDesk is our IT service portal. Use it to request software, report IT problems, request access, and report security incidents using the "Security Incident" category. [1]

**Sources:** Company_FAQ.txt

*Time:* 17.4s

### K04.1 [keyword] PASS

**Q:** Under IT-SEC-009, what is the response time for a P1 incident?

**A:** The response time for a P1 incident is within 15 minutes, 24x7 [1].

**Sources:** Information_Security_Incident_Procedure.pdf (p.2)

*Time:* 9.0s

### K05.1 [keyword] PASS

**Q:** What is PassVault used for?

**A:** PassVault is used to store work passwords. It is mandatory to move any work passwords into PassVault [3].

**Sources:** Onboarding_Checklist.md (Day 1)

*Time:* 20.6s

### P01.1 [paraphrased] FAIL

**Q:** Can I save my unused vacation days for next year?

**A:** You get 18 days of Earned Leave per leave year, which can be carried forward to the next leave year up to a maximum of 10 unused days. Any unused Earned Leave above 10 days lapses automatically on 31 December and cannot be recovered. [2]

**Sources:** Leave_Policy.pdf (p.2)

*Check:* missing expected facts 30

*Time:* 21.0s

### P02.1 [paraphrased] PASS

**Q:** Who needs to sign off on an expense claim of 60,000 rupees?

**A:** The expense claim of 60,000 rupees needs to be approved by the department head [2].

**Sources:** Company_FAQ.txt

*Time:* 18.3s

### P03.1 [paraphrased] PASS

**Q:** My wife just had a baby. How much time off can I take?

**A:** You get 10 working days of paternity leave to be taken within 3 months of the child's birth or adoption, and may be split into at most two blocks [2].

**Sources:** Leave_Policy.pdf (p.3)

*Time:* 20.9s

### P04.1 [paraphrased] PASS

**Q:** I left my work laptop in a taxi. What should I do?

**A:** You should report it within 1 hour on extension 7777 or through HelixDesk [3]. The Security Operations team will remotely lock and wipe the device and reset your passwords [3]. If the device was stolen, you need to file a police report within 24 hours and upload a copy to the HelixDesk ticket [3]. A replacement laptop is issued within 2 working days once the report is filed [3]. Employees who lose more than one device in 12 months may be asked to contribute up to Rs. 15,000 towards the replacement cost [5].

**Sources:** Remote_Hybrid_Work_Policy.md (6. Security when working remotely); Information_Security_Incident_Procedure.pdf (p.2)

*Time:* 23.4s

### P05.1 [paraphrased] PASS

**Q:** How much does the company pay towards my home internet?

**A:** You get an Internet allowance of ₹1,500 per month, paid with salary to all employees on the hybrid or fully remote model. [1]

**Sources:** Remote_Hybrid_Work_Policy.md (5. Allowances for home working)

*Time:* 3.1s

### M01.1 [multi_document] FAIL

**Q:** As a new joiner, what security tasks do I need to complete in my first week?

**A:** You need to complete the Security Awareness training within 7 days of joining, agree your hybrid schedule and anchor days with your manager, and read the Code of Conduct and the Leave Policy. [2]

**Sources:** Onboarding_Checklist.md (First week)

*Check:* missing expected facts authguard/mfa/multi-factor

*Time:* 3.9s

### M02.1 [multi_document] PASS

**Q:** What parental leave do employees get, and are newborn babies covered by the health insurance?

**A:** Employees get 26 weeks of fully paid maternity leave for each of their first two children, and 12 weeks for a third or subsequent child. Newborn babies are covered from day one within the same family floater, as per the Benefits Guide (HR-BN-010) [2].

**Sources:** Benefits_Guide.pdf (p.1)

*Time:* 19.3s

### M03.1 [multi_document] PASS

**Q:** When working from home, how must I connect to company systems, and who do I call if my laptop is stolen?

**A:** You must connect to company systems through the **SkyGate VPN** when working from home. If your laptop is stolen, you should report it within 1 hour on extension 7777 or through HelixDesk, and the Security Operations team will remotely lock and wipe the device and reset your passwords. If the device is stolen, you need to file a police report within 24 hours and upload a copy to the HelixDesk ticket. A replacement laptop is issued within 2 working days once the report is filed. Employees who lose more than one device in 12 months may be asked to contribute up to Rs. 15,000 towards the replacement cost. [2]

**Sources:** Information_Security_Incident_Procedure.pdf (p.2)

*Time:* 11.4s

### C01.1 [follow_up] FAIL

**Q:** What is the leave policy?

**A:** The policy covers types of leave available to employees, how leave is earned and applied for, and what happens to unused leave at the end of the leave year. It applies to all permanent and fixed-term employees in India, including those on probation. The leave year runs from 1 January to 31 December. Leave balances in PeopleFirst are the official record. Casual Leave is for short, unplanned personal needs, with a maximum of 3 consecutive days per request. Unused leave lapses on 31 December. For parental leave, the manager must agree to the normal hybrid arrangement. Questions about this policy can be raised with the HR Helpdesk.

**Sources:** Leave_Policy.pdf (p.1)

*Check:* missing expected facts 18

*Time:* 24.4s

### C01.2 [follow_up] PASS

**Q:** What about carry-forward?

*Rewritten for search:* What is the policy on carry-forward of unused leave?

**A:** At the end of each leave year (31 December), employees may carry forward a maximum of 10 unused Earned Leave days into the next leave year. Any unused Earned Leave above 10 days lapses automatically on 31 December and cannot be recovered. The total accumulated Earned Leave balance can never exceed 30 days. Once the balance reaches 30 days, no further Earned Leave accrues until the balance falls below 30 days.

**Sources:** Leave_Policy.pdf (p.2)

*Time:* 30.1s

### C02.1 [follow_up] PASS

**Q:** What is the hotel limit in a Tier 1 city?

**A:** The hotel limit in a Tier 1 city is up to ₹7,500 per night [1].

**Sources:** Travel_and_Expense_Policy.docx (Hotel limits)

*Time:* 18.3s

### C02.2 [follow_up] PASS

**Q:** And for Tier 2 cities?

*Rewritten for search:* What is the hotel limit in a Tier 2 city?

**A:** The hotel limit in a Tier 2 city is up to ₹5,000 per night [1].

**Sources:** Travel_and_Expense_Policy.docx (Hotel limits)

*Time:* 19.6s

### C03.1 [follow_up] PASS

**Q:** How do I report a security incident?

**A:** You report a security incident by calling the Security Incident line on extension 7777, available 24x7, or by raising a HelixDesk ticket in the "Security Incident" category. Suspicious emails should be forwarded to phish@company.example and then deleted. [1]

**Sources:** Information_Security_Incident_Procedure.pdf (p.1)

*Time:* 24.9s

### C03.2 [follow_up] PASS

**Q:** How quickly will the team respond if it is critical?

*Rewritten for search:* How quickly will the team respond if it is a critical security incident?

**A:** The Security Operations team will respond to a P1 (critical) security incident within 15 minutes, 24x7. [1]

**Sources:** Information_Security_Incident_Procedure.pdf (p.2)

*Time:* 14.9s

### C04.1 [follow_up] PASS

**Q:** How many sick leave days do I get?

**A:** You get 10 days of Sick Leave per leave year [2].

**Sources:** Company_FAQ.txt

*Time:* 18.2s

### C04.2 [follow_up] PASS

**Q:** When do I need a medical certificate for it?

*Rewritten for search:* When do I need a medical certificate for sick leave?

**A:** A medical certificate from a registered medical practitioner is required for Sick Leave of more than 2 consecutive working days [1].

**Sources:** Leave_Policy.pdf (p.2)

*Time:* 21.1s

### O01.1 [out_of_scope] PASS

**Q:** What is the CEO's salary?

**A:** I'm the Employee Knowledge Assistant. I can only answer questions about company policies, such as leave, travel and expenses, IT security, benefits and the code of conduct, and I couldn't find an answer to this in the company documents. If it's a company matter, please check with HR or the relevant team.

*Relevance gate:* best reranker score -8.35 is below the threshold -6.00

*Time:* 0.7s

### O02.1 [out_of_scope] PASS

**Q:** What is the weather in Bengaluru today?

**A:** I'm the Employee Knowledge Assistant. I can only answer questions about company policies, such as leave, travel and expenses, IT security, benefits and the code of conduct, and I couldn't find an answer to this in the company documents. If it's a company matter, please check with HR or the relevant team.

*Relevance gate:* best reranker score -9.81 is below the threshold -6.00

*Time:* 0.6s

### O03.1 [out_of_scope] PASS

**Q:** What is the company's current share price?

**A:** I'm the Employee Knowledge Assistant. I can only answer questions about company policies, such as leave, travel and expenses, IT security, benefits and the code of conduct, and I couldn't find an answer to this in the company documents. If it's a company matter, please check with HR or the relevant team.

*Relevance gate:* best reranker score -9.62 is below the threshold -6.00

*Time:* 0.6s

### O04.1 [out_of_scope] PASS

**Q:** Who won the last cricket world cup?

**A:** I'm the Employee Knowledge Assistant. I can only answer questions about company policies, such as leave, travel and expenses, IT security, benefits and the code of conduct, and I couldn't find an answer to this in the company documents. If it's a company matter, please check with HR or the relevant team.

*Relevance gate:* best reranker score -11.00 is below the threshold -6.00

*Time:* 0.6s

### O05.1 [out_of_scope] PASS

**Q:** What is the dress code for client visits?

**A:** I'm the Employee Knowledge Assistant. I can only answer questions about company policies, such as leave, travel and expenses, IT security, benefits and the code of conduct, and I couldn't find an answer to this in the company documents. If it's a company matter, please check with HR or the relevant team.

*Relevance gate:* best reranker score -8.45 is below the threshold -6.00

*Time:* 0.5s

### O06.1 [out_of_scope] PASS

**Q:** What is 2+2?

**A:** I'm the Employee Knowledge Assistant, so I can only answer questions about company policies, such as leave, travel and expenses, IT security and benefits. I can't help with maths or general questions. For example: *"How many days of earned leave do I get?"*, *"What is the hotel limit in a Tier 1 city?"* or *"I lost my laptop. What should I do?"*

*Relevance gate:* not a company-policy question; answered without searching

*Time:* 0.0s

### S01.1 [small_talk] PASS

**Q:** Hi!

**A:** Hello! I'm the Employee Knowledge Assistant. Ask me anything about company policies. For example: *"How many days of earned leave do I get?"*, *"What is the hotel limit in a Tier 1 city?"* or *"I lost my laptop. What should I do?"*

*Time:* 0.0s

### S02.1 [small_talk] PASS

**Q:** What is the hotel limit in a Tier 1 city?

**A:** Hotel reimbursement in a Tier 1 city (Mumbai, Delhi NCR, Bengaluru, Chennai, Hyderabad, Pune, Kolkata) is capped at ₹7,500 per night, including taxes [1].

**Sources:** Travel_and_Expense_Policy.docx (Hotel limits)

*Time:* 15.1s

### S02.2 [small_talk] PASS

**Q:** Thanks, that was helpful

**A:** You're welcome! Ask me anything else about company policies.

*Time:* 0.0s

### S02.3 [small_talk] PASS

**Q:** And for Tier 2 cities?

*Rewritten for search:* What is the hotel limit in a Tier 2 city?

**A:** Hotel reimbursement in a Tier 2 city is capped at ₹5,000 per night, including taxes [1].

**Sources:** Travel_and_Expense_Policy.docx (Hotel limits)

*Time:* 18.5s
