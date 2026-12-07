#!/usr/bin/env python3
"""gen_corpus.py -- the fixed workload of scripts/econ/run.sh.

Writes, from a fixed seed and the standard library only:

  tickets-v1.jsonl  500 help desk tickets of about 300 tokens, each from one
                    of four desks with 5 to 8 queues, with the queue it
                    belongs to: {"id", "desk", "queues", "label", "text"}
  chunks-v1.jsonl   200 chunks of internal documents of about 512 tokens:
                    {"id", "text"}
  MANIFEST          sha256 of both files, the seed and the version

The files are committed; run.sh reads them and never regenerates them.
--check regenerates them in memory and compares with the committed files.
A changed corpus gets a new version (tickets-v2.jsonl), never new bytes
under an old name.

Token counts are for the Qwen3 tokenizer and approximate here (about four
characters a token for this text); run.sh reports what the server counted.
"""
import argparse
import hashlib
import json
import os
import random
import sys

VERSION = 1
SEED = 20261206
N_TICKETS = 500
N_CHUNKS = 200
TICKET_CHARS = 1250   # about 300 tokens
CHUNK_CHARS = 2500    # about 512 Qwen3 tokens

FIRST = ["Maria", "James", "Priya", "Chen", "Olivia", "Ahmed", "Sofia", "Daniel", "Aiko", "Lucas",
         "Fatima", "Noah", "Elena", "Kwame", "Grace", "Mateo", "Hannah", "Ravi", "Zoe", "Tomasz",
         "Isabel", "Omar", "Mei", "Samuel", "Leila", "Jonas", "Carmen", "Ethan", "Nadia", "Victor"]
LAST = ["Garcia", "Smith", "Patel", "Wang", "Johnson", "Hassan", "Rossi", "Kim", "Tanaka", "Silva",
        "Khan", "Brown", "Petrova", "Mensah", "Lee", "Lopez", "Muller", "Sharma", "Martin", "Nowak",
        "Fernandes", "Ali", "Zhang", "Okafor", "Haddad", "Berg", "Ruiz", "Wilson", "Ivanova", "Dubois"]
CITIES = ["Denver", "Leeds", "Pune", "Toronto", "Austin", "Lyon", "Osaka", "Melbourne", "Dublin", "Porto",
          "Nairobi", "Seattle", "Krakow", "Monterrey", "Rotterdam", "Atlanta"]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
          "October", "November", "December"]

# Per desk, its queues (5 to 8); per queue, subjects and sentences that say
# what the ticket is about. Fillers, greetings and closings are shared.
DESKS = {
    "saas support": {
        "billing": (["Charged twice this month", "Invoice does not match my plan", "Question about my last bill"],
                    ["My card was charged twice for the same subscription period, once on the {d} and again two days later.",
                     "The invoice for {mon} shows {n} seats but we only have {m} active users on the account.",
                     "We were moved from the annual plan to monthly billing without anyone on our side asking for it.",
                     "The tax on the latest invoice is calculated for the wrong country; our billing address is in {city}.",
                     "Can you send a corrected invoice with our purchase order number on it? Finance will not pay it otherwise.",
                     "The discount we agreed on during the renewal call is not on the invoice."]),
        "technical": (["Dashboard will not load", "API returning errors", "Export stuck at 0%"],
                      ["Since this morning the dashboard shows a blank page after login, in Chrome and in Firefox.",
                       "Our integration gets HTTP 502 errors from the API about one call in five since {wd}.",
                       "The CSV export has been stuck at 0% for over an hour and cancelling it does nothing.",
                       "Webhooks stopped arriving at our endpoint around {h}:00 even though the event log shows them as sent.",
                       "Search returns no results for records we can open directly by their link.",
                       "The mobile app crashes as soon as I open the reports tab, on version {v}."]),
        "account access": (["Locked out of my account", "Two-factor code never arrives", "Cannot log in after email change"],
                           ["I am locked out of my account after too many attempts and the reset email never arrives.",
                            "The two-factor codes stopped arriving after I changed phones, and I no longer have the old one.",
                            "I changed the email on my account last week and now the login page says the account does not exist.",
                            "Our single sign-on broke for everyone after our identity provider rotated its certificate.",
                            "A former admin left the company and nobody else here can manage users anymore.",
                            "The login page loops back to itself after I enter my password."]),
        "sales": (["Pricing for a larger team", "Quote for the enterprise plan", "Do you offer nonprofit pricing?"],
                  ["We are evaluating your product for a team of about {n} people and would like a quote.",
                   "Could someone walk us through the differences between the business and enterprise plans?",
                   "We are a registered nonprofit and wanted to ask whether you offer a discount.",
                   "Our procurement team needs a formal quote and your security questionnaire before the end of the quarter.",
                   "Is it possible to start with a pilot for one department before committing to the whole company?",
                   "We would like to add {m} more seats and want to know if the price per seat changes at that size."]),
        "cancellations": (["Please cancel our subscription", "Close my account", "Stop the auto-renewal"],
                          ["Please cancel our subscription at the end of the current period; we are moving to another tool.",
                           "I want to close my account and have all of our data deleted.",
                           "Please turn off auto-renewal; the contract ends in {mon} and we will not continue.",
                           "We no longer need the extra workspace we created and would like it shut down.",
                           "How do I downgrade to the free plan without losing our existing projects?",
                           "The company is winding down and we need to end every paid service by the end of the month."]),
        "feature requests": (["Suggestion: bulk edit", "Feature request for reports", "Would love a dark mode"],
                             ["It would save us hours if we could edit the status of many records at once.",
                              "We would like to schedule reports to be emailed every {wd} morning.",
                              "Several people on my team asked whether a dark mode is planned.",
                              "Could you add custom fields to the export so that it matches our own spreadsheet?",
                              "An option to require approval before a record is deleted would help us a lot.",
                              "We would love an integration with our calendar so that deadlines show up there."]),
    },
    "it helpdesk": {
        "hardware": (["Laptop will not turn on", "Monitor flickering", "Keyboard keys stuck"],
                     ["My laptop will not power on anymore, even when it is plugged in; the charging light stays off.",
                      "The second monitor at my desk on floor {n} flickers every few seconds and then goes black.",
                      "Several keys on my keyboard stick and type twice, which makes writing anything painful.",
                      "The docking station stopped recognising my laptop after the weekend.",
                      "My laptop fan runs at full speed all the time and the machine is very hot.",
                      "The battery drains from full to empty in under an hour now."]),
        "software": (["Cannot install the design app", "Spreadsheet program crashes", "License expired message"],
                     ["I need the design application installed for a project starting {wd}, but the software portal shows an error.",
                      "The spreadsheet program crashes every time I open the quarterly budget file.",
                      "A pop-up says my license expired, but I was told the company renewed it in {mon}.",
                      "After last night's update the video call app no longer finds my headset.",
                      "The PDF editor is extremely slow and freezes for a minute when I scroll.",
                      "I need an older version of the statistics package for a model we have to reproduce."]),
        "network": (["VPN keeps disconnecting", "No wifi in meeting room", "Shared drive very slow"],
                    ["The VPN disconnects every ten to fifteen minutes when I work from home.",
                     "There is no wifi signal in meeting room {n} on the third floor; we had to move a client meeting.",
                     "Opening files on the shared drive takes minutes instead of seconds since {wd}.",
                     "My desk phone shows no network even though the cable is plugged in.",
                     "Video calls drop out every few minutes, but only on the office network.",
                     "The office in {city} has had no internet since about {h}:00."]),
        "access requests": (["Access to the finance folder", "Need admin rights", "New system access for project"],
                            ["Please give me read access to the finance team's shared folder; my manager approved it.",
                             "I need temporary admin rights on my laptop to install a driver for the lab equipment.",
                             "I joined the data team and need access to the analytics database and the dashboard tool.",
                             "Could you add me to the project channel and the matching email group?",
                             "Our contractor needs a guest account for the next {n} weeks.",
                             "I moved to a new team and still cannot open their document library."]),
        "password reset": (["Password expired", "Forgot my password", "Account locked after reset"],
                           ["My password expired while I was on leave and I cannot log in to reset it.",
                            "I forgot my password and the self-service reset asks security questions I never set.",
                            "After resetting my password this morning my account is locked on every device.",
                            "My email on my phone keeps asking for the old password and then locks the account.",
                            "I need my password reset before the payroll deadline at {h}:00 today.",
                            "The reset link in the email says it has already been used, but I never clicked it."]),
        "security incident": (["Suspicious email", "I clicked a link", "Unknown login alert"],
                              ["I received an email that looks like it is from our CEO asking me to buy gift cards urgently.",
                               "I clicked a link in an email about a shared invoice and entered my password before I realised.",
                               "I got an alert about a login to my account from a country I have never been to.",
                               "A USB stick was left on my desk with a label that says salaries; I have not plugged it in.",
                               "Someone called claiming to be from IT and asked for my verification code.",
                               "My laptop shows a message saying my files are encrypted and asking for payment."]),
        "printing": (["Printer offline", "Cannot print to floor printer", "Printer jams constantly"],
                     ["The printer on floor {n} shows as offline for everyone in our area.",
                      "I cannot add the new floor printer; it is not in the list of available devices.",
                      "The large printer jams on every second page and the tray light keeps blinking.",
                      "Print jobs sit in the queue for ten minutes and then disappear without printing.",
                      "The scanner sends documents to the wrong email address.",
                      "Colour printing comes out with streaks across the page."]),
        "mobile devices": (["Work phone not syncing email", "New phone setup", "Tablet will not enroll"],
                           ["My work phone stopped syncing email and calendar after the latest system update.",
                            "I received a new phone and need the company apps and email set up on it.",
                            "The tablet for the warehouse team fails to enroll in device management with an error.",
                            "The authenticator app on my phone shows codes that the login page rejects.",
                            "My phone screen cracked and I need a replacement before travelling on {wd}.",
                            "The company app on my phone asks me to sign in again every few minutes."]),
    },
    "hr desk": {
        "payroll": (["Missing overtime pay", "Wrong amount on payslip", "Tax code question"],
                    ["My overtime from the last two weeks of {mon} is not on this month's payslip.",
                     "The net pay on my payslip is lower than usual and I cannot see why.",
                     "My tax code changed this month and I did not request any change.",
                     "I was paid at my old rate even though my raise was effective on the first of {mon}.",
                     "My bank details changed and I want to make sure the next salary goes to the new account.",
                     "The bonus mentioned in my review letter has not been paid."]),
        "benefits": (["Adding my spouse to health insurance", "Pension contribution change", "Gym benefit question"],
                     ["I got married in {mon} and would like to add my spouse to my health insurance.",
                      "I want to increase my pension contribution from {n} percent to {m} percent.",
                      "Is the gym membership benefit available to part-time staff as well?",
                      "My dental claim was rejected and I do not understand the reason given.",
                      "When does the open enrollment period for next year's benefits start?",
                      "Can I change my health plan mid-year after the birth of my child?"]),
        "leave": (["Parental leave dates", "Sick leave balance", "Booking vacation"],
                  ["I am expecting a baby in {mon} and want to understand how parental leave works here.",
                   "My sick leave balance looks wrong after the days I took in {mon}.",
                   "The leave system will not let me book vacation for the week of the {d}.",
                   "I need to take unpaid leave for a family emergency and would like to know the process.",
                   "Do unused vacation days carry over to next year?",
                   "My manager approved my leave but it still shows as pending."]),
        "onboarding": (["New starter next week", "Equipment for new hire", "Onboarding schedule"],
                       ["A new analyst joins my team on {wd} and I want to make sure the contract and paperwork are ready.",
                        "Who prepares the welcome pack and the first-week schedule for new hires?",
                        "My new team member has not received their start date confirmation yet.",
                        "We have {n} interns starting at once; is there a group induction?",
                        "I started last week and have not been enrolled in the mandatory training yet.",
                        "The offer letter for our new hire lists the wrong job title."]),
        "offboarding": (["Employee leaving at month end", "Final pay question", "Exit interview"],
                        ["A member of my team resigned and their last day is the {d} of {mon}.",
                         "How is unused vacation paid out in the final salary?",
                         "I am leaving the company and want to know when my health coverage ends.",
                         "Please schedule an exit interview for an employee leaving next {wd}.",
                         "I need a reference letter confirming my dates of employment.",
                         "What happens to my share options when I leave?"]),
        "workplace concerns": (["Concern about my manager", "Conflict in the team", "Confidential matter"],
                               ["I would like to raise a concern about how my manager speaks to people in team meetings.",
                                "There is an ongoing conflict between two colleagues that is affecting the whole team.",
                                "I want to report behaviour that made me uncomfortable at the team event.",
                                "I need to discuss a confidential matter and would like to know who I can speak to.",
                                "A colleague is repeatedly taking credit for my work and I do not know how to handle it.",
                                "I am worried about workload on our team; several people are close to burning out."]),
        "policy questions": (["Remote work policy", "Expense policy question", "Travel policy"],
                             ["Can I work from another country for {n} weeks under the remote work policy?",
                              "Is a home office chair covered under the expense policy?",
                              "What is the hotel limit per night for business travel to {city}?",
                              "Does the code of conduct allow me to take on freelance work in my spare time?",
                              "How many days a week are we expected in the office now?",
                              "Are we allowed to accept gifts from suppliers at the end of the year?"]),
    },
    "online store": {
        "order status": (["Where is my order?", "Order not shipped yet", "Tracking not updating"],
                         ["I placed order {o} on the {d} and it still says processing.",
                          "The tracking number for order {o} has not updated in five days.",
                          "The confirmation said delivery by {wd}, but the order has not shipped.",
                          "Part of my order arrived but the second package never came.",
                          "Can you tell me which courier is delivering order {o}?",
                          "The order page shows delivered but nothing arrived at my address in {city}."]),
        "returns": (["Return request", "How do I send this back?", "Refund for returned item"],
                    ["I would like to return the jacket from order {o}; it is too small.",
                     "I sent the return back two weeks ago and have not received a refund yet.",
                     "The return label in the email does not work at the post office.",
                     "Can I exchange the shoes for a larger size instead of returning them?",
                     "The item is past the 30-day window by two days; can I still return it?",
                     "I received the wrong colour and want to send it back."]),
        "payments": (["Payment declined", "Charged but no order", "Gift card not accepted"],
                     ["My card was declined at checkout three times even though it works everywhere else.",
                      "I was charged {p} but I never received an order confirmation.",
                      "The gift card I received is not accepted at checkout.",
                      "I paid with a bank transfer and the order is still waiting for payment.",
                      "The discount code was applied in the basket but I was charged full price.",
                      "Can I pay for this order in instalments?"]),
        "product questions": (["Question about sizing", "Is this compatible?", "Material question"],
                              ["Does the {n} litre backpack fit a 16 inch laptop?",
                               "Is the blender dishwasher safe, and is the jug glass or plastic?",
                               "Will this charger work with the older model of the headphones?",
                               "What is the difference between the standard and the pro version of the desk lamp?",
                               "Is the sofa fabric suitable for a home with pets?",
                               "When will the blue version be back in stock?"]),
        "damaged delivery": (["Item arrived broken", "Box crushed in delivery", "Missing parts"],
                             ["The vase in order {o} arrived in pieces; the box was crushed on one side.",
                              "The table arrived with a deep scratch across the top.",
                              "The shelf came without the screws and two of the brackets.",
                              "The screen of the monitor is cracked; I have photos of the box and the damage.",
                              "Water got into the parcel and the books inside are ruined.",
                              "The lid of the cooking pot is dented and does not close."]),
    },
}

FILLERS = [
    "I have already tried logging out and back in, and restarting my computer, but nothing changed.",
    "This is the second time I am writing about this, and I did not get an answer to my first message.",
    "For context, we have been customers for about {n} years and have not had problems like this before.",
    "I am attaching a screenshot, although I am not sure it shows everything you need.",
    "My colleague {fn} had something similar last month, but I do not know how it was solved.",
    "I am in the {city} office and usually work from {h}:00 to {h2}:00, in case someone needs to call me.",
    "It would be great to get this sorted out before {wd}, because we have a deadline then.",
    "I looked through the help pages but could not find anything that matches my situation.",
    "If you need any other details from me, such as reference numbers or dates, just let me know.",
    "I am not very technical, so please explain any steps in plain terms.",
    "This affects {n} people on my team, so it is fairly urgent for us.",
    "I spoke to someone on the phone on {wd}, who said they would pass this on, but I have not heard back.",
    "To be clear, nothing else has changed on our side recently as far as I know.",
    "Our reference for this is {o}, if that helps you find it.",
    "I would appreciate a quick reply even if it is just to confirm that someone is looking at it.",
    "We are a small team, so any delay here holds up quite a lot of other work.",
    "I tried again this morning at around {h}:15 and got the same result.",
    "Please let me know if I have sent this to the wrong place, and I will forward it on.",
    "Thanks in advance for your help, I know you are probably busy.",
    "The same thing happened once in {mon}, but it fixed itself after a day.",
]
GREETINGS = ["Hi,", "Hello,", "Hi there,", "Hello team,", "Good morning,", "Dear support,", "Hey,"]
CLOSINGS = ["Thanks,", "Thank you,", "Best regards,", "Kind regards,", "Cheers,", "Many thanks,"]

# Internal documents: policy, runbook and planning text.
DOC_TOPICS = ["incident response", "data retention", "vendor onboarding", "release management",
              "access control", "backup and restore", "customer escalation", "expense approval",
              "capacity planning", "on-call rotation", "change management", "travel booking",
              "laptop provisioning", "security review", "quarterly planning", "service level objectives"]
DOC_SENT = [
    "The {topic} process applies to every team that operates a production service or handles customer data.",
    "Each request must name an owner, a target date and the systems affected before it is reviewed.",
    "Reviews take place every {wd}, and items that miss the cut-off move to the following week.",
    "The owner records the decision, the reason for it and any follow-up actions in the tracking system.",
    "If the change affects more than {n} customers, the account team is told at least two working days in advance.",
    "Exceptions to this policy need written approval from the head of the department and from security.",
    "All logs related to {topic} are kept for {n} months and then deleted automatically.",
    "During an incident the on-call engineer is the single point of contact until a coordinator takes over.",
    "Severity one incidents are those that stop customers from using the service or put data at risk.",
    "Status updates go out every {m} minutes while a severity one incident is open.",
    "After the incident is resolved, the team writes a review within five working days.",
    "The review describes the timeline, the impact, the cause and the actions that prevent a repeat.",
    "Costs above the team's monthly budget require approval from finance before the purchase is made.",
    "Receipts are submitted within {n} days of the expense, with the project code in the description.",
    "New vendors complete the security questionnaire and sign the data processing agreement first.",
    "A vendor that stores customer data is reviewed again every year, or sooner after a breach.",
    "Access is granted for the shortest time that lets the person do the work, and reviewed every quarter.",
    "Administrator rights are requested through the access portal and expire after {n} days.",
    "Backups run every night at {h}:00 and are copied to a second region within the hour.",
    "A restore test is carried out each month on a randomly chosen database, and the result is recorded.",
    "Capacity is planned for the expected peak plus a margin of {m} percent, reviewed each quarter.",
    "On-call shifts last one week, start on {wd} at {h}:00 and hand over with a short written summary.",
    "Engineers on call are paid a fixed allowance plus time off for any night they are woken up.",
    "Releases go out on weekdays only, never after {h2}:00 and never on the day before a public holiday.",
    "Every release has a rollback plan that has been tried in the staging environment.",
    "Feature flags are removed within {n} weeks of a feature reaching all customers.",
    "Customer escalations are acknowledged within one business hour and given a named owner.",
    "The escalation owner keeps the customer informed at least once a day until the case is closed.",
    "Travel is booked through the company portal so that the trip appears in the duty of care system.",
    "Economy class is the default for flights under {m} hours; longer flights may be booked in premium economy.",
    "New laptops are prepared with full disk encryption, the standard software set and automatic updates.",
    "A lost or stolen laptop is reported to the service desk immediately so that it can be wiped remotely.",
    "Service level objectives are set per service and measured over a rolling {n}-day window.",
    "When a service uses more than half of its error budget, new feature work pauses in favour of reliability.",
    "Quarterly plans list no more than {m} priorities per team, each with a measurable outcome.",
    "Planning documents are shared with dependent teams two weeks before the quarter starts.",
    "Questions about this document go to the {topic} channel, where the owners answer within a day.",
    "This document is reviewed every six months; the last review was in {mon}.",
]


def fill(rng, s, extra=None):
    v = {
        "d": f"{rng.randint(1, 28)}th", "n": rng.randint(2, 40), "m": rng.randint(2, 30),
        "mon": rng.choice(MONTHS), "wd": rng.choice(WEEKDAYS), "city": rng.choice(CITIES),
        "h": rng.randint(7, 11), "h2": rng.randint(16, 19),
        "v": f"{rng.randint(3, 9)}.{rng.randint(0, 20)}.{rng.randint(0, 9)}",
        "o": f"#{rng.randint(100000, 999999)}", "p": f"${rng.randint(12, 480)}.{rng.randint(0, 99):02d}",
        "fn": rng.choice(FIRST),
    }
    if extra:
        v.update(extra)
    return s.format(**v)


def ticket(rng, i):
    desk = rng.choice(sorted(DESKS))
    queues = sorted(DESKS[desk])
    label = rng.choice(queues)
    subjects, sentences = DESKS[desk][label]
    subj, greet, close = rng.choice(subjects), rng.choice(GREETINGS), rng.choice(CLOSINGS)
    name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
    own = [fill(rng, s) for s in rng.sample(sentences, rng.randint(2, 3))]
    parts = own[:2]
    if rng.random() < 0.25:  # real tickets wander: one line about another queue of the same desk
        other = rng.choice([q for q in queues if q != label])
        line = fill(rng, rng.choice(DESKS[desk][other][1]))
        parts.append("Separately, and less important: " + line[0].lower() + line[1:])
    fillers = [fill(rng, f) for f in rng.sample(FILLERS, len(FILLERS))]
    tail = own[2:]
    text = ""
    for k in range(len(fillers) + 1):
        body = parts + fillers[:k] + tail
        text = f"Subject: {subj}\n\n{greet}\n\n" + " ".join(body) + f"\n\n{close}\n{name}"
        if len(text) >= TICKET_CHARS:
            break
    return {"id": f"t{i:04d}", "desk": desk, "queues": queues, "label": label, "text": text}


def chunk(rng, i):
    topic = rng.choice(DOC_TOPICS)
    title = f"{topic.capitalize()}: section {rng.randint(1, 9)}.{rng.randint(1, 9)}"
    paras, cur, size = [], [], len(title) + 2
    want = rng.randint(3, 5)
    for s in rng.sample(DOC_SENT, len(DOC_SENT)):
        sent = fill(rng, s, {"topic": topic})
        cur.append(sent)
        size += len(sent) + 1
        if len(cur) >= want:
            paras.append(" ".join(cur))
            cur, want = [], rng.randint(3, 5)
            size += 1
        if size >= CHUNK_CHARS:
            break
    if cur:
        paras.append(" ".join(cur))
    return {"id": f"c{i:04d}", "text": title + "\n\n" + "\n\n".join(paras)}


def build():
    rng = random.Random(SEED)
    tickets = [ticket(rng, i) for i in range(N_TICKETS)]
    chunks = [chunk(rng, i) for i in range(N_CHUNKS)]

    def enc(rows):
        return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows).encode()

    files = {f"tickets-v{VERSION}.jsonl": enc(tickets), f"chunks-v{VERSION}.jsonl": enc(chunks)}
    man = [f"# scripts/econ/gen_corpus.py version {VERSION}, seed {SEED}"]
    man += [f"{hashlib.sha256(b).hexdigest()}  {n}" for n, b in sorted(files.items())]
    files["MANIFEST"] = ("\n".join(man) + "\n").encode()
    return files


def main():
    ap = argparse.ArgumentParser(description="Write the fixed workload of scripts/econ/run.sh.")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "corpus"))
    ap.add_argument("--check", action="store_true", help="compare with the files in --out, write nothing")
    a = ap.parse_args()
    files = build()
    if a.check:
        bad = []
        for n, b in files.items():
            p = os.path.join(a.out, n)
            if not os.path.exists(p) or open(p, "rb").read() != b:
                bad.append(n)
        if bad:
            print("gen_corpus: differs from the committed corpus: " + " ".join(bad), file=sys.stderr)
            return 1
        print("gen_corpus: committed corpus matches the generator")
        return 0
    os.makedirs(a.out, exist_ok=True)
    for n, b in files.items():
        with open(os.path.join(a.out, n), "wb") as f:
            f.write(b)
    print(files["MANIFEST"].decode(), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
