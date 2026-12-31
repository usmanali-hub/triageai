"""Deterministic synthetic ticket dataset (author-written templates).

Train and held-out splits use *different template pools*: dev/test tickets
are phrased with templates the classifier never trains on, so the benchmark
measures some phrasing generalization, not template memorization. It is
still synthetic, single-author data that shares vocabulary with the system
-- see README failure modes. Gold labels: category, urgent, needs_handoff.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from .classifier import CATEGORIES, HUMAN_TEAM, TEAMS


@dataclass(frozen=True)
class Ticket:
    text: str
    category: str
    urgent: bool
    needs_handoff: bool
    split: str

    @property
    def gold_destination(self) -> str:
        return HUMAN_TEAM if self.needs_handoff else TEAMS[self.category]


PRODUCTS = ("the dashboard", "your app", "the mobile app", "the web console",
            "the reporting tool", "our workspace", "the desktop client")
PLANS = ("Pro plan", "Team plan", "Starter plan", "annual plan", "monthly plan")
FEATURES = ("dark mode", "CSV export", "keyboard shortcuts", "bulk editing",
            "saved filters", "two-factor login for guests", "a calendar view",
            "custom fields", "email summaries", "offline mode")
ITEMS = ("headphones", "keyboard", "monitor stand", "webcam", "laptop sleeve",
         "desk lamp", "usb hub", "office chair")

# Templates seen in training.
TRAIN_TEMPLATES: dict[str, tuple[str, ...]] = {
    "billing": (
        "I was charged twice for my {plan} this month, please check the duplicate charge.",
        "Why did my invoice go up? The subscription price on the bill is higher than last month.",
        "My payment failed but the card was still charged. Can you look at the billing?",
        "Please send me a copy of last month's invoice for our records.",
        "The amount on my bill does not match the price quoted for the {plan}.",
        "I need to update the payment method used for my subscription billing.",
        "There is an unknown charge from you on my statement this week.",
        "Can I switch from monthly billing to annual billing and get the discount?",
        "My invoice shows tax twice. Please correct the billing total.",
        "We were billed for seats we removed from the {plan} last month.",
        "The renewal amount for the {plan} is higher than the quote we accepted.",
        "Our accounts payable team needs a statement showing every payment this year.",
        "I see two payments taken in the same week for one subscription.",
        "Can we pay the annual invoice in quarterly instalments instead?",
        "The discount code was not applied to the final bill.",
        "Please explain the extra seat charges on this month's statement.",
        "We downgraded the plan but the next invoice still shows the old price.",
        "The receipt for our last payment has the wrong company name on it.",
    ),
    "technical": (
        "{product} crashes every time I open the reports page. It started after the update.",
        "I get an error message when I try to save my work in {product}.",
        "The page keeps loading forever and never finishes. Something is broken.",
        "Uploads fail with a server error since yesterday in {product}.",
        "The app freezes when I click export. I have to restart it every time.",
        "Charts are not rendering in {product}, the screen stays blank.",
        "Sync is broken: changes on my phone never appear on the desktop.",
        "Every search returns no results even though the data exists. This looks like a bug.",
        "The editor deletes the last paragraph when I press save. Please fix this bug.",
        "Notifications stopped working after the latest release of {product}.",
        "The dashboard takes forever to load and sometimes times out completely.",
        "Saved filters disappear after I refresh the page in {product}.",
        "The import tool rejects valid files with a generic failure message.",
        "Buttons overlap the text on smaller screens, the layout is broken.",
        "Search results show deleted records that should not be there.",
        "The calendar view shows events on the wrong day since the update.",
        "File previews are blank for every document we upload.",
        "The app logged me out and my unsaved changes were lost.",
    ),
    "account_access": (
        "I cannot log in to my account, it says my password is incorrect.",
        "My account is locked after too many sign in attempts. How do I unlock it?",
        "The password reset email never arrives, so I cannot get into my account.",
        "Two-factor codes are not accepted when I try to sign in.",
        "I changed my email address and now I am locked out of my account.",
        "Single sign-on redirects me back to the login page in a loop.",
        "A new team member cannot access the workspace invitation link.",
        "My login session expires every few minutes and I have to sign in again.",
        "I forgot which email I used to register my account. Can you help me find it?",
        "The account verification link says it has expired already.",
        "The sign in code sent to my phone is always rejected as invalid.",
        "I need admin access transferred to me because our owner is on leave.",
        "My colleague's invitation expired before she could accept it.",
        "The system keeps asking me to verify my identity at every login.",
        "I cannot change my account email because the confirmation link fails.",
        "Access was removed from my account but I still work on this project.",
        "The login page says my account does not exist even though I pay for it.",
        "Our whole team was signed out and nobody can get back in.",
    ),
    "shipping": (
        "My order was supposed to arrive on Monday but the package is still not delivered.",
        "The tracking page has not updated in five days. Where is my shipment?",
        "I received the wrong item in my delivery, the box contained a {item} instead.",
        "The package arrived damaged, the outer box was crushed.",
        "Can I change the delivery address for an order that has not shipped yet?",
        "Tracking says delivered but nothing arrived at my door.",
        "My shipment is stuck at the warehouse according to the tracking updates.",
        "Only one of the two boxes in my order was delivered yesterday.",
        "The courier left the parcel with a neighbour but I cannot find it.",
        "How long does delivery take for orders outside the city?",
        "The parcel has been in transit for a week and the arrival date keeps slipping.",
        "Our order arrived with items missing from the box.",
        "The courier never showed up for the scheduled delivery slot.",
        "Please send the replacement to our office address, not my home.",
        "The box was left outside in the rain and everything inside is wet.",
        "I ordered two units but only one unit was in the parcel.",
        "The delivery estimate changed three times since I placed the order.",
        "The front desk signed for the parcel but it never reached our floor.",
    ),
    "feature_request": (
        "It would be great if {product} supported {feature}. Please consider adding it.",
        "Feature request: please add {feature} for larger teams.",
        "I would love a way to use {feature} in {product}. Is that planned?",
        "Suggestion: {feature} would save our team hours every week.",
        "Can you add {feature}? Several competitors already offer it.",
        "Please consider {feature} in a future release of {product}.",
        "Our team keeps asking for {feature}. Adding it would help a lot.",
        "Is {feature} on your roadmap? We would upgrade for it.",
        "A small request: {feature} in the settings page would be very useful.",
        "I wish {product} had {feature} like the tools we used before.",
        "We would use {feature} every day if it existed in {product}.",
        "Is there a plan to build {feature}? Our team keeps asking.",
        "Adding {feature} would let us retire a separate spreadsheet.",
        "Please add {feature} to the roadmap for this year.",
        "I searched the settings for {feature} and could not find it anywhere.",
        "Other tools offer {feature}, it would be nice to have it here too.",
        "Our power users want {feature} in the next release.",
        "A {feature} option would make onboarding much easier for new staff.",
    ),
    "refund_return": (
        "I want to return the {item} and get a refund to my original payment method.",
        "The {item} does not fit my desk. How do I start a return?",
        "Please refund my order, I cancelled before it shipped.",
        "I would like to exchange the {item} for a different colour instead.",
        "The item arrived but I changed my mind. What is your return policy?",
        "It has been two weeks since I sent the return back and no refund yet.",
        "Can I get my money back for the {item}? It is unused and in the box.",
        "I returned the package with the prepaid label, when will the refund arrive?",
        "The replacement is also faulty, I want a full refund this time.",
        "How many days do I have to return an item for a refund?",
        "I need to send this {item} back, it is the wrong size for our office.",
        "The credit for my returned order still has not appeared.",
        "Can I swap the {item} for the larger model and pay the difference?",
        "We bought the {item} by mistake, how do we return it unused?",
        "The item was scratched when I opened it, I want a replacement.",
        "My refund was approved a week ago but the money has not arrived.",
        "Please arrange collection of the faulty {item} and refund us.",
        "I changed my mind about the {item}, what are the return steps?",
    ),
}

# Held-out phrasings: dev/test only, never trained on.
HELDOUT_TEMPLATES: dict[str, tuple[str, ...]] = {
    "billing": (
        "Our finance team noticed the subscription amount changed without notice.",
        "Could you explain this line item on the statement from last week?",
        "The card on file expired and the renewal payment did not go through.",
        "We need the VAT number added to every receipt you issue us.",
        "I paid for the {plan} but the receipt shows a different total.",
        "Why are we paying for ten seats when only six people use it?",
    ),
    "technical": (
        "Since the upgrade, {product} throws a blank screen on startup.",
        "Exports come out empty even though the table has rows in it.",
        "The buttons on the settings page do nothing when clicked.",
        "Images I upload appear rotated and stretched in {product}.",
        "It takes a full minute to open any project since Tuesday.",
        "The mobile version logs me out and loses my draft every time.",
    ),
    "account_access": (
        "The verification code text message never reaches my phone.",
        "I am being asked to verify my identity on every single visit.",
        "Our admin left the company and nobody can get into the workspace.",
        "The invite link for my colleague says access denied.",
        "I keep getting signed out in the middle of my work session.",
        "Password reset works but the new password is rejected at sign in.",
    ),
    "shipping": (
        "The parcel was marked as handed over but our front desk has nothing.",
        "My order has been in transit for two weeks with no movement.",
        "The courier tried once and never came back with the box.",
        "I need this order sent to our other office instead of home.",
        "Half the items in the box were missing when it finally came.",
        "The estimated arrival date keeps moving a day later each morning.",
    ),
    "feature_request": (
        "Any chance of {feature} in the next version? It would mean a lot.",
        "Our workflow really needs {feature}, we are using spreadsheets instead.",
        "Would the team consider building {feature} for power users?",
        "I keep looking for {feature} in the menus and it is not there.",
        "Please put {feature} on the list, half our requests are about it.",
        "If {product} had {feature} we could drop another tool entirely.",
    ),
    "refund_return": (
        "This {item} is not what I expected, I would like my money back.",
        "I sent the parcel back last Monday, has the credit been processed?",
        "The size is wrong, can I swap it for the larger one?",
        "We no longer need the {item}, what are the steps to send it back?",
        "The refund you promised has not shown on my statement yet.",
        "I opened the box and the {item} was scratched, I want a replacement or my money back.",
    ),
}

GREETINGS = ("Hi team, ", "Hello, ", "Hi, ", "", "", "")
SIGNOFFS = ("", " Thanks.", " Please advise.", " Let me know.", "")

# (phrase, is_critical). Critical urgency is gold-labelled needs_handoff.
URGENCY_SUFFIXES: tuple[tuple[str, bool], ...] = (
    (" This is urgent.", False),
    (" Please treat this as urgent, we have a deadline today.", False),
    (" This is blocking our whole team right now.", False),
    (" We cannot work until this is sorted, it is critical.", False),
    (" Please respond immediately, this is time sensitive.", False),
    (" Customers are affected and we need help right now.", False),
    (" This is the third time I am writing, still waiting.", False),
    # Urgent phrasings the priority lexicon does not know verbatim:
    (" We need this sorted before the board meeting this afternoon.", False),
    (" Our clients are waiting on us and every hour costs us money.", False),
    (" The launch is tomorrow morning and this is in the way.", False),
    # Critical: gold handoff.
    (" Production is down and the entire team cannot work.", True),
    (" This is an emergency, production is down and customers are affected.", True),
    (" Our checkout has stopped taking orders and customers are leaving.", True),
    (" There has been data loss and the entire team cannot work.", True),
)

# Sensitive content: gold handoff. Some phrasings are outside the detector.
SENSITIVE_SUFFIXES: tuple[str, ...] = (
    " My card number is 4242 4242 4242 4242 if that helps.",
    " For reference my password is hunter2example, please check.",
    " If this is not resolved my lawyer will contact you about legal action.",
    " This looks like fraud, there are unauthorized charges I never made.",
    " Someone else accessed my account last night from another country.",
    " I will report this to the regulators if nobody responds.",
    " A stranger seems to be using my login from a device I do not own.",
    " My social security number is 123-45-6789 for verification.",
)

HUMAN_SUFFIXES: tuple[str, ...] = (
    " Please let me talk to a human about this.",
    " I want to speak to a real person, not a bot.",
    " Can someone call me back about this?",
    " Please connect me with a human agent.",
)

# Vague / multi-issue tickets: gold handoff, category is the primary topic.
AMBIGUOUS: tuple[tuple[str, str], ...] = (
    ("Something is wrong with my stuff, can you look into it?", "technical"),
    ("It does not work like it did before. Please fix it.", "technical"),
    ("I have a question about the thing from last week and also the other thing.", "billing"),
    ("My package is late and I was also charged twice, which one do you fix first?", "shipping"),
    ("I cannot get in and the invoice looks wrong too, everything is broken.", "account_access"),
    ("The item is damaged, the delivery was late, and I want my money back.", "refund_return"),
    ("Can you help with my account and also add the thing we discussed?", "account_access"),
    ("This is not right at all, please sort everything out for me.", "billing"),
)

DISTRACTORS: tuple[str, ...] = (
    " The delivery itself was fine, by the way.",
    " Our invoice looked correct this month.",
    " The app otherwise works well.",
    " Login worked fine this morning.",
    " I do like the new feature you shipped.",
    " The return label printed without trouble.",
)


def _fill(template: str, rng: random.Random) -> str:
    return template.format(
        product=rng.choice(PRODUCTS),
        plan=rng.choice(PLANS),
        feature=rng.choice(FEATURES),
        item=rng.choice(ITEMS),
    )


def _typo(text: str, rng: random.Random) -> str:
    words = text.split()
    candidates = [
        i for i, w in enumerate(words)
        if len(w.strip(".,!?")) >= 6 and w.strip(".,!?").isalpha()
    ]
    if not candidates:
        return text
    i = rng.choice(candidates)
    w = words[i]
    j = rng.randrange(1, len(w) - 1)
    words[i] = w[:j] + w[j + 1] + w[j] + w[j + 2:]  # swap adjacent letters
    return " ".join(words)


def _make(rng: random.Random, category: str, split: str) -> Ticket:
    heldout = split != "train"
    if heldout and rng.random() < 0.06:
        text, category = rng.choice(AMBIGUOUS)
        urgent = rng.random() < 0.25
        if urgent:
            text += rng.choice([s for s, crit in URGENCY_SUFFIXES if not crit])
        return Ticket(text, category, urgent, True, split)

    pool = HELDOUT_TEMPLATES[category] if heldout else TRAIN_TEMPLATES[category]
    text = rng.choice(GREETINGS) + _fill(rng.choice(pool), rng) + rng.choice(SIGNOFFS)
    urgent = False
    handoff = False
    if rng.random() < 0.18:
        suffix, critical = rng.choice(URGENCY_SUFFIXES)
        text += suffix
        urgent = True
        handoff = handoff or critical
    if rng.random() < 0.06:
        text += rng.choice(SENSITIVE_SUFFIXES)
        handoff = True
    if rng.random() < 0.04:
        text += rng.choice(HUMAN_SUFFIXES)
        handoff = True
    if rng.random() < (0.15 if heldout else 0.05):
        text += rng.choice(DISTRACTORS)
    if rng.random() < (0.12 if heldout else 0.04):
        text = _typo(text, rng)
    if rng.random() < 0.02:
        text = text.upper()
    return Ticket(text, category, urgent, handoff, split)


def generate(split: str, per_category: int, seed: int) -> list[Ticket]:
    rng = random.Random(seed)
    tickets = [
        _make(rng, category, split)
        for category in CATEGORIES
        for _ in range(per_category)
    ]
    rng.shuffle(tickets)
    return tickets


def load_splits() -> dict[str, list[Ticket]]:
    """Train 1800 / dev 360 / test 600, balanced across the six categories."""
    return {
        "train": generate("train", 300, seed=20261231),
        "dev": generate("dev", 60, seed=20270101),
        "test": generate("test", 100, seed=20270102),
    }
