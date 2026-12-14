"""Synthetic support requests. No private users, tickets or logs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

# Each line is a distinct intent. Whole intents stay in one split, including
# four surface variants. Synthetic category is for auditing the teacher only.
TRAIN = [
    """the invoice total is off
my card was charged twice
can you send a VAT receipt
I cannot pay with a gift card
my discount code changes the wrong amount
why was the tax so high
the transfer is still marked pending
my statement lists an extra fee
the coupon was not deducted
I need an itemized bill
please update the billing address
I want to pay in installments
the charge is in a different currency
I need a payment confirmation
can I split the cost between two cards
the sale price vanished at checkout
a prepaid card was declined
the final amount includes a surprise fee
I need to change the name on my receipt
why did the price change in my basket
the invoice does not list my company
will you accept a bank transfer
how do I use store credit at checkout
I need a paper copy of the bill
the discount applied only once
a deposit was taken without the balance
how do I add a purchase order number
the payment link expired
I need the applicable tax rate
when does the next installment go out
I have an unrecognized debit on my statement
my loyalty points did not reduce the price""",
    """my parcel is a week late
the tracking page shows no updates
can you change the destination address
the courier missed our house
my box was delivered to a neighbor
I need a faster delivery option
my package is still at the warehouse
the tracking number is missing
the parcel locker is empty
the carrier says delivery was attempted
can the driver come tomorrow
the shipment went to another city
one box in my order has not arrived
can you deliver on a Sunday
where is the rest of my shipment
I need to add a building number for the driver
the estimated arrival date has passed
will a courier call me on arrival
how do I collect a parcel at the depot
the delivery window is too early
I need to hold my package during a trip
can the carrier leave it by the side door
where is my tracking link
the delivery photo is not my house
my parcel has been circling the same hub
do you ship to an island
the driver needs directions to our office
a signature was required while I was away
please reschedule the drop off
the box never made it past customs
can I choose a pickup location
the tracking status says lost""",
    """the speaker will not turn on
how do I pair this headset
the screen stays black
the printer keeps jamming
the lamp flickers during use
the charger gets disconnected
the camera refuses to focus
how do I update the watch firmware
the display is upside down
my laptop keeps freezing
the new keyboard skips letters
my fan makes a clicking noise
the app cannot find the device
how do I calibrate the sensor
the microphone is too quiet
my monitor has a blue tint
why does the tablet keep restarting
the sound cuts out every minute
the controller is not responding
how do I assemble this desk
the clock shows the wrong time
the manual does not explain setup
what does the blinking red light mean
my mouse cursor jumps around
the remote stopped working
the battery drains in an hour
how do I connect the docking station
the left earbud is silent
I need help installing the software
the video feed is choppy
the buttons seem to be stuck
the touch panel does not register taps""",
    """how do I return this shirt
I want to exchange these shoes for a larger pair
I need a prepaid return label
can I send back an unopened product
what is your refund deadline
can I swap this for another color
I changed my mind and want to return it
is the packaging required for an exchange
my refund has not arrived
can I return a gift without the receipt
the return portal will not accept the item
please extend the return window
I need the return mailing address
can I get a refund instead of store credit
where do I take a product back
do you exchange clearance items
I need to start a replacement request
how do I get my money back
can I swap one part of a set
does a return need its original tags
I want to return one of two identical items
please cancel my exchange request
what is the status of my return
I want to trade this in for a different size
how long does a refund take
do you accept opened returns
can I return a web order at a store
is there a restocking fee when I send it back
how can I exchange a gift
the return authorization has expired
I need to send a product back for a refund
will you replace an unwanted gift""",
]
REFERENCE = [
    """my voucher had no effect on the total
can you reissue a business invoice
a second debit appeared for a single purchase
is there a surcharge for paying by card
my receipt shows the wrong net amount
where is the payment due date
what currency will you bill me in
how do I redeem my credit at the till""",
    """my order is stuck in transit
the van came before the scheduled hour
can the parcel wait at a local shop
I want to trace a missing box
how long is standard shipping
the carrier went to my old address
please put the package on the porch
will you deliver this overseas""",
    """the device will not boot
how do I sync the wristband
the audio is distorted
why does this laptop overheat
the image on the projector is blurry
I need the setup guide for this router
my tablet is not charging
the power switch no longer moves""",
    """how can I trade this jacket for a bigger one
please approve my return
where is the reimbursement for my returned order
which items are nonreturnable
can I send these curtains back
I need a copy of the exchange policy
can I get a refund for a gift
the replacement size is also wrong""",
]
TEST = [
    """the checkout subtotal ignores a promotion
can you divide this invoice across two departments
the amount withdrawn exceeds the advertised figure
I paid once but see two transactions
the receipt needs my tax identification number
which methods of payment are supported
the card authorization never completed
can you apply a nonprofit tax exemption
a service charge is missing from my quote
where can I download proof of purchase
why am I paying full price during the sale
I would like an explanation of this bill""",
    """the consignment was marked received but nothing is here
could you reroute my order to work
how can I follow my order on its journey
the delivery truck drove straight past us
my goods have been in transit for a month
please delay dispatch until next week
which company is transporting the order
the shipment is waiting at the border
can the messenger come after six
my mailbox contained a missed delivery slip
I have no estimated date of arrival
will all the cartons come together""",
    """the motor hums but the blades are still
which cable connects this display to a laptop
the camera lens refuses to zoom
how do I start using the smart plug
my monitor goes dark after ten seconds
the headphones have a constant buzz
the setup wizard keeps closing
the indicator stays orange while charging
the thermostat readings look inaccurate
my scanner produces blank pages
the joystick drifts to the right
the projector shuts down by itself""",
    """can I give the item back after thirty days
I ordered the wrong style and want a swap
does the shop allow returns without a box
when will you reimburse my returned purchase
do I have to pay to mail unwanted goods back
how do I get a different size instead
may I exchange a present without proof of purchase
I need another copy of the slip to send it back
the returns counter refused my unopened order
will I get cash or credit after a return
can I bring this back for a full refund
is it possible to exchange a personalized item""",
]
MIXED = [
    """the camera will not start and I would like to send it back
the courier lost the parcel and I want my money back
I am still paying for an item I already returned
the receipt is missing from the delivery
the speaker broke during transit
my replacement is late and the old one will not power up
how much will I pay to have a bigger size shipped
why did the driver ask for a second payment
my screen is faulty and the invoice is wrong
I cannot find the tracking number for the return
the new size was charged at a higher price
the product arrived late and does not work
I ordered a gift and need help with it
my order has a problem
could someone look into this for me
I received the wrong item and my coupon has expired"""
]
FORMATS = {
    "train": [
        "{}.",
        "Hello, {}. Can you help?",
        "Order question: {}.",
        "Please advise, {}. Thanks.",
    ],
    "reference": [
        "Support needed: {}.",
        "Hi team, {}. What should I do?",
        "Could you look into this? {}.",
        "One thing: {}. Thank you.",
    ],
    "test": [
        "I need some advice. {}.",
        "I am writing because {}.",
        "For my recent purchase, {}. Any ideas?",
        "Quick question for the shop: {}.",
    ],
    "mixed": [
        "{}!",
        "Help please. {}.",
        "My concern is that {}.",
        "Regarding my order: {}. What now?",
    ],
}


def messages():
    rows = []
    for split, blocks in [
        ("train", TRAIN),
        ("reference", REFERENCE),
        ("test", TEST),
        ("mixed", MIXED),
    ]:
        for label, block in enumerate(blocks):
            for idx, stem in enumerate(block.splitlines()):
                group = f"{split}-{label}-{idx:02d}"
                for form, fmt in enumerate(FORMATS[split]):
                    text = fmt.format(stem)
                    rows.append(
                        dict(
                            text=text,
                            split=split,
                            intent=group,
                            variant=form,
                            audit=None if split == "mixed" else "ABCD"[label],
                            rid=hashlib.sha256(text.encode("utf-8")).hexdigest()[:24],
                        )
                    )
    assert len(rows) == len({r["rid"] for r in rows}) == 896
    return rows


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "data/messages.jsonl"
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in messages()))
    print(len(messages()), "examples", path)
