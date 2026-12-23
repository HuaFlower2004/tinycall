"""Fifteen things that customers ask a clothes shop for. Several look alike on purpose."""

from datetime import date
from typing import Annotated, Literal

Order = Annotated[str, "an order number such as A-10293"]
Item = Annotated[str, "the product as the customer calls it, without 'the' or 'my'"]


def track_order(order: Order) -> None:
    """Say where a parcel is and when it will arrive."""
    print(f"tracking {order}")


def report_missing_parcel(order: Order) -> None:
    """Report a parcel that is marked as delivered but has not arrived."""
    print(f"searching for {order}")


def change_delivery_day(order: Order, day: date) -> None:
    """Deliver a parcel on another day."""
    print(f"{order} will come on {day:%A, %d %B %Y}")


def change_shipping_address(order: Order, address: str) -> None:
    """Send an order that is on its way to another address."""
    print(f"{order} goes to {address}")


def change_billing_address(address: str) -> None:
    """Change the address that is printed on invoices."""
    print(f"invoices go to {address}")


def cancel_order(order: Order) -> None:
    """Cancel an order that has not arrived yet."""
    print(f"cancelled {order}")


def return_item(
    order: Order,
    item: Item,
    reason: Literal["too_small", "too_big", "damaged", "wrong_item", "changed_mind"] | None = None,
) -> None:
    """Send an item back and get the money back."""
    print(f"return label for {item} from {order}" + (f" ({reason})" if reason else ""))


def exchange_item(
    order: Order, item: Item, size: Literal["XS", "S", "M", "L", "XL", "XXL"]
) -> None:
    """Swap an item for the same one in another size."""
    print(f"new {item} in {size} for {order}")


def refund_status(refund: Annotated[str, "a refund number such as R-5521"]) -> None:
    """Say whether a refund has been paid."""
    print(f"looking up refund {refund}")


def send_invoice(order: Order, email: str | None = None) -> None:
    """Send the invoice of an order again, to the address of the account unless another is given."""
    print(f"invoice of {order} sent to {email or 'the address of the account'}")


def redeem_voucher(code: str) -> None:
    """Redeem a voucher, a discount code or a gift card."""
    print(f"redeemed {code}")


def change_email(new_email: str) -> None:
    """Change the e-mail address of the account."""
    print(f"the account now uses {new_email}")


def reset_password(email: str) -> None:
    """Send a link for a new password."""
    print(f"password link sent to {email}")


def pause_subscription(months: Annotated[int, range(1, 13)]) -> None:
    """Pause the subscription for a number of months."""
    print(f"subscription paused for {months} months")


def cancel_subscription() -> None:
    """End the subscription for good."""
    print("subscription cancelled")
