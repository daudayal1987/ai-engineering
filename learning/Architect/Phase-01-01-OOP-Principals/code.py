"""
================================================================================
SYSTEM DESIGN & OOP CONCEPTS COVERED IN THIS MODULE
================================================================================
1. Design by Contract / Programming to an Interface (DIP - Dependency Inversion):
   - `PaymentProcessor` and `PaymentSelectionPolicy` define strict contracts (ABCs).
   - `PaymentOrchestrator` and `PaymentSelector` depend on abstractions, never
     concrete gateway SDKs (Razorpay, PayPal).

2. Strategy Pattern:
   - Encapsulates interchangeable payment providers (`RazorpayPaymentProcessor`,
     `PayPalPaymentProcessor`) and interchangeable routing algorithms
     (`LowestFeePolicy`, `RegionalPreferencePolicy`) behind common interfaces.

3. Decorator / Wrapper Pattern (Policy Composition):
   - `RegionalPreferencePolicy` wraps a `fallback_policy` (`LowestFeePolicy`),
     allowing rules to be chained or layered without modifying existing classes.

4. Single Responsibility Principle (SRP):
   - `PaymentOrchestrator`: Validates request and coordinates execution flow.
   - `PaymentSelector`: Enforces hard eligibility filters and customer overrides.
   - `PaymentSelectionPolicy`: Ranks/chooses among already-eligible providers.
   - `PaymentProcessor`: Handles gateway-specific API calls and fee calculations.

5. Open/Closed Principle (OCP):
   - New payment gateways (e.g., Stripe, Adyen) or new routing policies can be
     added as new classes without modifying `PaymentOrchestrator` or `PaymentSelector`.

6. Separation of Concerns (Intent vs. Routing Policy):
   - Segregates customer payment method (`PaymentMethod.UPI/CARD`) from explicit
     provider overrides (`explicit_provider="paypal"`), preventing user overrides
     from polluting business routing rules.

7. Interface Segregation Principle (ISP) [From Initial Design]:
   - Splitting optional capabilities (`Authorizable`, `Capturable`, `Refundable`,
     `PartialRefundable`) so providers only implement features they actually support.
================================================================================
"""


from dataclasses import dataclass
from decimal import Decimal
from enum import Enum
from abc import ABC, abstractmethod
import uuid
from typing import Optional, List, Dict
from razorpay import RazorpayClient
from paypalrestsdk import Payment as PayPalPayment


class PaymentStatus(Enum):
    SUCCESS = "success"
    FAILURE = "failure"
    PENDING = "pending"

class PaymentMethod(Enum):
    UPI = "upi"
    CARD = "card"
    NETBANKING = "netbanking"
    WALLET = "wallet"

@dataclass
class PaymentRequest:
    amount: Decimal
    currency: str
    region: str
    payment_method: PaymentMethod          # What the customer wants to pay WITH (e.g., UPI, CARD)
    transaction_id: str
    explicit_provider: Optional[str] = None  # Populated ONLY if customer clicked a specific gateway button (e.g., "paypal")

@dataclass
class PaymentResponse:
    status: PaymentStatus
    message: str
    payment_id: str
    provider_reference: str
    amount: Decimal
    currency: str


# --- 1. Provider Contract & Implementations ---
class PaymentProcessor(ABC):
    @property
    @abstractmethod
    def provider_id(self) -> str:
        pass

    @abstractmethod
    def process_payment(self, payment_request: PaymentRequest) -> PaymentResponse:
        pass

    @abstractmethod
    def supported_currencies(self) -> List[str]:
        pass

    @abstractmethod
    def supported_payment_methods(self) -> List[PaymentMethod]:
        pass

    @abstractmethod
    def supported_regions(self) -> List[str]:
        pass

    @abstractmethod
    def transaction_fee(self, amount: Decimal) -> Decimal:
        pass

    @abstractmethod
    def is_available(self) -> bool:
        pass

class Authorizable(ABC):
    @abstractmethod
    def authorization(self, payment_request: PaymentRequest) -> bool:
        pass

class Capturable(ABC):
    @abstractmethod
    def capture(self, payment_request: PaymentRequest) -> bool:
        pass

class Refundable(ABC):
    @abstractmethod
    def refund(self, payment_request: PaymentRequest) -> bool:
        pass

class PartialRefundable(ABC):
    @abstractmethod
    def partial_refund(self, payment_request: PaymentRequest) -> bool:
        pass


class RazorpayPaymentProcessor(PaymentProcessor, Authorizable, Capturable, Refundable, PartialRefundable):
    def __init__(self, razorpay_api_key, razorpay_api_secret, razorpay_client: RazorpayClient):
        super().__init__()
        self.razorpay_api_key = razorpay_api_key
        self.razorpay_api_secret = razorpay_api_secret
        self.razorpay_client = razorpay_client

    @property
    def provider_id(self) -> str:
        return "razorpay"

    def process_payment(self, payment_request: PaymentRequest) -> PaymentResponse:
        print(f"Processing Razorpay payment of ${payment_request.amount:.2f}")
        return PaymentResponse(
            status=PaymentStatus.SUCCESS, 
            message="Razorpay payment processed successfully.", 
            payment_id=payment_request.transaction_id,
            provider_reference="razorpay_txn_" + payment_request.transaction_id,
            amount=payment_request.amount,
            currency=payment_request.currency
        )

    def supported_currencies(self) -> list:
        return ["INR", "USD", "EUR"]

    def supported_payment_methods(self) -> List[PaymentMethod]:
        return [PaymentMethod.UPI, PaymentMethod.CARD, PaymentMethod.NETBANKING]

    def supported_regions(self) -> List[str]:
        return ["IN", "US", "EU"]

    def transaction_fee(self, amount: Decimal) -> Decimal:
        return amount * Decimal("0.02")  # 2% transaction fee

    def is_available(self) -> bool:
        return True

    def authorization(self, payment_request: PaymentRequest) -> bool:
        print(f"Authorizing Razorpay payment of ${payment_request.amount:.2f}")
        return True

    def capture(self, payment_request: PaymentRequest) -> bool:
        print(f"Capturing Razorpay payment of ${payment_request.amount:.2f}")
        return True

    def refund(self, payment_request: PaymentRequest) -> bool:
        print(f"Refunding Razorpay payment of ${payment_request.amount:.2f}")
        return True

    def partial_refund(self, payment_request: PaymentRequest) -> bool:
        print(f"Partially refunding Razorpay payment of ${payment_request.amount:.2f}")
        return True


class PayPalPaymentProcessor(PaymentProcessor, Authorizable, Capturable, Refundable):
    def __init__(self, paypal_client_id, paypal_client_secret, paypal_client: PayPalPayment):
        super().__init__()
        self.paypal_client_id = paypal_client_id
        self.paypal_client_secret = paypal_client_secret
        self.paypal_client = paypal_client

    @property
    def provider_id(self) -> str:
        return "paypal"
    
    def process_payment(self, payment_request: PaymentRequest) -> PaymentResponse:
        print(f"Processing PayPal payment of ${payment_request.amount:.2f}")
        return PaymentResponse(
            status=PaymentStatus.SUCCESS,
            message="PayPal payment processed successfully.",
            payment_id=payment_request.transaction_id,
            provider_reference="paypal_txn_" + payment_request.transaction_id,
            amount=payment_request.amount,
            currency=payment_request.currency
        )

    def supported_currencies(self) -> list:
        return ["USD", "EUR", "GBP"]

    def supported_payment_methods(self) -> List[PaymentMethod]:
        return [PaymentMethod.CARD, PaymentMethod.WALLET]

    def supported_regions(self) -> List[str]:
        return ["IN", "US", "EU", "UK"]

    def transaction_fee(self, amount: Decimal) -> Decimal:
        return amount * Decimal("0.03")  # 3% transaction fee

    def is_available(self) -> bool:
        return True

    def authorization(self, payment_request: PaymentRequest) -> bool:
        print(f"Authorizing PayPal payment of ${payment_request.amount:.2f}")
        return True

    def capture(self, payment_request: PaymentRequest) -> bool:
        print(f"Capturing PayPal payment of ${payment_request.amount:.2f}")
        return True

    def refund(self, payment_request: PaymentRequest) -> bool:      
        print(f"Refunding PayPal payment of ${payment_request.amount:.2f}")
        return True

# --- 2. Selection Policies (Strategy Pattern) ---
class PaymentSelectionPolicy(ABC):
    @abstractmethod
    def select_processor(self, providers: List[PaymentProcessor], payment_request: PaymentRequest) -> PaymentProcessor:
        pass

class LowestFeeSelectionPolicy(PaymentSelectionPolicy): 
    def select_processor(self, providers: List[PaymentProcessor], payment_request: PaymentRequest) -> PaymentProcessor:
        if not providers:
            raise ValueError("No eligible payment providers available for policy evaluation.")
        return min(providers, key=lambda p: p.transaction_fee(payment_request.amount))

class RegionBasedSelectionPolicy(PaymentSelectionPolicy):
    """Example business rule: Prefer domestic gateways for INR in India, fallback to lowest fee."""
    def __init__(self, preferred_ids: List[str], fallback_policy: PaymentSelectionPolicy):
        self.preferred_ids = preferred_ids
        self.fallback_policy = fallback_policy

    def select_processor(self, providers: List[PaymentProcessor], payment_request: PaymentRequest) -> PaymentProcessor:
        if payment_request.region == "IN" and payment_request.currency == "INR":
            preferred = [p for p in providers if p.provider_id in self.preferred_ids]
            if preferred:
                return self.fallback_policy.select_processor(preferred, payment_request)
        return self.fallback_policy.select_processor(providers, payment_request)


# --- 3. Selector (Segregates Customer Choice vs. Policy Rules) ---
class PaymentSelector:
    def __init__(self, payment_processors: Dict[str, PaymentProcessor], policy: PaymentSelectionPolicy):
        self.payment_processors = payment_processors
        self.policy = policy

    def _is_eligible(self, processor: PaymentProcessor, request: PaymentRequest) -> bool:
        return (
            processor.is_available()
            and request.currency in processor.supported_currencies()
            and request.payment_method in processor.supported_payment_methods()
            and request.region in processor.supported_regions()
        )
    
    def select_processor(self, request: PaymentRequest) -> PaymentProcessor:
        # CASE 1: Customer explicitly selected a specific provider (e.g., clicked "Pay with PayPal")
        if request.explicit_provider:
            processor = self.payment_processors.get(request.explicit_provider)
            if not processor:
                raise ValueError(f"Requested provider '{request.explicit_provider}' does not exist.")
            if not self._is_eligible(processor, request):
                raise ValueError(f"Requested provider '{request.explicit_provider}' cannot process this payment.")
            return processor

        # CASE 2: Customer only selected a payment method (e.g., CARD / UPI) -> Run Policy Engine
        eligible_providers = [
            p for p in self.payment_processors.values()
            if self._is_eligible(p, request)
        ]

        if not eligible_providers:
            raise ValueError(
                f"No available provider supports {request.payment_method.value} in {request.currency}/{request.region}."
            )

        return self.policy.select_processor(eligible_providers, request)


# --- 4. Orchestrator (Clean & Agnostic) ---
class PaymentOrchestrator:
    def __init__(self, payment_selector: PaymentSelector):
        self.payment_selector = payment_selector

    def validate(self, amount: Decimal):
        if amount <= 0:
            raise ValueError("Amount must be greater than zero.")

    def process_payment(
        self,
        amount: Decimal,
        currency: str,
        region: str,
        payment_method: PaymentMethod,
        explicit_provider: Optional[str] = None,
    ) -> Optional[PaymentResponse]:
        try:
            self.validate(amount)
            request = PaymentRequest(
                amount=amount,
                currency=currency,
                region=region,
                payment_method=payment_method,
                transaction_id=uuid.uuid4().hex,
                explicit_provider=explicit_provider,
            )
            processor: PaymentProcessor = self.payment_selector.select_processor(request)
            return processor.process_payment(request)
        except ValueError as e:
            print(f"Payment failed: {e}")
            return None


# --- Wiring & Usage ---

processors = {
    "razorpay": RazorpayPaymentProcessor("your_razorpay_api_key", "your_razorpay_api_secret", RazorpayClient("your_razorpay_api_key", "your_razorpay_api_secret")),
    "paypal": PayPalPaymentProcessor("your_paypal_client_id", "your_paypal_client_secret", PayPalPayment("your_paypal_client_id", "your_paypal_client_secret"))
}

policy = RegionBasedSelectionPolicy(
    preferred_ids=["razorpay"],
    fallback_policy=LowestFeeSelectionPolicy()
)

selector = PaymentSelector(processors, policy)
orchestrator = PaymentOrchestrator(selector)

# Scenario A: Customer pays ₹50,000 via CARD -> Policy picks Razorpay (lower fee & regional preference)
orchestrator.process_payment(Decimal("50000"), "INR", "IN", PaymentMethod.CARD)

# Scenario B: Customer explicitly clicks "Pay with PayPal" -> Bypasses policy and uses PayPal
orchestrator.process_payment(Decimal("50000"), "INR", "IN", PaymentMethod.CARD, explicit_provider="paypal")
