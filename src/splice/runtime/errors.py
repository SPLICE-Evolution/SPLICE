"""Errors at the model and distillation boundaries."""


class DistillationContractError(ValueError):
    """Model output exhausted the bounded structured-response attempts."""


class DistillationHarnessError(RuntimeError):
    """A distillation harness failed before returning model output."""


class DistillationProviderBlocked(RuntimeError):
    """The provider explicitly stopped a response; never accept its partial data."""


class InferenceTransportError(RuntimeError):
    """A model service could not complete the request."""


class InferenceContextLengthError(InferenceTransportError):
    """The model service rejected a request that exceeds its context window."""


class InferenceResponseError(InferenceTransportError):
    """A received model response could not be decoded; retain usage and raw data."""

    def __init__(self, message, *, response):
        super().__init__(message)
        self.response = response
