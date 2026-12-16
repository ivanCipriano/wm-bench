"""Hierarchy of the exceptions of the orchestrator (SPEC §17)."""

from __future__ import annotations


class BenchError(Exception):
    """Root of all the exceptions of the framework."""


class ConfigError(BenchError):
    """Invalid or inconsistent configuration."""


class MissingInputError(BenchError):
    """An input required by a stage does not exist (or has no complete manifest).

    Attributes:
        missing: Description of the missing artifact (usually its path).
        producer: Name of the stage to run to produce it, if known.
    """

    def __init__(self, missing: str, producer: str | None = None) -> None:
        """Initializes the error; the message suggests the stage to run first, if known.

        Args:
            missing: Description of the missing artifact (usually its path).
            producer: Name of the stage to run to produce it, if known.
        """
        self.missing = missing
        self.producer = producer
        hint = f"; run stage '{producer}' first" if producer else ""
        super().__init__(f"missing input: {missing}{hint}")


class WorkerError(BenchError):
    """The worker process of a method failed in a way that cannot be recovered."""


class SandboxError(BenchError):
    """Error of the Apptainer sandbox (not of the code it runs)."""


class ToolError(BenchError):
    """Error of an external tool used by the attacks."""


class InvariantViolation(BenchError):
    """Violation of an invariant of the protocol (SPEC §3.2): a fatal error."""


class ContractVersionError(BenchError):
    """Version of the contract schema different from the expected one."""


class DataError(BenchError):
    """Input data that do not match the expectations (schema, counts, identifiers)."""
