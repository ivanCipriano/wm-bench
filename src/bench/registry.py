"""Registries of the extensible components (Registry + Factory, SPEC §6, §7.1).

The registries are filled only when the modules that define the components are imported
(explicit imports, no dynamic discovery from the filesystem; ADR-003).

Attributes:
    T: Type of the registered components.
    STAGES: Registry of the pipeline stages.
    LOADERS: Registry of the dataset loaders.
    METHODS: Registry of the method adapters.
    ATTACKS: Registry of the attacks.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Generic, TypeVar

from bench.domain.errors import ConfigError

if TYPE_CHECKING:
    from bench.attacks.base import Attack
    from bench.data.loaders.base import DatasetLoader
    from bench.methods.base import MethodAdapter
    from bench.pipeline.stage import Stage

T = TypeVar("T")


class Registry(Generic[T]):
    """Registry name → class for one kind of component.

    Attributes:
        kind: Name of the kind of component, used in the error messages.
    """

    def __init__(self, kind: str) -> None:
        """Initializes an empty registry.

        Args:
            kind: Name of the kind of component, used in the error messages.
        """
        self.kind = kind
        self._items: dict[str, type[T]] = {}

    def register(self, name: str) -> Callable[[type[T]], type[T]]:
        """Returns a class decorator that registers the class under the given name.

        Args:
            name: Name of the component.

        Returns:
            The decorator; it returns the class unchanged.
        """

        def decorator(cls: type[T]) -> type[T]:
            """Registers the class.

            Raises:
                ConfigError: If the name is already registered.
            """
            if name in self._items:
                raise ConfigError(f"{self.kind} '{name}' already registered")
            self._items[name] = cls
            return cls

        return decorator

    def get(self, name: str) -> type[T]:
        """Returns the class registered under a name.

        Args:
            name: Name of the component.

        Returns:
            The registered class.

        Raises:
            ConfigError: If the name is unknown; the message lists the available names.
        """
        try:
            return self._items[name]
        except KeyError:
            available = ", ".join(self.names()) or "<none>"
            raise ConfigError(f"unknown {self.kind} '{name}'; available: {available}") from None

    def names(self) -> list[str]:
        """Returns the registered names, in alphabetical order."""
        return sorted(self._items)

    def __contains__(self, name: object) -> bool:
        """Tells whether a name is registered."""
        return name in self._items


STAGES: Registry[Stage] = Registry("stage")
LOADERS: Registry[DatasetLoader] = Registry("loader")
METHODS: Registry[MethodAdapter] = Registry("method")
ATTACKS: Registry[Attack] = Registry("attack")
