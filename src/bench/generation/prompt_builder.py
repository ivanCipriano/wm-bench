"""Building of the chat messages (SPEC §2.1, §7.5; ADR-006).

- A single fixed system prompt (``configs/prompt/system.txt``), **locked**: its SHA-256 must
  match ``prompt.system_prompt_sha256`` (decision of the user).
- User message from ``configs/prompt/user/<dataset>_<language>.j2`` (texts approved by the
  user): the prompt of the dataset is inserted word for word.

Attributes:
    NO_ENTRY_POINT_DATASETS: Datasets of complete programs (stdin/stdout): no entry point in the
        prompt (L2, CodeNet).
"""

from __future__ import annotations

from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined, TemplateNotFound

from bench.config.schema import PromptConfig
from bench.domain.errors import ConfigError
from bench.domain.models import Problem
from bench.store.hashing import sha256_bytes

NO_ENTRY_POINT_DATASETS: frozenset[str] = frozenset({"codenet"})


def load_system_prompt(cfg: PromptConfig) -> str:
    """Reads the system prompt and checks its hash.

    The file ends with a newline, which is not part of the prompt.

    Args:
        cfg: Prompt configuration.

    Returns:
        The system prompt, without the final newlines.

    Raises:
        ConfigError: If the file is missing or its SHA-256 is not the locked one.
    """
    path = cfg.system_prompt_file
    if not path.is_file():
        raise ConfigError(f"system prompt not found: {path}")
    data = path.read_bytes()
    digest = sha256_bytes(data)
    if digest != cfg.system_prompt_sha256:
        raise ConfigError(
            f"system prompt {path} has SHA-256 {digest}, expected the locked "
            f"{cfg.system_prompt_sha256}: the system prompt must not change"
        )
    return data.decode("utf-8").rstrip("\n")


class PromptBuilder:
    """Builds the chat messages ``[system, user]`` of a problem.

    Attributes:
        template_dir: Folder of the user templates.
        system_prompt: Text of the system prompt.
        system_prompt_sha256: Hash of the file of the system prompt (for the manifests).
    """

    def __init__(self, template_dir: Path, system_prompt: str, system_prompt_sha256: str) -> None:
        """Initializes the builder with a strict Jinja environment on the templates.

        Args:
            template_dir: Folder of the user templates.
            system_prompt: Text of the system prompt.
            system_prompt_sha256: Hash of the file of the system prompt (for the manifests).
        """
        self.template_dir = template_dir
        self.system_prompt = system_prompt
        self.system_prompt_sha256 = system_prompt_sha256
        self._env = Environment(
            loader=FileSystemLoader(str(template_dir)),
            undefined=StrictUndefined,
            autoescape=False,
            keep_trailing_newline=False,
        )

    @classmethod
    def from_config(cls, cfg: PromptConfig) -> PromptBuilder:
        """Builds the builder from the configuration, checking the hash of the system prompt.

        Args:
            cfg: Prompt configuration.

        Returns:
            The builder.
        """
        return cls(cfg.template_dir, load_system_prompt(cfg), cfg.system_prompt_sha256)

    @staticmethod
    def template_name(problem: Problem) -> str:
        """Returns the name of the template of a problem: ``<dataset>_<language>.j2``.

        Args:
            problem: Problem.

        Returns:
            The template name.
        """
        return f"{problem.dataset}_{problem.language}.j2"

    def render_user(self, problem: Problem) -> str:
        """Renders the user message of a problem.

        A newline is added to the prompt if missing, so that the code block closes on a line of
        its own; the prompt is otherwise unchanged.

        Args:
            problem: Problem.

        Returns:
            The user message.

        Raises:
            ConfigError: If the template is missing, or if the problem has no ``entry_point``
                (required except for the datasets of ``NO_ENTRY_POINT_DATASETS``).
        """
        if not problem.entry_point and problem.dataset not in NO_ENTRY_POINT_DATASETS:
            raise ConfigError(f"{problem.problem_key}: entry_point is required by the prompt")
        try:
            template = self._env.get_template(self.template_name(problem))
        except TemplateNotFound as exc:
            raise ConfigError(f"no user template {exc.name} in {self.template_dir}") from exc
        prompt = problem.prompt_text
        if not prompt.endswith("\n"):
            prompt += "\n"
        return template.render(prompt=prompt, entry_point=problem.entry_point or "")

    def build(self, problem: Problem, system_prompt: str | None = None) -> list[dict[str, str]]:
        """Builds the chat messages of a problem (SPEC §7.5).

        Args:
            problem: Problem.
            system_prompt: System prompt to use instead of the default one, if any.

        Returns:
            The system message and the user message.
        """
        return [
            {
                "role": "system",
                "content": self.system_prompt if system_prompt is None else system_prompt,
            },
            {"role": "user", "content": self.render_user(problem)},
        ]

    def prompt_hashes(self) -> dict[str, str]:
        """Returns the SHA-256 of the system prompt and of all the user templates.

        Returns:
            The hashes by file name, for the manifests.
        """
        hashes = {"system.txt": self.system_prompt_sha256}
        for path in sorted(self.template_dir.glob("*.j2")):
            hashes[path.name] = sha256_bytes(path.read_bytes())
        return hashes
