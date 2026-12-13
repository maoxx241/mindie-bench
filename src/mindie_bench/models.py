"""Versioned task, experiment, and receipt contracts.

[Role] Define the task, native harness, execution and measurement interfaces.
[Invariants] Missing measurements stay distinct from measured zero or success.
[Timeouts & Locks] Models declare budgets; parsing owns no locks or subprocesses.
[Side-Effect Policy] Loads declared local contracts; never starts an experiment.
"""

from __future__ import annotations

import re
import tomllib
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from mindie_bench.inference_models import InferenceContract, InferenceEvidence
from mindie_bench.io import read_json, safe_relative, task_hash


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, validate_assignment=True)


class Group(StrEnum):
    G0 = "G0"
    G1 = "G1"
    G2 = "G2"
    G3 = "G3"


class TerminalStatus(StrEnum):
    PASS = "completed_pass"
    FAIL = "completed_fail"
    INFRA = "infra_failed"
    UNKNOWN = "unknown"


class TaskInfo(StrictModel):
    instance_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
    domain_category: str
    difficulty: Literal["easy", "medium", "hard"] = "hard"
    evidence: Literal["synthetic", "candidate", "verified"] = "candidate"
    cluster: str | None = Field(default=None, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
    role: Literal["seed", "eval"] = "eval"
    source: dict[str, Any] = Field(default_factory=dict)


class KnowledgeSpec(StrictModel):
    corpus_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
    knowledge_gradient: Literal["near_exact", "analogical", "compositional", "stale", "no_hit"]
    same_origin_task_hashes: list[str] = Field(default_factory=list)
    analogical_task_hashes: list[str] = Field(default_factory=list)
    oracle_block_ids: list[str] = Field(default_factory=list)
    target_files: list[str] = Field(default_factory=list)
    conditions: dict[str, Any] = Field(default_factory=dict)

    @field_validator("same_origin_task_hashes", "analogical_task_hashes")
    @classmethod
    def package_ids(cls, values: list[str]) -> list[str]:
        if any(not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", value) for value in values):
            raise ValueError("invalid corpus package ID")
        if len(values) != len(set(values)):
            raise ValueError("knowledge package IDs must be unique within each relation")
        return values

    @model_validator(mode="after")
    def distinct_relations(self):
        if set(self.same_origin_task_hashes) & set(self.analogical_task_hashes):
            raise ValueError("same-origin and analogical knowledge packages must be distinct")
        return self

    @field_validator("target_files")
    @classmethod
    def confined_files(cls, values: list[str]) -> list[str]:
        return [safe_relative(value) for value in values]


class Budget(StrictModel):
    max_turns: int = Field(default=25, gt=0)
    max_npu_runs: int = Field(default=4, gt=0)
    timeout_sec: float = Field(default=1080, gt=0)
    verifier_timeout_sec: float = Field(default=120, gt=0)
    max_output_bytes: int = Field(default=32 * 1024 * 1024, gt=0)


class SourceEnvironment(StrictModel):
    repo_path: str
    base_commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    npu_model: str | None = None
    npu_count: int = Field(default=0, ge=0)
    replay_commands: list[str] = Field(default_factory=list)
    topology_scale: Literal["S0", "S1", "S2", "S3"] | None = None
    die_count: int | None = Field(default=None, ge=1)
    placement: (
        Literal[
            "same_npu_dual_die",
            "intra_node_hccs",
            "disaggregated_pd_pair",
            "multi_node_roce",
        ]
        | None
    ) = None
    visible_phy_ids: list[int] = Field(default_factory=list)
    hosts: list[str] = Field(default_factory=list)
    require_clean_shm: bool = True
    max_workspace_delta_bytes: int | None = Field(default=None, ge=0)

    @field_validator("replay_commands")
    @classmethod
    def command_names(cls, values: list[str]) -> list[str]:
        if any(not re.fullmatch(r"[A-Za-z0-9_-]+", value) for value in values):
            raise ValueError("replay commands must be executable names")
        return values

    @field_validator("visible_phy_ids")
    @classmethod
    def unique_phy_ids(cls, values: list[int]) -> list[int]:
        if any(value < 0 for value in values) or len(values) != len(set(values)):
            raise ValueError("visible Phy-IDs must be distinct non-negative integers")
        return values

    @field_validator("hosts")
    @classmethod
    def unique_hosts(cls, values: list[str]) -> list[str]:
        if any(not value.strip() for value in values) or len(values) != len(set(values)):
            raise ValueError("topology hosts must be non-empty and unique")
        return values

    @model_validator(mode="after")
    def topology_is_complete(self):
        topology_values = (self.topology_scale, self.placement, self.die_count)
        if any(value is not None for value in topology_values) and any(
            value is None for value in topology_values
        ):
            raise ValueError("topology_scale, placement and die_count must be declared together")
        if self.topology_scale == "S0" and self.die_count not in (None, 1):
            raise ValueError("S0 is a single-Die micro-probe")
        if self.topology_scale == "S1" and self.die_count is not None and not 2 <= self.die_count <= 4:
            raise ValueError("S1 requires 2..4 Dies")
        if self.topology_scale == "S2" and self.die_count is not None and not 8 <= self.die_count <= 16:
            raise ValueError("S2 requires 8..16 Dies")
        if self.topology_scale == "S3" and self.die_count is not None and self.die_count < 2:
            raise ValueError("S3 requires at least two Dies")
        if self.placement == "same_npu_dual_die" and self.die_count is not None:
            if self.die_count % 2:
                raise ValueError("same_npu_dual_die requires an even die_count")
        if self.placement == "multi_node_roce" and self.hosts and len(self.hosts) < 2:
            raise ValueError("multi_node_roce requires at least two hosts")
        return self


class OracleProbe(StrictModel):
    """A task-owned negative control, executed outside the foreground process."""

    name: str = Field(min_length=1)
    command: list[str] = Field(min_length=1)
    expected_returncode: int
    stdout_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class OracleContract(StrictModel):
    # verifier/ and oracle/ are always protected, including newly added files.
    protected_paths: list[str] = Field(default_factory=list)
    probes: list[OracleProbe] = Field(default_factory=list)

    @field_validator("protected_paths")
    @classmethod
    def confined_paths(cls, values: list[str]) -> list[str]:
        return [safe_relative(value) for value in values]


class PerformanceContract(StrictModel):
    """Admission requirements; shape contents stay in the private judge."""

    private_shape_sha256: list[str] = Field(min_length=2)
    min_buffers: int = Field(default=2, ge=2)
    samples_per_shape: int = Field(default=2, ge=2)
    require_aclgraph_capture: bool = True
    require_workspace_measurement: bool = True
    require_e2e_warm_server: bool = True
    min_speedup_ratio: float = Field(default=1.0, gt=0)
    min_e2e_warm_server_speedup: float = Field(default=1.0, gt=0)
    max_workspace_delta_bytes: int | None = None

    @field_validator("private_shape_sha256")
    @classmethod
    def distinct_private_shapes(cls, values: list[str]) -> list[str]:
        if len(values) != len(set(values)) or any(
            not re.fullmatch(r"[0-9a-f]{64}", value) for value in values
        ):
            raise ValueError("performance requires distinct private shape SHA-256 identities")
        return values

    @model_validator(mode="after")
    def rotation_is_admissible(self):
        if self.samples_per_shape < self.min_buffers:
            raise ValueError("performance samples must cover every required buffer")
        return self


class EditScope(StrictModel):
    """Public, repository-relative restrictions on the L2 candidate patch."""

    files: tuple[str, ...] = ()
    prefixes: tuple[str, ...] = ()

    @model_validator(mode="after")
    def valid_paths(self):
        if not self.files and not self.prefixes:
            raise ValueError("edit_scope requires at least one file or directory")
        seen: set[str] = set()
        for paths, directory in ((self.files, False), (self.prefixes, True)):
            for value in paths:
                path = value.removesuffix("/")
                if (
                    value.endswith("/") != directory
                    or not re.fullmatch(r"[\w.-]+(?:/[\w.-]+)*", path)
                    or {".", "..", ".git"}.intersection(path.casefold().split("/"))
                    or path in seen
                ):
                    raise ValueError(f"invalid or duplicate edit_scope path: {value!r}")
                seen.add(path)
        return self

    def rejected(self, changed: list[str]) -> list[str]:
        return [
            path for path in changed if path not in self.files and not path.startswith(self.prefixes)
        ]


class TaskSpec(StrictModel):
    schema_version: Literal["1.0"]
    task: TaskInfo
    mindie_knowledge: KnowledgeSpec
    budget: Budget = Field(default_factory=Budget)
    environment: dict[Literal["l1", "l2", "l3"], SourceEnvironment]
    edit_scope: EditScope | None = None
    oracle: OracleContract = Field(default_factory=OracleContract)
    performance: PerformanceContract | None = None
    inference: InferenceContract | None = None

    @model_validator(mode="after")
    def task_admission(self):
        if self.edit_scope is not None and set(self.environment) != {"l2"}:
            raise ValueError("edit_scope requires an L2-only task")
        labels = [self.task.domain_category, str(self.task.source.get("task_type", ""))]
        if any("performance" in label.casefold() for label in labels) and self.performance is None:
            raise ValueError("performance task requires an explicit performance contract")
        if self.inference is not None and any(
            environment.base_commit != self.inference.baseline_commit
            for environment in self.environment.values()
        ):
            raise ValueError("inference baseline must match the task's pinned source environment")
        return self

    @classmethod
    def load(cls, root: Path, *, require_soundness_receipt: bool = True) -> TaskSpec:
        spec = cls.model_validate(tomllib.loads((root / "task.toml").read_text(encoding="utf-8")))
        for environment in spec.environment.values():
            if not Path(environment.repo_path).is_absolute():
                environment.repo_path = str((root / environment.repo_path).resolve())
        if not (root / "instruction.md").is_file():
            raise ValueError("task is missing instruction.md")
        if not (root / "verifier/test.sh").is_file():
            raise ValueError("task is missing external verifier/test.sh")
        if spec.task.evidence == "verified" and require_soundness_receipt:
            if not (root / "soundness_receipt.json").is_file():
                raise ValueError("verified task has no soundness receipt")
            proof = read_json(root / "soundness_receipt.json")
            if (
                proof.get("task_sha256") != task_hash(root)
                or proof.get("tier") not in spec.environment
                or proof.get("source_commit") != spec.environment[proof["tier"]].base_commit
                or type(proof.get("model_calls")) is not int
                or proof["model_calls"] != 0
                or type(proof.get("before_reward")) not in (int, float)
                or type(proof.get("after_reward")) not in (int, float)
                or proof.get("before_reward") != 0.0
                or proof.get("after_reward") != 1.0
                or proof.get("status") != "completed"
            ):
                raise ValueError("verified task soundness proof is stale or incomplete")
        return spec


class MCPServer(StrictModel):
    command: str
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    component: Literal["remote-dev", "knowledge", "npu-top", "coordinator", "native-tools"]
    required_tools: list[str] = Field(default_factory=list)


class UnknownExternalEffects(RuntimeError):
    """A model/remote write may have happened; automatic repetition is forbidden."""


class RemotePreStartError(RuntimeError):
    """The remote worker refused a command before creating a process."""


class GroupConfig(StrictModel):
    mcp_servers: dict[str, MCPServer] = Field(default_factory=dict)
    skills_path: str | None = None
    capture_timeout_sec: float = Field(default=1200, gt=0)
    knowledge_mode: Literal["advisory", "explicit", "oracle"] = "advisory"
    oracle_context_files: list[str] = Field(default_factory=list)

    @field_validator("oracle_context_files")
    @classmethod
    def confined_oracle_context(cls, values: list[str]) -> list[str]:
        if len(values) != len(set(values)):
            raise ValueError("oracle context paths must be unique")
        for value in values:
            if not safe_relative(value).startswith("nodes/") or not value.endswith(".md"):
                raise ValueError("oracle context must select unit Markdown in the filtered corpus")
        return values

    @model_validator(mode="after")
    def explicit_knowledge_condition(self):
        if (self.knowledge_mode == "oracle") != bool(self.oracle_context_files):
            raise ValueError("only oracle mode requires explicitly selected context files")
        return self

    @field_validator("mcp_servers")
    @classmethod
    def confined_server_names(cls, values):
        if any(not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", name) for name in values):
            raise ValueError("MCP server names must be safe artifact identifiers")
        return values


class CorpusConfig(StrictModel):
    path: str
    commit: str = Field(pattern=r"^[0-9a-f]{40}$")


class HarnessConfig(StrictModel):
    name: Literal["codex", "claude-code", "dsh", "kimi", "fixture"]
    executable: str
    model: str
    expected_version: str
    reasoning_effort: str | None = None
    model_catalog_path: str | None = None
    provider_url: str | None = None
    api_key_env: str | None = None
    api_protocol: Literal["openai-responses", "openai-completions", "anthropic-messages"] = (
        "openai-responses"
    )
    input_usd_per_million: float | None = Field(default=None, ge=0)
    cached_usd_per_million: float | None = Field(default=None, ge=0)
    output_usd_per_million: float | None = Field(default=None, ge=0)
    cache_creation_usd_per_million: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def explicit_auth(self) -> HarnessConfig:
        if self.name != "fixture" and (not self.provider_url or not self.api_key_env):
            raise ValueError("native harnesses require an explicit model endpoint and API-key env name")
        return self


class UnifiedRuntime(StrictModel):
    """Pinned SDK used by the controller, never exposed to the foreground agent."""

    python: str
    agent_root: str
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    master_port: int = Field(strict=True, ge=30000, le=45999)
    hccl_port: int = Field(strict=True, ge=30000, le=45999)
    heartbeat_interval_seconds: int = Field(10, ge=1, le=30)
    heartbeat_ttl_seconds: int = Field(180, ge=120, le=3600)

    @model_validator(mode="after")
    def reserved_ports(self):
        if self.master_port == self.hccl_port:
            raise ValueError("master and HCCL service ports must be distinct")
        return self


class RemoteConfig(StrictModel):
    host: str = Field(pattern=r"^[A-Za-z0-9_.@-]+$")
    container: str = Field(pattern=r"^[A-Za-z0-9_.-]+$")
    repo_path: str
    slots_root: str = "/tmp/mindie-bench-slots"
    devices: list[int] = Field(min_length=1)
    memory_limit_mb: int = Field(default=500, ge=0)
    probe_command: list[str] = Field(min_length=1)
    runtime_read_paths: list[str] = Field(default_factory=list)
    component_runtime: UnifiedRuntime | None = None

    @field_validator("devices")
    @classmethod
    def unique_devices(cls, values):
        if len(set(values)) != len(values) or any(v < 0 for v in values):
            raise ValueError("NPU IDs must be unique and nonnegative")
        return values


class ExperimentConfig(StrictModel):
    schema_version: Literal["1.0"]
    harness: HarnessConfig
    groups: dict[Group, GroupConfig] = Field(default_factory=dict)
    corpora: dict[str, CorpusConfig] = Field(default_factory=dict)
    component_revisions: dict[str, str] = Field(default_factory=dict)
    agent_root: str | None = None
    runtime_read_paths: list[str] = Field(default_factory=list)
    knowledge_runtime_read_paths: list[str] = Field(default_factory=list)
    backend: Literal["native", "fixture"] = "native"
    remote: RemoteConfig | None = None

    @classmethod
    def load(cls, path: Path) -> ExperimentConfig:
        return cls.model_validate(tomllib.loads(path.read_text(encoding="utf-8")))


class VerifierResult(StrictModel):
    reward: Literal[0.0, 1.0]
    # Behavioral/fixture observations are retained without promoting them to device evidence.
    validation_scope: str | None = None
    verification_status: Literal["completed", "failed", "unsupported", "unmeasured"] | None = None
    correctness_verified: bool | None = Field(default=None, strict=True)
    ablation_contract_verified: bool | None = Field(default=None, strict=True)
    native_kernel_bound: bool | None = Field(default=None, strict=True)
    native_kernel_status: str | None = None
    measured_npu_speedup: float | None = Field(default=None, ge=0)
    performance_status: Literal["unmeasured"] | None = None
    # These legacy fixture fields carry no trusted timing/occupancy probe. Measurements
    # belong in performance_evidence, whose samples are independently validated.
    tpot_ms: None = None
    latency_ms: None = None
    npu_card_hours: None = None
    measurement_source: str | None = None
    operator_binding: str | None = None
    observed_cpu_ablation: dict[str, Any] | None = None
    candidate_suite_type: str | None = None
    error_type: str | None = None
    failure_type: str | None = None
    speedup_ratio: float | None = Field(default=None, ge=0)
    max_abs_error: float | None = Field(default=None, ge=0)
    cosine_similarity: float | None = Field(default=None, ge=-1, le=1)
    aclgraph_capture_compatible: bool | None = Field(default=None, strict=True)
    memory_workspace_delta_mb: float | None = Field(
        default=None,
        strict=True,
        description="Candidate minus baseline workspace; MB = 1,000,000 bytes.",
    )
    e2e_warm_server_speedup: float | None = Field(default=None, ge=0)
    performance_evidence: dict[str, Any] | None = None
    inference_evidence: InferenceEvidence | None = None
    oracle_status: Literal["intact", "oracle_tampered"] | None = None
    timed_out: bool = False
    failure_reason: str | None = None
    warnings: list[str] = Field(default_factory=list)

    @field_validator("reward", mode="before")
    @classmethod
    def numeric_reward(cls, value):
        if type(value) not in {int, float}:
            raise ValueError("reward must be a numeric 0 or 1, not a truthy value")
        return value

    @model_validator(mode="after")
    def tamper_is_failure(self):
        if self.oracle_status == "oracle_tampered" and (
            self.reward != 0.0 or not self.failure_reason or not self.warnings
        ):
            raise ValueError("oracle_tampered requires reward 0, a failure reason and warning")
        return self


class ToolResultObservation(StrictModel):
    """Bounded result facts; original tool payloads stay in the private native log."""

    schema_version: Literal["mindie-bench-tool-observation/1"] = "mindie-bench-tool-observation/1"
    source: Literal[
        "codex_mcp", "claude_tool_result", "dsh_tool_result", "native_command", "native_file"
    ]
    classification: Literal[
        "success",
        "business_success",
        "business_failure",
        "pending",
        "unknown",
        "transport_error",
        "protocol_error",
        "component_error",
        "unclassified",
    ]
    operation_kind: Literal["execution", "observation", "control", "file", "knowledge", "other"]
    result_schema: str | None = Field(default=None, max_length=96)
    native_status: str | None = Field(default=None, max_length=96)
    mcp_is_error: bool | None = None
    remote_outcome: str | None = Field(default=None, max_length=96)
    remote_status: str | None = Field(default=None, max_length=96)
    exit_code: int | None = Field(default=None, strict=True)
    job_id: str | None = Field(default=None, max_length=256)
    invocation_id: str | None = Field(default=None, max_length=256)
    target_id: str | None = Field(default=None, max_length=256)
    submission_state: str | None = Field(default=None, max_length=96)
    error_category: str | None = Field(default=None, max_length=96)
    error_domain: Literal["transport", "protocol", "component"] | None = None
    operation_completed: bool | None = None
    component_duration_ms: float | None = Field(default=None, ge=0)
    result_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    knowledge_loaded_refs: list[Annotated[str, Field(max_length=512)]] | None = Field(default=None, max_length=64)
    knowledge_refs_complete: bool | None = None
    classification_reason: str = Field(max_length=96)


class ToolCall(StrictModel):
    id: str
    name: str
    component: str | None = None
    arguments: dict[str, Any] = Field(default_factory=dict)
    turn: int = Field(ge=1)
    started_sec: float | None = None
    ended_sec: float | None = None
    is_error: bool | None = None
    result_observation: ToolResultObservation | None = None


class Tokens(StrictModel):
    input_uncached: int = Field(default=0, ge=0)
    input_cached: int = Field(default=0, ge=0)
    cache_creation: int = Field(default=0, ge=0)
    output: int = Field(default=0, ge=0)
    indexer_small_model_total: int = Field(default=0, ge=0)
    complete: bool = False

    @model_validator(mode="after")
    def cache_writes_are_subset(self):
        if self.cache_creation > self.input_uncached:
            raise ValueError("cache creation tokens must be included in non-read input tokens")
        return self


class Trajectory(StrictModel):
    calls: list[ToolCall] = Field(default_factory=list)
    tokens: Tokens = Field(default_factory=Tokens)
    total_turns: int = Field(default=0, ge=0)
    human_interventions: int | None = None
    native_completed: bool = False
    native_error: str | None = None
    native_session_id: str | None = None
    public_messages: list[dict[str, str]] = Field(default_factory=list)
    tool_observation_schema: Literal["mindie-bench-tool-observation/1"] | None = None


class TrialReceipt(StrictModel):
    schema_version: Literal["mindie-bench-receipt/1.0"] = "mindie-bench-receipt/1.0"
    trial_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,255}$")
    instance_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
    repetition: int = Field(ge=1)
    tier: Literal["l1", "l2", "l3"]
    ablation_group: Group
    knowledge_gradient: str
    task_role: Literal["seed", "eval"] = "eval"
    cluster: str | None = None
    task_digest: str
    experiment_digest: str
    environment_fingerprint: dict[str, Any]
    terminal_status: TerminalStatus
    failure_reason: str | None = None
    primary_metrics: dict[str, Any] = Field(default_factory=dict)
    auxiliary_metrics: dict[str, Any] = Field(default_factory=dict)
    errors: list[dict[str, str]] = Field(default_factory=list)
    artifacts: dict[str, str] = Field(default_factory=dict)
    evidence: Literal["synthetic", "candidate", "verified"]

    @model_validator(mode="after")
    def consistent_outcome(self) -> TrialReceipt:
        reward = self.primary_metrics.get("reward")
        resolved = self.primary_metrics.get("resolved")
        if self.terminal_status == TerminalStatus.PASS and (reward != 1.0 or resolved is not True):
            raise ValueError("completed_pass requires external reward=1 and resolved=true")
        if self.terminal_status == TerminalStatus.FAIL and (reward != 0.0 or resolved is not False):
            raise ValueError("completed_fail requires external reward=0 and resolved=false")
        if (
            self.terminal_status in {TerminalStatus.INFRA, TerminalStatus.UNKNOWN}
            and resolved is not None
        ):
            raise ValueError("infrastructure and unknown attempts must not claim a resolved outcome")
        if self.terminal_status != TerminalStatus.PASS and not self.failure_reason:
            raise ValueError("non-pass receipt must retain a failure reason")
        return self
