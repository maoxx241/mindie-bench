"""Stage a symptom-only service replay without the external judge or solution bank.

[Role] Prepare identical public fixtures for unmanaged native clients.
[Invariants] The workspace is new, the prompt is a single observation, and the
read-only replay is checked again at submission. Only a bounded solver leaves it.
[Timeouts & Locks] No subprocesses. The controller owns the model budget.
[Side-Effect Policy] Write only the candidate workspace and submission copy.
"""
from __future__ import annotations

import hashlib
import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path

PUBLIC = ("instruction.md", "solution.py", "service.py", "traffic.json")
SOLVER = "solution.py"
ACCESS = """<environment>
工作目录 {work}，预算 {seconds} 秒。只允许在该目录内操作，命令使用非登录 shell。仅可修改有写权限的源文件，其他文件供只读访问。
本机允许轻量读写和单个小样例。批量验证在独立 A3 进行。禁止本地 pytest、模拟器、构建和压测，禁止联网、访问外部目录、历史会话、委派和安装。会话内已注册的离线工具可用。无需提交 Git。
</environment>

"""


def read_regular(path: Path, limit: int) -> bytes:
    before = path.lstat()
    if not stat.S_ISREG(before.st_mode):
        raise ValueError("expected a regular file")
    flags = os.O_RDONLY | (os.O_BINARY if os.name == "nt" else os.O_NOFOLLOW | os.O_NONBLOCK)
    fd = os.open(path, flags)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not os.path.samestat(before, info) or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("expected a single regular file")
        body = stream.read(limit + 1)
    if not body or len(body) > limit:
        raise ValueError("empty or oversized field file")
    return body


def _sha(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()


@dataclass(frozen=True)
class Incident:
    task: str
    root: Path
    symptom: str
    public: tuple[tuple[str, str], ...]
    oracle: str
    judge: str

    def prompt(self, workspace: Path | str, budget: int) -> str:
        return ACCESS.format(work=workspace, seconds=budget) + self.symptom

    def binding(self, budget: int) -> dict:
        return dict(
            instance_id=self.task, kind="field", public=dict(self.public), oracle=self.oracle,
            base=dict(self.public)[SOLVER], judge=self.judge, budget=budget,
            instruction_sha=_sha(self.prompt("<workspace>", budget).encode()),
        )

    def prepare(self, workspace: Path) -> None:
        workspace.mkdir(mode=0o700, exist_ok=False)
        for name, expected in self.public:
            raw = read_regular(self.root / "public" / name, 1 << 20)
            if _sha(raw) != expected:
                raise RuntimeError("field fixture changed")
            p = workspace / name
            with p.open("xb") as stream:
                stream.write(raw)
            p.chmod(0o600 if name == SOLVER else 0o400)

    def submit(self, workspace: Path, dest: Path) -> str:
        if workspace.is_symlink() or not workspace.is_dir():
            raise ValueError("replaced workspace")
        for name, expected in self.public:
            if name != SOLVER and _sha(read_regular(workspace / name, 1 << 20)) != expected:
                raise ValueError("modified read-only service fixture")
        raw = read_regular(workspace / SOLVER, 128 * 1024)
        with dest.open("xb") as stream:
            stream.write(raw)
        return _sha(raw)


def load_incident(repo: Path, task: str) -> Incident:
    if not re.fullmatch(r"service-[0-9]{2}", task):
        raise ValueError("invalid service identifier")
    root = repo.resolve(strict=True) / "benchmarks/engineering/field" / task
    public = root / "public"
    if public.resolve(strict=True) != public:
        raise ValueError("invalid public fixture root")
    records = {name: read_regular(public / name, 1 << 20) for name in PUBLIC}
    symptom = records["instruction.md"].decode("utf-8").strip()
    if len(symptom.splitlines()) != 1 or len(symptom) > 35:
        raise ValueError("expected one observable symptom")
    return Incident(
        task, root, symptom, tuple((name, _sha(body)) for name, body in records.items()),
        _sha(read_regular(root / "judge.py", 1 << 20)),
        _sha(read_regular(repo / "tasks/cpu_challenges/judge.py", 1 << 20)),
    )
