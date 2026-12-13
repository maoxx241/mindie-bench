import hashlib

import pytest

from mindie_bench.models import Group
from mindie_bench.runner.native_routing import installed_routing


@pytest.mark.parametrize("host", ("codex", "agy", "dsh"))
def test_default_skill_is_host_specific_and_not_a_retrieval_injection(tmp_path, host):
    for group in (Group.G0, Group.G1):
        assert installed_routing(tmp_path, host, group) is None
    directory = tmp_path / "plugins/generated" / host
    if host != "dsh":
        directory /= "plugins/mindie-agent"
    skill = directory / "skills/mindie-agent/SKILL.md"
    skill.parent.mkdir(parents=True)
    raw = b"---\r\nname: mindie-agent\r\n---\r\nNative routes.\r\n"
    skill.write_bytes(raw)
    (tmp_path / "oracle.txt").write_text("private")
    for group in (Group.G2, Group.G3):
        result = installed_routing(tmp_path, host, group)
        assert result.body == "Native routes."
        assert result.sha256 == hashlib.sha256(raw).hexdigest()
        assert result.context() == "<installed-skill>\nNative routes.\n</installed-skill>\n\n"
    skill.write_text("---\nname: other\n---\nOther domain.")
    with pytest.raises(ValueError, match="identity"):
        installed_routing(tmp_path, host, Group.G2)
