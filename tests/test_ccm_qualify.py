"""资格生成：真实文件/解析/loader，仅替换目标机器的只读诊断。"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

from starccm.runtime.gpu_qualification import load_gpu_qualification

ROOT = Path(__file__).resolve().parents[1]
SECRET = "SENSITIVE_POD_KEY_SENTINEL"
VERSION = "Simcenter STAR-CCM+ 2606 Build 21.04.007 (linux-x86_64-2.28/clang20.1-r8 Double Precision)"


def generator():
    name = "starccm.runtime.gpu_qualification_generator"
    assert importlib.util.find_spec(name) is not None, "尚未实现资格生成模块"
    return importlib.import_module(name)


@pytest.fixture
def machine(tmp_path, monkeypatch):
    # 模拟真实 STAR 安装的版本目录与平台子目录，不伪造业务解析结果。
    install = tmp_path / "Siemens STAR" / "STAR-CCM+21.04.007-R8"
    star = install / "star/bin/starccm+"
    star.parent.mkdir(parents=True)
    star.write_text("synthetic executable\n")
    star.chmod(0o755)
    mpi = install / "mpi/openmpi/5.0.9-cda-002"
    mpirun = mpi / "linux-x86_64-2.28/bin/mpirun"
    mpirun.parent.mkdir(parents=True)
    mpirun.write_text("synthetic MPI\n")
    mpirun.chmod(0o755)
    sim = tmp_path / "synthetic.sim"
    sim.write_bytes(b"explicitly synthetic simulation")
    base = tmp_path / "base.json"
    payload = json.loads((ROOT / "examples/ccm_gpu/qualification.rtxpro6000.json").read_text())
    payload["sim_review"]["sim_sha256"] = hashlib.sha256(sim.read_bytes()).hexdigest()
    payload["approved_launch"]["occupancy_ignore_process_names"] = ["old-site-agent"]
    base.write_text(json.dumps(payload))
    os_release = tmp_path / "os-release"
    os_release.write_text('ID="ubuntu"\nUNUSED_SECRET=' + SECRET + '\n')
    monkeypatch.setattr(generator(), "OS_RELEASE_PATH", os_release)
    responses = {
        (str(star), "-version"): VERSION + "\n" + SECRET,
        (str(star), "-help"): "-gpgpu -require-gpgpu-compatibility -mpi\n" + SECRET,
        ("uname", "-srm"): "Linux 6.8.0 x86_64\n",
        ("nvidia-smi", "--query-gpu=index,uuid,name,pci.bus_id,memory.total,driver_version,mig.mode.current", "--format=csv,noheader"): (
            "0, GPU-aaa, NVIDIA RTX PRO 5000, 0000:01:00.0, 32768 MiB, 590.48.01, Disabled\n"
            "1, GPU-bbb, NVIDIA RTX PRO 5000, 0000:02:00.0, 32768 MiB, 590.48.01, Disabled\n"
        ),
    }
    calls = []

    def run(argv, **kwargs):
        assert isinstance(argv, list)
        assert kwargs.get("timeout", 0) > 0
        assert kwargs.get("shell", False) is False
        cwd = Path(kwargs["cwd"]).resolve()
        assert cwd != ROOT and ROOT not in cwd.parents
        calls.append(tuple(argv))
        answer = responses.get(tuple(argv), FileNotFoundError())
        if isinstance(answer, Exception):
            raise answer
        if isinstance(answer, tuple):
            return subprocess.CompletedProcess(argv, *answer)
        return subprocess.CompletedProcess(argv, 0, answer, SECRET)

    monkeypatch.setattr(subprocess, "run", run)
    for name in ("SLURM_JOB_ID", "CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("POD_KEY", SECRET)
    return dict(starccm_path=star, sim_path=sim, base_path=base, output_dir=tmp_path / "result"), responses, calls, mpi


def test_generated_file_loads_and_preserves_human_review_without_modifying_base(machine):
    module = generator()
    args, _, _, _ = machine
    original = args["base_path"].read_bytes()
    result = module.generate_gpu_qualification(**args)
    payload = load_gpu_qualification(result)
    base = json.loads(original)
    assert result == (args["output_dir"] / "qualification.json").resolve()
    for key in ("reviewer", "reviewed_at", "documentation", "sim_review", "required_flags"):
        assert payload[key] == base[key]
    assert args["base_path"].read_bytes() == original
    platform = payload["approved_platforms"][0]
    assert platform["gpu_model"] == "RTX PRO 5000"
    assert platform["driver_requirement"] == "==590.48.01"
    assert payload["approved_launch"]["approved_gpu_counts"] == [1, 2]
    assert payload["approved_launch"]["mpi_version"] == "5.0.9-cda-002"
    assert "occupancy_ignore_process_names" not in payload["approved_launch"]
    evidence = json.loads((result.parent / "evidence.json").read_text())
    assert evidence["base_sha256"] == hashlib.sha256(original).hexdigest()
    assert evidence["runtime_preflight_passed"] is False
    assert (result.parent / "AGENT_HANDOFF.md").exists()
    assert SECRET not in "".join(p.read_text() for p in result.parent.iterdir())


@pytest.mark.parametrize("field,value", [
    ("star_build", "21.04.008"), ("precision", "single"),
    ("hash", "0" * 64), ("hash", None), ("test_only", True), ("status", "unknown"),
])
def test_incompatible_or_unreviewed_base_never_produces_qualification(machine, field, value):
    args, responses, _, _ = machine
    payload = json.loads(args["base_path"].read_text())
    if field == "hash":
        if value is None:
            payload["sim_review"].pop("sim_sha256")
        else:
            payload["sim_review"]["sim_sha256"] = value
    elif field == "status":
        payload["sim_review"]["items"][0]["status"] = value
    elif field == "star_build":
        responses[(str(args["starccm_path"]), "-version")] = VERSION.replace("21.04.007", value)
    elif field == "precision":
        responses[(str(args["starccm_path"]), "-version")] = VERSION.replace("Double", "Single")
    else:
        payload[field] = value
    args["base_path"].write_text(json.dumps(payload))
    original = args["base_path"].read_bytes()
    with pytest.raises(ValueError):
        generator().generate_gpu_qualification(**args)
    assert args["base_path"].read_bytes() == original
    assert not (args["output_dir"] / "qualification.json").exists()


def test_existing_output_directory_is_never_overwritten(machine):
    args, _, calls, _ = machine
    args["output_dir"].mkdir()
    keep = args["output_dir"] / "qualification.json"
    keep.write_text("keep original")
    with pytest.raises((FileExistsError, ValueError)):
        generator().generate_gpu_qualification(**args)
    assert keep.read_text() == "keep original"
    assert not calls


@pytest.mark.parametrize("failure", ["timeout", "failed", "none", "malformed", "heterogeneous", "mig", "missing_flag"])
def test_probe_failures_do_not_leak_sensitive_output_or_publish(machine, failure):
    args, responses, _, _ = machine
    gpu_key = next(key for key in responses if key[0] == "nvidia-smi")
    if failure == "timeout":
        responses[gpu_key] = subprocess.TimeoutExpired("nvidia-smi", 15, SECRET, SECRET)
    elif failure == "failed":
        responses[gpu_key] = (1, SECRET, SECRET)
    elif failure == "none":
        responses[gpu_key] = ""
    elif failure == "malformed":
        responses[gpu_key] = SECRET
    elif failure == "heterogeneous":
        responses[gpu_key] = responses[gpu_key].replace("GPU-bbb, NVIDIA RTX PRO 5000", "GPU-bbb, NVIDIA A6000")
    elif failure == "mig":
        responses[gpu_key] = responses[gpu_key].replace("Disabled", "Enabled")
    else:
        responses[(str(args["starccm_path"]), "-help")] = SECRET
    with pytest.raises(ValueError) as exc:
        generator().generate_gpu_qualification(**args)
    assert SECRET not in str(exc.value)
    assert not args["output_dir"].exists()


def test_ambiguous_mpi_requires_explicit_valid_install_directory(machine):
    args, _, _, mpi = machine
    second = mpi.parent / "4.1.5-cda-003/bin/mpirun"
    second.parent.mkdir(parents=True)
    second.write_text("MPI")
    second.chmod(0o755)
    with pytest.raises(ValueError, match="MPI"):
        generator().generate_gpu_qualification(**args)
    result = generator().generate_gpu_qualification(**args, mpi_dir=mpi)
    assert load_gpu_qualification(result)["approved_launch"]["mpi_version"] == "5.0.9-cda-002"


def test_explicit_unrelated_mpi_is_rejected(machine, tmp_path):
    args, _, _, _ = machine
    foreign = tmp_path / "unrelated/mpi/openmpi/5.0.9/bin/mpirun"
    foreign.parent.mkdir(parents=True)
    foreign.write_text("MPI")
    foreign.chmod(0o755)
    with pytest.raises(ValueError, match="MPI"):
        generator().generate_gpu_qualification(**args, mpi_dir=foreign.parent.parent)


@pytest.mark.parametrize("layout", [
    "bin/mpirun",
    "linux-x86_64-2.28/bin/mpirun",
    "linux-x86_64-2.28/gnu11.2/bin/mpirun",
])
@pytest.mark.parametrize("explicit", [False, True])
def test_bundled_mpi_known_layouts_generate_with_auto_or_explicit_version(machine, layout, explicit):
    args, _, _, mpi = machine
    original = mpi / "linux-x86_64-2.28/bin/mpirun"
    launcher = mpi / layout
    if launcher != original:
        launcher.parent.mkdir(parents=True, exist_ok=True)
        original.rename(launcher)
    options = {"mpi_dir": mpi} if explicit else {}
    result = generator().generate_gpu_qualification(**args, **options)
    assert load_gpu_qualification(result)["approved_launch"]["mpi_version"] == "5.0.9-cda-002"


@pytest.mark.parametrize("layout,executable", [
    ("linux-x86_64-2.28/gnu11.2/bin/mpirun", False),
    ("linux-x86_64-2.28/gnu11.2/extra/bin/mpirun", True),
])
def test_bundled_mpi_rejects_non_executable_or_unrecognized_deeper_layout(machine, layout, executable):
    args, _, _, mpi = machine
    original = mpi / "linux-x86_64-2.28/bin/mpirun"
    launcher = mpi / layout
    launcher.parent.mkdir(parents=True)
    original.rename(launcher)
    if not executable:
        launcher.chmod(0o644)
    with pytest.raises(ValueError, match="MPI"):
        generator().generate_gpu_qualification(**args)
    assert not args["output_dir"].exists()


def test_two_level_bundled_mpi_versions_still_require_explicit_choice(machine):
    args, _, _, mpi = machine
    original = mpi / "linux-x86_64-2.28/bin/mpirun"
    launcher = mpi / "linux-x86_64-2.28/gnu11.2/bin/mpirun"
    launcher.parent.mkdir(parents=True)
    original.rename(launcher)
    second = mpi.parent / "4.1.5-cda-003/linux-x86_64-2.28/gnu11.2/bin/mpirun"
    second.parent.mkdir(parents=True)
    second.write_text("synthetic second MPI")
    second.chmod(0o755)
    with pytest.raises(ValueError, match="MPI"):
        generator().generate_gpu_qualification(**args)
    assert not args["output_dir"].exists()
    result = generator().generate_gpu_qualification(**args, mpi_dir=mpi)
    assert load_gpu_qualification(result)["approved_launch"]["mpi_version"] == "5.0.9-cda-002"


def hygon_responses(responses):
    responses[next(key for key in responses if key[0] == "nvidia-smi")] = FileNotFoundError()
    responses[("hy-smi", "--showuniqueid", "--json")] = json.dumps({"card0": {"Unique ID": "HCU123456"}})
    responses[("hy-smi", "--showproductname", "--json")] = json.dumps({"card0": {"Card Vendor": "C-3000 IC Design Co., Ltd.", "Card Series": "BW"}})
    responses[("hy-smi", "--showdriverversion")] = "Driver Version: 6.3.31-V1.5.0a\n" + SECRET
    responses[("hy-smi", "--mig")] = "0 C-3000 BW Normal\n" + SECRET


def test_hygon_uses_numeric_driver_constraint_but_retains_full_observed_version(machine):
    args, responses, _, _ = machine
    hygon_responses(responses)
    result = generator().generate_gpu_qualification(**args)
    payload = load_gpu_qualification(result)
    assert payload["approved_platforms"][0]["gpu_vendor"] == "hygon"
    assert payload["approved_platforms"][0]["driver_requirement"] == "==6.3.31"
    evidence = json.loads((result.parent / "evidence.json").read_text())
    assert evidence["devices"][0]["driver_version"] == "6.3.31-V1.5.0a"
    assert SECRET not in "".join(p.read_text() for p in result.parent.iterdir())


def test_mixed_vendor_is_rejected(machine):
    args, responses, _, _ = machine
    nvidia = next((key, value) for key, value in responses.items() if key[0] == "nvidia-smi")
    hygon_responses(responses)
    responses[nvidia[0]] = nvidia[1]
    with pytest.raises(ValueError):
        generator().generate_gpu_qualification(**args)


@pytest.mark.parametrize("mode", ["N/A", "[N/A]", "[Not Supported]"])
def test_nvidia_mig_not_supported_matches_existing_preflight_safety_rule(machine, mode):
    args, responses, _, _ = machine
    key = next(key for key in responses if key[0] == "nvidia-smi")
    responses[key] = responses[key].replace("Disabled", mode)
    result = generator().generate_gpu_qualification(**args)
    assert load_gpu_qualification(result)["approved_launch"]["approved_gpu_counts"] == [1, 2]


@pytest.mark.parametrize("context", ["absent", "wrong_node", "multi_node", "not_running", "no_gpu"])
def test_slurm_requires_actual_single_node_job_context(machine, monkeypatch, context):
    args, responses, _, _ = machine
    module = generator()
    monkeypatch.setattr(module.socket, "gethostname", lambda: "compute01")
    if context != "absent":
        monkeypatch.setenv("SLURM_JOB_ID", "1234")
        responses[("scontrol", "show", "job", "-o", "1234")] = (
            "JobId=1234 JobState=" + ("PENDING" if context == "not_running" else "RUNNING") +
            " NodeList=compute01 NumNodes=1 AllocTRES=" + ("cpu=8" if context == "no_gpu" else "cpu=8,gres/gpu=1") + " " + SECRET
        )
        responses[("scontrol", "show", "hostnames", "compute01")] = (
            "compute02\n" if context == "wrong_node" else "compute01\ncompute02\n" if context == "multi_node" else "compute01\n"
        )
    with pytest.raises(ValueError, match="Slurm"):
        module.generate_gpu_qualification(**args, scheduler="slurm")
    assert not args["output_dir"].exists()


def test_slurm_default_records_facts_without_claiming_runtime_preflight(machine, monkeypatch):
    args, responses, _, _ = machine
    module = generator()
    monkeypatch.setattr(module.socket, "gethostname", lambda: "compute01.example")
    monkeypatch.setenv("SLURM_JOB_ID", "1234")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    responses[("scontrol", "show", "job", "-o", "1234")] = "JobId=1234 JobState=RUNNING NodeList=compute01 AllocTRES=cpu=8,gres/dcu=1 Secret=" + SECRET
    responses[("scontrol", "show", "hostnames", "compute01")] = "compute01\n"
    result = module.generate_gpu_qualification(**args)
    assert load_gpu_qualification(result)["approved_launch"]["scheduler"] == "slurm"
    evidence = json.loads((result.parent / "evidence.json").read_text())
    assert evidence["scheduler_context"]["allocated_gpu_count"] == 1
    assert SECRET not in "".join(p.read_text() for p in result.parent.iterdir())


def test_publication_failure_removes_partial_artifacts(machine, monkeypatch):
    args, _, _, _ = machine
    module = generator()
    original = Path.write_text

    def fail(self, *values, **kwargs):
        if self.name == "AGENT_HANDOFF.md":
            raise OSError("synthetic disk failure")
        return original(self, *values, **kwargs)

    monkeypatch.setattr(Path, "write_text", fail)
    with pytest.raises(OSError):
        module.generate_gpu_qualification(**args)
    assert not args["output_dir"].exists()


def test_cli_uses_repo_defaults_from_foreign_cwd(machine, tmp_path, monkeypatch, capsys):
    name = "flow_control.cli.ccm_qualify"
    assert importlib.util.find_spec(name) is not None, "尚未实现 ccm-qualify CLI"
    cli = importlib.import_module(name)
    args, _, _, _ = machine
    monkeypatch.chdir(tmp_path)
    # 默认底稿使用仓库示例；本测试只替换合成 sim 的哈希比对来源。
    monkeypatch.setattr(cli, "DEFAULT_BASE", args["base_path"])
    module = generator()
    monkeypatch.setattr(module, "DEFAULT_EVIDENCE_ROOT", tmp_path / "repo-evidence")
    assert cli.main(["--starccm-path", str(args["starccm_path"]), "--sim", str(args["sim_path"])]) == 0
    generated = list((tmp_path / "repo-evidence").glob("qualification_*/qualification.json"))
    assert len(generated) == 1
    assert str(generated[0].resolve()) in capsys.readouterr().out
    assert cli.DEFAULT_BASE.is_absolute()


def test_cli_reports_probe_failure_without_raw_output(machine, capsys):
    name = "flow_control.cli.ccm_qualify"
    assert importlib.util.find_spec(name) is not None, "尚未实现 ccm-qualify CLI"
    cli = importlib.import_module(name)
    args, responses, _, _ = machine
    responses[(str(args["starccm_path"]), "-version")] = (1, SECRET, SECRET)
    status = cli.main(["--starccm-path", str(args["starccm_path"]), "--sim", str(args["sim_path"]), "--base", str(args["base_path"]), "--output-dir", str(args["output_dir"])])
    assert status != 0
    output = capsys.readouterr()
    assert SECRET not in output.out + output.err


def test_cli_default_base_is_found_from_foreign_cwd_and_checks_real_template_hash(machine, tmp_path, monkeypatch, capsys):
    cli = importlib.import_module("flow_control.cli.ccm_qualify")
    args, _, calls, _ = machine
    monkeypatch.chdir(tmp_path)
    status = cli.main(["--starccm-path", str(args["starccm_path"]), "--sim", str(args["sim_path"])])
    assert status == 2
    assert "SHA-256" in capsys.readouterr().err
    assert not calls  # 仓库底稿确实找到，合成模板在调用诊断前被拒绝。


@pytest.mark.parametrize("container", [False, True])
def test_launch_mode_uses_current_container_markers(machine, monkeypatch, container):
    args, _, _, _ = machine
    original = Path.exists

    def exists(path):
        if str(path) in ("/.dockerenv", "/run/.containerenv"):
            return container
        return original(path)

    monkeypatch.setattr(Path, "exists", exists)
    result = generator().generate_gpu_qualification(**args)
    assert load_gpu_qualification(result)["approved_launch"]["mode"] == ("container" if container else "native")


def test_mpi_version_directory_without_executable_launcher_is_rejected(machine):
    args, _, _, mpi = machine
    (mpi / "linux-x86_64-2.28/bin/mpirun").chmod(0o644)
    with pytest.raises(ValueError, match="MPI"):
        generator().generate_gpu_qualification(**args)
    assert not args["output_dir"].exists()


def test_manual_cannot_override_existing_slurm_context(machine, monkeypatch):
    args, _, _, _ = machine
    monkeypatch.setenv("SLURM_JOB_ID", "1234")
    with pytest.raises(ValueError, match="manual"):
        generator().generate_gpu_qualification(**args, scheduler="manual")
    assert not args["output_dir"].exists()
