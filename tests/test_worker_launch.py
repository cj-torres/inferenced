from pathlib import Path
import subprocess
import sys
import venv

from system_inference import worker_launch


def test_application_package_uses_the_selected_workers_dependency(tmp_path, monkeypatch):
    # Reproduce a wheel installed beside a conflicting dependency in the
    # supervisor environment, independently of Bubblewrap availability in CI.
    supervisor = tmp_path / "supervisor-site-packages"
    package = supervisor / "system_inference"
    package.mkdir(parents=True)
    (package / "__init__.py").touch()
    (package / "probe.py").write_text("from conflicting import value\nprint(value)\n")
    (supervisor / "conflicting.py").write_text("value = 'supervisor'\n")
    runtime = tmp_path / "runtime"
    venv.EnvBuilder().create(runtime)
    site = runtime / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    (site / "conflicting.py").write_text("value = 'worker'\n")

    mount_root = tmp_path / "mounted-code"
    mount_root.mkdir()
    monkeypatch.setattr(worker_launch, "CODE_ROOT", str(mount_root))
    monkeypatch.setattr(worker_launch, "PACKAGE_ROOT", package)
    flag, source, target = worker_launch.code_mount()
    assert flag == "--ro-bind"
    Path(target).symlink_to(source, target_is_directory=True)
    command = worker_launch.module_command(str(runtime / "bin/python"), "system_inference.probe")
    assert subprocess.check_output(command, text=True).strip() == "worker"
