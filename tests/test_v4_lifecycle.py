import asyncio,time
import pytest
from system_inference.appliance.v4.jobs import PreparationJobs
from system_inference.protocol import Fault


def test_preparation_resume_preserves_deadline_and_completed_identity(tmp_path):
    async def exercise():
        store=PreparationJobs(tmp_path)
        async def interrupted(job):raise Fault('INTERRUPTED','Test worker interruption',True)
        receipt=store.submit(1000,'BUILD','test-prepare-000001',{'timeout_ms':60000,'method':'packages.prepare'},interrupted)
        original=store.owned(1000,receipt['job_id']);await original.task;deadline=original.deadline
        store=PreparationJobs(tmp_path);job=store.owned(1000,original.id)
        assert abs(job.deadline-deadline)<.1
        async def resumed(job):return {'complete':True,'attempt':job.metadata['attempt']}
        first=store.resume(1000,job.id,'test-resume-000001',resumed)
        assert store.resume(1000,job.id,'test-resume-000001',resumed)==first
        await job.task
        assert job.state=='SUCCEEDED' and job.result=={'complete':True,'attempt':1}
        assert abs(job.deadline-deadline)<.1
        restarted=PreparationJobs(tmp_path);assert restarted.owned(1000,job.id).result==job.result
        with pytest.raises(Fault):restarted.resume(1001,job.id,'test-resume-000002',resumed)
    asyncio.run(exercise())


def test_resume_cannot_extend_expired_job(tmp_path):
    async def exercise():
        store=PreparationJobs(tmp_path)
        async def fail(job):raise Fault('INTERRUPTED','fixture')
        receipt=store.submit(1000,'BUILD','test-prepare-000001',{'timeout_ms':1000},fail)
        job=store.owned(1000,receipt['job_id']);await job.task;job.deadline=time.monotonic()-1
        with pytest.raises(Fault,match='deadline'):store.resume(1000,job.id,'test-resume-000001',fail)
    asyncio.run(exercise())


def test_natural_cli_text_is_not_mistaken_for_subcommand(monkeypatch):
    from system_inference.appliance.v4.cli import main
    from system_inference.appliance import cli
    called=[];monkeypatch.setattr(cli,'main',lambda argv:called.append(argv) or 0)
    args=['embed','model','--text','prepare']
    assert main(args)==0 and called==[args]


def test_systemd_readiness_uses_local_datagram(tmp_path,monkeypatch):
    import socket
    from system_inference.appliance.service import notify_systemd
    with socket.socket(socket.AF_UNIX,socket.SOCK_DGRAM) as listener:
        path=str(tmp_path/'notify');listener.bind(path);listener.settimeout(1)
        monkeypatch.setenv('NOTIFY_SOCKET',path)
        assert notify_systemd('READY=1') and listener.recv(100)==b'READY=1'
    monkeypatch.delenv('NOTIFY_SOCKET')
    assert notify_systemd('READY=1') is False
