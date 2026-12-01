import hashlib
import os
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from inference_client.packages import Packages as ClientPackages
from system_inference.appliance.v4 import asset_fd
from system_inference.appliance.v4.common import Fault
from system_inference.appliance.v4.sources import Sources

PAYLOAD = b"sample weight bytes"
UID = os.getuid()


def source(tmp_path, data=PAYLOAD):
    store = Sources(tmp_path)
    origin = {'provider':'fixture', 'reference':'fixture', 'revision':'abc'}
    desc = [{'source_key':'main', 'origin':origin}]
    entry = {'file_id':'weights', 'source_key':'main', 'path':'model.onnx', 'encoded_bytes':len(data),
             'upstream_sha256':hashlib.sha256(data).hexdigest()}
    token = store.create(UID, desc, 'test-create-000001')['source_set_id']
    inventory = store.append(UID, token, 0, [entry], 'test-inventory-000001')
    store.seal(UID, token, inventory['inventory_digest'], 'test-seal-0000001')
    upload = store.begin(UID, token, 'weights', 'test-begin-000001')['upload_id']
    return store, token, upload, entry


@pytest.mark.parametrize('bad', [False, True])
def test_large_descriptor_uses_owned_bytes_and_pinned_digest(tmp_path, bad):
    data = PAYLOAD + bytes(8 * 1024**2)
    store, token, upload, entry = source(tmp_path, data)
    model = tmp_path / 'external'
    model.write_bytes(data if not bad else b'A' * len(data))
    finished = []
    identity, peer_socket = socket.socketpair()
    with ThreadPoolExecutor(max_workers=1) as pool, identity, peer_socket:
        class API:
            socket = identity
            capabilities = {'package_preparation_v1', 'asset_fd_v1'}

            def call(self, method, params, **kwargs):
                assert method == 'assets.offer'
                finished.append(pool.submit(asset_fd.receive, store, UID, params['upload_id'], params['address'],
                                            threading.Event(), time.monotonic() + 30))
                return {'job_id':'fixture'}

        client = ClientPackages(API())
        client.wait = lambda *a, **k: finished[0].result(10)
        with model.open('rb') as stream:
            if bad:
                with pytest.raises(Fault, match='digest'):
                    client.upload_descriptor(stream, upload, entry, None)
                assert store.get(UID, token)['uploads']['weights']['state'] == 'UPLOADING'
            else:
                answer = client.upload_descriptor(stream, upload, entry, None)
                assert answer['sha256'] == entry['upstream_sha256']
                internal = store.asset_path(store.get(UID, token), 'weights')
                assert internal.stat().st_ino != model.stat().st_ino
                model.write_bytes(b'edited')
                assert internal.read_bytes() == data


def test_explicit_release_frees_preparation_result_slot_and_retains_identity(tmp_path):
    import asyncio
    import time
    from system_inference.appliance.v4.jobs import PreparationJobs

    async def exercise():
        store = PreparationJobs(tmp_path)

        async def operation(job):
            return {'done': True}

        for i in range(64):
            receipt = store.submit(UID, 'PLAN', f'capacity-test-key-{i}', {}, operation)
            await store.records[receipt['job_id']].task
        with pytest.raises(Fault, match='Release completed'):
            store.submit(UID, 'PLAN', 'capacity-test-key-next', {}, operation)
        token = next(iter(store.records))
        store.release(UID, token)
        reopened = PreparationJobs(tmp_path)
        prior = reopened.submit(UID, 'PLAN', 'capacity-test-key-0', {}, operation)
        assert prior['job_id'] == token
        receipt = reopened.submit(UID, 'PLAN', 'capacity-test-key-next', {}, operation)
        await reopened.records[receipt['job_id']].task
        reopened.records[token].metadata['released_at'] = time.time() - 8 * 86400
        reopened.expire()
        assert not (reopened.root / (token + '.json')).exists()
        assert len(reopened.records) == 64

    asyncio.run(exercise())


def test_verified_asset_reuse_requires_same_uid_digest_and_size(tmp_path):
    import base64

    store, original, first, entry = source(tmp_path)
    store.chunk(UID, first, 0, base64.b64encode(PAYLOAD).decode())
    store.commit(UID, first, len(PAYLOAD), entry['upstream_sha256'], 'dedup-original-commit')
    original_path = store.asset_path(store.get(UID, original), entry['file_id'])
    store.release(UID, original, 'dedup-original-release')
    store.quota = len(PAYLOAD)
    counter = 0

    def second(uid, file):
        nonlocal counter
        counter += 1
        key = f'dedup-test-{counter:07d}'
        desc = [{'source_key':'main', 'origin':{'provider':'local', 'reference':'another', 'revision':'2'}}]
        token = store.create(uid, desc, key + '.create')['source_set_id']
        digest = store.append(uid, token, 0, [file], key + '.append')['inventory_digest']
        store.seal(uid, token, digest, key + '.seal')
        result = store.begin(uid, token, file['file_id'], key + '.begin')
        return result, token

    reused, token = second(UID, entry)
    assert reused['state'] == 'VERIFIED'
    assert store.asset_path(store.get(UID, token), entry['file_id']).samefile(original_path)
    other, _ = second(UID + 1, entry)
    assert other['state'] == 'UPLOADING'
    for file in [{**entry, 'encoded_bytes':len(PAYLOAD)-1}, {**entry, 'upstream_sha256':'0'*64}]:
        with pytest.raises(Fault, match='quota'):
            second(UID, file)
