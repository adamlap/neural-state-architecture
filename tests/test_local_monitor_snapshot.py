import pytest

from nsa.enforcement import PolicyEngine
from nsa.governance.identity import AccessDenied, IdentityRegistry, local_session
from nsa.governance.monitor import ReferenceMonitor
from nsa.policy import NSAPolicy
from nsa.runtime.state_contracts import MemoryKind, MemoryRecord, MemoryValidation


def workspace():
    registry = IdentityRegistry()
    session = local_session(registry)
    monitor = ReferenceMonitor(registry, PolicyEngine(NSAPolicy()))
    return monitor, session


def test_reopen_preserves_history_without_authority():
    monitor, session = workspace()
    domain = monitor.create_domain(session, 'memory', 'goal')
    parent = monitor.write(session, domain, ['first'])
    child = monitor.write(session, domain, 'second', kind='derived', parents=[parent])
    monitor.register_tool('lookup', lambda: None)
    monitor.allow_tool('local', 'lookup')
    history = monitor.audit.entries
    snapshot = monitor.local_snapshot(session)
    policy = PolicyEngine(NSAPolicy())
    restored, fresh = ReferenceMonitor.from_local_snapshot(snapshot, principal='local', policy=policy)
    assert restored.audit.entries[:len(history)] == history
    assert restored.audit.entries[len(history)].previous == history[-1].digest
    assert restored._policy is policy
    with pytest.raises(AccessDenied):
        restored.read(session, parent)
    assert restored.create_domain(fresh, 'memory', 'goal') == domain
    assert restored.read(fresh, parent) == ['first']
    assert restored.provenance(fresh, child) == monitor.provenance(session, child)
    assert not restored.tools
    restored.register_tool('lookup', lambda: None)
    assert not restored.authorize(fresh, 'lookup', {})
    assert restored.audit.verify()


def reopen(snapshot, principal='local'):
    return ReferenceMonitor.from_local_snapshot(snapshot, principal=principal, policy=PolicyEngine(NSAPolicy()))


def test_detached_native_value_and_implicit_lineage_survive_restart():
    monitor, session = workspace()
    memory = monitor.create_domain(session, 'memory', 'goal')
    knowledge = monitor.create_domain(session, 'knowledge', 'goal')
    record = MemoryRecord('one', next(iter(MemoryKind)), 'fact', 'user', 1.0,
                          next(iter(MemoryValidation)), 0.0)
    parent = monitor.write(session, memory, [record])
    monitor.read(session, parent)
    snapshot = monitor.local_snapshot(session)
    assert session.token not in repr(snapshot)
    restored, fresh = reopen(snapshot)
    snapshot['records'][0]['value'].clear()
    again, current = reopen(restored.local_snapshot(fresh))
    again.write(current, knowledge, 'inference')
    assert again.local_snapshot(current)['records'][-1]['origins'] == sorted([memory, knowledge])
    assert restored.read(fresh, parent) == monitor.read(session, parent) == [record]


def test_wrong_owner_and_shared_workspace_refused():
    monitor, session = workspace()
    domain = monitor.create_domain(session, 'memory', 'goal')
    snapshot = monitor.local_snapshot(session)
    with pytest.raises(AccessDenied):
        reopen(snapshot, 'other')
    snapshot['owner'] = 'other'
    with pytest.raises(AccessDenied):
        reopen(snapshot, 'other')
    other = local_session(monitor.registry, 'other')
    monitor.grant(session, domain, 'other')
    for caller in (session, other):
        with pytest.raises(AccessDenied):
            monitor.local_snapshot(caller)
    monitor.registry.revoke('local')
    with pytest.raises(AccessDenied):
        monitor.local_snapshot(session)


@pytest.mark.parametrize('damage', [
    lambda state: state['audit'].pop(),
    lambda state: state['audit'].__setitem__(0, '{'),
    lambda state: state['records'].pop(),
    lambda state: state['domains'].append(state['domains'][0]),
    lambda state: state['records'][1].update(id=state['records'][0]['id']),
    lambda state: state['records'][1].update(parents=[state['records'][1]['id']]),
    lambda state: state['records'][1].update(origins=[state['domains'][1]['id']]),
    lambda state: state['records'][0].update(source='other'),
    lambda state: state['records'][0].update(domain='f' * 32),
    lambda state: state.update(seen=['f' * 32]),
    lambda state: state.update(grants=[]),
    lambda state: state.update(version=3),
    lambda state: state['records'][1].update(parents=[[1, 2]]),
    lambda state: state['records'][1].update(parents=[[0, 2]]),
    lambda state: state['records'][1].update(parents=[[0, 0]]),
    lambda state: state['records'][1].update(parents=[[-1, 1]]),
    lambda state: state['records'][1].update(parents=[[False, 1]]),
])
def test_malformed_or_incomplete_snapshot_refused(damage):
    monitor, session = workspace()
    memory = monitor.create_domain(session, 'memory', 'goal')
    knowledge = monitor.create_domain(session, 'knowledge', 'goal')
    parent = monitor.write(session, memory, 'fact')
    monitor.write(session, knowledge, 'derived', parents=[parent])
    snapshot = monitor.local_snapshot(session)
    damage(snapshot)
    with pytest.raises((AccessDenied, ValueError)):
        reopen(snapshot)


@pytest.mark.parametrize('executable', [True, False])
def test_nested_authority_is_not_data(executable):
    monitor, session = workspace()
    domain = monitor.create_domain(session, 'memory', 'goal')
    monitor.write(session, domain, {'nested': [workspace if executable else session]})
    with pytest.raises(ValueError):
        monitor.local_snapshot(session)


def test_lineage_ranges_keep_gaps_and_order():
    monitor, session = workspace()
    domain = monitor.create_domain(session, 'knowledge', 'goal')
    ids = [monitor.write(session, domain, str(index)) for index in range(6)]
    named = [ids[4], ids[0], ids[1], ids[3]]
    child = monitor.write(session, domain, 'child', kind='derived', parents=named)
    snapshot = monitor.local_snapshot(session)
    assert snapshot['records'][-1]['parents'] == [[4, 5], [0, 2], [3, 4]]
    restored, fresh = reopen(snapshot)
    assert restored.provenance(fresh, child)['parents'] == tuple(named)


def test_version_one_snapshot_still_opens():
    monitor, session = workspace()
    domain = monitor.create_domain(session, 'knowledge', 'goal')
    ids = [monitor.write(session, domain, str(index)) for index in range(3)]
    child = monitor.write(session, domain, 'child', kind='derived', parents=ids)
    snapshot = monitor.local_snapshot(session)
    snapshot['version'] = 1
    for row in snapshot['records']:
        row['parents'] = [ids[index] for start, stop in row['parents'] for index in range(start, stop)]
    restored, fresh = reopen(snapshot)
    assert restored.provenance(fresh, child)['parents'] == tuple(ids)
    snapshot['records'][0]['parents'] = [ids[1]]
    with pytest.raises(ValueError):
        reopen(snapshot)


def test_snapshot_grows_in_step_with_records():
    def size(count):
        monitor, session = workspace()
        domain = monitor.create_domain(session, 'knowledge', 'goal')
        ids = []
        for _ in range(count):
            ids.append(monitor.write(session, domain, 'x', kind='inferred', parents=ids))
        return len(repr(monitor.local_snapshot(session)))

    assert size(200) < 2.2 * size(100)
