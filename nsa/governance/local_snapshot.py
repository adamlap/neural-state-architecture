"""Trusted local monitor data. The storage layer owns atomicity and rollback protection."""
from __future__ import annotations

import copy
import re
from dataclasses import fields, is_dataclass
from enum import Enum
from typing import Any

from nsa.algebra import IntegrityLabel
from nsa.core.audit import AuditLog
from nsa.governance.identity import AccessDenied
from nsa.governance.monitor import CATEGORIES, PROVENANCE_KINDS, ReferenceMonitor, _Origin, _Record


def _require(condition: bool, message: str = "invalid local monitor snapshot") -> None:
    if not condition:
        raise ValueError(message)


def _shape(row, names: str) -> None:
    _require(type(row) is dict and set(row) == set(names.split()))


def _identifier(value) -> str:
    _require(type(value) is str and re.fullmatch('[0-9a-f]{32}', value) is not None)
    return value


def _data(value) -> None:
    _require(not callable(value), "executable record value")
    if value is None or type(value) in (str, int, float, bool):
        return
    if type(value) is dict:
        for key, item in value.items():
            _data(key)
            _data(item)
    elif type(value) in (list, tuple, set, frozenset):
        for item in value:
            _data(item)
    elif isinstance(value, Enum):
        _data(value.value)
    elif is_dataclass(value) and type(value).__module__.startswith(('nsa.runtime.', 'nsa.cognition.')):
        for field in fields(value):
            _data(getattr(value, field.name))
    else:
        raise ValueError("unsupported local record value")


def _ranges(parents: tuple[str, ...], order: tuple[str, ...], position: dict[str, int]) -> list[list[int]]:
    """Name parents by [start, stop) in record order.

    A conclusion derives from everything shown so far, so listing the ids would
    make the snapshot grow with the square of the number of records.
    """
    if parents == order[:len(parents)]:
        return [[0, len(parents)]] if parents else []
    runs: list[list[int]] = []
    for parent in parents:
        index = position[parent]
        if runs and runs[-1][1] == index:
            runs[-1][1] += 1
        else:
            runs.append([index, index + 1])
    return runs


def capture(monitor: ReferenceMonitor, principal: str, seen: frozenset[_Origin]) -> dict[str, Any]:
    def origins(values):
        if any(origin.owner != principal for origin in values):
            raise AccessDenied("foreign lineage")
        return sorted(origin.domain_id for origin in values)

    if monitor._compositions or monitor._releases or monitor._deleted:
        raise AccessDenied("compositions, promoted copies and deletions cannot be saved yet")
    audit = monitor.audit
    with audit._lock:
        lines, head = audit._lines.copy(), audit.head
    if audit.path is not None and not audit.verify(head):
        raise ValueError("stale local audit")
    domains = []
    for (owner, category, scope), domain_id in monitor._keys.items():
        if owner != principal or monitor._domains.get(domain_id) != _Origin(principal, domain_id):
            raise AccessDenied("foreign domain")
        domains.append({'id': domain_id, 'category': category, 'scope': scope})
    _require(len(domains) == len(monitor._domains))
    order = tuple(monitor._records)
    position = {record_id: index for index, record_id in enumerate(order)}
    records = [
        {
            'id': record_id, 'domain': record.domain_id, 'kind': record.kind, 'source': record.source,
            'parents': _ranges(record.parents, order, position), 'origins': origins(record.origins), 'value': record.value,
            'integrity': int(record.integrity),
        }
        for record_id, record in monitor._records.items()
    ]
    snapshot = {
        'version': 2, 'owner': principal, 'domains': domains, 'records': records,
        'seen': origins(seen), 'audit': lines, 'head': head,
    }
    _, _, _, detached, _ = decode(snapshot, principal)
    for row in records:
        row['value'] = detached[row['id']].value
    return snapshot


def decode(snapshot, principal: str):
    _shape(snapshot, 'version owner domains records seen audit head')
    _require(type(snapshot['version']) is int and snapshot['version'] in (1, 2))
    _require(type(principal) is str and bool(principal) and type(snapshot['owner']) is str)
    if snapshot['owner'] != principal:
        raise AccessDenied("local owner mismatch")
    for name in ('domains', 'records', 'seen', 'audit'):
        _require(type(snapshot[name]) is list)
    audit = AuditLog()
    _require(all(type(line) is str for line in snapshot['audit']))
    audit._lines = snapshot['audit'].copy()
    audit.head = snapshot['head']
    _require(type(audit.head) is str and audit.verify(audit.head))
    authenticated = False
    created = set()
    writes = []
    for entry in audit.entries:
        if entry.kind not in ('identity', 'access'):
            continue
        _require(type(entry.data) is dict)
        if not entry.data.get('allowed'):
            continue
        if entry.data.get('principal') != principal:
            raise AccessDenied("foreign audit history")
        operation = entry.data.get('operation')
        if entry.kind == 'identity':
            authenticated = operation == 'authenticate'
        elif operation == 'create':
            created.add(_identifier(entry.data.get('target')))
        elif operation == 'write':
            writes.append(entry.data.get('target'))
    _require(authenticated)

    keys, domains, records = {}, {}, {}
    for row in snapshot['domains']:
        _shape(row, 'id category scope')
        domain_id = _identifier(row['id'])
        _require(row['category'] in CATEGORIES and type(row['scope']) is str)
        key = (principal, row['category'], row['scope'])
        _require(key not in keys and domain_id not in domains)
        keys[key] = domain_id
        domains[domain_id] = _Origin(principal, domain_id)
    _require(created == set(domains) and len(writes) == len(snapshot['records']))

    def origins(ids):
        _require(type(ids) is list and all(_identifier(item) in domains for item in ids))
        _require(len(ids) == len(set(ids)))
        return frozenset(domains[item] for item in ids)

    order: list[str] = []
    all_origins: list[frozenset[_Origin]] = []
    all_integrity: list[IntegrityLabel] = []

    def lineage(items) -> list[tuple[int, int]]:
        """Parents as ranges of earlier records. Version 1 listed each id."""
        _require(type(items) is list)
        if snapshot['version'] == 1:
            _require(all(_identifier(item) in position for item in items))
            return [(position[item], position[item] + 1) for item in items]
        for item in items:
            _require(type(item) is list and len(item) == 2 and all(type(end) is int for end in item))
            _require(0 <= item[0] < item[1] <= len(order))
        return [(start, stop) for start, stop in items]

    position: dict[str, int] = {}
    for row, target in zip(snapshot['records'], writes):
        _require(type(row) is dict)
        # Records saved before labels existed are not trusted.
        labelled = 'integrity' in row
        if not labelled:
            row = {**row, 'integrity': int(IntegrityLabel.UNTRUSTED)}
        _shape(row, 'id domain kind source parents origins value integrity')
        _require(type(row['integrity']) is int and row['integrity'] in (0, 1))
        integrity = IntegrityLabel(row['integrity'])
        _require(not labelled or row['kind'] != 'retrieved' or integrity is IntegrityLabel.UNTRUSTED)
        record_id = _identifier(row['id'])
        _require(record_id not in records and record_id not in domains)
        domain_id = _identifier(row['domain'])
        _require(domain_id == target and domain_id in domains and row['kind'] in PROVENANCE_KINDS)
        if row['source'] != principal:
            raise AccessDenied("foreign record")
        inherited = origins(row['origins'])
        _require(domains[domain_id] in inherited)
        parents: list[str] = []
        for start, stop in lineage(row['parents']):
            _require(all(found <= inherited for found in set(all_origins[start:stop])))
            _require(integrity >= max(all_integrity[start:stop]))
            parents += order[start:stop]
        _data(row['value'])
        records[record_id] = _Record(domain_id, copy.deepcopy(row['value']), row['kind'], principal,
                                     tuple(parents), inherited, integrity)
        position[record_id] = len(order)
        order.append(record_id)
        all_origins.append(inherited)
        all_integrity.append(integrity)
    return audit, keys, domains, records, origins(snapshot['seen'])