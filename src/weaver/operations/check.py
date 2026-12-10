"""Source-only project checking, and the parsed project as plain data."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from ..catalogue.builtin import BUILTIN_ITEM
from ..declaration.metadata import (
    ASSUMPTION,
    DAX,
    SPARK_SQL,
    SQL,
    TABLE,
    TEST,
    VIEW,
    Column,
    ForeignKey,
    WeaverDocument,
)
from ..declaration.model import WeaverDocumentId, WeaverItemId, WeaverRepository
from ..declaration.source import (
    SourceDocument,
    expected_sql_language,
    parse_sql_program,
)
from ..errors import CommandError
from ..etl import ETL_SCHEMA
from ..locations import Location
from ..sql_statements import parse_statements, sql_parse_cache
from ..store import FilesystemStore

#: The version of the mapping :func:`project_mapping` returns. It changes when a
#: field is removed or changes meaning; an added field keeps it.
EXPORT_FORMAT = 1

#: What each result-producing statement is, in order, by the document's kind.
#: A statement that returns no rows is ``setup``.
RESULT_ROLES = {
    TABLE: ("staging", "deletes"),
    VIEW: ("query",),
    TEST: ("expected", "actual"),
    ASSUMPTION: ("violations",),
}
#: A SemanticModel validation's DAX query. A DAX Test's expected side is its
#: Expected SQL, run in its Expected source.
DAX_ROLES = {TEST: ("actual",), ASSUMPTION: ("violations",)}
EXPECTED_ROLES = ("expected",)
SETUP = "setup"


@dataclass(frozen=True)
class CheckResult:
    project_folder: str
    #: The parsed project, when :func:`check` was asked to export it.
    project: dict[str, Any] | None = field(default=None, hash=False)


def check(project_folder=None, *, export: bool = False) -> CheckResult:
    """Parse and validate a project folder without contacting Fabric.

    With ``export``, the result also carries the parsed project, as
    :func:`project_mapping` describes it.
    """

    from ..build_bundle.workflow import prepare_repository

    location = Location(str(Path.cwd() if project_folder is None else project_folder))
    if location.is_url:
        raise CommandError("check needs a local project folder")
    with prepare_repository(location, source_store=FilesystemStore()) as prepared:
        project = project_mapping(prepared.repository) if export else None
    return CheckResult(project_folder=location.value, project=project)


def project_mapping(repository: WeaverRepository) -> dict[str, Any]:
    """The parsed project as plain data, for tools that read a project without
    running it.

    ``format`` is :data:`EXPORT_FORMAT`. ``documents`` are the authored
    documents, each with its declaration and its program. ``managed`` names
    the documents Weaver adds to every project (its catalogue and the ``_``
    schema), which a document may read but no author writes.
    ``dependencies`` are the resolved edges between documents.

    A document's ``statements`` are its program in the order the build runs
    it. Each statement says whether it returns rows, and its ``role``: setup
    for one that returns none, otherwise, by kind, a Table's staging then
    deletes, a View's query, a Test's expected then actual, and an
    Assumption's violations. A DAX validation's statement is its DAX query,
    and a DAX Test's ``expected`` is its Expected SQL with the dialect of its
    Expected source.

    ``columns`` are a Table's columns as the build materialises them, each
    with its ``origin``: identity, authored, audit or signature. With
    ``schema_mode`` inferred, the authored columns come from the query and
    are not listed. ``primary_key`` and ``unique_keys`` are as declared, and
    hold among a tracked Table's current rows; ``key_columns`` identify one
    stored row. A foreign key's ``reference`` is the referenced document's
    identity, and ``written`` is how the header names it.

    A dependency's ``resolution`` is native, shortcut, physical,
    expected_source, semantic_source or artifact. A physical one reads a
    three-part name outside the project and has no ``producer``.
    """

    from .. import __version__

    with sql_parse_cache():
        documents = sorted(
            repository.source_documents.items(), key=lambda pair: str(pair[0])
        )
        return {
            "format": EXPORT_FORMAT,
            "weaverstack": __version__,
            "documents": [
                _document(identity, source)
                for identity, source in documents
                if not _is_managed(identity)
            ],
            "managed": [
                str(identity) for identity, _ in documents if _is_managed(identity)
            ],
            "dependencies": sorted(
                (
                    {
                        "consumer": str(edge.consumer),
                        "producer": (
                            None if edge.producer is None else str(edge.producer)
                        ),
                        "reference": edge.reference,
                        "resolution": edge.resolution_kind,
                    }
                    for edge in repository.dependency_edges
                ),
                key=lambda edge: (
                    edge["consumer"],
                    edge["producer"] or "",
                    edge["reference"],
                ),
            ),
        }


def _is_managed(identity: WeaverDocumentId) -> bool:
    """Weaver's catalogue item, and the reserved schema every item receives."""

    return identity.item == BUILTIN_ITEM or identity.object_id.schema == ETL_SCHEMA


def _document(identity: WeaverDocumentId, source: SourceDocument) -> dict[str, Any]:
    document = source.document
    tabular = document.kind in (TABLE, VIEW)
    return {
        "id": str(identity),
        "item": str(identity.item),
        "qualified": document.qualified,
        "path": source.relative_path,
        "kind": document.kind,
        "language": source.language,
        "incremental": document.is_incremental,
        "tracked": document.tracked,
        "schema_mode": (
            ("declared" if document.has_declared_schema else "inferred")
            if tabular
            else None
        ),
        "columns": [_column(column, document) for column in document.effective_schema],
        "primary_key": list(document.primary_key),
        "key_columns": list(document.key_columns),
        "unique_keys": [list(key) for key in document.unique_keys],
        "foreign_keys": [
            _foreign_key(key, identity.item) for key in document.foreign_keys
        ],
        "statements": _statements(source),
        "expected": _expected(source),
    }


def _column(column: Column, document: WeaverDocument) -> dict[str, Any]:
    if column.is_identity:
        origin = "identity"
    elif column.is_audit:
        origin = "audit"
    elif column == document.signature_column:
        origin = "signature"
    else:
        origin = "authored"
    return {
        "name": column.name,
        "type": column.type,
        "not_null": column.not_null,
        "origin": origin,
    }


def _foreign_key(key: ForeignKey, owner: WeaverItemId) -> dict[str, Any]:
    reference = key.logical_reference
    item = (
        WeaverItemId(reference.item_type, reference.item_name)
        if reference is not None and reference.is_item_qualified
        else owner
    )
    target = WeaverDocumentId(
        item,
        key.reference,
        is_files=reference is not None and reference.is_files,
    )
    return {
        "columns": list(key.columns),
        "reference": str(target),
        "written": (
            reference.target if reference is not None else key.reference.qualified
        ),
        "reference_columns": list(key.reference_columns),
    }


def _statements(source: SourceDocument) -> list[dict[str, Any]] | None:
    kind = source.kind
    if source.language == DAX:
        return _with_roles(
            [(source.dax_body or "", True)], DAX_ROLES[kind], what=source.relative_path
        )
    if source.sql_body is None or source.language not in (SPARK_SQL, SQL):
        return None
    if kind == VIEW:
        # A View is one query, and may leave out its final ';'.
        pairs = [(each.text, True) for each in parse_statements(source.sql_body)]
    else:
        program = parse_sql_program(
            source.sql_body,
            language=source.language,
            what=source.relative_path,
            error=CommandError,
        )
        pairs = [(each.sql, each.produces_result) for each in program.statements]
    return _with_roles(pairs, RESULT_ROLES[kind], what=source.relative_path)


def _expected(source: SourceDocument) -> dict[str, Any] | None:
    document = source.document
    if source.language != DAX or document.expected_sql is None:
        return None
    language = expected_sql_language(document)
    what = f"{source.relative_path}: Expected SQL"
    program = parse_sql_program(
        document.expected_sql, language=language, what=what, error=CommandError
    )
    return {
        "source": document.expected_source,
        "language": language,
        "statements": _with_roles(
            [(each.sql, each.produces_result) for each in program.statements],
            EXPECTED_ROLES,
            what=what,
        ),
    }


def _with_roles(
    pairs: Iterable[tuple[str, bool]], roles: tuple[str, ...], *, what: str
) -> list[dict[str, Any]]:
    """Name each statement's role; discovery has already checked the count."""

    remaining = iter(roles)
    statements = []
    for text, returns_rows in pairs:
        role = next(remaining, None) if returns_rows else SETUP
        if role is None:
            raise CommandError(
                f"{what}: more result queries than the {len(roles)} its kind has"
            )
        statements.append({"text": text, "returns_rows": returns_rows, "role": role})
    return statements
