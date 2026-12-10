"""The parsed project `weaver check --export` writes for tools that read it.

The golden files under ``fixtures/check-export`` are the contract an outside
reader relies on. After a deliberate change to the export, rewrite them with
``WEAVER_REGENERATE_GOLDEN=1 pytest tests/test_check_export_boundary.py``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from shutil import copytree

import pytest
from support.weaver_test import weaver_test
from test_semantic_validation_build_cycle import with_validations

from weaver.operations.check import EXPORT_FORMAT, check
from weaver_cli.main import build_parser, handle_check

FIXTURES = Path(__file__).parent / "fixtures"
GOLDEN = FIXTURES / "check-export"


def _project(root: Path, fixture: str = "build-lakehouse-item") -> Path:
    copytree(FIXTURES / fixture, root)
    return root


def _write(root: Path, relative: str, text: str) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _documents(root: Path) -> dict[str, dict]:
    project = check(root, export=True).project
    return {each["id"]: each for each in project["documents"]}


def _statements(document: dict) -> list[tuple[str, str]]:
    return [
        (each["role"], " ".join(each["text"].split()))
        for each in document["statements"]
    ]


# --- the command ---------------------------------------------------------------


@weaver_test()
def test_plain_check_parses_no_export(tmp_path):
    assert check(_project(tmp_path / "project")).project is None


@weaver_test()
def test_export_writes_the_parsed_project_beside_the_usual_result(tmp_path, capsys):
    root = _project(tmp_path / "project")
    target = tmp_path / "project.json"
    args = build_parser().parse_args(
        ["check", str(root), "--json", "--export", str(target)]
    )

    assert handle_check(args) == 0

    assert json.loads(capsys.readouterr().out) == {
        "status": "succeeded",
        "project_folder": root.as_posix(),
        "export": str(target),
    }
    assert (
        json.loads(target.read_text(encoding="utf-8"))
        == check(root, export=True).project
    )


@weaver_test()
def test_export_says_where_it_wrote_in_text(tmp_path, capsys):
    root = _project(tmp_path / "project")
    target = tmp_path / "project.json"
    args = build_parser().parse_args(["check", str(root), "--export", str(target)])

    assert handle_check(args) == 0

    assert capsys.readouterr().out == (
        f"Project valid.\nWrote the parsed project to {target}.\n"
    )


# --- the golden files -----------------------------------------------------------


@pytest.mark.parametrize("fixture", ["acceptance", "mixed-estate-item"])
@weaver_test()
def test_the_export_of_a_fixture_matches_its_golden_file(tmp_path, fixture):
    project = check(_project(tmp_path / fixture, fixture), export=True).project
    assert project["format"] == EXPORT_FORMAT
    # The release would rewrite every golden file, and says nothing about shape.
    project.pop("weaverstack")
    golden = GOLDEN / f"{fixture}.json"
    if os.environ.get("WEAVER_REGENERATE_GOLDEN"):
        golden.parent.mkdir(exist_ok=True)
        golden.write_text(json.dumps(project, indent=2) + "\n", encoding="utf-8")

    assert project == json.loads(golden.read_text(encoding="utf-8"))


# --- documents ----------------------------------------------------------------


@weaver_test()
def test_a_document_names_its_item_and_the_name_sql_uses(tmp_path):
    customer = _documents(_project(tmp_path / "project"))[
        "Lakehouse/Raw/Tables/DWG.Customer"
    ]

    assert (customer["item"], customer["qualified"]) == (
        "Lakehouse/Raw",
        "DWG.Customer",
    )
    assert (customer["kind"], customer["language"]) == ("Table", "python")
    assert customer["statements"] is None


@weaver_test()
def test_weaver_s_own_documents_are_named_not_exported(tmp_path):
    project = check(_project(tmp_path / "project"), export=True).project

    assert "Warehouse/_weaver/_.Log" in project["managed"]
    assert "Lakehouse/Raw/Files/_.Load" in project["managed"]
    assert not any(
        each["id"].startswith("Warehouse/_weaver/") or "/_." in each["id"]
        for each in project["documents"]
    )


@weaver_test()
def test_a_table_lists_the_columns_the_build_materialises(tmp_path):
    root = _project(tmp_path / "project")
    _write(
        root,
        "Lakehouse/Raw/Tables/DWG.Tracked.sql",
        "/*\nTable ID: DWG.Tracked\n\nDescription: d.\n\nLineage: $DWG.Customer\n\n"
        "Primary key: CustomerId\n\nTrack changes: true\n\nIdentity: Sk\n\n"
        "Schema:\n  CustomerId: bigint\n  CustomerName: string\n\n"
        "Dependencies:\n  - DWG.Customer\n*/\n"
        "select CustomerId, CustomerName from DWG.Customer;\n",
    )

    tracked = _documents(root)["Lakehouse/Raw/Tables/DWG.Tracked"]

    assert tracked["tracked"] is True
    assert tracked["schema_mode"] == "declared"
    assert [(c["name"], c["origin"]) for c in tracked["columns"]] == [
        ("Sk", "identity"),
        ("CustomerId", "authored"),
        ("CustomerName", "authored"),
        ("row_insert_datetime", "audit"),
        ("row_update_datetime", "audit"),
        ("row_delete_datetime", "audit"),
        ("row_signature", "signature"),
    ]
    # A tracked table keeps a key's ended rows, so the key holds among current
    # rows and a stored row is told apart by when it was written.
    assert tracked["primary_key"] == ["CustomerId"]
    assert tracked["key_columns"] == ["CustomerId", "row_update_datetime"]


@weaver_test()
def test_a_foreign_key_names_the_document_it_references(tmp_path):
    root = _project(tmp_path / "project")
    _write(
        root,
        "Lakehouse/Raw/Tables/DWG.Order.sql",
        "/*\nTable ID: DWG.Order\n\nDescription: d.\n\nLineage: $DWG.Customer\n\n"
        "Primary key: OrderId\n\n"
        "Foreign keys:\n  - CustomerId: DWG.Customer[CustomerId]\n\n"
        "Dependencies:\n  - DWG.Customer\n*/\n"
        "select CustomerId as OrderId, CustomerId from DWG.Customer;\n",
    )

    [key] = _documents(root)["Lakehouse/Raw/Tables/DWG.Order"]["foreign_keys"]

    assert key == {
        "columns": ["CustomerId"],
        "reference": "Lakehouse/Raw/Tables/DWG.Customer",
        "written": "DWG.Customer",
        "reference_columns": ["CustomerId"],
    }


# --- statements -----------------------------------------------------------------


@weaver_test()
def test_a_spark_table_keeps_its_statements_in_build_order(tmp_path):
    """Setup between the two queries changes what the delete query reads."""

    root = _project(tmp_path / "project")
    _write(
        root,
        "Lakehouse/Raw/Tables/DWG.Changed.sql",
        "/*\nTable ID: DWG.Changed\n\nDescription: d.\n\nLineage: $DWG.Customer\n\n"
        "Primary key: CustomerId\n\nIncremental: true\n\n"
        "Dependencies:\n  - DWG.Customer\n*/\n"
        "create or replace temporary view v as select * from DWG.Customer "
        "where IsActive = true;\n"
        "select * from v;\n"
        "create or replace temporary view v as select CustomerId from DWG.Customer "
        "where IsActive = false;\n"
        "select CustomerId from v;\n",
    )

    table = _documents(root)["Lakehouse/Raw/Tables/DWG.Changed"]

    assert [role for role, _ in _statements(table)] == [
        "setup",
        "staging",
        "setup",
        "deletes",
    ]
    assert [each["returns_rows"] for each in table["statements"]] == [
        False,
        True,
        False,
        True,
    ]


@weaver_test()
def test_a_warehouse_table_keeps_select_into_where_it_was_written(tmp_path):
    root = _project(tmp_path / "project", "mixed-estate-item")
    _write(
        root,
        "Warehouse/Reporting/Wh.Changed.sql",
        "/*\nTable ID: Wh.Changed\n\nDescription: d.\n\n"
        "Lineage: A three-part read of the Lakehouse.\n\n"
        "Primary key: CustomerId\n\nIncremental: true\n*/\n"
        "select CustomerId, CustomerName into #current\n"
        "from [Sales_LH].[Sales].[Customer];\n"
        "select CustomerId, CustomerName from #current;\n"
        "select CustomerId into #gone from #current where CustomerName is null;\n"
        "select CustomerId from #gone;\n",
    )

    table = _documents(root)["Warehouse/Reporting/Wh.Changed"]

    assert table["language"] == "sql"
    assert _statements(table) == [
        (
            "setup",
            "select CustomerId, CustomerName into #current "
            "from [Sales_LH].[Sales].[Customer]",
        ),
        ("staging", "select CustomerId, CustomerName from #current"),
        (
            "setup",
            "select CustomerId into #gone from #current where CustomerName is null",
        ),
        ("deletes", "select CustomerId from #gone"),
    ]


@weaver_test()
def test_a_view_is_its_one_query(tmp_path):
    view = _documents(_project(tmp_path / "project"))[
        "Lakehouse/Raw/Tables/DWG.ActiveCustomer"
    ]

    assert _statements(view) == [
        (
            "query",
            "select CustomerId, CustomerName from DWG.Customer where IsActive = true",
        )
    ]


@weaver_test()
def test_a_test_is_its_setup_then_its_expected_and_actual_queries(tmp_path):
    root = _project(tmp_path / "project")
    _write(
        root,
        "Lakehouse/Raw/tests/DWG.ActiveCount.sql",
        "/*\nTest ID: DWG.ActiveCount\n\nDescription: The summary counts the active "
        "customers.\n*/\n"
        "create or replace temporary view active as\n"
        "select * from DWG.Customer where IsActive = true;\n"
        "select count(*) as CustomerCount from active;\n"
        "select CustomerCount from DWG.ActiveCustomerSummary;\n",
    )

    test = _documents(root)["Lakehouse/Raw/DWG.ActiveCount"]

    assert [role for role, _ in _statements(test)] == ["setup", "expected", "actual"]


@weaver_test()
def test_a_dax_test_keeps_its_expected_sql(tmp_path):
    documents = _documents(with_validations(tmp_path))
    test = documents["SemanticModel/Reporting/Sales.RevenueReconciles"]
    assumption = documents["SemanticModel/Reporting/Sales.RevenueIsPositive"]

    assert test["language"] == "dax"
    assert [role for role, _ in _statements(test)] == ["actual"]
    assert test["statements"][0]["text"].startswith("EVALUATE")
    assert test["expected"] == {
        "source": "Warehouse/Serving",
        "language": "sql",
        "statements": [
            {
                "text": "SELECT Month, SUM(Revenue) AS Revenue\nFROM Cake.Sales\n"
                "GROUP BY Month",
                "returns_rows": True,
                "role": "expected",
            }
        ],
    }
    assert [role for role, _ in _statements(assumption)] == ["violations"]
    assert assumption["expected"] is None


# --- dependencies ---------------------------------------------------------------


@weaver_test()
def test_a_physical_read_has_no_producer(tmp_path):
    project = check(_project(tmp_path / "project", "mixed-estate-item"), export=True)

    assert {
        "consumer": "Warehouse/Reporting/Wh.CustomerReport",
        "producer": None,
        "reference": "Sales_LH.Sales.Customer",
        "resolution": "physical",
    } in project.project["dependencies"]


@weaver_test()
def test_a_native_read_names_its_producer(tmp_path):
    edges = check(_project(tmp_path / "project"), export=True).project["dependencies"]

    assert {
        "consumer": "Lakehouse/Raw/Tables/DWG.ActiveCustomerSummary",
        "producer": "Lakehouse/Raw/Tables/DWG.ActiveCustomer",
        "reference": "DWG.ActiveCustomer",
        "resolution": "native",
    } in edges
