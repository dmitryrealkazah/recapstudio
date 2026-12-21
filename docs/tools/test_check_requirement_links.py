"""Integration tests for the portable requirements-link checker."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "tools/check_requirement_links.py"
AGREED = """# Export

## REQ-EXPORT-001 — Row limit

Reject an export above the agreed limit.
"""
LINK = "REQ-EXPORT-001"
TEST_BODY = "    from src.export import export\n    assert export(range(1001)) is False\n"
SCENARIO_DOC = """# Scenario

## Сценарий: экспорт отчёта

```mermaid
sequenceDiagram
    participant SRC as Источник
    participant DP as dat_processor
    SRC->>DP: Команда экспорта
    DP-->>SRC: Готово
```

### REQ-EXPORT-010 — Scenario row limit

Reject an export above the agreed limit.
"""
C4_SCENARIO_DOC = SCENARIO_DOC.replace("sequenceDiagram", "C4Container")
MIXED_DOC = """# Mixed

## REQ-EXPORT-020 — General rule

General rule without a diagram of its own.

## Сценарий: выгрузка отчёта

```mermaid
sequenceDiagram
    A->>B: Команда
```

### REQ-EXPORT-021 — Scenario rule

Scenario rule under the diagram.
"""
SCENARIO_LINK = "REQ-EXPORT-010"
INTEGRATION_SCENARIO_LINK = "REQ-EXPORT-010"
MIXED_LINK_020 = "REQ-EXPORT-020"
MIXED_LINK_021 = "REQ-EXPORT-021"
EXEMPTION = "Интеграционный тест: не требуется (правило проверяется только Web-интерфейсом)."
AGGREGATION_LINE = "Юнит-тесты: на подпунктах (REQ-PASS-001A, REQ-PASS-001B)."
AGGREGATOR_DOC = f"""# Passage

## REQ-PASS-001 — Passage rules

{AGGREGATION_LINE}

### REQ-PASS-001A — First rule

First rule.

### REQ-PASS-001B — Second rule

Second rule.
"""
AGGREGATOR_LINK = "REQ-PASS-001"
SUB_LINK_A = "REQ-PASS-001A"
SUB_LINK_B = "REQ-PASS-001B"
OUTSIDE_DOC = """# Passage

## REQ-PASS-001 — Passage rules

Юнит-тесты: на подпунктах (REQ-PASS-001A).

## Notes

### REQ-PASS-001A — First rule

First rule.
"""
NESTED_AGGREGATOR_DOC = """# Passage

## REQ-PASS-001 — Passage rules

Юнит-тесты: на подпунктах (REQ-PASS-001A).

### REQ-PASS-001A — Group rule

Юнит-тесты: на подпунктах (REQ-PASS-001A1, REQ-PASS-001A2).

#### REQ-PASS-001A1 — Leaf rule one

Leaf rule one.

#### REQ-PASS-001A2 — Leaf rule two

Leaf rule two.
"""
LEAF_LINK_ONE = "REQ-PASS-001A1"
LEAF_LINK_TWO = "REQ-PASS-001A2"
AGGREGATOR_SCENARIO_DOC = """# Scenario

## Сценарий: прохождение

```mermaid
sequenceDiagram
    A->>B: Шаг
```

### REQ-PASS-001 — Passage rules

Юнит-тесты: на подпунктах (REQ-PASS-001A, REQ-PASS-001B).

#### REQ-PASS-001A — First rule

First rule.

#### REQ-PASS-001B — Second rule

Second rule.
"""
SCENARIO_SUB_LINK_A = "REQ-PASS-001A"
SCENARIO_SUB_LINK_B = "REQ-PASS-001B"
SCENARIO_SUB_LINK_A_INTEGRATION = "REQ-PASS-001A"
SCENARIO_SUB_LINK_B_INTEGRATION = "REQ-PASS-001B"
AGGREGATOR_SCENARIO_LINK = "REQ-PASS-001"
AGGREGATOR_SCENARIO_LINK_INTEGRATION = "REQ-PASS-001"
PLAIN_SCENARIO_DOC = """# Scenario

## Сценарий: прохождение

```mermaid
sequenceDiagram
    A->>B: Шаг
```

### REQ-PASS-001 — Passage rules

Юнит-тесты: на подпунктах (REQ-PASS-001A, REQ-PASS-001B).

#### REQ-PASS-001A — First rule

First rule.

#### REQ-PASS-001B — Second rule

Second rule.

#### REQ-PASS-040 — Independent rule

Independent rule.
"""
PLAIN_SCENARIO_LINK = "REQ-PASS-040"
BOLD_DOC = """# Passage

### **REQ-BOLD-001 — Bold item**

Юнит-тесты: на подпунктах (REQ-BOLD-001A).

#### REQ-BOLD-001A — Plain subitem

First rule.
"""


class CheckLinksTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.write("docs/requirements/export.md", AGREED)
        self.write("src/export.py", f"# @requirement {LINK}\ndef export(rows):\n    return len(rows) <= 1000\n")
        self.write("tests/test_export.py", f"# @verifies {LINK}\ndef test_export():\n{TEST_BODY}")

    def write(self, name, content):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def run_check(self, *args):
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "--root", str(self.root), "--format", "json", *args],
            capture_output=True, text=True, check=False,
        )
        self.assertIn(result.returncode, (0, 1, 2), result.stderr)
        self.assertTrue(result.stdout.startswith("{"), result.stderr or result.stdout)
        return result.returncode, json.loads(result.stdout)

    def codes(self, report):
        return {item["code"] for item in report["diagnostics"]}

    def second_requirement(self):
        text = AGREED.replace("REQ-EXPORT-001", "REQ-EXPORT-002")
        self.write("docs/requirements/second.md", text)
        return "REQ-EXPORT-002"

    def coverage(self, report, identity="REQ-EXPORT-001"):
        return next(row for row in report["coverage"] if row["id"] == identity)

    def test_bold_item_heading_and_plain_subitem_are_recognized(self):
        self.write("docs/requirements/bold.md", BOLD_DOC)
        code, report = self.run_check()
        ids = {row["id"] for row in report["coverage"]}
        self.assertIn("REQ-BOLD-001", ids)
        self.assertIn("REQ-BOLD-001A", ids)
        unexpected = [item for item in report["diagnostics"]
                      if "REQ-BOLD" in (item.get("message") or "")
                      and item["code"] not in ("missing_implementation", "missing_test")]
        self.assertFalse(unexpected, report["diagnostics"])

    def test_consecutive_markers_allow_two_but_reject_third(self):
        for count, expected_code in ((1, 0), (2, 0), (3, 1), (4, 1)):
            with self.subTest(count=count):
                self.write("src/export.py", f"# @requirement {LINK}\n" * count +
                           "def export(rows):\n    return len(rows) <= 1000\n")
                code, report = self.run_check()
                self.assertEqual(code, expected_code)
                errors = [d for d in report["diagnostics"]
                          if d["code"] == "too_many_consecutive_markers"]
                self.assertEqual([(d["path"], d["line"]) for d in errors],
                                 [("src/export.py", 3)] if count > 2 else [])

    def test_consecutive_markers_count_verifies_and_mixed_kinds_together(self):
        for kinds in (("verifies", "verifies"),
                      ("requirement", "verifies"),
                      ("verifies", "verifies", "verifies"),
                      ("requirement", "verifies", "requirement")):
            with self.subTest(kinds=kinds):
                markers = "".join(f"# @{kind} {LINK}\n" for kind in kinds)
                self.write("tests/test_export.py", markers + f"def test_export():\n{TEST_BODY}")
                code, report = self.run_check()
                self.assertEqual(code, 1 if len(kinds) > 2 else 0)
                self.assertEqual("too_many_consecutive_markers" in self.codes(report),
                                 len(kinds) > 2)

    def test_consecutive_markers_ignore_blank_lines_and_explanatory_comments(self):
        self.write("src/export.py", f"# @requirement {LINK}\n\n"
                   f"# Limit validation.\n# @requirement {LINK}\n#\n"
                   f"# @requirement {LINK}\ndef export(rows):\n    return len(rows) <= 1000\n")
        code, report = self.run_check()
        self.assertEqual(code, 1)
        errors = [d for d in report["diagnostics"]
                  if d["code"] == "too_many_consecutive_markers"]
        self.assertEqual([(d["path"], d["line"]) for d in errors], [("src/export.py", 6)])

    def test_consecutive_marker_count_resets_at_code_and_file_boundaries(self):
        pair = f"# @requirement {LINK}\n" * 2
        self.write("src/export.py", pair + "def export(rows):\n    return len(rows) <= 1000\n" +
                   pair + "def export_batch(rows):\n    return export(rows)\n")
        self.write("src/other.py", pair + "def supports_export():\n    return True\n")
        code, report = self.run_check()
        self.assertEqual(code, 0, report["diagnostics"])

    def test_consecutive_markers_use_comment_protocol_for_other_languages(self):
        for name, prefix, suffix, opener, closer in (
            ("sample.ts", "// ", "", "", ""),
            ("sample.sql", "-- ", "", "", ""),
            ("sample.html", "<!-- ", " -->", "", ""),
            ("sample.c", "/* ", " */", "", ""),
            ("sample.java", " * ", "", "/*\n", " */\n"),
        ):
            with self.subTest(name=name):
                target = f"src/{name}"
                self.write(target, opener + (f"{prefix}@requirement {LINK}{suffix}\n" * 3) + closer)
                code, report = self.run_check("--source", target, "--source", "src/export.py",
                                              "--source", "tests/test_export.py")
                self.assertEqual(code, 1)
                errors = [d for d in report["diagnostics"]
                          if d["code"] == "too_many_consecutive_markers"]
                self.assertEqual([(d["path"], d["line"]) for d in errors],
                                 [(target, 4 if opener else 3)])

    def test_python_string_markers_do_not_trigger_consecutive_limit(self):
        self.write("src/export.py", 'EXAMPLE = """\n' +
                   f"# @requirement {LINK}\n" * 3 + '"""\n' +
                   f"# @requirement {LINK}\ndef export(rows):\n    return len(rows) <= 1000\n")
        code, report = self.run_check()
        self.assertEqual(code, 0, report["diagnostics"])

    def test_coverage_reports_unreferenced_requirement_and_both_missing_edges(self):
        self.second_requirement()
        code, report = self.run_check()
        self.assertEqual(code, 1)
        row = self.coverage(report, "REQ-EXPORT-002")
        self.assertEqual(row["state"], "incomplete")
        self.assertEqual(row["missing"], ["implementation", "test"])
        self.assertEqual(row["implementations"], [])
        self.assertEqual(row["tests"], [])
        self.assertTrue({"missing_implementation", "missing_test"} <= self.codes(report))

    def test_coverage_reports_missing_test_separately(self):
        link = self.second_requirement()
        self.write("src/second.py", f"# @requirement {link}\ndef second():\n    pass\n")
        code, report = self.run_check()
        self.assertEqual(code, 1)
        row = self.coverage(report, "REQ-EXPORT-002")
        self.assertEqual(row["missing"], ["test"])
        self.assertEqual(row["implementations"], [{"path": "src/second.py", "line": 1}])

    def test_coverage_reports_missing_implementation_separately(self):
        link = self.second_requirement()
        self.write("tests/test_second.py", f"# @verifies {link}\ndef test_second():\n{TEST_BODY}")
        code, report = self.run_check()
        self.assertEqual(code, 1)
        row = self.coverage(report, "REQ-EXPORT-002")
        self.assertEqual(row["missing"], ["implementation"])
        self.assertEqual(row["tests"], [{"path": "tests/test_second.py", "line": 1}])

    def test_coverage_complete_report_is_per_id_and_includes_locations(self):
        code, report = self.run_check()
        self.assertEqual(code, 0, report)
        row = self.coverage(report)
        self.assertEqual(row["state"], "complete")
        self.assertEqual(row["missing"], [])
        self.assertEqual(row["implementations"], [{"path": "src/export.py", "line": 1}])
        self.assertEqual(row["tests"], [{"path": "tests/test_export.py", "line": 1}])
        self.assertEqual(row["definitions"], [{"path": "docs/requirements/export.md", "line": 3}])
        self.assertEqual(report["coverage_summary"],
                         {"complete": 1, "incomplete": 0, "ambiguous": 0, "aggregated": 0})
        self.assertEqual(report["semantic_verification"], "not_performed")
        self.assertFalse(report["tests_executed"])

    def test_coverage_test_association_does_not_count_as_implementation(self):
        self.write("src/export.py", "def export():\n    pass\n")
        self.write("tests/test_export.py", f"# @requirement {LINK}\n# @verifies {LINK}\ndef test_export():\n{TEST_BODY}")
        code, report = self.run_check()
        self.assertEqual(code, 1)
        row = self.coverage(report)
        self.assertEqual(row["missing"], ["implementation"])
        self.assertEqual(row["test_references"], [{"path": "tests/test_export.py", "line": 1}])
        self.assertEqual(row["tests"], [{"path": "tests/test_export.py", "line": 2}])

    def test_coverage_test_association_does_not_count_as_verification(self):
        self.write("tests/test_export.py", f"# @requirement {LINK}\ndef test_observed_behavior():\n    pass\n")
        code, report = self.run_check()
        self.assertEqual(code, 1)
        self.assertEqual(self.coverage(report)["missing"], ["test"])

    def test_coverage_verifies_in_product_source_is_not_a_test(self):
        self.write("tests/test_export.py", "def test_export():\n    pass\n")
        self.write("src/export.py", f"# @requirement {LINK}\n# @verifies {LINK}\ndef export():\n    pass\n")
        code, report = self.run_check()
        self.assertEqual(code, 1)
        self.assertIn("invalid_test_location", self.codes(report))
        self.assertEqual(self.coverage(report)["tests"], [])

    def test_coverage_test_named_file_in_src_is_classified_as_test(self):
        self.write("src/export.py", "def export():\n    pass\n")
        self.write("src/test_export.py", f"# @requirement {LINK}\ndef test_export():\n    pass\n")
        code, report = self.run_check()
        self.assertEqual(code, 1)
        self.assertEqual(self.coverage(report)["implementations"], [])

    def test_coverage_custom_test_source_is_scanned_even_with_source_filter(self):
        self.write("checks/boundary.py", f"# @verifies {LINK}\ndef test_boundary():\n{TEST_BODY}")
        code, report = self.run_check("--source", "src", "--test-source", "checks")
        self.assertEqual(code, 0, report)
        self.assertEqual(self.coverage(report)["tests"], [{"path": "checks/boundary.py", "line": 1}])
        self.assertEqual(report["scope"]["test_sources"], ["checks"])

    def test_coverage_missing_explicit_test_source_is_configuration_error(self):
        code, report = self.run_check("--test-source", "does-not-exist")
        self.assertEqual(code, 2)
        self.assertIn("configuration_error", self.codes(report))

    def test_coverage_explicit_test_source_cannot_bypass_skipped_directories(self):
        self.write("build/tests/test_export.py", f'# @verifies {LINK}\n')
        for source in ("build", "build/tests", "build/tests/test_export.py"):
            with self.subTest(source=source):
                code, report = self.run_check("--source", "src", "--test-source", source)
                self.assertEqual(code, 1, report)
                self.assertEqual(self.coverage(report)["tests"], [])
                self.assertEqual(self.coverage(report)["missing"], ["test"])

    def test_coverage_explicit_test_files_override_name_detection(self):
        self.write("checks/boundary.py", f"# @verifies {LINK}\ndef test_boundary():\n{TEST_BODY}")
        code, report = self.run_check("--source", "src", "--test-source", "checks/boundary.py")
        self.assertEqual(code, 0, report)
        self.assertEqual(report["scope"]["test_detection"], "explicit")
        self.assertEqual(self.coverage(report)["tests"], [{"path": "checks/boundary.py", "line": 1}])
        code, report = self.run_check("--test-source", "checks/boundary.py")
        self.assertEqual(code, 1)
        self.assertIn("invalid_test_location", self.codes(report))
        self.assertEqual(self.coverage(report)["tests"], [{"path": "checks/boundary.py", "line": 1}])

    def test_coverage_conventional_test_names_are_not_implementation(self):
        self.write("src/export.py", "")
        for filename in ("__tests__/export.py", "src/export_test.go", "src/export.test.ts", "src/export.spec.js", "src/ExportTests.cs"):
            with self.subTest(filename=filename):
                prefix = "#" if filename.endswith(".py") else "//"
                path = self.write(filename, f"{prefix} @requirement {LINK}\n")
                code, report = self.run_check()
                self.assertEqual(code, 1)
                self.assertEqual(self.coverage(report)["implementations"], [])
                self.assertEqual(self.coverage(report)["test_references"], [{"path": filename, "line": 1}])
                path.unlink()

    def test_legacy_markdown_link_cannot_fill_an_edge(self):
        link = self.second_requirement()
        self.write("src/second.py",
                   f"# @requirement [REQ-EXPORT-002](../docs/requirements/second.md#req-export-002)\n")
        self.write("tests/test_second.py", f"# @verifies {link}\ndef test_second():\n{TEST_BODY}")
        code, report = self.run_check()
        self.assertEqual(code, 1)
        self.assertIn("invalid_marker", self.codes(report))
        row = self.coverage(report, "REQ-EXPORT-002")
        self.assertEqual(row["implementations"], [])
        self.assertEqual(row["missing"], ["implementation"])

    def test_coverage_duplicate_id_is_ambiguous_not_complete(self):
        self.write("docs/requirements/duplicate.md", AGREED)
        code, report = self.run_check()
        self.assertEqual(code, 1)
        row = self.coverage(report)
        self.assertEqual(row["state"], "ambiguous")
        self.assertEqual(len(row["definitions"]), 2)
        self.assertEqual(row["implementations"], [])
        self.assertEqual(row["tests"], [])

    def test_missing_test_is_an_error_for_any_requirement(self):
        link = self.second_requirement()
        self.write("src/second.py", f"# @requirement {link}\n")
        code, report = self.run_check()
        self.assertEqual(code, 1)
        row = self.coverage(report, "REQ-EXPORT-002")
        self.assertEqual(row["state"], "incomplete")
        self.assertEqual(row["missing"], ["test"])
        issues = [d for d in report["diagnostics"] if d["code"] == "missing_test"]
        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0]["severity"], "error")

    def test_agent_worktrees_are_skipped_by_default(self):
        # A nested agent worktree duplicates the corpus and the sources; the
        # default skip must keep it out of the scan without an explicit --exclude.
        self.write(".agents/worktrees/dsh-abc/docs/requirements/export.md", AGREED)
        self.write(".agents/worktrees/dsh-abc/tests/test_export.py",
                   f"# @verifies {LINK}\ndef test_export():\n{TEST_BODY}")
        code, report = self.run_check()
        self.assertEqual(code, 0, report["diagnostics"])
        self.assertEqual([d for d in report["diagnostics"] if "REQ-EXPORT" in (d.get("message") or "")], [])
        self.assertIn(".agents/worktrees", report["excluded_directories"])

    def test_coverage_excluded_test_leaves_a_visible_gap(self):
        code, report = self.run_check("--exclude", "tests/**")
        self.assertEqual(code, 1)
        self.assertEqual(self.coverage(report)["missing"], ["test"])
        self.assertIn("tests/test_export.py", report["excluded_files"])

    def test_nx_cache_directory_is_skipped(self):
        # Build-cache copies could credit markers for sources that are not in
        # the build; the cache must never be scanned.
        self.write("src/web/.nx/cache/1/release/dcap/assets/styles/tags.css",
                   "/* @requirement REQ-EXPORT-999 */\n")
        code, report = self.run_check()
        self.assertEqual(code, 0, report["diagnostics"])
        self.assertIn(".nx", report["excluded_directories"])
        code, report = self.run_check("--source", "src/export.py", "--source", "tests/test_export.py",
                                      "--source", "src/web/.nx")
        self.assertEqual(code, 0, report["diagnostics"])

    def test_release_build_directory_is_skipped(self):
        # Build copies could credit markers for sources that are not in the
        # build; the build output must never be scanned.
        self.write("src/web/release/dcap/assets/styles/tags.css",
                   "/* @requirement REQ-EXPORT-999 */\n")
        code, report = self.run_check()
        self.assertEqual(code, 0, report["diagnostics"])
        self.assertIn("release", report["excluded_directories"])
        code, report = self.run_check("--source", "src/export.py", "--source", "tests/test_export.py",
                                      "--source", "src/web/release")
        self.assertEqual(code, 0, report["diagnostics"])

    def test_coverage_text_output_shows_errors_without_successful_requirements(self):
        self.second_requirement()
        result = subprocess.run([sys.executable, str(SCRIPT), "--root", str(self.root)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 1)
        self.assertIn("docs/requirements/second.md:3: error [missing_implementation] REQ-EXPORT-002:", result.stdout)
        self.assertIn("docs/requirements/second.md:3: error [missing_test] REQ-EXPORT-002:", result.stdout)
        self.assertNotIn("REQ-EXPORT-001", result.stdout)
        self.assertNotIn("implementations:", result.stdout)
        self.assertNotIn("tests/test_export.py", result.stdout)
        self.assertNotIn("Scan scope:", result.stdout)

    def test_valid_implementation_and_test_links_are_reported_without_mutation(self):
        before = {str(p): p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        code, report = self.run_check()
        self.assertEqual(code, 0, report)
        self.assertEqual(report["links"], {"requirement": 1, "verifies": 1})
        self.assertEqual(report["diagnostics"], [])
        self.assertEqual(before, {str(p): p.read_bytes() for p in self.root.rglob("*") if p.is_file()})

    def test_unknown_requirement_id_is_error(self):
        self.write("src/export.py", "# @requirement REQ-EXPORT-999\ndef export():\n    pass\n")
        code, report = self.run_check()
        self.assertEqual(code, 1)
        self.assertIn("unknown_requirement", self.codes(report))
        self.assertEqual(self.coverage(report)["implementations"], [])

    def test_duplicate_requirement_definitions_fail_even_when_unreferenced(self):
        self.write("docs/requirements/duplicate.md", AGREED)
        code, report = self.run_check()
        self.assertEqual(code, 1)
        self.assertIn("duplicate_id", self.codes(report))

    def test_malformed_marker_is_not_silently_skipped(self):
        for marker in ["@requirement", "@requirement REQ-EXPORT-001 extra",
                       "@requirement [REQ-EXPORT-001](../docs/requirements/export.md#req-export-001)",
                       "@verifies req-export-001"]:
            with self.subTest(marker=marker):
                self.write("src/export.py", f"# {marker}\n")
                code, report = self.run_check()
                self.assertEqual(code, 1)
                self.assertIn("invalid_marker", self.codes(report))

    def test_python_strings_are_not_comments(self):
        self.write("src/export.py", 'text = """\n# @requirement broken\n"""\n' + f"# @requirement {LINK}\n")
        code, report = self.run_check()
        self.assertEqual(code, 0, report)
        self.assertEqual(report["links"]["requirement"], 1)

    def test_comment_markers_in_multiple_languages(self):
        for filename, content in {
            "export.ts": f"// @requirement {LINK}\n",
            "export.sql": f"-- @requirement {LINK}\n",
            "export.c": f"/* @requirement {LINK} */\n",
            "export.html": f"<!-- @requirement {LINK} -->\n",
        }.items():
            self.write("src/" + filename, content)
        code, report = self.run_check()
        self.assertEqual(code, 0, report)
        self.assertEqual(report["links"]["requirement"], 5)

    def test_examples_in_markdown_do_not_define_requirements(self):
        self.write("docs/requirements/examples.md", '# Examples\n\n```markdown\n' + AGREED + '\n```\n')
        code, report = self.run_check()
        self.assertEqual(code, 0, report)

    def test_html_comment_in_code_example_cannot_hide_real_duplicate(self):
        self.write("docs/requirements/duplicate.md", '# Example\n\n```html\n<!--\n```\n\n' + AGREED)
        code, report = self.run_check()
        self.assertEqual(code, 1)
        self.assertIn("duplicate_id", self.codes(report))

    @unittest.skipIf(hasattr(os, "geteuid") and os.geteuid() == 0, "root can read mode-000 directories")
    def test_unreadable_directory_is_not_silently_omitted(self):
        path = self.write("src/inaccessible/bad.py", "# @requirement broken\n").parent
        path.chmod(0)
        try:
            code, report = self.run_check()
        finally:
            path.chmod(0o700)
        self.assertEqual(code, 1)
        self.assertIn("unreadable_directory", self.codes(report))

    def test_adjacent_requirements_keep_their_own_ids(self):
        second = AGREED.replace("# Export\n", "").replace("REQ-EXPORT-001", "REQ-EXPORT-002")
        self.write("docs/requirements/export.md", AGREED + "\n" + second)
        link2 = "REQ-EXPORT-002"
        self.write("src/second.py", f"# @requirement {link2}\ndef second():\n    return True\n")
        self.write("tests/test_second.py", f"# @verifies {link2}\ndef test_second():\n    return True\n")
        code, report = self.run_check()
        self.assertEqual(code, 0, report["diagnostics"])
        states = {row["id"]: row["state"] for row in report["coverage"]}
        self.assertEqual(states, {"REQ-EXPORT-001": "complete", "REQ-EXPORT-002": "complete"})

    def test_moved_document_still_resolves_requirements_by_id(self):
        # Markers carry bare IDs, so moving a requirement document does not
        # break the links from code and tests.
        (self.root / "docs/requirements/export.md").rename(self.root / "docs/requirements/moved.md")
        code, report = self.run_check()
        self.assertEqual(code, 0, report["diagnostics"])
        self.assertEqual(self.coverage(report)["definitions"],
                         [{"path": "docs/requirements/moved.md", "line": 3}])

    def test_explicit_exclusions_are_reported_and_skipped(self):
        self.write("src/generated/output.py", "# @requirement invalid\n")
        code, report = self.run_check("--exclude", "src/generated/**")
        self.assertEqual(code, 0, report)
        self.assertIn("src/generated/output.py", report["excluded_files"])

    def test_nonexistent_scan_root_is_configuration_error(self):
        code, report = self.run_check("--source", "typo")
        self.assertEqual(code, 2)
        self.assertIn("configuration_error", self.codes(report))

    def test_empty_marker_scan_fails_for_uncovered_requirement(self):
        self.write("src/export.py", "def export():\n    pass\n")
        self.write("tests/test_export.py", "def test_export():\n    pass\n")
        code, report = self.run_check()
        self.assertEqual(code, 1)
        self.assertTrue({"no_links", "missing_implementation", "missing_test"} <= self.codes(report))


class IntegrationTestCoverageTests(unittest.TestCase):
    """Scenario sequence diagrams create integration-test duties per requirement."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.write("docs/requirements/scenario.md", SCENARIO_DOC)
        self.write("src/export.py", f"# @requirement {SCENARIO_LINK}\ndef export(rows):\n    return len(rows) <= 1000\n")

    def write(self, name, content):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def run_check(self, *args):
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "--root", str(self.root), "--format", "json", *args],
            capture_output=True, text=True, check=False,
        )
        self.assertIn(result.returncode, (0, 1, 2), result.stderr)
        self.assertTrue(result.stdout.startswith("{"), result.stderr or result.stdout)
        return result.returncode, json.loads(result.stdout)

    def codes(self, report):
        return {item["code"] for item in report["diagnostics"]}

    def coverage(self, report, identity="REQ-EXPORT-010"):
        return next(row for row in report["coverage"] if row["id"] == identity)

    def write_unit_test(self, path="tests/test_export.py", link=SCENARIO_LINK):
        self.write(path, f"# @verifies {link}\ndef test_export():\n{TEST_BODY}")

    def test_scenario_with_sequence_diagram_requires_integration_test(self):
        self.write_unit_test()
        code, report = self.run_check()
        self.assertEqual(code, 1)
        self.assertNotIn("missing_test", self.codes(report))
        row = self.coverage(report)
        self.assertEqual(row["state"], "incomplete")
        self.assertEqual(row["missing"], ["integration_test"])
        self.assertTrue(row["integration_required"])
        self.assertFalse(row["integration_exempt"])
        self.assertEqual(row["integration_tests"], [])
        error = next(d for d in report["diagnostics"] if d["code"] == "missing_integration_test")
        self.assertEqual((error["path"], error["line"], error["severity"]),
                         ("docs/requirements/scenario.md", 13, "error"))
        result = subprocess.run([sys.executable, str(SCRIPT), "--root", str(self.root)],
                                capture_output=True, text=True)
        self.assertIn("docs/requirements/scenario.md:13: error [missing_integration_test] REQ-EXPORT-010:", result.stdout)

    def test_scenario_without_sequence_diagram_creates_no_integration_duty(self):
        self.write("docs/requirements/scenario.md", C4_SCENARIO_DOC)
        self.write_unit_test()
        code, report = self.run_check()
        self.assertEqual(code, 0, report["diagnostics"])
        row = self.coverage(report)
        self.assertFalse(row["integration_required"])
        self.assertEqual((row["state"], row["missing"]), ("complete", []))

    def test_tilde_fenced_sequence_diagram_creates_duty(self):
        self.write("docs/requirements/scenario.md",
                   SCENARIO_DOC.replace("```mermaid", "~~~mermaid").replace("```", "~~~"))
        self.write_unit_test()
        code, report = self.run_check()
        self.assertEqual(code, 1)
        self.assertIn("missing_integration_test", self.codes(report))
        self.assertTrue(self.coverage(report)["integration_required"])

    def test_blockquoted_diagram_does_not_create_duty(self):
        self.write("docs/requirements/scenario.md",
                   SCENARIO_DOC.replace("```mermaid\nsequenceDiagram", "> ```mermaid\n> sequenceDiagram")
                   .replace("\n```\n", "\n> ```\n"))
        self.write_unit_test()
        code, report = self.run_check()
        self.assertEqual(code, 0, report["diagnostics"])
        self.assertFalse(self.coverage(report)["integration_required"])

    def test_general_rules_section_is_not_affected_by_another_scenarios_diagram(self):
        self.write("docs/requirements/mixed.md", MIXED_DOC)
        self.write("src/general.py", f"# @requirement {MIXED_LINK_020}\ndef general():\n    return True\n")
        self.write("src/scenario.py", f"# @requirement {MIXED_LINK_021}\ndef scenario_rule():\n    return True\n")
        self.write("tests/test_general.py", f"# @verifies {MIXED_LINK_020}\ndef test_general():\n    assert general() is True\n")
        self.write("tests/test_scenario.py", f"# @verifies {MIXED_LINK_021}\ndef test_scenario_rule():\n    assert scenario_rule() is True\n")
        code, report = self.run_check()
        self.assertEqual(code, 1)
        general = self.coverage(report, "REQ-EXPORT-020")
        self.assertFalse(general["integration_required"])
        self.assertEqual((general["state"], general["missing"]), ("complete", []))
        scenario = self.coverage(report, "REQ-EXPORT-021")
        self.assertTrue(scenario["integration_required"])
        self.assertEqual(scenario["missing"], ["integration_test"])

    def test_exemption_line_lifts_integration_duty(self):
        for line in (EXEMPTION, "Integration test: not required (verified through the Web UI only).",
                     "**Интеграционный тест**: **не требуется**"):
            with self.subTest(line=line):
                self.write("docs/requirements/scenario.md",
                           SCENARIO_DOC.replace("Reject an export above the agreed limit.",
                                                f"{line}\n\nReject an export above the agreed limit."))
                self.write_unit_test()
                code, report = self.run_check()
                self.assertEqual(code, 0, report["diagnostics"])
                row = self.coverage(report)
                self.assertTrue(row["integration_required"])
                self.assertTrue(row["integration_exempt"])
                self.assertEqual((row["state"], row["missing"]), ("complete", []))

    def test_unknown_exemption_value_warns_and_keeps_duty(self):
        self.write("docs/requirements/scenario.md",
                   SCENARIO_DOC.replace("Reject an export above the agreed limit.",
                                        "Интеграционный тест: проверяется вручную.\n\nReject an export above the agreed limit."))
        self.write_unit_test()
        code, report = self.run_check()
        self.assertEqual(code, 1)
        self.assertIn("unknown_integration_exemption", self.codes(report))
        warning = next(d for d in report["diagnostics"] if d["code"] == "unknown_integration_exemption")
        self.assertEqual(warning["severity"], "warning")
        row = self.coverage(report)
        self.assertFalse(row["integration_exempt"])
        self.assertEqual(row["missing"], ["integration_test"])

    def test_ambiguous_exemption_lines_are_not_applied(self):
        self.write("docs/requirements/scenario.md",
                   SCENARIO_DOC.replace("Reject an export above the agreed limit.",
                                        "Интеграционный тест: не требуется (только Web-интерфейс).\n"
                                        "Интеграционный тест: не требуется (нет API-пути).\n\n"
                                        "Reject an export above the agreed limit."))
        self.write_unit_test()
        code, report = self.run_check()
        self.assertEqual(code, 1)
        self.assertIn("ambiguous_integration_exemption", self.codes(report))
        self.assertNotIn("unknown_integration_exemption", self.codes(report))
        row = self.coverage(report)
        self.assertFalse(row["integration_exempt"])
        self.assertEqual(row["missing"], ["integration_test"])

    def test_verifies_in_integration_directory_goes_to_integration_edge(self):
        for path, link in (("testing/integration/test_export.py", INTEGRATION_SCENARIO_LINK),
                           ("testing/integrational/test_export.py", INTEGRATION_SCENARIO_LINK),
                           ("Testing/Integrational/test_export.py", INTEGRATION_SCENARIO_LINK),
                           ("tests/integration/test_export.py", INTEGRATION_SCENARIO_LINK)):
            with self.subTest(path=path):
                self.write_unit_test()
                self.write(path, f"# @verifies {link}\ndef test_export_via_api():\n{TEST_BODY}")
                code, report = self.run_check()
                self.assertEqual(code, 0, report["diagnostics"])
                row = self.coverage(report)
                self.assertEqual(row["tests"], [{"path": "tests/test_export.py", "line": 1}])
                self.assertEqual(row["integration_tests"], [{"path": path, "line": 1}])
                self.assertEqual(row["missing"], [])
                self.assertEqual(row["state"], "complete")
                self.write(path, "")

    def test_integration_marker_is_not_credited_as_unit_test(self):
        self.write("testing/integration/test_export.py", f"# @verifies {INTEGRATION_SCENARIO_LINK}\ndef test_export_via_api():\n{TEST_BODY}")
        code, report = self.run_check()
        self.assertEqual(code, 1)
        row = self.coverage(report)
        self.assertEqual(row["integration_tests"], [{"path": "testing/integration/test_export.py", "line": 1}])
        self.assertEqual(row["tests"], [])
        self.assertEqual(row["missing"], ["test"])

    def test_missing_unit_and_integration_tests_are_reported_independently(self):
        for unit, integration, expected_missing in ((False, False, ["test", "integration_test"]),
                                                    (True, False, ["integration_test"]),
                                                    (False, True, ["test"])):
            with self.subTest(unit=unit, integration=integration):
                if unit:
                    self.write_unit_test()
                else:
                    self.write("tests/test_export.py", "def test_export():\n    pass\n")
                if integration:
                    self.write("testing/integration/test_export.py",
                               f"# @verifies {INTEGRATION_SCENARIO_LINK}\ndef test_export_via_api():\n{TEST_BODY}")
                else:
                    self.write("testing/integration/test_export.py", "def test_export_via_api():\n    pass\n")
                code, report = self.run_check()
                self.assertEqual(code, 1)
                row = self.coverage(report)
                self.assertEqual(row["missing"], expected_missing)
                self.assertEqual({d["code"] for d in report["diagnostics"] if d["code"].startswith("missing_")},
                                 {f"missing_{role}" for role in expected_missing})
                self.write("tests/test_export.py", "")
                self.write("testing/integration/test_export.py", "")

    def test_integration_test_source_replaces_directory_convention(self):
        self.write("checks/test_boundary.py", f"# @verifies {SCENARIO_LINK}\ndef test_boundary():\n{TEST_BODY}")
        code, report = self.run_check()
        self.assertEqual(code, 1)
        self.assertEqual(report["scope"]["integration_test_detection"], "conventional_integration_dir")
        row = self.coverage(report)
        self.assertEqual(row["integration_tests"], [])
        self.assertEqual(row["missing"], ["integration_test"])
        code, report = self.run_check("--integration-test-source", "checks")
        self.assertEqual(code, 1)
        self.assertEqual(report["scope"]["integration_test_detection"], "explicit")
        self.assertEqual(report["scope"]["integration_test_sources"], ["checks"])
        row = self.coverage(report)
        self.assertEqual(row["integration_tests"], [{"path": "checks/test_boundary.py", "line": 1}])
        self.assertEqual(row["tests"], [])
        self.assertEqual(row["missing"], ["test"])

    def test_invalid_integration_test_source_is_configuration_error(self):
        code, report = self.run_check("--integration-test-source", "does-not-exist")
        self.assertEqual(code, 2)
        self.assertIn("configuration_error", self.codes(report))


class AggregationTests(unittest.TestCase):
    """Aggregator requirements delegate their duties to listed sub-requirements."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.write("docs/requirements/passage.md", AGGREGATOR_DOC)

    def write(self, name, content):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def run_check(self, *args):
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "--root", str(self.root), "--format", "json", *args],
            capture_output=True, text=True, check=False,
        )
        self.assertIn(result.returncode, (0, 1, 2), result.stderr)
        self.assertTrue(result.stdout.startswith("{"), result.stderr or result.stdout)
        return result.returncode, json.loads(result.stdout)

    def codes(self, report):
        return {item["code"] for item in report["diagnostics"]}

    def coverage(self, report, identity="REQ-PASS-001"):
        return next(row for row in report["coverage"] if row["id"] == identity)

    def wire_children(self):
        self.write("src/first.py", f"# @requirement {SUB_LINK_A}\ndef first():\n    return True\n")
        self.write("src/second.py", f"# @requirement {SUB_LINK_B}\ndef second():\n    return True\n")
        self.write("tests/test_first.py", f"# @verifies {SUB_LINK_A}\ndef test_first():\n    assert first() is True\n")
        self.write("tests/test_second.py", f"# @verifies {SUB_LINK_B}\ndef test_second():\n    assert second() is True\n")

    def test_aggregator_with_two_nested_children_is_aggregated(self):
        self.wire_children()
        code, report = self.run_check()
        self.assertEqual(code, 0, report["diagnostics"])
        row = self.coverage(report)
        self.assertEqual(row["state"], "aggregated")
        self.assertEqual(row["aggregates"], ["REQ-PASS-001A", "REQ-PASS-001B"])
        self.assertEqual(row["missing"], [])
        self.assertEqual(row["definitions"],
                         [{"path": "docs/requirements/passage.md", "line": 3}])
        for identity in ("REQ-PASS-001A", "REQ-PASS-001B"):
            child = self.coverage(report, identity)
            self.assertEqual((child["state"], child["missing"], child["aggregates"]), ("complete", [], []))
        self.assertEqual(report["coverage_summary"],
                         {"complete": 2, "incomplete": 0, "ambiguous": 0, "aggregated": 1})

    def test_aggregation_line_accepts_markup_english_and_trailing_period(self):
        for line in (AGGREGATION_LINE,
                     "**Юнит-тесты**: на подпунктах (REQ-PASS-001A,REQ-PASS-001B)",
                     "Unit tests: on sub-requirements (REQ-PASS-001A, REQ-PASS-001B)."):
            with self.subTest(line=line):
                self.write("docs/requirements/passage.md", AGGREGATOR_DOC.replace(AGGREGATION_LINE, line))
                self.wire_children()
                code, report = self.run_check()
                self.assertEqual(code, 0, report["diagnostics"])
                row = self.coverage(report)
                self.assertEqual((row["state"], row["aggregates"]),
                                 ("aggregated", ["REQ-PASS-001A", "REQ-PASS-001B"]))

    def test_aggregation_list_with_unknown_id_is_an_error(self):
        self.write("docs/requirements/passage.md", AGGREGATOR_DOC.replace(
            "(REQ-PASS-001A, REQ-PASS-001B)", "(REQ-PASS-001A, REQ-PASS-009Z)"))
        self.wire_children()
        code, report = self.run_check()
        self.assertEqual(code, 1)
        issues = [d for d in report["diagnostics"] if d["code"] == "aggregation_target_missing"]
        self.assertEqual([(d["path"], d["line"], d["severity"]) for d in issues],
                         [("docs/requirements/passage.md", 3, "error")])
        row = self.coverage(report)
        self.assertEqual((row["state"], row["aggregates"], row["missing"]),
                         ("aggregated", ["REQ-PASS-001A", "REQ-PASS-009Z"], []))

    def test_child_defined_outside_the_aggregator_section_warns(self):
        self.write("docs/requirements/passage.md", OUTSIDE_DOC)
        self.write("src/first.py", f"# @requirement {SUB_LINK_A}\ndef first():\n    return True\n")
        self.write("tests/test_first.py", f"# @verifies {SUB_LINK_A}\ndef test_first():\n    assert first() is True\n")
        code, report = self.run_check()
        self.assertEqual(code, 0, report["diagnostics"])
        issues = [d for d in report["diagnostics"] if d["code"] == "aggregation_target_outside_section"]
        self.assertEqual([(d["path"], d["line"], d["severity"]) for d in issues],
                         [("docs/requirements/passage.md", 3, "warning")])
        row = self.coverage(report)
        self.assertEqual((row["state"], row["aggregates"]), ("aggregated", ["REQ-PASS-001A"]))
        self.assertEqual(self.coverage(report, "REQ-PASS-001A")["state"], "complete")

    def test_verifies_on_aggregator_warns_but_link_is_recorded(self):
        self.wire_children()
        self.write("src/entry.py", f"# @requirement {AGGREGATOR_LINK}\ndef entry():\n    return True\n")
        self.write("tests/test_entry.py", f"# @verifies {AGGREGATOR_LINK}\ndef test_entry():\n    assert entry() is True\n")
        code, report = self.run_check()
        self.assertEqual(code, 0, report["diagnostics"])
        issues = [d for d in report["diagnostics"] if d["code"] == "verifies_on_aggregator"]
        self.assertEqual([(d["path"], d["line"], d["severity"]) for d in issues],
                         [("tests/test_entry.py", 1, "warning")])
        row = self.coverage(report)
        self.assertEqual((row["state"], row["missing"]), ("aggregated", []))
        self.assertEqual(row["tests"], [{"path": "tests/test_entry.py", "line": 1}])
        self.assertEqual(row["implementations"], [{"path": "src/entry.py", "line": 1}])

    def test_unrecognized_aggregation_line_warns_and_keeps_normal_duties(self):
        self.write("docs/requirements/passage.md", AGGREGATOR_DOC.replace(AGGREGATION_LINE, "Юнит-тесты: потом."))
        self.wire_children()
        self.write("src/entry.py", f"# @requirement {AGGREGATOR_LINK}\ndef entry():\n    return True\n")
        code, report = self.run_check()
        self.assertEqual(code, 1)
        self.assertIn("unknown_aggregation_line", self.codes(report))
        self.assertIn("missing_test", self.codes(report))
        warning = next(d for d in report["diagnostics"] if d["code"] == "unknown_aggregation_line")
        self.assertEqual((warning["path"], warning["line"], warning["severity"]),
                         ("docs/requirements/passage.md", 3, "warning"))
        row = self.coverage(report)
        self.assertEqual((row["state"], row["missing"], row["aggregates"]), ("incomplete", ["test"], []))

    def test_aggregator_group_is_integration_covered_by_subrequirement_markers(self):
        # Group integration coverage (the aggregator owes it, the sub-requirements
        # do not): integration markers on the listed sub-requirements cover the
        # group, so the aggregator under the sequence diagram stays aggregated.
        # The scenario document replaces the default corpus for this case.
        self.write("docs/requirements/passage.md", "")
        self.write("docs/requirements/scenario.md", AGGREGATOR_SCENARIO_DOC)
        self.write("src/first.py", f"# @requirement {SCENARIO_SUB_LINK_A}\ndef first():\n    return True\n")
        self.write("src/second.py", f"# @requirement {SCENARIO_SUB_LINK_B}\ndef second():\n    return True\n")
        self.write("tests/test_first.py", f"# @verifies {SCENARIO_SUB_LINK_A}\ndef test_first():\n    assert first() is True\n")
        self.write("tests/test_second.py", f"# @verifies {SCENARIO_SUB_LINK_B}\ndef test_second():\n    assert second() is True\n")
        self.write("testing/integration/test_pass.py",
                   f"# @verifies {SCENARIO_SUB_LINK_A_INTEGRATION}\ndef test_first_via_api():\n    assert first() is True\n"
                   f"# @verifies {SCENARIO_SUB_LINK_B_INTEGRATION}\ndef test_second_via_api():\n    assert second() is True\n")
        code, report = self.run_check()
        self.assertEqual(code, 0, report["diagnostics"])
        row = self.coverage(report)
        self.assertEqual(row["state"], "aggregated")
        self.assertTrue(row["integration_required"])
        self.assertFalse(row["integration_exempt"])
        self.assertEqual(row["missing"], [])
        self.assertNotIn("missing_integration_test", self.codes(report))
        child = self.coverage(report, "REQ-PASS-001A")
        self.assertEqual((child["state"], child["missing"]), ("complete", []))
        self.assertTrue(child["integration_required"])

    def test_nested_aggregators_apply_the_same_rules(self):
        self.write("docs/requirements/passage.md", NESTED_AGGREGATOR_DOC)
        self.write("src/leaf_one.py", f"# @requirement {LEAF_LINK_ONE}\ndef leaf_one():\n    return True\n")
        self.write("src/leaf_two.py", f"# @requirement {LEAF_LINK_TWO}\ndef leaf_two():\n    return True\n")
        self.write("tests/test_leaves.py",
                   f"# @verifies {LEAF_LINK_ONE}\ndef test_leaf_one():\n    assert leaf_one() is True\n"
                   f"# @verifies {LEAF_LINK_TWO}\ndef test_leaf_two():\n    assert leaf_two() is True\n")
        code, report = self.run_check()
        self.assertEqual(code, 0, report["diagnostics"])
        self.assertEqual(self.coverage(report, "REQ-PASS-001")["state"], "aggregated")
        self.assertEqual(self.coverage(report, "REQ-PASS-001")["aggregates"], ["REQ-PASS-001A"])
        self.assertEqual(self.coverage(report, "REQ-PASS-001A")["state"], "aggregated")
        self.assertEqual(self.coverage(report, "REQ-PASS-001A")["aggregates"], ["REQ-PASS-001A1", "REQ-PASS-001A2"])
        self.assertEqual({d["code"] for d in report["diagnostics"] if d["code"].startswith("aggregation")}, set())

    def test_sub_id_requirement_without_aggregation_line_is_ordinary(self):
        self.write("docs/requirements/passage.md",
                   AGREED.replace("REQ-EXPORT-001", "REQ-PASS-001A"))
        code, report = self.run_check()
        self.assertEqual(code, 1)
        row = self.coverage(report, "REQ-PASS-001A")
        self.assertEqual(row["aggregates"], [])
        self.assertEqual((row["state"], row["missing"]), ("incomplete", ["implementation", "test"]))
        self.assertEqual(self.codes(report) & {"unknown_aggregation_line", "aggregation_target_missing",
                                               "aggregation_target_outside_section"}, set())


class GroupIntegrationCoverageTests(unittest.TestCase):
    """An aggregator owes the group's integration coverage, sub-requirements none.

    Under a scenario section with a sequence diagram the aggregation group is
    covered when the aggregator or any listed sub-requirement keeps a valid
    integration test link. Sub-requirements never fail with
    missing_integration_test; a covered group only advises about sub-requirements
    that no integration test exercises.
    """

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.write("docs/requirements/scenario.md", AGGREGATOR_SCENARIO_DOC)
        self.write("src/first.py", f"# @requirement {SCENARIO_SUB_LINK_A}\ndef first():\n    return True\n")
        self.write("src/second.py", f"# @requirement {SCENARIO_SUB_LINK_B}\ndef second():\n    return True\n")
        self.write("tests/test_first.py", f"# @verifies {SCENARIO_SUB_LINK_A}\ndef test_first():\n    assert first() is True\n")
        self.write("tests/test_second.py", f"# @verifies {SCENARIO_SUB_LINK_B}\ndef test_second():\n    assert second() is True\n")

    def write(self, name, content):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def run_check(self, *args):
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "--root", str(self.root), "--format", "json", *args],
            capture_output=True, text=True, check=False,
        )
        self.assertIn(result.returncode, (0, 1, 2), result.stderr)
        self.assertTrue(result.stdout.startswith("{"), result.stderr or result.stdout)
        return result.returncode, json.loads(result.stdout)

    def codes(self, report):
        return {item["code"] for item in report["diagnostics"]}

    def coverage(self, report, identity="REQ-PASS-001"):
        return next(row for row in report["coverage"] if row["id"] == identity)

    def line_of(self, needle):
        lines = AGGREGATOR_SCENARIO_DOC.splitlines()
        return next(i + 1 for i, line in enumerate(lines) if line.startswith(needle))

    def write_child_integration_tests(self):
        self.write("testing/integration/test_pass.py",
                   f"# @verifies {SCENARIO_SUB_LINK_A_INTEGRATION}\ndef test_first_via_api():\n    assert first() is True\n"
                   f"# @verifies {SCENARIO_SUB_LINK_B_INTEGRATION}\ndef test_second_via_api():\n    assert second() is True\n")

    def test_group_covered_by_aggregator_integration_marker_is_valid(self):
        # A marker from an integration test file on the aggregator ID credits the
        # group's integration edge and raises no verifies_on_aggregator warning.
        self.write("testing/integration/test_pass.py",
                   f"# @verifies {AGGREGATOR_SCENARIO_LINK_INTEGRATION}\ndef test_pass_via_api():\n    assert first() is True\n")
        code, report = self.run_check()
        self.assertEqual(code, 0, report["diagnostics"])
        row = self.coverage(report)
        self.assertEqual((row["state"], row["missing"]), ("aggregated", []))
        self.assertTrue(row["integration_required"])
        self.assertEqual(row["integration_tests"], [{"path": "testing/integration/test_pass.py", "line": 1}])
        self.assertNotIn("verifies_on_aggregator", self.codes(report))
        self.assertNotIn("missing_integration_test", self.codes(report))
        # Both sub-requirements lack integration edges of their own inside the
        # covered group; the advice is issued once for the aggregator and lists
        # both of them.
        advised = [d for d in report["diagnostics"] if d["code"] == "subitem_not_integration_covered"]
        self.assertEqual([(d["path"], d["line"], d["severity"]) for d in advised],
                         [("docs/requirements/scenario.md", self.line_of("### REQ-PASS-001 "), "warning")])
        self.assertIn("REQ-PASS-001A", advised[0]["message"])
        self.assertIn("REQ-PASS-001B", advised[0]["message"])

    def test_uncovered_group_errors_on_the_aggregator_only(self):
        code, report = self.run_check()
        self.assertEqual(code, 1)
        row = self.coverage(report)
        self.assertEqual((row["state"], row["missing"]), ("incomplete", ["integration_test"]))
        self.assertEqual(row["integration_tests"], [])
        errors = [d for d in report["diagnostics"] if d["code"] == "missing_integration_test"]
        self.assertEqual([(d["path"], d["line"], d["severity"]) for d in errors],
                         [("docs/requirements/scenario.md", self.line_of("### REQ-PASS-001 "), "error")])
        # Sub-requirements keep no integration duty and get no advice while the
        # group is uncovered: the aggregator carries the whole obligation.
        self.assertNotIn("subitem_not_integration_covered", self.codes(report))
        for child in ("REQ-PASS-001A", "REQ-PASS-001B"):
            self.assertEqual((self.coverage(report, child)["state"], self.coverage(report, child)["missing"]),
                             ("complete", []))
            self.assertEqual(self.coverage(report, child)["integration_tests"], [])

    def test_uncovered_group_reports_only_the_aggregator_error(self):
        code, report = self.run_check()
        self.assertEqual(code, 1)
        self.assertEqual([(d["code"], d["path"], d["line"], d["severity"]) for d in report["diagnostics"]],
                         [("missing_integration_test", "docs/requirements/scenario.md",
                           self.line_of("### REQ-PASS-001 "), "error")])

    def test_covered_group_advises_about_subrequirement_without_own_marker(self):
        self.write("testing/integration/test_pass.py",
                   f"# @verifies {SCENARIO_SUB_LINK_A_INTEGRATION}\ndef test_first_via_api():\n    assert first() is True\n")
        code, report = self.run_check()
        self.assertEqual(code, 0, report["diagnostics"])
        row = self.coverage(report)
        self.assertEqual((row["state"], row["missing"]), ("aggregated", []))
        advised = [d for d in report["diagnostics"] if d["code"] == "subitem_not_integration_covered"]
        self.assertEqual([(d["path"], d["line"], d["severity"]) for d in advised],
                         [("docs/requirements/scenario.md", self.line_of("### REQ-PASS-001 "), "warning")])
        self.assertIn("REQ-PASS-001B", advised[0]["message"])
        covered = self.coverage(report, "REQ-PASS-001A")
        self.assertEqual(covered["integration_tests"], [{"path": "testing/integration/test_pass.py", "line": 1}])
        self.assertEqual((covered["state"], covered["missing"]), ("complete", []))

    def test_exempt_subrequirement_gets_no_advice_in_covered_group(self):
        self.write("docs/requirements/scenario.md", AGGREGATOR_SCENARIO_DOC.replace(
            "#### REQ-PASS-001B — Second rule\n\nSecond rule.",
            "#### REQ-PASS-001B — Second rule\n\n" + EXEMPTION + "\n\nSecond rule."))
        self.write("testing/integration/test_pass.py",
                   f"# @verifies {SCENARIO_SUB_LINK_A_INTEGRATION}\ndef test_first_via_api():\n    assert first() is True\n")
        code, report = self.run_check()
        self.assertEqual(code, 0, report["diagnostics"])
        self.assertNotIn("subitem_not_integration_covered", self.codes(report))
        exempt = self.coverage(report, "REQ-PASS-001B")
        self.assertTrue(exempt["integration_exempt"])
        self.assertEqual((exempt["state"], exempt["missing"]), ("complete", []))

    def test_exempt_aggregator_lifts_group_duty_and_subrequirement_advice(self):
        self.write("docs/requirements/scenario.md", AGGREGATOR_SCENARIO_DOC.replace(
            "### REQ-PASS-001 — Passage rules\n\nЮнит-тесты: на подпунктах (REQ-PASS-001A, REQ-PASS-001B).",
            "### REQ-PASS-001 — Passage rules\n\n" + EXEMPTION +
            "\n\nЮнит-тесты: на подпунктах (REQ-PASS-001A, REQ-PASS-001B)."))
        code, report = self.run_check()
        self.assertEqual(code, 0, report["diagnostics"])
        row = self.coverage(report)
        self.assertEqual((row["state"], row["missing"]), ("aggregated", []))
        self.assertTrue(row["integration_required"])
        self.assertTrue(row["integration_exempt"])
        self.assertNotIn("missing_integration_test", self.codes(report))
        self.assertNotIn("subitem_not_integration_covered", self.codes(report))

    def test_unit_verifies_on_aggregator_still_warns_under_covered_group(self):
        self.write_child_integration_tests()
        self.write("tests/test_entry.py", f"# @verifies {AGGREGATOR_SCENARIO_LINK}\ndef test_entry():\n    assert first() is True\n")
        code, report = self.run_check()
        self.assertEqual(code, 0, report["diagnostics"])
        issues = [d for d in report["diagnostics"] if d["code"] == "verifies_on_aggregator"]
        self.assertEqual([(d["path"], d["line"], d["severity"]) for d in issues],
                         [("tests/test_entry.py", 1, "warning")])
        row = self.coverage(report)
        self.assertEqual((row["state"], row["missing"]), ("aggregated", []))
        self.assertEqual(row["tests"], [{"path": "tests/test_entry.py", "line": 1}])

    def test_undecomposed_requirement_keeps_personal_integration_duty(self):
        # A requirement without an aggregation line and not listed by any
        # aggregator still owes its own integration test under the diagram.
        self.write("docs/requirements/scenario.md", PLAIN_SCENARIO_DOC)
        self.write("src/plain.py", f"# @requirement {PLAIN_SCENARIO_LINK}\ndef plain():\n    return True\n")
        self.write("tests/test_plain.py", f"# @verifies {PLAIN_SCENARIO_LINK}\ndef test_plain():\n    assert plain() is True\n")
        self.write_child_integration_tests()
        code, report = self.run_check()
        self.assertEqual(code, 1)
        plain_line = next(i + 1 for i, line in enumerate(PLAIN_SCENARIO_DOC.splitlines())
                          if line.startswith("#### REQ-PASS-040"))
        plain = self.coverage(report, "REQ-PASS-040")
        self.assertEqual((plain["state"], plain["missing"]), ("incomplete", ["integration_test"]))
        self.assertFalse(plain["aggregates"])
        errors = [d for d in report["diagnostics"] if d["code"] == "missing_integration_test"]
        self.assertEqual([(d["path"], d["line"], d["severity"]) for d in errors],
                         [("docs/requirements/scenario.md", plain_line, "error")])
        # The covered group keeps the aggregator aggregated and silent.
        self.assertEqual((self.coverage(report)["state"], self.coverage(report)["missing"]), ("aggregated", []))


if __name__ == "__main__":
    unittest.main()
