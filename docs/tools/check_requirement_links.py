#!/usr/bin/env python3
"""Validate requirement links and reverse coverage per ID.

Python 3.10+; third-party libraries are not required.
See the maintain-requirements skill (maintain_requirements.md) for the supported protocol
and review boundary.
"""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import fnmatch
import io
import json
import os
from pathlib import Path
import re
import tokenize


ID = r"REQ-[A-Z0-9]+(?:-[A-Z0-9]+)+"
HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+?)\s*#*\s*$")
DECLARATION = re.compile(rf"^\*{{0,2}}`?({ID})`?\*{{0,2}}(?=$|[\s:—–-])")
MARKER = re.compile(r"@(requirement|verifies)\b")
# Markers carry the bare requirement ID; resolution goes through the scanned
# requirements corpus by heading definition, not through document paths or
# HTML anchors.
LINK = re.compile(rf"^@(requirement|verifies)\s+({ID})\s*$")
COMMENT = re.compile(r"^\s*(?://|\#|--|/\*|\*|<!--)\s*(.*?)\s*(?:\*/|-->)?\s*$")
DEFAULT_EXTENSIONS = set(".py .pyi .js .jsx .ts .tsx .mjs .cjs .java .c .h .cc .cpp .hpp .cs .go .rs .kt .kts .swift .scala .php .rb .sh .bash .zsh .sql .yaml .yml .toml .tf .html .htm .xml .vue .svelte .css .scss .less .lua .r .R .ex .exs .erl .hs .fs .fsx .ps1".split())
# .nx and .angular are the Nx and Angular CLI build caches: their relocated
# copies of the sources must never be scanned or credited with markers.
DEFAULT_SKIP = {".git", ".hg", ".svn", "node_modules", ".venv", "venv", "__pycache__", "vendor", "dist", "build", "release", ".mypy_cache", ".pytest_cache", ".nx", ".angular"}
# Whole working copies of the project nested by agent harnesses (DSH worktrees)
# duplicate every source; scanning them from the project root would duplicate
# each diagnostic, so they are skipped by default just like vendor trees.
DEFAULT_EXCLUDED_DIRECTORIES = (".agents/worktrees",)
TEST_DIRECTORIES = {"test", "tests", "__tests__", "spec", "specs"}
INTEGRATION_TEST_DIRECTORIES = {"integration", "integrational"}


def is_default_excluded(relative: Path) -> bool:
    return any(relative.parts[:len(Path(excluded).parts)] == Path(excluded).parts
               for excluded in DEFAULT_EXCLUDED_DIRECTORIES)
SEQUENCE_DIAGRAM = re.compile(r"(?<![A-Za-z])sequenceDiagram(?![A-Za-z])")
EXEMPTION = re.compile(r"^\s*(?:\*\*)?(?:Интеграционный тест|Integration test)(?:\*\*)?\s*:\s*(.+?)\s*$", re.I)
NOT_REQUIRED = re.compile(r"^(?:не\s+требуется|not\s+required)(?=$|[^а-яёa-z])")
# An aggregator requirement decomposes into sub-requirements: its body carries an
# aggregation line listing the sub-requirement IDs, and the aggregator itself
# carries no unit-test duties. Under a scenario section with a sequence diagram
# the aggregator keeps the group's integration-test duty instead: the group is
# covered when the aggregator or any listed sub-requirement carries an
# integration test link, while the sub-requirements never carry the duty
# personally. Only an explicit comma-separated list of IDs is supported; ranges
# between IDs are deliberately not parsed.
AGGREGATION = re.compile(r"^\s*(?:\*\*)?(?:Юнит-тесты|Unit tests)(?:\*\*)?\s*:\s*(.+?)\s*$", re.I)
AGGREGATION_LIST = re.compile(
    r"^(?:\*\*)?\s*(?:на\s+подпунктах|on\s+sub-requirements)\s*(?:\*\*)?\s*\((.+)\)\s*(?:\*\*)?\s*\.?\s*$", re.I)


@dataclass
class Requirement:
    identity: str
    path: Path
    line: int
    level: int
    end: int
    integration_required: bool = False
    integration_exempt: bool = False
    aggregates: list = field(default_factory=list)


class Checker:
    def __init__(self, root, excludes):
        self.root = root
        self.excludes = excludes
        self.diagnostics = []
        self.requirements = defaultdict(list)
        self.links = {"requirement": 0, "verifies": 0}
        self.excluded = set()
        self.unhandled = set()
        self.scanned_sources = 0
        self.edges = defaultdict(lambda: {"implementations": [], "tests": [], "test_references": [], "integration_tests": []})
        self.coverage = []
        self.test_sources = None
        self.integration_test_sources = None
        self.scope = {}

    def relative(self, path):
        return path.relative_to(self.root).as_posix()

    def issue(self, severity, code, path, line, message):
        self.diagnostics.append(dict(severity=severity, code=code, path=self.relative(path), line=line, message=message))

    def files(self, paths):
        def walk_error(error):
            self.issue("error", "unreadable_directory", Path(error.filename), 1, f"Cannot scan directory: {error.strerror}")

        found = set()
        for path in paths:
            # Explicit scan roots must obey the same directory policy as a
            # whole-project walk, including roots nested inside build/vendor
            # and default-excluded directories such as .agents/worktrees.
            relative = path.relative_to(self.root)
            scope_root = relative if path.is_dir() else relative.parent
            if any(part in DEFAULT_SKIP for part in scope_root.parts) or is_default_excluded(scope_root):
                if path.is_file():
                    self.excluded.add(relative.as_posix())
                continue
            if path.is_file():
                candidates = [path]
                self.consider(candidates, found)
                continue
            for directory, dirs, names in os.walk(path, followlinks=False, onerror=walk_error):
                kept = []
                for name in sorted(dirs):
                    candidate = Path(directory) / name
                    if name in DEFAULT_SKIP or candidate.is_symlink() or is_default_excluded(candidate.relative_to(self.root)):
                        continue
                    kept.append(name)
                dirs[:] = kept
                self.consider([Path(directory) / name for name in sorted(names)], found)
        return sorted(found)

    def consider(self, candidates, found):
        for path in candidates:
            relative = self.relative(path)
            if path.is_symlink() or any(fnmatch.fnmatchcase(relative, pattern) for pattern in self.excludes):
                self.excluded.add(relative)
            elif path.is_file():
                found.add(path)

    def read(self, path):
        try:
            return path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError) as exc:
            self.issue("error", "unreadable_file", path, 1, f"Cannot read UTF-8 text: {exc}")
            return None

    def sequence_diagram_spans(self, lines):
        """Line ranges of fenced ```mermaid blocks that contain a sequenceDiagram token.

        Mirrors the fence handling of parse_document: blockquote lines never open
        or close a fence, and the fence marker must sit in the first four columns.
        C4 and other mermaid diagrams do not produce spans.
        """
        spans = []
        fence = None
        start = 0
        mermaid = False
        sequence = False
        for i, line in enumerate(lines):
            if line.lstrip().startswith(">"):
                continue
            match = re.match(r"^ {0,3}(`{3,}|~{3,})(.*)$", line)
            if match:
                token, rest = match.groups()
                if fence is None:
                    fence, start = token, i
                    info = rest.strip().split()
                    mermaid = bool(info) and info[0].casefold() == "mermaid"
                    sequence = False
                elif token[0] == fence[0] and len(token) >= len(fence) and not rest.strip():
                    if mermaid and sequence:
                        spans.append((start, i))
                    fence = None
            elif fence is not None and mermaid and SEQUENCE_DIAGRAM.search(line):
                sequence = True
        return spans

    def parse_document(self, path):
        text = self.read(path)
        if text is None:
            return
        lines = text.splitlines()
        visible = list(lines)
        fence = None
        for i, line in enumerate(lines):
            if line.lstrip().startswith(">"):
                visible[i] = ""
                continue
            match = re.match(r"^ {0,3}(`{3,}|~{3,})(.*)$", line)
            if match:
                token, rest = match.groups()
                if fence is None:
                    fence = token
                elif token[0] == fence[0] and len(token) >= len(fence) and not rest.strip():
                    fence = None
                visible[i] = ""
            elif fence or line.startswith(("    ", "\t")):
                visible[i] = ""

        # Mask comments only after fenced examples have been removed, so an
        # example's unclosed <!-- cannot hide real requirements below it.
        def mask(match):
            return re.sub(r"[^\n]", " ", match[0])

        rendered = re.sub(r"<!--[\s\S]*?(?:-->|$)", mask, "\n".join(visible))
        visible = rendered.split("\n")
        anchor_lines = re.sub(r"(`+)(.*?)\1", mask, rendered, flags=re.S).split("\n")

        headings = []
        records = []
        for i, line in enumerate(visible):
            heading = HEADING.match(line)
            if not heading:
                continue
            level, title = len(heading[1]), heading[2]
            headings.append((i, level, title))
            identity = DECLARATION.match(title)
            if identity:
                record = Requirement(identity[1], path, i + 1, level, len(lines))
                records.append(record)
                self.requirements[record.identity].append(record)
        # A mermaid sequence diagram belongs to the section whose own content
        # (heading line up to the first heading of any level) holds it. This keeps
        # a document-level heading or a sibling section from inheriting another
        # scenario's diagram: only requirements nested under the section that
        # carries the diagram must come with an integration test.
        diagram_spans = self.sequence_diagram_spans(lines)
        sections = []
        for position, (i, level, _) in enumerate(headings):
            body_end = next((j for j, l, _ in headings[position + 1:] if l <= level), len(lines))
            own_end = headings[position + 1][0] if position + 1 < len(headings) else len(lines)
            has_diagram = any(start >= i and start < own_end for start, _ in diagram_spans)
            sections.append((i, level, body_end, has_diagram))
        for record in records:
            record.end = next((i for i, level, _ in headings if i >= record.line and level <= record.level), len(lines))
            # Direct body of the requirement: heading line up to its first child heading.
            direct_end = next((i for i, _, _ in headings if record.line <= i < record.end), record.end)
            record.integration_required = any(level < record.level and i <= record.line - 1 < body_end and has_diagram
                                              for i, level, body_end, has_diagram in sections)
            exemptions = [m[1].strip(" *.") for line in anchor_lines[record.line:direct_end] if (m := EXEMPTION.match(line))]
            if len(exemptions) > 1:
                self.issue("warning", "ambiguous_integration_exemption", path, record.line,
                           f"Multiple integration-test exemption lines for {record.identity}; the exemption is not applied")
            elif exemptions:
                if NOT_REQUIRED.match(exemptions[0].casefold()):
                    record.integration_exempt = True
                else:
                    self.issue("warning", "unknown_integration_exemption", path, record.line,
                               f'{record.identity}: unrecognized integration-test exemption value: "{exemptions[0]}" '
                               "(expected \"не требуется\" / \"not required\")")
            aggregation_values = [m[1].strip() for line in anchor_lines[record.line:direct_end]
                                  if (m := AGGREGATION.match(line))]
            if aggregation_values:
                aggregates = []
                for value in aggregation_values:
                    identities = self.parse_aggregation_ids(value)
                    if identities is None:
                        self.issue("warning", "unknown_aggregation_line", path, record.line,
                                   f'{record.identity}: unrecognized unit-test aggregation line: "{value}" '
                                   '(expected "на подпунктах (REQ-...)" / "on sub-requirements (REQ-...)" '
                                   "with a comma-separated list of requirement IDs)")
                        aggregates = []
                        break
                    if not aggregates:
                        # Several well-formed lines are not expected; the first one wins.
                        aggregates = identities
                record.aggregates = aggregates

    def parse_aggregation_ids(self, value):
        """Return the ID list of an aggregation value, or None if it does not parse.

        The value must be "на подпунктах (...)" / "on sub-requirements (...)"
        with an explicit comma-separated list of requirement IDs in brackets.
        """
        match = AGGREGATION_LIST.match(value)
        if not match:
            return None
        identities = [item.strip() for item in match[1].split(",")]
        if any(not re.fullmatch(ID, item) for item in identities):
            return None
        return identities

    def is_test(self, path):
        if self.test_sources is not None:
            return any(path == source or (source.is_dir() and path.is_relative_to(source)) for source in self.test_sources)
        relative = path.relative_to(self.root)
        if any(part.casefold() in TEST_DIRECTORIES for part in relative.parts[:-1]):
            return True
        name = path.name.casefold()
        return (name.startswith("test_") or
                bool(re.search(r"(?:_test|\.test|\.spec)\.", name)) or
                bool(re.search(r"(?:Test|Tests|Spec)\.[^.]+$", path.name)))

    def is_integration_test(self, path):
        if self.integration_test_sources is not None:
            return self.is_test(path) and any(
                path == source or (source.is_dir() and path.is_relative_to(source))
                for source in self.integration_test_sources)
        relative = path.relative_to(self.root)
        return self.is_test(path) and any(part.casefold() in INTEGRATION_TEST_DIRECTORIES
                                          for part in relative.parts[:-1])

    def check_link(self, path, line, content):
        match = LINK.fullmatch(content.strip())
        if not match:
            self.issue("error", "invalid_marker", path, line,
                       "Expected @requirement REQ-ID or @verifies REQ-ID with the bare requirement ID, "
                       "one per comment; Markdown links with a path or anchor are not accepted")
            return
        kind, identity = match.groups()
        self.links[kind] += 1
        records = self.requirements.get(identity)
        if not records:
            self.issue("error", "unknown_requirement", path, line,
                       f"Requirement {identity} is not defined in the scanned requirements corpus")
            return
        if len(records) != 1:
            self.issue("error", "ambiguous_requirement_link", path, line, f"Cannot credit a link to ambiguous requirement {identity}")
            return
        record = records[0]
        in_test = self.is_test(path)
        integration_test = in_test and self.is_integration_test(path)
        if kind == "verifies" and not in_test:
            self.issue("error", "invalid_test_location", path, line, f"{identity}: @verifies must be in a test file; configure --test-source for custom test locations")
            return
        if kind == "verifies" and record.aggregates and not integration_test:
            # The link is syntactically valid and stays recorded as a fact, but an
            # aggregator carries no unit-test obligations of its own. A marker
            # from an integration test is the allowed exception: it credits the
            # integration_tests edge that covers the aggregator's group.
            self.issue("warning", "verifies_on_aggregator", path, line,
                       f"{identity}: the aggregator carries no unit-test obligations; for the group's "
                       "integration coverage a marker from an integration test is allowed")
        if kind == "verifies":
            # An integration test keeps the usual test classification; its link
            # is credited to the separate integration_tests edge.
            role = "integration_tests" if integration_test else "tests"
        else:
            role = "test_references" if in_test else "implementations"
        self.edges[identity][role].append(dict(path=self.relative(path), line=line))

    def scan_source(self, path):
        text = self.read(path)
        if text is None:
            return
        self.scanned_sources += 1
        comments = {}
        if path.suffix in {".py", ".pyi"}:
            try:
                for token in tokenize.generate_tokens(io.StringIO(text).readline):
                    if token.type == tokenize.COMMENT:
                        if token.line[:token.start[1]].strip():
                            if MARKER.search(token.string):
                                self.issue("error", "invalid_marker", path, token.start[0], "Place the marker on a standalone comment line")
                        else:
                            content = token.string[1:].strip()
                            comments[token.start[0]] = content
                            if MARKER.search(content):
                                self.check_link(path, token.start[0], content)
            except (tokenize.TokenError, IndentationError, SyntaxError) as exc:
                self.issue("error", "source_parse_error", path, 1, f"Cannot tokenize Python comments: {exc}")
        else:
            # Deliberately a line protocol, not a multi-language syntax parser.
            for number, line in enumerate(text.splitlines(), 1):
                comment = COMMENT.fullmatch(line)
                if comment:
                    comments[number] = comment[1]
                    if MARKER.search(comment[1]):
                        self.check_link(path, number, comment[1])
        self.check_marker_runs(path, text, comments)

    def check_marker_runs(self, path, text, comments):
        count = 0
        for number, line in enumerate(text.splitlines(), 1):
            if number in comments:
                if MARKER.search(comments[number]):
                    count += 1
                    if count == 3:
                        self.issue("error", "too_many_consecutive_markers", path, number,
                                   "At most two @requirement/@verifies markers per comment block; "
                                   "place additional links at the relevant code or test checks")
            elif line.strip():
                # Blank lines and ordinary comments do not split a marker block.
                count = 0

    def check_aggregation_targets(self):
        """Cross-check the ID list of every aggregator against the corpus."""
        for records in self.requirements.values():
            for record in records:
                for target_id in record.aggregates:
                    targets = self.requirements.get(target_id)
                    if not targets:
                        self.issue("error", "aggregation_target_missing", record.path, record.line,
                                   f"{record.identity}: aggregated requirement {target_id} is not defined in the requirements corpus")
                        continue
                    target = targets[0]
                    # A nested aggregator is allowed; the same checks apply to its
                    # own list in turn, so nothing special is needed here.
                    if record.level and (target.path != record.path
                                         or not record.line < target.line <= record.end):
                        self.issue("warning", "aggregation_target_outside_section", record.path, record.line,
                                   f"{record.identity}: aggregated requirement {target_id} is defined outside the aggregator's section")

    def check_coverage(self):
        # Integration coverage of an aggregation group: an aggregator keeps the
        # group's integration-test duty, and the group is covered when the
        # aggregator itself or any listed sub-requirement carries a valid
        # integration test link. Sub-requirements never carry that duty
        # personally.
        group_edges = {}
        subitems = set()
        for identity, records in sorted(self.requirements.items()):
            record = records[0]
            if record.aggregates:
                edges = list(self.edges[identity]["integration_tests"])
                for child_id in record.aggregates:
                    edges.extend(self.edges[child_id]["integration_tests"])
                group_edges[identity] = edges
                subitems.update(record.aggregates)
        for identity, records in sorted(self.requirements.items()):
            definitions = [dict(path=self.relative(r.path), line=r.line) for r in records]
            edges = {role: sorted(locations, key=lambda loc: (loc["path"], loc["line"]))
                     for role, locations in self.edges[identity].items()}
            record = records[0]
            missing = []
            if len(records) != 1:
                state = "ambiguous"
            elif record.aggregates:
                # The aggregator delegates its unit duties to the listed
                # sub-requirements: no unit test and no implementation link of its
                # own. Under a scenario section with a sequence diagram it keeps
                # the group's integration-test duty instead; the exemption line in
                # its body lifts that duty.
                if (record.integration_required and not record.integration_exempt
                        and not group_edges[identity]):
                    missing.append("integration_test")
                    state = "incomplete"
                    self.issue("error", "missing_integration_test", record.path, record.line,
                               f"{identity}: no valid integration test link for the aggregator or its "
                               "listed sub-requirements in the selected scan scope")
                else:
                    state = "aggregated"
            else:
                for role, edge in (("implementation", "implementations"), ("test", "tests")):
                    if not edges[edge]:
                        missing.append(role)
                        self.issue("error", f"missing_{role}", record.path, record.line,
                                   f"{identity}: no valid {role} link found in the selected scan scope")
                # A scenario section with a sequence diagram obliges every
                # non-decomposed requirement to keep an integration test; the
                # exemption line in the requirement body lifts that duty for this
                # ID only. A requirement listed as a sub-requirement of an
                # aggregator has no personal integration duty; the group edge of
                # its aggregator carries the obligation instead.
                if (identity not in subitems and record.integration_required
                        and not record.integration_exempt and not edges["integration_tests"]):
                    missing.append("integration_test")
                    self.issue("error", "missing_integration_test", record.path, record.line,
                               f"{identity}: no valid integration test link found in the selected scan scope")
                state = "incomplete" if missing else "complete"
            self.coverage.append(dict(id=identity, definitions=definitions,
                                      aggregates=list(record.aggregates),
                                      integration_required=record.integration_required,
                                      integration_exempt=record.integration_exempt,
                                      **edges, missing=missing, state=state))
        self.check_subitem_integration_warnings(group_edges)

    def check_subitem_integration_warnings(self, group_edges):
        """Advise once per aggregator about sub-requirements outside integration coverage.

        A sub-requirement carries no integration obligation of its own, so a gap
        here is a warning, not an error: the group of a non-exempt aggregator is
        integration-covered, yet some of its sub-requirements are not exercised
        by any integration test. The warning is issued once for the aggregator
        and lists every uncovered sub-requirement, so review sees one entry per
        пункт instead of one per подпункт. Ambiguous and exempt
        sub-requirements and those with their own integration test link stay
        silent.
        """
        warned = set()
        for aggregator_id, edges in sorted(group_edges.items()):
            if not edges:
                continue
            aggregator = self.requirements[aggregator_id][0]
            if aggregator.integration_exempt:
                continue
            uncovered = []
            for child_id in aggregator.aggregates:
                if child_id in warned:
                    continue
                child_records = self.requirements.get(child_id)
                if not child_records:
                    continue  # aggregation_target_missing already reports this
                child = child_records[0]
                if len(child_records) != 1:
                    continue
                if self.edges[child_id]["integration_tests"] or child.integration_exempt:
                    continue
                warned.add(child_id)
                uncovered.append(child_id)
            if uncovered:
                self.issue("warning", "subitem_not_integration_covered", aggregator.path, aggregator.line,
                           f"{aggregator_id}: the aggregation group is integration-covered, but sub-requirements "
                           f"{', '.join(sorted(uncovered))} are not exercised by any integration test; "
                           "sub-requirements carry no integration obligation of their own")

    def report(self):
        counts = Counter(d["severity"] for d in self.diagnostics)
        coverage_counts = Counter(row["state"] for row in self.coverage)
        return dict(
            errors=counts["error"], warnings=counts["warning"],
            requirements=sum(len(v) for v in self.requirements.values()),
            scanned_sources=self.scanned_sources, links=self.links,
            diagnostics=sorted(self.diagnostics, key=lambda d: (d["path"], d["line"], d["code"])),
            excluded_files=sorted(self.excluded), unhandled_files=sorted(self.unhandled),
            excluded_directories=sorted(DEFAULT_SKIP | set(DEFAULT_EXCLUDED_DIRECTORIES)),
            scope=self.scope, coverage=self.coverage,
            coverage_summary={state: coverage_counts[state] for state in ("complete", "incomplete", "ambiguous", "aggregated")},
            semantic_verification="not_performed", tests_executed=False,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Project root (default: current directory)")
    parser.add_argument("--requirements", action="append", help="Requirement file or directory relative to root; repeatable (default: docs/requirements)")
    parser.add_argument("--source", action="append", help="Source file or directory relative to root; repeatable (default: whole project)")
    parser.add_argument("--test-source", action="append", help="Explicit test file or directory; repeatable. Replaces test-name detection and is also scanned")
    parser.add_argument("--integration-test-source", action="append",
                        help="Explicit integration test file or directory; repeatable. Replaces the conventional "
                             "integration/integrational directory detection and is also scanned")
    parser.add_argument("--exclude", action="append", default=[],
                        help="Exclude a project-relative glob; repeatable (applied on top of the default "
                             f"{' and '.join(DEFAULT_EXCLUDED_DIRECTORIES)} worktree skip)")
    parser.add_argument("--include-extension", action="append", default=[], help="Additional text suffix using the comment line protocol, e.g. .conf")
    parser.add_argument("--warnings-as-errors", action="store_true")
    parser.add_argument("--format", choices=("text", "json"), default="text")
    args = parser.parse_args()
    root = args.root.resolve()
    checker = Checker(root, args.exclude)
    configuration_error = False
    try:
        if not root.is_dir():
            raise ValueError("Project root must be an existing directory")

        def resolve_inputs(values):
            result = []
            for value in values:
                path = (root / value).resolve()
                if not path.is_relative_to(root) or not path.exists():
                    raise ValueError(f"Scan path must exist inside the project: {value}")
                result.append(path)
            return result

        requirement_paths = resolve_inputs(args.requirements or ["docs/requirements"])
        source_paths = resolve_inputs(args.source or ["."])
        checker.test_sources = resolve_inputs(args.test_source) if args.test_source is not None else None
        checker.integration_test_sources = (resolve_inputs(args.integration_test_source)
                                            if args.integration_test_source is not None else None)
        checker.scope = dict(requirements=[checker.relative(p) for p in requirement_paths],
                             sources=[checker.relative(p) for p in source_paths],
                             test_sources=[checker.relative(p) for p in checker.test_sources] if checker.test_sources is not None else [],
                             test_detection="explicit" if checker.test_sources is not None else "conventional_names",
                             integration_test_sources=[checker.relative(p) for p in checker.integration_test_sources] if checker.integration_test_sources is not None else [],
                             integration_test_detection="explicit" if checker.integration_test_sources is not None else "conventional_integration_dir",
                             excludes=args.exclude)
        documents = [p for p in checker.files(requirement_paths) if p.suffix.lower() == ".md"]
        if not documents:
            raise ValueError("No Markdown requirement documents were found")
        for path in documents:
            checker.parse_document(path)
        if not checker.requirements:
            checker.issue("error", "no_requirements", root, 1, "No requirement headings found; expected headings starting with REQ-AREA-NUMBER")
        for identity, records in checker.requirements.items():
            if len(records) > 1:
                for record in records:
                    checker.issue("error", "duplicate_id", record.path, record.line, f"Duplicate requirement definition: {identity}")
        extensions = DEFAULT_EXTENSIONS | {ext if ext.startswith(".") else "." + ext for ext in args.include_extension}
        scan_roots = source_paths + (checker.test_sources or []) + (checker.integration_test_sources or [])
        for path in checker.files(scan_roots):
            if path in documents or path.suffix.lower() == ".md":
                continue
            if path.suffix in extensions or path.name in {"Dockerfile", "Makefile"}:
                checker.scan_source(path)
            else:
                checker.unhandled.add(checker.relative(path))
        if not sum(checker.links.values()):
            checker.issue("warning", "no_links", root, 1, "No syntactically valid link markers found; this does not establish requirements coverage")
        checker.check_aggregation_targets()
        checker.check_coverage()
    except (OSError, ValueError) as exc:
        configuration_error = True
        checker.issue("error", "configuration_error", root, 1, str(exc))

    report = checker.report()
    if args.format == "json":
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        for diagnostic in report["diagnostics"]:
            print(f'{diagnostic["path"]}:{diagnostic["line"]}: {diagnostic["severity"]} [{diagnostic["code"]}] {diagnostic["message"]}')
        print(f'Checked {report["requirements"]} requirements; {report["errors"]} errors, {report["warnings"]} warnings.')
    return 2 if configuration_error else int(bool(report["errors"] or (args.warnings_as_errors and report["warnings"])))


if __name__ == "__main__":
    raise SystemExit(main())
