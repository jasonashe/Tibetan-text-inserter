"""Tests for the command line interface."""

import pytest

from tibetan_text_inserter.cli import build_parser, main
from tibetan_text_inserter.config import Settings


def test_version(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])
    assert exit_info.value.code == 0
    assert "0." in capsys.readouterr().out


def test_a_command_is_required():
    with pytest.raises(SystemExit):
        main([])


def test_unknown_command_is_rejected():
    with pytest.raises(SystemExit):
        main(["frobnicate"])


def test_run_reports_a_missing_pdf(tmp_path, capsys):
    code = main(["run", "--pdf", str(tmp_path / "absent.pdf")])
    assert code == 1
    assert "not found" in capsys.readouterr().err


def test_extract_reports_a_missing_pdf(tmp_path, capsys):
    assert main(["extract", "--pdf", str(tmp_path / "absent.pdf")]) == 1
    assert "not found" in capsys.readouterr().err


def test_convert_rejects_a_non_directory(tmp_path, capsys):
    assert main(["convert", str(tmp_path / "absent")]) == 1
    assert "not a directory" in capsys.readouterr().err


def test_convert_writes_a_mapping(tmp_path, capsys):
    from tibetan_text_inserter.gemini import DEFAULT_RUNNING_TITLE

    source = tmp_path / "dumps"
    source.mkdir()
    (source / "1-10.txt").write_text(
        "\n".join(["2", DEFAULT_RUNNING_TITLE, "ཀ", "ཁ"]), encoding="utf-8"
    )
    output = tmp_path / "t.txt"

    assert main(["convert", str(source), "-o", str(output)]) == 0
    assert output.read_text(encoding="utf-8").splitlines() == ["page_1_line_1|ཀ", "page_1_line_2|ཁ"]


def test_convert_honours_the_page_offset(tmp_path):
    from tibetan_text_inserter.gemini import DEFAULT_RUNNING_TITLE

    source = tmp_path / "dumps"
    source.mkdir()
    (source / "1-10.txt").write_text(
        "\n".join(["2", DEFAULT_RUNNING_TITLE, "ཀ"]), encoding="utf-8"
    )
    output = tmp_path / "t.txt"

    main(["convert", str(source), "-o", str(output), "--page-offset", "0"])
    assert output.read_text(encoding="utf-8").strip() == "page_2_line_1|ཀ"


def test_convert_reports_when_nothing_parses(tmp_path, capsys):
    source = tmp_path / "dumps"
    source.mkdir()
    assert main(["convert", str(source)]) == 1


# --- argument plumbing ----------------------------------------------------


def test_cli_overrides_reach_the_settings():
    from tibetan_text_inserter.cli import _settings_from

    args = build_parser().parse_args(
        ["run", "--edge-margin", "250", "--black-threshold", "180", "--render-scale", "3"]
    )
    settings = _settings_from(args)
    assert settings.edge_margin == 250
    assert settings.black_threshold == 180
    assert settings.render_scale == 3.0


def test_unset_options_keep_their_defaults():
    from tibetan_text_inserter.cli import _settings_from

    settings = _settings_from(build_parser().parse_args(["run"]))
    default = Settings()
    assert settings.edge_margin == default.edge_margin
    assert settings.interactive is False
    assert settings.search_layer is True


def test_no_search_layer_flag():
    from tibetan_text_inserter.cli import _settings_from

    settings = _settings_from(build_parser().parse_args(["run", "--no-search-layer"]))
    assert settings.search_layer is False


def test_interactive_flag():
    from tibetan_text_inserter.cli import _settings_from

    settings = _settings_from(build_parser().parse_args(["run", "--interactive"]))
    assert settings.interactive is True


def test_search_layer_scope_choices_are_validated():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["run", "--search-layer-scope", "sideways"])


def test_settings_reject_unknown_overrides():
    with pytest.raises(TypeError):
        Settings().with_overrides(not_a_real_setting=1)


def test_settings_ignore_none_overrides():
    assert Settings().with_overrides(edge_margin=None).edge_margin == Settings().edge_margin


# --- check ----------------------------------------------------------------


def test_check_reports_agreement(tmp_path, capsys, make_page_fn):
    """check compares detected line counts against transcription counts.

    A transcription offset by a page produces no error anywhere else in the
    pipeline -- the text simply lands on the wrong ink -- so this is the only
    place the mistake is visible before a full run.
    """
    import cv2
    import fitz

    from tibetan_text_inserter.transcriptions import save_transcriptions

    png = tmp_path / "page.png"
    cv2.imwrite(str(png), make_page_fn(line_rows=((150, 180), (250, 280), (350, 380))))
    doc = fitz.open()
    page = doc.new_page(width=400, height=300)
    page.insert_image(page.rect, filename=str(png))
    pdf = tmp_path / "scan.pdf"
    doc.save(str(pdf))
    doc.close()

    transcriptions = tmp_path / "t.txt"
    save_transcriptions(transcriptions, {f"page_1_line_{i}": "x" for i in (1, 2, 3)})

    code = main(["check", "--pdf", str(pdf), "--transcriptions", str(transcriptions)])
    out = capsys.readouterr().out
    assert code == 0
    assert "1/1 pages agree" in out


def test_check_flags_a_line_count_mismatch(tmp_path, capsys, make_page_fn):
    import cv2
    import fitz

    from tibetan_text_inserter.transcriptions import save_transcriptions

    png = tmp_path / "page.png"
    cv2.imwrite(str(png), make_page_fn(line_rows=((150, 180), (250, 280), (350, 380))))
    doc = fitz.open()
    page = doc.new_page(width=400, height=300)
    page.insert_image(page.rect, filename=str(png))
    pdf = tmp_path / "scan.pdf"
    doc.save(str(pdf))
    doc.close()

    transcriptions = tmp_path / "t.txt"
    save_transcriptions(transcriptions, {f"page_1_line_{i}": "x" for i in (1, 2)})

    code = main(["check", "--pdf", str(pdf), "--transcriptions", str(transcriptions)])
    assert code == 2
    assert "-1" in capsys.readouterr().out


def test_check_without_transcriptions(tmp_path, capsys):
    import fitz

    doc = fitz.open()
    doc.new_page(width=400, height=300)
    pdf = tmp_path / "scan.pdf"
    doc.save(str(pdf))
    doc.close()

    code = main(["check", "--pdf", str(pdf), "--transcriptions", str(tmp_path / "absent.txt")])
    assert code == 1
    assert "No transcriptions" in capsys.readouterr().out
