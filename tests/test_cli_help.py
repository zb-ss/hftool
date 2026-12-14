"""Regression checks for top-level Click help."""
from click.testing import CliRunner

from hftool.cli.main import main


def test_help_preserves_lines_in_each_example():
    result = CliRunner().invoke(main, ["--help"], terminal_width=80)
    assert result.exit_code == 0, result.output
    examples = result.output.split("EXAMPLES:", 1)[1].split("Options:", 1)[0]
    lines = {line.strip() for line in examples.splitlines()}
    assert "# Interactive file selection" in lines
    assert "hftool -t t2i -i @ -o output.png" in lines
    assert 'hftool -t t2i -i "A cat" -o cat.png -- --num_inference_steps 20' in lines
    assert 'hftool -t t2i -i "A cat" -o cat.png --seed 42' in lines


def test_help_distinguishes_file_picker_from_json_input_builder():
    result = CliRunner().invoke(main, ["--help"], terminal_width=80)
    assert result.exit_code == 0, result.output
    picker = result.output.split("FILE PICKER", 1)[1].split("INTERACTIVE MODE:", 1)[0]
    interactive = result.output.split("INTERACTIVE MODE:", 1)[1].split("MANAGE MODELS:", 1)[0]
    assert "@           Interactive file picker" in picker
    assert "@?" not in picker
    assert "-i @?" in interactive
    assert "Guided JSON builder (i2i and i2v only)" in interactive
