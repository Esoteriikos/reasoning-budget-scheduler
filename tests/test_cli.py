from rbs.cli import main


def test_help_runs_without_a_command(capsys) -> None:
    assert main([]) == 0
    out = capsys.readouterr().out
    assert "rbs" in out
