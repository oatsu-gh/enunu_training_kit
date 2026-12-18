"""utils/check_config.py の test。"""

from pathlib import Path

from utils.check_config import check_config

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = (ROOT / 'config.yaml').read_text(encoding='utf-8')


def _write(tmp_path: Path, text: str) -> Path:
    """config を conf などへの link と一緒に tmp_path に置く。"""
    for name in ('conf', 'dic', 'hed'):
        (tmp_path / name).symlink_to(ROOT / name)
    path = tmp_path / 'config.yaml'
    path.write_text(text, encoding='utf-8')
    return path


def test_default_config_is_valid() -> None:
    assert check_config(ROOT / 'config.yaml') == ([], [])


def test_errors_and_warnings(tmp_path: Path) -> None:
    extra = [
        'sampel_rate: 48000',  # 未知 (近い候補あり)
        'segment_mode: middle',  # 選択肢外
        'cpu_threads: 0',  # 範囲外
        'trajectory_smoothing: no',  # YAML 1.1 の真偽値
    ]
    text = DEFAULT.replace('segment_mode: rest', '').replace('cpu_threads:', '')
    text = text.replace('trajectory_smoothing: false', '')
    errors, warnings = check_config(_write(tmp_path, text + '\n'.join(extra) + '\n'))
    assert len(errors) == 3
    assert "unknown key 'sampel_rate' (did you mean sample_rate?)" in errors
    assert errors[1].startswith('segment_mode') and errors[2].startswith('cpu_threads')
    assert len(warnings) == 1 and "'no'" in warnings[0]


def test_duplicate_key(tmp_path: Path) -> None:
    errors, _ = check_config(_write(tmp_path, DEFAULT + 'spk: "again"\n'))
    assert len(errors) == 1 and 'duplicate key' in errors[0]


def test_missing_conf_file(tmp_path: Path) -> None:
    text = DEFAULT.replace('acoustic_model: etk_', 'acoustic_model: no_such_', 1)
    errors, _ = check_config(_write(tmp_path, text))
    assert len(errors) == 1 and 'no_such_acoustic' in errors[0]
