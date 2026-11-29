"""Small helpers shared by the scripts in tools/."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]  # repository root


def resolve_data_yaml(data_yaml, out_dir=ROOT / "runs"):
    """Return a data YAML whose `path` is absolute.

    ultralytics resolves a relative `path` against its own global datasets directory,
    not against the YAML file or the current directory. This writes a copy of the
    YAML with `path` resolved against the repository root.
    """
    data_yaml = Path(data_yaml)
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    p = Path(cfg.get("path", "."))
    if not p.is_absolute():
        cfg["path"] = str((ROOT / p).resolve())
    if not Path(cfg["path"]).exists():
        raise FileNotFoundError(
            f"Dataset not found at {cfg['path']}. Run tools/prepare_data.py first (see README)."
        )
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"_resolved_{data_yaml.name}"
    out.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return str(out)
