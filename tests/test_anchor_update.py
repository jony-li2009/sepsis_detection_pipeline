import importlib.util
from pathlib import Path
import pytest
from sepsis_rerun.common import file_hash,write_json


def test_update_uses_scratch_with_read_only_input_link_and_checks_before_copy(tmp_path):
    spec=importlib.util.spec_from_file_location('anchor_update',Path('scripts/anchor_code_update.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    source=tmp_path/'source';project=tmp_path/'project';original=tmp_path/'original_data'
    source.mkdir();project.mkdir();original.mkdir()
    (project/'pyproject.toml').write_text('test')
    (project/'data').symlink_to(original,target_is_directory=True)
    names=['src/example.py','data/anchored_inputs/lookback6h/manifest.json']
    for name in names:
        f=source/name;f.parent.mkdir(parents=True,exist_ok=True);f.write_text(name)
    write_json(source/'sepsis_onset_anchored_update_manifest.json',{'files':{n:file_hash(source/n) for n in names}})
    module.apply_update(source,project)
    assert (project/'work/anchored_inputs/lookback6h/manifest.json').exists()
    assert not list(original.iterdir())
    (project/'src/example.py').write_text('keep existing copy')
    (source/names[-1]).write_text('tampered')
    with pytest.raises(ValueError,match='checksum mismatch'):module.apply_update(source,project)
    assert (project/'src/example.py').read_text()=='keep existing copy'
