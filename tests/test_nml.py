import pytest

from traktor_beatthis.nml import read_grids

# Sanitized subset of a closed-format sample; no library paths or track IDs.
SAMPLE = """<NML VERSION="20"><COLLECTION><ENTRY>
<TEMPO BPM="159.764709" BPM_QUALITY="100.000000"/>
<CUE_V2 NAME="n.n." TYPE="5" START="0.000000" LEN="13699.171152" HOTCUE="0"/>
<CUE_V2 NAME="Beat Marker" TYPE="4" START="101244.804382" HOTCUE="-1">
  <GRID BPM="159.764709"/>
</CUE_V2>
<CUE_V2 NAME="Beat Marker" TYPE="4" START="210530.518668" HOTCUE="-1">
  <GRID BPM="140.000000"/>
</CUE_V2>
</ENTRY></COLLECTION></NML>"""


def test_nested_tempos(tmp_path):
    path = tmp_path / "sample.nml"
    path.write_text(SAMPLE)
    ((number, markers),) = read_grids(path)
    assert number == 1 and len(markers) == 2
    assert markers[0] == pytest.approx((101.244804382, 159.764709), abs=1e-9)
    assert markers[1] == pytest.approx((210.530518668, 140), abs=1e-9)
    assert path.read_text() == SAMPLE


@pytest.mark.parametrize("replacement", ["", '<GRID BPM="nan"/>', '<GRID BPM="0"/>'])
def test_never_infer_missing_section_tempo(tmp_path, replacement):
    path = tmp_path / "sample.nml"
    path.write_text(SAMPLE.replace('<GRID BPM="140.000000"/>', replacement))
    with pytest.raises(ValueError):
        list(read_grids(path))
