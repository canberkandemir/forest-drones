import io
from zipfile import ZipFile

from PIL import Image
import pytest

from scripts.audit_phase16c2_airesq import audit, person_box


def test_normalized_center_to_native_xywh():
    assert person_box("0 .5 .25 .25 .5",640,512) == [240,0,160,256]


@pytest.mark.parametrize("line", ["1 .5 .5 .1 .1","0 .5 .5 0 .1","0 nan .5 .1 .1","0 0 .5 .2 .1"])
def test_unsupported_person_targets(line):
    with pytest.raises(ValueError):
        person_box(line,640,512)


def test_explicit_empty_and_missing(tmp_path):
    image = io.BytesIO()
    Image.new("L",(32,32)).save(image,"PNG")
    path = tmp_path/"fixture.zip"
    with ZipFile(path,"w") as archive:
        for name in ("positive","negative","unknown"):
            archive.writestr(f"Benchmark/images/{name}.png",image.getvalue())
        archive.writestr("Benchmark/labels/positive.txt","0 .5 .5 .25 .25")
        archive.writestr("Benchmark/labels/negative.txt","")
    coco,report = audit(path)
    assert len(coco["images"])==2 and len(coco["annotations"])==1
    assert report["explicit_empty"]==report["missing"]==1
