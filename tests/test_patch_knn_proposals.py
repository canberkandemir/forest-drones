import numpy as np
from forestpersons.dinov3_detector import PreprocessInfo
from forestpersons.patch_knn_proposals import connected_components, patch_scores_to_proposals

def test_components_are_eight_connected():
    assert len(connected_components(np.array([[1,0,0],[0,1,0],[0,0,0]],dtype=bool)))==1

def test_proposal_box_maps_patch_grid():
    info=PreprocessInfo(64,32,64,32,1.0,4,2); scores=np.zeros((2,4),dtype=np.float32); scores[0,1:3]=.8
    assert patch_scores_to_proposals(scores,info,.5)[0]["box"]==[16.0,0.0,48.0,16.0]

def test_threshold_is_deterministic():
    info=PreprocessInfo(64,32,64,32,1.0,4,2); assert patch_scores_to_proposals(np.ones((2,4),dtype=np.float32),info,1.1)==[]
