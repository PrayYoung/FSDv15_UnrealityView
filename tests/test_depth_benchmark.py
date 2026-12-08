from unrealityview.demo.depth_benchmark import graph_connected
from unrealityview.explicit3d.preprocess import depth_input_shape


def test_subset_graphs_and_rectangular_token_counts():
    assert graph_connected(5,[dict(a=i,b=i+1) for i in range(4)])
    assert not graph_connected(5,[dict(a=0,b=1),dict(a=2,b=3)])
    assert depth_input_shape(160,256,392)==(392,630)
    assert depth_input_shape(160,256,336)==(336,532)
    assert depth_input_shape(160,256,280)==(280,448)
